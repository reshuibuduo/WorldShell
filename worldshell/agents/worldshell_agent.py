#!/usr/bin/env python3
"""ladder_hybrid_sparse_agent.py - Hybrid Routine Pure-Text Motion-Vector CLI + 2-TRAP Sparse Re-compilation.

Implements `esh-vec v3` for INSAIT LADDER (`SimplerEnv-Long` & `RobotArena-Long`):
1. `t=0` Initial Scene Compilation (1 VLM call via `gpt-6.3-astra` + 3D Depth SVD/Cross-Section fitting),
   immediately sealed via `compiler.seal()`.
2. Routine Execution (`>= 95%` of physical motion steps, ZERO vision tokens to runtime LLM):
   - Local `vLLM` serving `Qwen/Qwen4-35B-A3B-FP8` with `--language-model-only` emits pure-text
     parameterized vector CLI commands (`grasp_vec`, `rim_vec`, `push_vec`, `carry_vec`, `move_vec`,
     `probe_contact`, `recompile_dom`, `done`).
   - Underlying `HybridSmoothSE3Kernel` combines C2-blended 5th-order Minimum-Jerk aerial arches,
     WidowX in-plane XY gravity-sag feedforward + `CENTER` + `close_the_gap` adaptive Z-bias,
     flared-wall `rim_vec` & closed-jaw `push_vec` for wide/hollow bowls and pots, collision-free
     3D corridor clearance, `5x5` unoccupied destination release grid, and suite-accurate non-visual
     grasp/placement verification (properly handling Genesis's `openness==0.0` weld convention vs
     ManiSkill3's `openness>0.05` jaw-spread convention).
3. Hardware-Gated Event-Triggered Sparse Re-compilation (`2-TRAP` Firewall):
   - `recompile_dom` is physically rejected (`STDERR [E_FIREWALL_LOCKED]`) unless
     `consecutive_unrecovered_traps >= 2` (and strictly capped at `max_sparse_recompiles = 3`).
   - Before sparse refresh, the arm retracts to a clear camera view so zero objects are occluded,
     runs 1 sparse `gpt-6.3-astra` + 3D Depth SVD refresh, immediately re-seals vision, and returns
     a refreshed pure-text `World-DOM` to `Qwen4-35B-A3B`.

NOTE: Intentionally avoids `from __future__ import annotations` and `@dataclass` so LADDER's
`plugin/system.py` (`spec.loader.exec_module` without `sys.modules` registration) loads cleanly on Py3.10.
"""
import json
import math
import os
import re
import shlex
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from llm_clients import AstraSparseCompiler, PureTextVLLMClient
from motion_math import (
    compute_trajectory_smoothness_metrics,
    generate_blended_se3_trajectory,
    rot_axis_angle,
    rot_z,
)

_LOG_LOCK = threading.Lock()
_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)
_MAX_WIDOWX_JAW_SPAN_M = 0.074
_SAFE_GRIP_SPAN_M = 0.063  # 0.85 * 0.074m


ASTRA_COMPILE_PROMPT = """You see a robot manipulation workspace ({width}x{height} pixels, x right, y down).
Task instruction: "{task}"
{extra_note}

Compile EVERY movable object and destination container/surface mentioned in the task into a clean JSON object for a blind CLI robot controller.
Rules:
- Use concise snake_case IDs matching the task nouns (e.g. "carrot", "spoon", "eggplant", "apple", "banana", "lemon", "orange", "plate", "bin", "blue_towel", "purple_cloth", "yellow_cloth", "metal_pot", "blue_bowl"). If there are multiple identical objects, append _1, _2, etc.
- "role": "object" for items to be moved; "container" for surfaces/bins/plates/cloths/pots where items are placed. (If an item like a bowl or pot is itself being moved onto a cloth, its role is "object"!)
- "center": [x, y] pixel on a solid graspable part of the object (for utensils, pick the handle balance point; for bowls/pots being moved, pick the outer rim or handle rather than empty air; for destination plates/bins/cloths/pans/pots, pick the placement center).
- "bbox": [x1, y1, x2, y2] tight pixel bounding box around the entity.
- "on_dest": null if not yet on/in its target destination, or the destination's id string (e.g. "plate", "bin", "purple_cloth") if it is ALREADY clearly resting on/in that destination.

Return JSON ONLY in this exact schema:
{{
  "entities": [
    {{"id": "apple", "role": "object", "center": [310, 240], "bbox": [288, 225, 334, 256], "on_dest": null}}
  ],
  "subgoal_hint": "ordered list of remaining subgoals (obj -> dest) in exact task order"
}}"""


ASTRA_PLACEMENT_VERIFY_PROMPT = """You are verifying a single robot placement in a manipulation workspace ({width}x{height} pixels, x right, y down).
Task instruction: "{task}"
Action just executed: released "{obj_id}" aimed at destination "{dest_id}".
A 3D depth sensor detected possible spill/miss activity near "{dest_id}".

Inspect the image VERY CAREFULLY:
- Did "{obj_id}" ACTUALLY land INSIDE / ON "{dest_id}"?
  * For a bin/box/bowl/pot, if "{obj_id}" is resting on the table OUTSIDE the walls or balanced precariously on the outer edge, then `placed_inside` MUST be `false` and its `on_dest` MUST be `null`!
  * If "{obj_id}" dropped cleanly inside a deep bin and is partially hidden by the bin walls (no longer visible on the table outside), set `placed_inside` to `true`!
- Locate "{obj_id}" (if visible outside "{dest_id}") and "{dest_id}", plus any other visible unplaced task objects, using the exact IDs `{known_ids}`.

Return JSON ONLY in this exact schema:
{{
  "placed_inside": false,
  "reason": "orange bounced onto the table just outside the bin wall",
  "entities": [
    {{"id": "orange", "role": "object", "center": [410, 290], "bbox": [388, 270, 432, 312], "on_dest": null}}
  ],
  "subgoal_hint": "remaining subgoals in exact task order"
}}"""


ASTRA_AUDIT_DONE_PROMPT = """You are a strict visual auditor checking whether a robot has ACTUALLY completed a manipulation task ({width}x{height} pixels, x right, y down).
Task instruction: "{task}"
Known entity IDs from this episode: {known_ids}

Inspect the workspace VERY CAREFULLY for ANY failure or incomplete subgoal:
- Check if ANY required object bounced or rolled OUTSIDE its target container/bin/plate/cloth/towel (e.g., resting on the table right next to the bin/plate, or still at its starting spot).
- An object sitting on the table NEXT TO a bin/plate/cloth is NOT inside/on it (`on_dest: null`, `task_verified_complete: false`)!
- For objects that were placed inside a deep walled container/bin and are now hidden from the camera (no longer visible on the table), do NOT invent a false table bbox for them; simply mark them omitted or `on_dest: "<bin_id>"` and focus `entities` on every visible misplaced/unplaced object plus the containers.
- ONLY set `"task_verified_complete": true` if EVERY required object in the task is genuinely in/on its required final destination with ZERO misplaced, spilled, or unmoved items!

Return JSON ONLY in this exact schema:
{{
  "task_verified_complete": false,
  "discrepancies": ["orange is resting on the table outside bin"],
  "entities": [
    {{"id": "orange", "role": "object", "center": [410, 290], "bbox": [388, 270, 432, 312], "on_dest": null}},
    {{"id": "bin", "role": "container", "center": [340, 260], "bbox": [260, 190, 420, 330], "on_dest": null}}
  ],
  "subgoal_hint": "ordered list of ONLY the remaining/failed subgoals to fix"
}}"""


HYBRID_VEC_CLI_SYSTEM_PROMPT = """You are an embodied robot operator controlling a robotic manipulator strictly through `WorldShell` (`esh-vec v3` Motion-Vector CLI).
You have ZERO visual access. Operate exclusively from the compiled 3D World-DOM and CLI stdout/stderr feedback.

AVAILABLE COMMANDS (emit EXACTLY ONE clean command line per turn, no prose, no markdown fences, no brackets):
1. grasp_vec #<obj_id> --vel=0.22 --acc=1.5 --jerk=9.5 --blend_r=0.030
   Optional flags: --offset=(dx,dy,dz) --yaw=<deg|auto>
   Smoothly approaches, aligns wrist yaw via 3D SVD, plunges with sag compensation, closes jaws, lifts, and verifies grasp.
2. rim_vec #<wide_obj_id> --roll=-30 --inset=0.008 --vel=0.16
   Grasps wide hollow containers (bowls/pots whose span exceeds parallel jaws) on their flared rim wall with 30deg roll.
3. push_vec #<wide_obj_id> --to=#<flat_surface_id> --vel=0.15
   Slides a wide/heavy object (marked [WIDE_HOLLOW]) smoothly with closed jaws onto a flat surface on the table.
4. carry_vec --to=#<dest_id> --vel=0.24 --acc=1.6 --jerk=10.0 --blend_r=0.035
   Optional flags: --offset=(dx,dy,dz) --clear_z=0.10
   Transports held object along a collision-free C2 arch onto an unoccupied clear spot of `#dest_id`, releases gently, and verifies placement in 3D depth.
5. probe_contact #<obj_id>
   Zero-vision 3D depth-blob re-centering around `#obj_id`.
6. recompile_dom
   HARDWARE-GATED sparse visual refresh of the 3D World-DOM. LOCKED during normal operation! Call ONLY when STDERR explicitly prints [SPARSE_RECOMPILE_UNLOCKED].
7. done
   Call ONLY when EVERY subgoal of TASK is verified complete!

STRICT OPERATIONAL RULES:
- Execute ALL subgoals in the EXACT order required by TASK (for ordered tasks, follow the exact order; for relays like table->plate->bin, each carry_vec automatically updates `#obj`'s settled 3D coordinates so you can call `grasp_vec #<obj>` again).
- Skip any object already marked `on=#<its_target_dest>` unless TASK requires moving it again in a relay or transfer!
- For any object marked `[WIDE_HOLLOW]`: use `rim_vec #<obj> --roll=-30 --inset=0.008` followed by `carry_vec --to=#<dest>` FIRST (keep `push_vec` only as secondary fallback).
- On the 1st `TRAP` (`consecutive_traps=1`): `recompile_dom` is LOCKED. Immediately retry with pure-text CLI (`grasp_vec #<obj> --vel=0.15` using the DOM's updated coordinates; do NOT copy the old residual into `--offset`).
- Whenever STDERR says `[SPARSE_RECOMPILE_UNLOCKED]`, IMMEDIATELY emit `recompile_dom` on the very next turn to refresh displaced objects, then resume remaining subgoals!
- Whenever STDERR says `[TRAP_PLACE_OUTSIDE_CONFIRMED]` or `[AUDIT_REJECTED_DONE]`, the 3D World-DOM has ALREADY been visually refreshed and the destination aim auto-calibrated: IMMEDIATELY re-grasp the reported missed/spilled object(s) and place them cleanly BEFORE proceeding or emitting `done` again!
"""


ZERO_VISION_VEC_CLI_SYSTEM_PROMPT = HYBRID_VEC_CLI_SYSTEM_PROMPT.replace(
    "6. recompile_dom\n   HARDWARE-GATED sparse visual refresh of the 3D World-DOM. LOCKED during normal operation! Call ONLY when STDERR explicitly prints [SPARSE_RECOMPILE_UNLOCKED].\n",
    "",
).replace(
    "- Whenever STDERR says `[SPARSE_RECOMPILE_UNLOCKED]`, IMMEDIATELY emit `recompile_dom` on the very next turn to refresh displaced objects, then resume remaining subgoals!\n",
    "- Vision is permanently sealed after t=0; recover from any TRAP using `probe_contact #<obj>`, adjusted `grasp_vec`, `rim_vec`, or `push_vec`.\n",
)


class WorldEntity3D:
    def __init__(
        self,
        handle: str,
        role: str,
        center_xy: np.ndarray,
        pos: np.ndarray,
        top_z: float,
        surf_z: float,
        table_z: float,
        extents: np.ndarray,
        grasp_yaw_deg: float,
        elongated: bool,
        is_wide_hollow: bool = False,
        handle_grip_xy: Optional[np.ndarray] = None,
        is_deep: bool = False,
        currently_on: Optional[str] = None,
        aabb_min_xy: Optional[np.ndarray] = None,
        aabb_max_xy: Optional[np.ndarray] = None,
    ) -> None:
        self.handle = handle
        self.role = role
        self.center_xy = np.asarray(center_xy, dtype=np.float64).reshape(2)
        self.pos = np.asarray(pos, dtype=np.float64).reshape(3)
        self.top_z = float(top_z)
        self.surf_z = float(surf_z)
        self.table_z = float(table_z)
        self.extents = np.asarray(extents, dtype=np.float64).reshape(3)  # [L, W, H] with L >= W
        self.grasp_yaw_deg = float(grasp_yaw_deg)
        self.elongated = bool(elongated)
        self.is_wide_hollow = bool(is_wide_hollow)
        self.handle_grip_xy = (
            np.asarray(handle_grip_xy, dtype=np.float64).reshape(2)
            if handle_grip_xy is not None
            else None
        )
        self.is_deep = bool(is_deep)
        self.currently_on = currently_on
        self.aabb_min_xy = (
            np.asarray(aabb_min_xy, dtype=np.float64).reshape(2)
            if aabb_min_xy is not None
            else (self.center_xy - 0.5 * self.extents[:2])
        )
        self.aabb_max_xy = (
            np.asarray(aabb_max_xy, dtype=np.float64).reshape(2)
            if aabb_max_xy is not None
            else (self.center_xy + 0.5 * self.extents[:2])
        )
        self.fail_count = 0
        # In-episode closed-loop self-calibration state (updated ONLY on observed placement misses)
        self.calib_offset_xy = np.zeros(2, dtype=np.float64)
        self.release_margin_scale = 1.0


def _parse_vec3_opt(s: str) -> np.ndarray:
    parts = [float(x.strip()) for x in s.strip().strip("()[]{}").split(",") if x.strip()]
    if len(parts) != 3:
        return np.zeros(3, dtype=np.float64)
    return np.array(parts, dtype=np.float64)


def _parse_flags(tokens: List[str]) -> Tuple[List[str], Dict[str, str]]:
    pos: List[str] = []
    flags: Dict[str, str] = {}
    i = 0
    while i < len(tokens):
        t = tokens[i].strip("[]")
        if not t:
            i += 1
            continue
        if t.startswith("--"):
            if "=" in t:
                k, v = t[2:].split("=", 1)
                flags[k.strip()] = v.strip().strip("[]")
            elif i + 1 < len(tokens) and not tokens[i + 1].strip("[]").startswith("--"):
                flags[t[2:].strip()] = tokens[i + 1].strip().strip("[]")
                i += 1
            else:
                flags[t[2:].strip()] = "true"
        else:
            pos.append(t)
        i += 1
    return pos, flags


def _wrap_yaw_deg(deg: float) -> float:
    return float(((deg + 90.0) % 180.0) - 90.0)


def _nearest_blob(points_m: np.ndarray, seed_xy: np.ndarray, cell_m: float = 0.012) -> np.ndarray:
    """Extract 8-connected 1.2cm XY grid component closest to `seed_xy`."""
    if points_m.shape[0] < 12:
        return points_m
    cells = np.floor(points_m[:, :2] / cell_m).astype(np.int64)
    members: Dict[Tuple[int, int], List[int]] = {}
    for idx, cell in enumerate(map(tuple, cells)):
        members.setdefault(cell, []).append(idx)

    def _dist(cell: Tuple[int, int]) -> float:
        cx = (cell[0] + 0.5) * cell_m
        cy = (cell[1] + 0.5) * cell_m
        return float(math.hypot(cx - float(seed_xy[0]), cy - float(seed_xy[1])))

    seed_cell = min(members, key=_dist)
    seen = {seed_cell}
    frontier = [seed_cell]
    while frontier:
        cx, cy = frontier.pop()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nb = (cx + dx, cy + dy)
                if nb in members and nb not in seen:
                    seen.add(nb)
                    frontier.append(nb)
    idxs = [idx for c in seen for idx in members[c]]
    return points_m[idxs]


def _fit_box_svd(points_m: np.ndarray, support_z: float) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Fit oriented 2D box via SVD: returns (center_xy, extents[L>=W, H], yaw_rad in [-pi/2,pi/2), top_z)."""
    xy = points_m[:, :2]
    mean_xy = xy.mean(axis=0)
    centred = xy - mean_xy
    yaw = 0.0
    if points_m.shape[0] >= 5:
        _, _, vh = np.linalg.svd(centred, full_matrices=False)
        yaw = float(math.atan2(vh[0, 1], vh[0, 0]))
    c, s = math.cos(yaw), math.sin(yaw)
    rot = centred @ np.array([[c, s], [-s, c]], dtype=np.float64).T
    lo = np.percentile(rot, 3.0, axis=0)
    hi = np.percentile(rot, 97.0, axis=0)
    mid_r = 0.5 * (lo + hi)
    center_xy = mean_xy + np.array([c * mid_r[0] - s * mid_r[1], s * mid_r[0] + c * mid_r[1]], dtype=np.float64)
    ext0 = max(0.010, float(hi[0] - lo[0]))
    ext1 = max(0.010, float(hi[1] - lo[1]))
    if ext1 > ext0:
        ext0, ext1 = ext1, ext0
        yaw += math.pi / 2.0
    yaw = float(((yaw + math.pi / 2.0) % math.pi) - math.pi / 2.0)
    top_z = float(np.percentile(points_m[:, 2], 90.0))
    height = max(0.008, top_z - support_z)
    return center_xy, np.array([ext0, ext1, height], dtype=np.float64), yaw, top_z


def _cross_section_grip(
    points_m: np.ndarray,
    center_xy: np.ndarray,
    length_m: float,
    yaw_rad: float,
    max_width_m: float = _SAFE_GRIP_SPAN_M,
    samples: int = 5,
) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
    """5-slab cross-section profile along major axis -> (best_grip_xy, grip_width, optional_handle_xy)."""
    along = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float64)
    across = np.array([-along[1], along[0]], dtype=np.float64)
    rel = points_m[:, :2] - center_xy[None, :]
    t_along = rel @ along
    step = max(0.008, length_m / float(samples))

    widths: List[Tuple[float, float, np.ndarray]] = []
    for i in range(samples):
        lo = -0.5 * length_m + i * step
        slab = points_m[(t_along >= lo) & (t_along < lo + step)]
        if slab.shape[0] < 3:
            widths.append((0.0, lo + 0.5 * step, center_xy.copy()))
            continue
        w = float(np.ptp((slab[:, :2] - center_xy[None, :]) @ across))
        slab_xy = np.median(slab[:, :2], axis=0)
        widths.append((w, lo + 0.5 * step, slab_xy))

    mid_w = widths[samples // 2][0]
    best_xy = center_xy.copy()
    best_w = -1.0
    handle_xy: Optional[np.ndarray] = None
    best_handle_w = 999.0

    for idx, (w, off, slab_xy) in enumerate(widths):
        if 0.006 <= w <= max_width_m and w > best_w:
            best_w = w
            best_xy = slab_xy
        # Protruding handle slab on outer slabs (e.g. pot handle)
        if idx in (0, samples - 1) and 0.010 <= w <= 0.054 and w < best_handle_w:
            best_handle_w = w
            handle_xy = slab_xy

    if 0.006 <= mid_w <= max_width_m:
        return center_xy.copy(), mid_w, handle_xy
    if best_w > 0.0:
        return best_xy, best_w, handle_xy
    return center_xy.copy(), 0.0, handle_xy


class Perception3DSVD:
    """Zero-VLM 3D depth point-cloud SVD, cross-section, corridor clearance & release-grid engine."""

    def __init__(self, arm: Any, camera: str) -> None:
        self.arm = arm
        self.camera = camera
        obs0 = arm.observation
        self.is_franka = (str(obs0.get("robot", "")).lower() == "franka") or (float(arm._config.tool_offset_m) >= 0.08)
        self.is_simpler = (not self.is_franka) and (float(arm._config.max_step_m) >= 0.035)
        self.is_robot_arena = (not self.is_franka) and (not self.is_simpler)
        self.safe_grip_span_m = 0.068 if self.is_franka else _SAFE_GRIP_SPAN_M
        self._support_samples: List[float] = []

    def _frame(self) -> Any:
        return self.arm._episode.observation.cameras.get(self.camera)

    def _not_the_arm(self, points: np.ndarray, tip_pos: np.ndarray, carrying: bool) -> np.ndarray:
        rad = 0.18 if self.is_franka else 0.12
        beside = np.linalg.norm(points[:, :2] - tip_pos[:2], axis=1) < rad
        drop = 0.055 if carrying else 0.022
        keep = ~(beside & (points[:, 2] > float(tip_pos[2]) - drop))
        if self.is_franka and not carrying:
            # Exclude high Franka forearm/wrist links above tabletop workspace (>0.32m)
            keep = keep & (points[:, 2] < 0.32)
        return keep

    def _in_range(self, points: np.ndarray, frame: Any) -> np.ndarray:
        finite = np.isfinite(points).all(axis=1)
        cam_p = np.asarray(frame.base_from_camera[:3, 3], dtype=np.float64)
        safe_pts = np.where(finite[:, None], points, 0.0)
        dist = np.linalg.norm(safe_pts - cam_p[None, :], axis=1)
        ws_min = np.asarray(self.arm._config.workspace_min_m, dtype=np.float64) - 0.12
        ws_max = np.asarray(self.arm._config.workspace_max_m, dtype=np.float64) + 0.15
        in_ws = ((safe_pts >= ws_min) & (safe_pts <= ws_max)).all(axis=1)
        return finite & (dist > 0.05) & (dist < 2.5) & in_ws

    def full_cloud(self, carrying: bool = False) -> Tuple[np.ndarray, float]:
        frame = self._frame()
        if frame is None:
            return np.zeros((0, 3), dtype=np.float64), 0.0
        H_d, W_d = frame.shape[0], frame.shape[1]
        cols, rows = np.meshgrid(np.arange(0, W_d, 4), np.arange(0, H_d, 4), indexing="xy")
        pts = frame.unproject(np.stack([cols.ravel(), rows.ravel()], axis=1).astype(np.float64))
        pts = pts[self._in_range(pts, frame)]
        if pts.shape[0] > 0:
            pts = pts[self._not_the_arm(pts, self.arm.position(), carrying)]
        support_z = self.estimate_support_z(pts)
        return pts, support_z

    def estimate_support_z(self, cloud: np.ndarray) -> float:
        if self.is_robot_arena:
            # RobotArena table plane sits strictly at z=0.0m (same as harness_robot_arena_composition.yaml)
            return 0.0
        if cloud.shape[0] >= 20:
            z = cloud[:, 2]
            if self.is_franka:
                z_tbl = z[(z >= -0.02) & (z <= 0.12)]
                if z_tbl.size >= 20:
                    z = z_tbl
            span = max(0.01, float(np.ptp(z)))
            bins = max(10, int(span / 0.005) + 1)
            counts, edges = np.histogram(z, bins=bins)
            peak = int(np.argmax(counts))
            band = z[(z >= edges[peak]) & (z <= edges[peak + 1])]
            if band.size > 0:
                self._support_samples.append(float(np.median(band)))
        if self._support_samples:
            return float(np.median(self._support_samples))
        return 0.0

    def fit_entity_from_bbox(
        self,
        hid: str,
        role: str,
        center_uv: Sequence[float],
        bbox_xyxy: Sequence[float],
        rival_bboxes_xyxy: List[Sequence[float]],
        support_z: float,
        carrying: bool = False,
        on_dest: Optional[str] = None,
    ) -> Optional[WorldEntity3D]:
        frame = self._frame()
        image = (self.arm.observation.get("images") or {}).get(self.camera)
        if frame is None or image is None:
            return None

        H_img, W_img = image.shape[0], image.shape[1]
        H_d, W_d = frame.shape[0], frame.shape[1]
        sx, sy = W_d / float(W_img), H_d / float(H_img)

        cx_u, cy_v = float(center_uv[0]), float(center_uv[1])
        p_seed = self.arm.locate(self.camera, cx_u, cy_v)

        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        bx1, bx2 = min(x1, x2), max(x1, x2)
        by1, by2 = min(y1, y2), max(y1, y2)

        u1 = max(0, int(math.floor(bx1 * sx)))
        u2 = min(W_d - 1, int(math.ceil(bx2 * sx)))
        v1 = max(0, int(math.floor(by1 * sy)))
        v2 = min(H_d - 1, int(math.ceil(by2 * sy)))
        if u2 <= u1 or v2 <= v1:
            if p_seed is None:
                return None
            return WorldEntity3D(
                handle=hid,
                role=role,
                center_xy=p_seed[:2],
                pos=p_seed.copy(),
                top_z=float(p_seed[2]),
                surf_z=float(p_seed[2]),
                table_z=support_z,
                extents=np.array([0.04, 0.04, max(0.012, float(p_seed[2]) - support_z)]),
                grasp_yaw_deg=0.0,
                elongated=False,
                currently_on=on_dest,
            )

        step_u = max(1, (u2 - u1) // 36)
        step_v = max(1, (v2 - v1) // 36)
        uu, vv = np.meshgrid(np.arange(u1, u2 + 1, step_u), np.arange(v1, v2 + 1, step_v), indexing="xy")
        pixels = np.stack([uu.ravel(), vv.ravel()], axis=1).astype(np.float64)
        points = frame.unproject(pixels)

        mask = self._in_range(points, frame)
        pixels, points = pixels[mask], points[mask]
        if points.shape[0] > 0:
            amask = self._not_the_arm(points, self.arm.position(), carrying)
            pixels, points = pixels[amask], points[amask]

        if points.shape[0] < 6:
            if p_seed is None:
                return None
            return WorldEntity3D(
                handle=hid,
                role=role,
                center_xy=p_seed[:2],
                pos=p_seed.copy(),
                top_z=float(p_seed[2]),
                surf_z=float(p_seed[2]),
                table_z=support_z,
                extents=np.array([0.04, 0.04, max(0.012, float(p_seed[2]) - support_z)]),
                grasp_yaw_deg=0.0,
                elongated=False,
                currently_on=on_dest,
            )

        if role == "object":
            z_hi_cap = support_z + (0.16 if self.is_franka else 0.22)
            fg_mask = (points[:, 2] > support_z + 0.0045) & (points[:, 2] < z_hi_cap)
            if np.count_nonzero(fg_mask) >= 6:
                pixels, points = pixels[fg_mask], points[fg_mask]

            # Mask out pixels inside overlapping rival object bboxes (unless rival encompasses >85% of us)
            for rb in rival_bboxes_xyxy:
                rx1, ry1, rx2, ry2 = min(rb[0], rb[2]) * sx, min(rb[1], rb[3]) * sy, max(rb[0], rb[2]) * sx, max(rb[1], rb[3]) * sy
                inside = (pixels[:, 0] >= rx1) & (pixels[:, 0] <= rx2) & (pixels[:, 1] >= ry1) & (pixels[:, 1] <= ry2)
                if np.count_nonzero(inside) < 0.85 * len(inside) and np.count_nonzero(~inside) >= 8:
                    pixels, points = pixels[~inside], points[~inside]

            # Nearest camera-depth layer within 8 cm to discard background clutter
            cam_axis = np.asarray(frame.base_from_camera[:3, 2], dtype=np.float64)
            cam_orig = np.asarray(frame.base_from_camera[:3, 3], dtype=np.float64)
            depths = (points - cam_orig[None, :]) @ cam_axis
            dmask = depths < float(np.min(depths)) + 0.08
            if np.count_nonzero(dmask) >= 6:
                pixels, points = pixels[dmask], points[dmask]

            # 8-connected 1.2cm XY blob closest to seed ray
            seed_xy = p_seed[:2] if (p_seed is not None and np.isfinite(p_seed).all()) else np.median(points[:, :2], axis=0)
            blob = _nearest_blob(points, seed_xy, cell_m=0.012)
            if blob.shape[0] >= 6:
                points = blob

            center_xy, extents, yaw_rad, top_z = _fit_box_svd(points, support_z)
            aabb_min_xy = np.percentile(points[:, :2], 3.0, axis=0)
            aabb_max_xy = np.percentile(points[:, :2], 97.0, axis=0)
            world_span_xy = aabb_max_xy - aabb_min_xy
            L_ext, W_ext, H_ext = float(extents[0]), float(extents[1]), float(extents[2])
            elongated = L_ext > 1.38 * max(0.012, W_ext)

            grip_xy, grip_w, handle_xy = _cross_section_grip(points, center_xy, L_ext, yaw_rad, self.safe_grip_span_m)
            # Check unrotated SVD minor-axis width (never rotated world AABB, which inflates diagonal utensils!)
            if self.is_robot_arena:
                is_wide_hollow = (W_ext > 0.062) or (grip_w <= 0.0 and W_ext > 0.058)
            elif self.is_franka:
                is_wide_hollow = (W_ext > 0.074) or (grip_w <= 0.0 and W_ext > 0.070)
            else:
                is_wide_hollow = False

            # Local grasp height near `grip_xy`
            r_loc = max(0.020, 0.5 * (grip_w if grip_w > 0.0 else W_ext))
            near = points[np.linalg.norm(points[:, :2] - grip_xy[None, :], axis=1) < r_loc]
            if near.shape[0] < 3:
                near = points
            local_top = float(np.percentile(near[:, 2], 90.0))
            local_foot = float(np.percentile(near[:, 2], 5.0))

            if self.is_simpler:
                # SimplerEnv lays objects axis-aligned; curved stems (eggplant) can skew SVD yaw at t=0
                yaw_deg = 0.0
                grip_xy = grip_xy.copy()
                grip_xy[1] = min(float(grip_xy[1]), 0.160)
                grasp_z = max(
                    support_z + 0.004,
                    support_z + 0.48 * (local_top - support_z),
                    min(local_foot, local_top - 0.004),
                )
                grasp_z = min(grasp_z, max(support_z + 0.004, local_top - 0.003))
            elif self.is_franka:
                # RoboLab Franka Panda (80mm parallel jaws): align perpendicular to elongated object major axis
                yaw_deg = round(math.degrees(yaw_rad), 1) if elongated else 0.0
                grasp_z = max(
                    support_z + 0.008,
                    support_z + 0.46 * (local_top - support_z),
                    min(local_foot + 0.006, local_top - 0.006),
                )
                grasp_z = min(grasp_z, max(support_z + 0.008, local_top - 0.006))
            else:
                # RobotArena objects rest at arbitrary free yaw and grasp from top (grasp_z_offset_m=-0.005)
                yaw_deg = round(math.degrees(yaw_rad), 1) if elongated else 0.0
                grasp_z = max(support_z + 0.002, local_top - 0.005)

            return WorldEntity3D(
                handle=hid,
                role="object",
                center_xy=center_xy,
                pos=np.array([float(grip_xy[0]), float(grip_xy[1]), float(grasp_z)], dtype=np.float64),
                top_z=top_z,
                surf_z=local_top,
                table_z=support_z,
                extents=extents,
                grasp_yaw_deg=yaw_deg,
                elongated=elongated,
                is_wide_hollow=is_wide_hollow,
                handle_grip_xy=handle_xy,
                is_deep=False,
                currently_on=on_dest,
                aabb_min_xy=aabb_min_xy,
                aabb_max_xy=aabb_max_xy,
            )
        else:
            # Destination container or flat surface (plate, towel, cloth, pan, pot, bin)
            # Exclude overlapping movable object bboxes so nearby items don't inflate cloth surf_z
            for rb in rival_bboxes_xyxy:
                rx1, ry1, rx2, ry2 = min(rb[0], rb[2]) * sx, min(rb[1], rb[3]) * sy, max(rb[0], rb[2]) * sx, max(rb[1], rb[3]) * sy
                inside = (pixels[:, 0] >= rx1) & (pixels[:, 0] <= rx2) & (pixels[:, 1] >= ry1) & (pixels[:, 1] <= ry2)
                if np.count_nonzero(inside) < 0.85 * len(inside) and np.count_nonzero(~inside) >= 8:
                    pixels, points = pixels[~inside], points[~inside]

            center_xy, extents, yaw_rad, top_z = _fit_box_svd(points, support_z)
            aabb_min_xy = np.percentile(points[:, :2], 3.0, axis=0)
            aabb_max_xy = np.percentile(points[:, :2], 97.0, axis=0)
            surf_z = float(np.percentile(points[:, 2], 25.0))
            is_deep = (top_z - support_z) > 0.038
            # For flat surfaces (plates/cloths), p_seed hits the top surface reliably; for deep walled containers
            # viewed obliquely, a single raycast hits the front/back wall, so keep the 3D point-cloud geometric center!
            if (not is_deep) and (p_seed is not None) and np.isfinite(p_seed).all():
                if np.all(np.abs(p_seed[:2] - center_xy) <= 0.55 * extents[:2]):
                    center_xy = p_seed[:2].copy()
            place_z = (top_z + 0.018) if is_deep else max(support_z + 0.006, surf_z + 0.006)
            return WorldEntity3D(
                handle=hid,
                role="container",
                center_xy=center_xy,
                pos=np.array([float(center_xy[0]), float(center_xy[1]), float(place_z)], dtype=np.float64),
                top_z=max(top_z, surf_z),
                surf_z=surf_z,
                table_z=support_z,
                extents=np.maximum(extents, np.array([0.06, 0.06, 0.008])),
                grasp_yaw_deg=round(math.degrees(yaw_rad), 1),
                elongated=float(extents[0]) > 1.35 * float(extents[1]),
                is_wide_hollow=False,
                is_deep=is_deep,
                currently_on=None,
                aabb_min_xy=aabb_min_xy,
                aabb_max_xy=aabb_max_xy,
            )

    def column_top(self, cloud: np.ndarray, support_z: float, xy: np.ndarray, radius_m: float) -> float:
        if cloud.shape[0] == 0:
            return support_z
        obs = cloud[cloud[:, 2] <= support_z + (0.35 if self.is_franka else 0.25)]
        if obs.shape[0] == 0:
            return support_z
        near = obs[np.linalg.norm(obs[:, :2] - xy[None, :2], axis=1) < radius_m]
        if near.shape[0] < 3:
            return support_z
        return float(np.percentile(near[:, 2], 90.0))

    def corridor_clearance_z(
        self, cloud: np.ndarray, support_z: float, start_xy: np.ndarray, goal_xy: np.ndarray, radius_m: float = 0.06
    ) -> float:
        if cloud.shape[0] == 0:
            return support_z
        obs = cloud[cloud[:, 2] <= support_z + (0.35 if self.is_franka else 0.25)]
        if obs.shape[0] == 0:
            return support_z
        seg = goal_xy[:2] - start_xy[:2]
        lsq = float(seg @ seg)
        off = obs[:, :2] - start_xy[None, :2]
        t = np.clip((off @ seg) / lsq, 0.0, 1.0) if lsq > 1e-9 else np.zeros(len(obs))
        nearest = start_xy[None, :2] + t[:, None] * seg[None, :]
        inside = np.linalg.norm(obs[:, :2] - nearest, axis=1) < radius_m
        return float(np.max(obs[inside, 2])) if np.any(inside) else support_z

    def find_clear_release_spot(
        self, cloud: np.ndarray, support_z: float, dest: WorldEntity3D, held_ext: np.ndarray
    ) -> np.ndarray:
        """Rank 5x5 grid inside destination by (lowest piled height above dest median, closest to center).
        Uses universal wall-clearance geometry scaled dynamically by in-episode `dest.release_margin_scale`
        (tightened automatically if sparse visual self-check ever observes an object spilling outside!).
        """
        radius = 0.5 * float(min(held_ext[0], held_ext[1]))
        wall_margin = 0.028 if dest.is_deep else 0.008
        reach = np.maximum(0.5 * dest.extents[:2] - radius - wall_margin, 0.0) * float(dest.release_margin_scale)
        if float(np.max(reach)) < 0.012:
            col = self.column_top(cloud, support_z, dest.center_xy, max(radius, 0.02))
            return np.array([dest.center_xy[0], dest.center_xy[1], max(dest.surf_z, col)], dtype=np.float64)

        steps = np.linspace(-1.0, 1.0, 5)
        gx, gy = np.meshgrid(steps, steps, indexing="xy")
        offsets = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        cands = dest.center_xy[None, :] + offsets * reach[None, :]

        measured = np.array(
            [self.column_top(cloud, support_z, c, max(radius, 0.020)) for c in cands], dtype=np.float64
        )
        level = float(np.median(measured))
        piled = np.maximum(measured - level, 0.0)
        rung = np.round(piled / 0.020)
        dist_c = np.linalg.norm(cands - dest.center_xy[None, :], axis=1)
        best = int(np.lexsort((dist_c, rung))[0])
        return np.array([float(cands[best, 0]), float(cands[best, 1]), float(measured[best])], dtype=np.float64)

    def detect_placement_anomaly(
        self,
        cloud_pre: np.ndarray,
        cloud_post: np.ndarray,
        support_z: float,
        dest: WorldEntity3D,
        spot_xy: np.ndarray,
        held_ext: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        """Zero-VLM 3D Depth-Diff Placement Sentinel.
        Compares 1.5cm height grids before carry vs after release across:
          (1) Interior footprint of `dest`, and
          (2) Outside spill halo (1.5cm..17cm outside `dest`'s AABB).
        Detects bounced/rolled/spilled objects immediately after drop with ZERO VLM cost on clean drops!
        """
        if cloud_pre.shape[0] < 30 or cloud_post.shape[0] < 30:
            return None
        cell_m = 0.015
        pad = 0.18
        lo = np.minimum(dest.aabb_min_xy, spot_xy[:2] - 0.06) - pad
        hi = np.maximum(dest.aabb_max_xy, spot_xy[:2] + 0.06) + pad
        nx = max(6, min(64, int(math.ceil((hi[0] - lo[0]) / cell_m))))
        ny = max(6, min(64, int(math.ceil((hi[1] - lo[1]) / cell_m))))

        def _grid_stats(cloud: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            z_max = np.full((nx, ny), support_z, dtype=np.float64)
            cnt = np.zeros((nx, ny), dtype=np.int32)
            m = (
                (cloud[:, 0] >= lo[0])
                & (cloud[:, 0] < hi[0])
                & (cloud[:, 1] >= lo[1])
                & (cloud[:, 1] < hi[1])
                & (cloud[:, 2] >= support_z - 0.02)
                & (cloud[:, 2] <= support_z + 0.30)
            )
            pts = cloud[m]
            if pts.shape[0] == 0:
                return z_max, cnt
            ix = np.clip(((pts[:, 0] - lo[0]) / cell_m).astype(np.int64), 0, nx - 1)
            iy = np.clip(((pts[:, 1] - lo[1]) / cell_m).astype(np.int64), 0, ny - 1)
            for k in range(pts.shape[0]):
                a, b, zk = int(ix[k]), int(iy[k]), float(pts[k, 2])
                cnt[a, b] += 1
                if zk > z_max[a, b]:
                    z_max[a, b] = zk
            return z_max, cnt

        z_pre, c_pre = _grid_stats(cloud_pre)
        z_post, c_post = _grid_stats(cloud_post)
        # Only flag cells that were directly observed (unoccluded) in cloud_pre
        obs_pre = c_pre > 0

        dz = z_post - z_pre
        xs = lo[0] + (np.arange(nx) + 0.5) * cell_m
        ys = lo[1] + (np.arange(ny) + 0.5) * cell_m
        gx, gy = np.meshgrid(xs, ys, indexing="ij")

        # Signed XY distance outside dest AABB (0 inside)
        out_x = np.maximum(0.0, np.maximum(dest.aabb_min_xy[0] - gx, gx - dest.aabb_max_xy[0]))
        out_y = np.maximum(0.0, np.maximum(dest.aabb_min_xy[1] - gy, gy - dest.aabb_max_xy[1]))
        out_dist = np.hypot(out_x, out_y)

        in_mask = out_dist <= 0.010
        halo_mask = (out_dist >= 0.016) & (out_dist <= 0.17)

        min_h = max(0.014, min(0.022, 0.35 * float(held_ext[2])))
        inside_new = int(np.count_nonzero(in_mask & (c_post > 0) & (dz > min_h) & (z_post > support_z + 0.012)))
        halo_new_mask = halo_mask & obs_pre & (c_post > 0) & (dz > min_h) & (z_post > support_z + 0.014)

        # Find largest 8-connected new spill cluster in outside halo
        spill_coords = list(zip(*np.where(halo_new_mask)))
        best_cluster: List[Tuple[int, int]] = []
        if spill_coords:
            remaining = set(spill_coords)
            while remaining:
                seed = next(iter(remaining))
                remaining.remove(seed)
                comp = [seed]
                stack = [seed]
                while stack:
                    cx, cy = stack.pop()
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            nb = (cx + dx, cy + dy)
                            if nb in remaining:
                                remaining.remove(nb)
                                comp.append(nb)
                                stack.append(nb)
                if len(comp) > len(best_cluster):
                    best_cluster = comp

        # Require >=4 connected 1.5cm cells (~9 cm^2) to reject single-pixel depth noise
        if len(best_cluster) >= 4 and (dest.is_deep or inside_new < 3):
            c_xs = np.array([xs[i] for i, _ in best_cluster], dtype=np.float64)
            c_ys = np.array([ys[j] for _, j in best_cluster], dtype=np.float64)
            c_zs = np.array([z_post[i, j] for i, j in best_cluster], dtype=np.float64)
            return {
                "anomaly": "outside_spill",
                "spill_xy": np.array([float(np.median(c_xs)), float(np.median(c_ys))], dtype=np.float64),
                "spill_top_z": float(np.percentile(c_zs, 85.0)),
                "outside_cells": len(best_cluster),
                "inside_cells": inside_new,
            }
        return None

    def locate_local_3d_blob(
        self, approx_xy: np.ndarray, support_z: float, radius_m: float = 0.085, carrying: bool = False
    ) -> Optional[Tuple[np.ndarray, float]]:
        """Zero-VLM pure-NumPy 3D depth-blob centroid near `approx_xy`, strictly excluding arm & floating artifacts."""
        cloud, _ = self.full_cloud(carrying=carrying)
        if cloud.shape[0] == 0:
            return None
        near = (
            (np.linalg.norm(cloud[:, :2] - approx_xy[None, :2], axis=1) <= radius_m)
            & (cloud[:, 2] > support_z + 0.004)
            & (cloud[:, 2] < support_z + 0.10)
        )
        cand = cloud[near]
        if cand.shape[0] < 4:
            return None
        blob = _nearest_blob(cand, approx_xy[:2], cell_m=0.012)
        if blob.shape[0] >= 4:
            cand = blob
        med_xy = np.median(cand[:, :2], axis=0)
        top_z = float(np.percentile(cand[:, 2], 90.0))
        gz = max(support_z + 0.003, support_z + 0.46 * (top_z - support_z))
        return np.array([float(med_xy[0]), float(med_xy[1]), float(gz)], dtype=np.float64), top_z


class HybridSmoothSE3Kernel:
    """C2 Minimum-Jerk SE(3) + WidowX XY/Z Sag Compensation + Rim/Push + Dual-Suite Verification + 2-TRAP Gate."""

    def __init__(self, arm: Any, perception: Perception3DSVD) -> None:
        self.arm = arm
        self.perc = perception
        self.cfg = arm._config
        self.R_home = arm._rotation.copy()
        self.home_tip = arm.position().copy()
        self.cur_yaw_deg = 0.0
        self.cur_R = self.R_home.copy()
        self.gripper = float(arm._gripper)
        self.cmd_tip = self.home_tip.copy()
        self.tip_trace: List[np.ndarray] = [self.home_tip.copy()]
        self.dt_nominal = 0.20  # True 5.0 Hz LADDER control step
        self.is_franka = perception.is_franka
        self.is_widowx = not self.is_franka
        self.is_simpler = perception.is_simpler
        self.is_robot_arena = perception.is_robot_arena

        # Control-step accounting for >=95% pure-text modality verification
        self.control_steps = 0
        self.pure_text_control_steps = 0
        self.rehome_control_steps = 0

        # Physical sag & grasp state
        self.bias_z_m = 0.0
        self.hold_offset_xy = np.zeros(2, dtype=np.float64)
        self.grasp_openness = 0.0
        self.is_rim_hold = False

        # Hardware-enforced 2-TRAP sparse re-compilation gate
        self.consecutive_unrecovered_traps = 0
        self.total_traps = 0
        self.trap_recovered_nonvisual = 0
        self.trap_recovered_sparse = 0
        self._last_trap_recovery_mode = "none"

    def openness(self) -> float:
        return float(self.arm.observation["gripper"])

    def tip_pos(self) -> np.ndarray:
        return self.arm.position().copy()

    def _clamp_ws(self, xyz: np.ndarray, R_wrist: Optional[np.ndarray] = None) -> np.ndarray:
        pt = np.clip(
            np.asarray(xyz, dtype=np.float64),
            self.cfg.workspace_min_m,
            self.cfg.workspace_max_m,
        ).copy()
        if self.is_widowx:
            if self.is_simpler and pt[1] > 0.165:
                rise = min(max((float(pt[2]) - 0.04) / 0.06, 0.0), 1.0)
                y_cap = 0.168 + rise * (0.145 - 0.168)
                pt[1] = min(float(pt[1]), y_cap)
            R_use = self.cur_R if R_wrist is None else R_wrist
            approach = R_use @ (self.R_home.T @ _DOWN)
            offset = approach * 0.158
            center = np.array([0.0, 0.0, 0.111], dtype=np.float64)
            radius = 0.488
            wrist = pt - offset - center
            w_norm = float(np.linalg.norm(wrist))
            if w_norm > radius:
                planar = float(np.linalg.norm(wrist[:2]))
                vertical = float(wrist[2])
                if abs(vertical) < radius and planar > 1e-6:
                    wrist[:2] *= 0.998 * math.sqrt(radius * radius - vertical * vertical) / planar
                else:
                    wrist *= 0.998 * radius / w_norm
                pt = center + wrist + offset
        if self.is_franka:
            # Keep Franka within physical spherical reach (~0.84m) without pulling legal workspace_max_m=[0.75,0.5] short of bins!
            r_xy = float(np.linalg.norm(pt[:2]))
            if r_xy > 0.84:
                pt[:2] *= 0.84 / r_xy
        return pt

    def _step_tip_rot(
        self, tip_xyz: np.ndarray, R_wrist: np.ndarray, gripper: float, is_rehome: bool = False
    ) -> None:
        tip = self._clamp_ws(tip_xyz, R_wrist)
        self.cmd_tip = tip.copy()
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = R_wrist
        approach_dir = R_wrist @ (self.R_home.T @ _DOWN)
        pose[:3, 3] = tip - approach_dir * self.cfg.tool_offset_m
        self.arm.step(pose, gripper)
        self.cur_R = R_wrist.copy()
        self.gripper = gripper
        self.control_steps += 1
        if is_rehome:
            self.rehome_control_steps += 1
        else:
            self.pure_text_control_steps += 1
        self.tip_trace.append(self.tip_pos())

    def set_gripper(self, open_val: float, max_steps: Optional[int] = None, is_rehome: bool = False) -> float:
        self.gripper = float(open_val)
        hist: List[float] = []
        hold_tip = self.cmd_tip.copy()
        # Genesis loaded jaws close ~30x slower than free air until weld fires (max_grasp_steps=90 in LADDER);
        # unwelded empty close stops at GRIPPER_SOFT_POSITION_LOWER (~0.404) in ~20 steps!
        if max_steps is None:
            max_g = (56 if self.is_robot_arena else self.cfg.gripper_steps) if open_val < 0.5 else 10
        else:
            max_g = max_steps
        still_tol = 0.004
        confirm_weld = 0
        for step_i in range(max_g):
            self._step_tip_rot(hold_tip, self.cur_R, self.gripper, is_rehome=is_rehome)
            op = self.openness()
            hist.append(op)
            if self.is_robot_arena and open_val < 0.5:
                if op <= 0.04:
                    confirm_weld += 1
                    if confirm_weld >= 2:
                        break
                else:
                    confirm_weld = 0
                # Empty floor reached (~0.404) -> stop early instead of waiting all 56 steps
                if step_i >= 16 and op <= 0.425 and len(hist) > 4 and abs(hist[-1] - hist[-4]) < 0.0025:
                    break
                # Jammed open against immovable geometry -> stop after 24 steps
                if step_i >= 24 and len(hist) > 6 and abs(hist[-1] - hist[-6]) < 0.002:
                    break
                # Wait at least 10 steps on Franka so parallel jaws fully tighten around fruit before declaring still!
            elif (not self.is_franka or step_i >= 10) and len(hist) > 3 and abs(hist[-1] - hist[-4]) < still_tol:
                break
        return self.openness()

    def _is_mid_carry_slip(self) -> bool:
        op = self.openness()
        if self.is_robot_arena:
            # RobotArena Genesis: welded held state reports openness==0.000; weld release pops >0.20!
            return (self.grasp_openness < 0.08) and (op > 0.20)
        if self.is_franka:
            # Franka parallel jaws gently settle around curved fruits during lift/carry; only truly empty when < 0.032!
            return op < 0.032
        return op < max(0.040, 0.45 * self.grasp_openness)

    def move_aerial_c2(
        self,
        waypoints: Sequence[np.ndarray],
        target_yaw_deg: Optional[float] = None,
        R_override: Optional[np.ndarray] = None,
        vel: float = 0.22,
        acc: float = 1.8,
        jerk: float = 12.0,
        blend_r: float = 0.035,
        monitor_held_slip: bool = False,
        settle: bool = False,
        is_rehome: bool = False,
    ) -> Tuple[bool, str]:
        yaw_goal = self.cur_yaw_deg if target_yaw_deg is None else float(target_yaw_deg)
        R_goal = R_override if R_override is not None else (rot_z(math.radians(yaw_goal)) @ self.R_home)
        cur = self.tip_pos()
        start_p = cur if float(np.linalg.norm(cur - self.cmd_tip)) > 0.035 else self.cmd_tip.copy()
        pts = [start_p] + [self._clamp_ws(p, R_goal) for p in waypoints]

        v_cap = min(float(vel), (0.99 * self.cfg.max_step_m) / self.dt_nominal)
        v_cap = max(0.04, v_cap)

        traj = generate_blended_se3_trajectory(
            pts,
            self.cur_R,
            R_goal,
            dt=self.dt_nominal,
            vel_limit=v_cap,
            acc_limit=acc,
            jerk_limit=jerk,
            blend_radius_m=blend_r,
        )
        for k in range(1, len(traj["pos"])):
            self._step_tip_rot(traj["pos"][k], traj["rot"][k], self.gripper, is_rehome=is_rehome)
            if monitor_held_slip and k > 2 and self._is_mid_carry_slip():
                vec_rem = pts[-1] - self.tip_pos()
                self.cur_yaw_deg = yaw_goal
                return (
                    False,
                    f"STDERR [TRAP_MID_CARRY_SLIP]: lost object mid-carry (openness={self.openness():.3f}) "
                    f"at pos=({self.tip_pos()[0]:.3f},{self.tip_pos()[1]:.3f},{self.tip_pos()[2]:.3f}) | "
                    f"vec_rem=({vec_rem[0]:+.3f},{vec_rem[1]:+.3f},{vec_rem[2]:+.3f})",
                )
        if settle:
            goal_p = pts[-1]
            hist: List[float] = []
            for _ in range(min(6, self.cfg.settle_steps)):
                err = float(np.linalg.norm(self.tip_pos() - goal_p))
                if err < 0.004:
                    break
                self._step_tip_rot(goal_p, R_goal, self.gripper, is_rehome=is_rehome)
                hist.append(float(np.linalg.norm(self.tip_pos() - goal_p)))
                if len(hist) > 3 and abs(hist[-1] - hist[-4]) < 0.002:
                    break
        self.cur_yaw_deg = yaw_goal
        return True, ""

    def plunge_and_center(
        self,
        grasp_p: np.ndarray,
        R_goal: np.ndarray,
        support_z: float,
        max_plunge_step_m: Optional[float] = None,
    ) -> None:
        """Sag-compensated vertical plunge + separate CENTER phase + close_the_gap Z closure."""
        step_cap = max_plunge_step_m if max_plunge_step_m is not None else (0.022 if self.is_simpler else 0.016)
        aim_z = max(support_z + 0.002, float(grasp_p[2]) - self.bias_z_m)

        # 1) Vertical descent with live in-plane XY gravity-sag feedforward
        last_z = float(self.tip_pos()[2])
        stall_z = 0
        for _ in range(9):
            cur = self.tip_pos()
            xy_err_vec = grasp_p[:2] - cur[:2]
            xy_err = float(np.linalg.norm(xy_err_vec))
            z_err = float(cur[2]) - aim_z
            if xy_err <= 0.008 and abs(z_err) <= 0.006:
                break
            if xy_err <= 0.014 and (last_z - float(cur[2])) < 0.0006:
                stall_z += 1
            else:
                stall_z = 0
            last_z = float(cur[2])
            if stall_z >= 3:
                break
            cmd_xy = grasp_p[:2] + np.clip(0.90 * xy_err_vec, -0.035, 0.035)
            dz = np.clip(aim_z - float(cur[2]), -step_cap, step_cap)
            cmd_z = max(support_z + 0.001, float(cur[2]) + float(dz))
            # Clamp total step in XY as well so descent stays smooth
            dxy = cmd_xy - cur[:2]
            dxy_n = float(np.linalg.norm(dxy))
            if dxy_n > step_cap:
                cmd_xy = cur[:2] + dxy * (step_cap / dxy_n)
            self._step_tip_rot(np.array([cmd_xy[0], cmd_xy[1], cmd_z], dtype=np.float64), R_goal, self.gripper)

        # 2) Separate CENTER phase at held Z (widowx cannot center and lower simultaneously)
        xy_hist: List[float] = []
        for _ in range(3):
            cur = self.tip_pos()
            xy_err_vec = grasp_p[:2] - cur[:2]
            xy_err = float(np.linalg.norm(xy_err_vec))
            if xy_err <= 0.008:
                break
            xy_hist.append(xy_err)
            if len(xy_hist) > 2 and (xy_hist[-3] - xy_err) < 0.0015:
                break
            cmd_xy = grasp_p[:2] + np.clip(1.0 * xy_err_vec, -0.035, 0.035)
            dxy = cmd_xy - cur[:2]
            dxy_n = float(np.linalg.norm(dxy))
            if dxy_n > step_cap:
                cmd_xy = cur[:2] + dxy * (step_cap / dxy_n)
            self._step_tip_rot(np.array([cmd_xy[0], cmd_xy[1], float(cur[2])], dtype=np.float64), R_goal, self.gripper)

        # 3) close_the_gap: close residual vertical sag so jaws don't pinch air 1cm above flat spoon/fork
        for _ in range(2):
            cur = self.tip_pos()
            short_z = float(cur[2]) - float(grasp_p[2])
            if short_z <= 0.005:
                break
            xy_err_vec = grasp_p[:2] - cur[:2]
            cmd_xy = grasp_p[:2] + np.clip(0.9 * xy_err_vec, -0.030, 0.030)
            target_z = max(support_z + 0.001, float(grasp_p[2]) - short_z)
            self._step_tip_rot(np.array([cmd_xy[0], cmd_xy[1], target_z], dtype=np.float64), R_goal, self.gripper)

        # Update adaptive Z sag bias
        residual_z = float(self.tip_pos()[2]) - float(grasp_p[2])
        self.bias_z_m = float(np.clip(self.bias_z_m + 0.5 * (residual_z - self.bias_z_m), -0.018, 0.018))

    def verify_grasp_after_lift(
        self, ent: WorldEntity3D, pick_xy: np.ndarray, pre_top_z: float, support_z: float
    ) -> Tuple[bool, float, bool]:
        """Suite-accurate non-visual grasp verification (ManiSkill3 jaw-spread vs Genesis weld+depth-column)."""
        ap_after = self.openness()
        cloud, _ = self.perc.full_cloud(carrying=True)
        rad = max(0.020, 0.45 * float(min(ent.extents[0], ent.extents[1])))
        left_col = self.perc.column_top(cloud, support_z, pick_xy, rad)
        depth_cleared = left_col < 0.5 * (support_z + pre_top_z)

        if not self.is_robot_arena:
            # SimplerEnv (ManiSkill3) & RoboLab (Franka Isaac): empty closed jaws -> ~0.000; held object -> >0.050
            held = (ap_after > 0.050) or (self.is_franka and depth_cleared and ap_after > 0.030)
        else:
            # RobotArena (Genesis): welded object -> openness==0.000; unwelded empty close -> ~0.404!
            held = (ap_after < 0.08) or (depth_cleared and ap_after < 0.36)
        return held, ap_after, depth_cleared

    def retreat_for_clear_view(self) -> None:
        """Retract arm out of camera line-of-sight before a 2-TRAP sparse re-compile snapshot."""
        cur = self.tip_pos()
        if self.is_franka:
            clear_p = np.array(
                [min(0.24, float(self.home_tip[0])), 0.0, max(0.48, float(self.home_tip[2]))],
                dtype=np.float64,
            )
        else:
            clear_p = np.array(
                [min(0.16, max(0.06, float(self.home_tip[0]))), float(self.home_tip[1]), max(0.24, float(self.home_tip[2]))],
                dtype=np.float64,
            )
        if float(np.linalg.norm(cur - clear_p)) > 0.04:
            self.move_aerial_c2(
                [clear_p],
                target_yaw_deg=0.0,
                vel=0.22,
                acc=1.8,
                jerk=12.0,
                blend_r=0.0,
                settle=False,
                is_rehome=True,
            )


class WorldShellAgent:
    """WorldShell v3.1 LADDER `--agent`: t=0 Astra + >=95% Pure-Text `vLLM Qwen4-35B-A3B` Vector CLI + Closed-Loop Sparse Visual Self-Verification."""

    MAX_SPARSE_RECOMPILES = 4
    MAX_PRE_DONE_AUDITS = 2
    TELEMETRY_ENV_VAR = "WORLDSHELL_TELEMETRY"
    DEFAULT_TELEMETRY_PATH = "results/worldshell_telemetry.jsonl"
    AGENT_LABEL = "WorldShellAgent"

    @staticmethod
    def _calibrate_dest_on_miss(dest: WorldEntity3D, actual_xy: np.ndarray) -> str:
        """Purely geometric in-episode self-calibration when visual verification observes an object outside `dest`."""
        miss_xy = np.asarray(actual_xy, dtype=np.float64)[:2] - dest.center_xy
        miss_d = float(np.linalg.norm(miss_xy))
        dest.release_margin_scale = max(0.10, float(dest.release_margin_scale) * 0.40)
        if 0.025 <= miss_d <= 0.24:
            # Damped nudge opposite to observed bounce/miss side, safely bounded inside the container cavity
            step_corr = -0.22 * miss_xy
            dest.calib_offset_xy = np.clip(dest.calib_offset_xy + step_corr, -0.028, 0.028)
        return (
            f"margin_scale={dest.release_margin_scale:.2f}, "
            f"calib_off=({dest.calib_offset_xy[0]:+.3f},{dest.calib_offset_xy[1]:+.3f})m"
        )

    @staticmethod
    def _merge_refreshed_dom(
        old_dom: Dict[str, WorldEntity3D],
        new_dom: Dict[str, WorldEntity3D],
        preserve_occluded_placed: bool = False,
    ) -> Dict[str, WorldEntity3D]:
        """Merge visually refreshed entities while preserving static container calibration & occluded placed items."""
        merged: Dict[str, WorldEntity3D] = {}
        for k, v in old_dom.items():
            if v.role == "container":
                merged[k] = v
            elif preserve_occluded_placed and v.currently_on is not None:
                merged[k] = v
        for k, v in new_dom.items():
            if k in old_dom and old_dom[k].role == "container" and v.role == "container":
                # Keep dynamically calibrated offset & margin scale across visual refreshes!
                v.calib_offset_xy = old_dom[k].calib_offset_xy.copy()
                v.release_margin_scale = old_dom[k].release_margin_scale
            merged[k] = v
        return merged

    def _compile_world_dom(
        self,
        arm: Any,
        perc: Perception3DSVD,
        parsed: Any,
        carrying: bool = False,
        is_recompile: bool = False,
        trust_vlm_on_dest: bool = False,
    ) -> Tuple[Dict[str, WorldEntity3D], str, float]:
        raw_entities = parsed.get("entities", parsed if isinstance(parsed, list) else [])
        subgoal_hint = parsed.get("subgoal_hint", "") if isinstance(parsed, dict) else ""

        _, support_z = perc.full_cloud(carrying=carrying)

        # Normalize entries first so we have rival object bboxes ready
        norm_items: List[Dict[str, Any]] = []
        used_ids: Dict[str, int] = {}
        for item in raw_entities:
            if not isinstance(item, dict):
                continue
            hid = str(item.get("id", "")).strip().lstrip("#").lower().replace(" ", "_")
            if not hid:
                continue
            if hid in used_ids:
                used_ids[hid] += 1
                hid = f"{hid}_{used_ids[hid]}"
            else:
                used_ids[hid] = 1
            role = (
                "container"
                if str(item.get("role", "")).lower() in ("container", "surface", "destination", "zone")
                else "object"
            )
            center = item.get("center")
            if not isinstance(center, (list, tuple)) or len(center) != 2 or any(v is None for v in center):
                continue
            bbox = item.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or any(v is None for v in bbox):
                bbox = [float(center[0]) - 18, float(center[1]) - 18, float(center[0]) + 18, float(center[1]) + 18]
            on_dest = item.get("on_dest") if is_recompile else None
            if isinstance(on_dest, str):
                on_dest = on_dest.strip().lstrip("#").lower().replace(" ", "_") or None
            else:
                on_dest = None
            norm_items.append(
                {"id": hid, "role": role, "center": center, "bbox": bbox, "on_dest": on_dest}
            )

        obj_bboxes = [(it["id"], it["bbox"]) for it in norm_items if it["role"] == "object"]
        world_dom: Dict[str, WorldEntity3D] = {}
        for it in norm_items:
            rivals = [bb for oid, bb in obj_bboxes if oid != it["id"]]
            ent = perc.fit_entity_from_bbox(
                hid=it["id"],
                role=it["role"],
                center_uv=it["center"],
                bbox_xyxy=it["bbox"],
                rival_bboxes_xyxy=rivals,
                support_z=support_z,
                carrying=carrying,
                on_dest=it["on_dest"],
            )
            if ent is not None:
                world_dom[it["id"]] = ent

        # Geometric post-check ONLY on generic sparse re-compiles (not at t=0 and not when visual audit explicitly checked on_dest!)
        if is_recompile and (not trust_vlm_on_dest):
            containers = [(cid, c) for cid, c in world_dom.items() if c.role == "container"]
            for oid, o in world_dom.items():
                if o.role != "object" or o.currently_on is not None or o.top_z <= support_z + 0.008:
                    continue
                for cid, c in containers:
                    if np.all(np.abs(o.center_xy - c.center_xy) <= 0.45 * c.extents[:2]):
                        o.currently_on = cid
                        break
        return world_dom, subgoal_hint, support_z

    def run(self, arm: Any) -> None:
        t_ep_start = time.perf_counter()
        obs0 = arm.observation
        if not obs0.get("depth"):
            return
        camera = "scene" if "scene" in obs0["depth"] else next(iter(obs0["depth"]))
        img0 = obs0["images"][camera]

        perc = Perception3DSVD(arm, camera)
        kernel = HybridSmoothSE3Kernel(arm, perc)
        compiler = AstraSparseCompiler(
            model=os.environ.get("ASTRA_PRE_MODEL", "gpt-6.3-astra"),
            max_sparse_recompiles=self.MAX_SPARSE_RECOMPILES,
        )

        # ======================================================================
        # PHASE 1: t=0 Single-Frame Scene Compilation + 3D SVD -> SEAL VISION!
        # ======================================================================
        prompt0 = ASTRA_COMPILE_PROMPT.format(
            width=img0.shape[1],
            height=img0.shape[0],
            task=arm.task,
            extra_note="This is the initial t=0 workspace snapshot.",
        )
        try:
            compiled = compiler.compile_t0_scene(img0, prompt0)
        except Exception as e:
            self._log_episode(
                arm,
                {
                    "agent": self.AGENT_LABEL,
                    "error": f"astra_t0_failed: {e}",
                    "vlm_calls": compiler.calls_made,
                },
            )
            return
        finally:
            del img0, obs0

        world_dom, subgoal_hint, support_z = self._compile_world_dom(arm, perc, compiled["parsed"], carrying=False)
        if not world_dom:
            self._log_episode(
                arm,
                {"agent": self.AGENT_LABEL, "error": "empty_world_dom", "vlm_calls": compiler.calls_made},
            )
            return

        # ======================================================================
        # PHASE 2: Runtime Pure-Text Vector CLI (`vLLM Qwen4-35B-A3B`) + 2-TRAP Gate
        # ======================================================================
        sys_prompt = (
            HYBRID_VEC_CLI_SYSTEM_PROMPT if self.MAX_SPARSE_RECOMPILES > 0 else ZERO_VISION_VEC_CLI_SYSTEM_PROMPT
        )
        llm = PureTextVLLMClient(
            system_prompt=sys_prompt,
            base_url=os.environ.get("CLI_LLM_BASE_URL", "http://127.0.0.1:8001/v1"),
            model=os.environ.get("CLI_LLM_MODEL", "Qwen/Qwen4-35B-A3B"),
            max_tokens=88,
        )

        held_obj: Optional[str] = None
        ttfts: List[float] = []
        step_latencies: List[float] = []
        transcript: List[Dict[str, Any]] = []
        logged_error: Optional[str] = None
        pre_done_audits = 0
        audit_rejections = 0
        placement_spill_triggers = 0
        placement_spill_confirmed = 0

        boot_view = self._format_world_dom(arm.task, subgoal_hint, kernel, world_dom, held_obj, compiler)
        next_terminal_msg = boot_view + "\n$ "
        max_cli_turns = 44

        try:
            for turn_idx in range(max_cli_turns):
                raw_meta = getattr(arm._episode.observation, "metadata", None) or {}
                if raw_meta.get("done", False):
                    break
                try:
                    decision = llm.step_cli(next_terminal_msg)
                except Exception as e:
                    logged_error = f"vllm_error: {e}"
                    break

                ttfts.append(decision.ttft_ms)
                step_latencies.append(decision.total_ms)
                cmd_str = decision.command

                if cmd_str.strip().lower() in ("done", "exit", "quit"):
                    # Pre-`done` In-Episode Sparse Visual Self-Audit Gate (closes open-loop miss blind spot!)
                    if (
                        self.MAX_SPARSE_RECOMPILES > 0
                        and pre_done_audits < self.MAX_PRE_DONE_AUDITS
                        and compiler.sparse_recompiles < compiler.max_sparse_recompiles
                        and held_obj is None
                    ):
                        pre_done_audits += 1
                        if kernel.openness() < 0.75:
                            kernel.set_gripper(1.0, is_rehome=True)
                        kernel.retreat_for_clear_view()
                        obs_aud = arm.observation
                        img_aud = obs_aud["images"][camera]
                        audit_prompt = ASTRA_AUDIT_DONE_PROMPT.format(
                            width=img_aud.shape[1],
                            height=img_aud.shape[0],
                            task=arm.task,
                            known_ids=list(world_dom.keys()),
                        )
                        try:
                            aud_res = compiler.compile_sparse_audit(img_aud, audit_prompt)
                        except Exception as e:
                            transcript.append({"turn": turn_idx, "cmd": cmd_str, "ttft_ms": decision.ttft_ms, "out": f"AUDIT_ERR_ACCEPT_DONE: {e}"})
                            break
                        finally:
                            del img_aud, obs_aud

                        parsed_aud = aud_res.get("parsed") if isinstance(aud_res.get("parsed"), dict) else {}
                        verified_ok = bool(parsed_aud.get("task_verified_complete", False))
                        discrepancies = parsed_aud.get("discrepancies") or []
                        if isinstance(discrepancies, str):
                            discrepancies = [discrepancies] if discrepancies.strip() else []
                        if verified_ok and not discrepancies:
                            transcript.append(
                                {
                                    "turn": turn_idx,
                                    "cmd": cmd_str,
                                    "ttft_ms": decision.ttft_ms,
                                    "ms": decision.total_ms,
                                    "out": f"SESSION_DONE_AUDIT_VERIFIED (vlm_call #{compiler.calls_made})",
                                }
                            )
                            break

                        # Audit REJECTED `done`: refresh 3D World-DOM, auto-calibrate any missed container, and hand back to blind CLI!
                        audit_rejections += 1
                        prev_on = {k: v.currently_on for k, v in world_dom.items() if v.role == "object"}
                        new_dom, new_hint, new_sz = self._compile_world_dom(
                            arm, perc, parsed_aud, carrying=False, is_recompile=True, trust_vlm_on_dest=True
                        )
                        calib_notes: List[str] = []
                        if new_dom:
                            for oid, new_ent in new_dom.items():
                                if new_ent.role != "object":
                                    continue
                                prev_d = prev_on.get(oid)
                                if prev_d and prev_d in world_dom and new_ent.currently_on != prev_d:
                                    cn = self._calibrate_dest_on_miss(world_dom[prev_d], new_ent.center_xy)
                                    calib_notes.append(f"#{prev_d} auto-calibrated after #{oid} missed ({cn})")
                            world_dom = self._merge_refreshed_dom(world_dom, new_dom, preserve_occluded_placed=True)
                            support_z = new_sz
                        kernel.consecutive_unrecovered_traps = 0
                        kernel._last_trap_recovery_mode = "sparse"
                        llm.trim_history(keep_tail=4)
                        disc_str = "; ".join(str(x) for x in discrepancies[:4]) or "unplaced/misplaced object detected"
                        calib_str = (" | CALIBRATION: " + "; ".join(calib_notes)) if calib_notes else ""
                        dom_txt = self._format_world_dom(arm.task, new_hint, kernel, world_dom, held_obj, compiler)
                        out_msg = (
                            f"STDERR [AUDIT_REJECTED_DONE]: Sparse visual self-audit found task INCOMPLETE! "
                            f"DISCREPANCIES: {disc_str}{calib_str} "
                            f"(vlm_call #{compiler.calls_made}, latency={aud_res['latency_ms']}ms, vision re-sealed)\n"
                            f"{dom_txt}\n"
                            f"Fix ONLY the uncompleted/spilled object(s), then emit `done` again."
                        )
                        transcript.append(
                            {"turn": turn_idx, "cmd": cmd_str, "rc": 1, "ttft_ms": decision.ttft_ms, "ms": decision.total_ms, "out": out_msg}
                        )
                        next_terminal_msg = f"{out_msg}\n$ "
                        continue

                    transcript.append(
                        {
                            "turn": turn_idx,
                            "cmd": cmd_str,
                            "ttft_ms": decision.ttft_ms,
                            "ms": decision.total_ms,
                            "out": "SESSION_DONE",
                        }
                    )
                    break

                rc, out_msg, held_obj, world_dom, support_z, meta_ev = self._exec_cli_command(
                    cmd_line=cmd_str,
                    arm=arm,
                    camera=camera,
                    perc=perc,
                    kernel=kernel,
                    compiler=compiler,
                    llm=llm,
                    world_dom=world_dom,
                    support_z=support_z,
                    held_obj=held_obj,
                )
                placement_spill_triggers += int(meta_ev.get("spill_trigger", 0))
                placement_spill_confirmed += int(meta_ev.get("spill_confirmed", 0))
                transcript.append(
                    {
                        "turn": turn_idx,
                        "cmd": cmd_str,
                        "rc": rc,
                        "ttft_ms": decision.ttft_ms,
                        "ms": decision.total_ms,
                        "out": out_msg,
                    }
                )
                next_terminal_msg = f"{out_msg}\n$ "
        finally:
            smooth = compute_trajectory_smoothness_metrics(np.asarray(kernel.tip_trace), dt=kernel.dt_nominal)
            tot_steps = max(1, kernel.control_steps)
            pure_step_pct = round(100.0 * kernel.pure_text_control_steps / tot_steps, 2)
            tot_decisions = max(1, len(ttfts) + compiler.calls_made)
            pure_turn_pct = round(100.0 * len(ttfts) / tot_decisions, 2)
            suite_tag = "robolab" if kernel.is_franka else ("simpler" if kernel.is_simpler else "robot_arena")
            rec_payload: Dict[str, Any] = {
                "agent": self.AGENT_LABEL,
                "suite_tag": suite_tag,
                "task": arm.task,
                "vlm_calls": compiler.calls_made,
                "t0_vlm_calls": compiler.t0_calls,
                "sparse_recompiles": compiler.sparse_recompiles,
                "placement_checks": compiler.placement_checks,
                "audit_calls": compiler.audit_calls,
                "audit_rejections": audit_rejections,
                "placement_spill_triggers": placement_spill_triggers,
                "placement_spill_confirmed": placement_spill_confirmed,
                "max_sparse_recompiles": self.MAX_SPARSE_RECOMPILES,
                "vlm_prompt_tokens": compiler.total_prompt_tokens,
                "vlm_cached_tokens": compiler.total_cached_tokens,
                "vlm_completion_tokens": compiler.total_completion_tokens,
                "vlm_reasoning_tokens": compiler.total_reasoning_tokens,
                "vlm_cost_usd": round(compiler.total_cost_usd, 6),
                "runtime_vision_tokens_to_llm": 0,
                "total_vlm_ms": round(compiler.total_vlm_latency_ms, 2),
                "cli_turns": len(ttfts),
                "mean_ttft_ms": round(float(np.mean(ttfts)), 2) if ttfts else 0.0,
                "mean_cli_step_ms": round(float(np.mean(step_latencies)), 2) if step_latencies else 0.0,
                "control_steps": kernel.control_steps,
                "pure_text_control_steps": kernel.pure_text_control_steps,
                "rehome_control_steps": kernel.rehome_control_steps,
                "pure_text_step_pct": pure_step_pct,
                "pure_text_turn_pct": pure_turn_pct,
                "total_traps": kernel.total_traps,
                "trap_recovered_nonvisual": kernel.trap_recovered_nonvisual,
                "trap_recovered_sparse": kernel.trap_recovered_sparse,
                "smoothness": smooth,
                "wall_s": round(time.perf_counter() - t_ep_start, 2),
                "transcript_head": transcript[:24],
            }
            if logged_error:
                rec_payload["error"] = logged_error
            self._log_episode(arm, rec_payload)

    def _format_world_dom(
        self,
        task: str,
        subgoal_hint: str,
        kernel: HybridSmoothSE3Kernel,
        world_dom: Dict[str, WorldEntity3D],
        held_obj: Optional[str],
        compiler: AstraSparseCompiler,
    ) -> str:
        tip = kernel.tip_pos()
        mode_tag = (
            f"HYBRID SPARSE (t=0 sealed; 2-TRAP sparse quota {compiler.sparse_recompiles}/{compiler.max_sparse_recompiles})"
            if compiler.max_sparse_recompiles > 0
            else "STRICT ZERO-VISION AFTER t=0"
        )
        lines = [
            f"=== ESH-VEC v3 SHELL [{mode_tag} | Runtime LLM Vision: 0 images] ===",
            f"TASK: {task}",
        ]
        if subgoal_hint:
            lines.append(f"REMAINING_SUBGOALS: {subgoal_hint}")
        lines.append(
            f"ARM: tip=({tip[0]:.3f},{tip[1]:.3f},{tip[2]:.3f}) yaw={kernel.cur_yaw_deg:.1f}deg "
            f"held={held_obj or 'none'} traps={kernel.consecutive_unrecovered_traps}"
        )
        lines.append("WORLD-DOM (3D Base-Frame Metres, SVD Cross-Section Fitted):")
        for hid, e in world_dom.items():
            tags = [e.role]
            if e.is_wide_hollow:
                tags.append(f"WIDE_HOLLOW:{e.extents[1]*1000:.0f}mm -> prefer rim_vec then carry_vec")
            if e.is_deep:
                tags.append("DEEP_CONTAINER")
            if e.currently_on:
                tags.append(f"on=#{e.currently_on}")
            lines.append(
                f"  #{hid} [{' | '.join(tags)}]: pos=({e.pos[0]:.3f},{e.pos[1]:.3f},{e.pos[2]:.3f}) "
                f"ext=({e.extents[0]:.3f},{e.extents[1]:.3f},{e.extents[2]:.3f}) "
                f"top_z={e.top_z:.3f} yaw_pca={e.grasp_yaw_deg:.1f}deg"
            )
        return "\n".join(lines)

    def _trap_suffix(self, kernel: HybridSmoothSE3Kernel, compiler: AstraSparseCompiler) -> str:
        if (
            kernel.consecutive_unrecovered_traps >= 2
            and compiler.sparse_recompiles < compiler.max_sparse_recompiles
        ):
            return (
                f" [SPARSE_RECOMPILE_UNLOCKED: consecutive_traps={kernel.consecutive_unrecovered_traps} >= 2; "
                f"call `recompile_dom` NOW to refresh displaced 3D World-DOM!]"
            )
        return ""

    def _record_recovery_if_any(self, kernel: HybridSmoothSE3Kernel) -> None:
        if kernel.consecutive_unrecovered_traps > 0:
            kernel.trap_recovered_nonvisual += 1
        elif kernel._last_trap_recovery_mode == "sparse":
            kernel.trap_recovered_sparse += 1
        kernel.consecutive_unrecovered_traps = 0
        kernel._last_trap_recovery_mode = "none"

    def _exec_cli_command(
        self,
        cmd_line: str,
        arm: Any,
        camera: str,
        perc: Perception3DSVD,
        kernel: HybridSmoothSE3Kernel,
        compiler: AstraSparseCompiler,
        llm: PureTextVLLMClient,
        world_dom: Dict[str, WorldEntity3D],
        support_z: float,
        held_obj: Optional[str],
    ) -> Tuple[int, str, Optional[str], Dict[str, WorldEntity3D], float, Dict[str, int]]:
        ev: Dict[str, int] = {}
        clean = re.split(r"\s+#\s", cmd_line.strip(), maxsplit=1)[0].strip()
        try:
            tokens = shlex.split(clean)
        except ValueError as e:
            return 2, f"STDERR [E_SYNTAX]: {e}", held_obj, world_dom, support_z, ev
        if not tokens:
            return 2, "STDERR [E_EMPTY]: emit a valid command", held_obj, world_dom, support_z, ev

        verb = tokens[0].lstrip("+$ ").lower()
        pos_args, flags = _parse_flags(tokens[1:])

        if verb in ("status", "ls"):
            return 0, self._format_world_dom(arm.task, "", kernel, world_dom, held_obj, compiler), held_obj, world_dom, support_z, ev

        if verb == "recompile_dom":
            if compiler.max_sparse_recompiles <= 0:
                return (
                    2,
                    "STDERR [E_FIREWALL_PERMANENT]: vision is permanently sealed in zero-vision mode; use probe_contact / grasp_vec / push_vec.",
                    held_obj,
                    world_dom,
                    support_z,
                    ev,
                )
            if kernel.consecutive_unrecovered_traps < 2:
                return (
                    2,
                    f"STDERR [E_FIREWALL_LOCKED]: sparse re-compilation is LOCKED (consecutive_traps={kernel.consecutive_unrecovered_traps} < 2). "
                    f"Resolve via pure-text vector CLI first!",
                    held_obj,
                    world_dom,
                    support_z,
                    ev,
                )
            if compiler.sparse_recompiles >= compiler.max_sparse_recompiles:
                return (
                    2,
                    f"STDERR [E_SPARSE_QUOTA]: sparse re-compile quota exhausted ({compiler.sparse_recompiles}/{compiler.max_sparse_recompiles}).",
                    held_obj,
                    world_dom,
                    support_z,
                    ev,
                )
            # Park arm clear of camera line-of-sight when empty so zero workspace objects are occluded
            if held_obj is None:
                if kernel.openness() < 0.75:
                    kernel.set_gripper(1.0, is_rehome=True)
                kernel.retreat_for_clear_view()

            obs_now = arm.observation
            img_now = obs_now["images"][camera]
            focus_hint = flags.get("focus", "")
            prompt_re = ASTRA_COMPILE_PROMPT.format(
                width=img_now.shape[1],
                height=img_now.shape[0],
                task=arm.task,
                extra_note=(
                    f"SPARSE RE-COMPILATION AFTER COLLISION/TRAP (focus={focus_hint or 'all'}). "
                    f"Locate current displaced positions accurately and mark 'on_dest' for any object already resting on/in its target."
                ),
            )
            try:
                refreshed = compiler.compile_sparse_on_double_trap(
                    img_now, prompt_re, kernel.consecutive_unrecovered_traps
                )
            except Exception as e:
                return 2, f"STDERR [E_RECOMPILE]: {e}", held_obj, world_dom, support_z, ev
            finally:
                del img_now, obs_now

            new_dom, new_hint, new_sz = self._compile_world_dom(
                arm, perc, refreshed["parsed"], carrying=(held_obj is not None), is_recompile=True
            )
            if new_dom:
                world_dom = self._merge_refreshed_dom(world_dom, new_dom, preserve_occluded_placed=True)
                support_z = new_sz
            kernel.consecutive_unrecovered_traps = 0
            kernel._last_trap_recovery_mode = "sparse"
            llm.trim_history(keep_tail=4)
            dom_txt = self._format_world_dom(arm.task, new_hint, kernel, world_dom, held_obj, compiler)
            return (
                0,
                f"STDOUT: SPARSE_DOM_REFRESHED (vlm_call #{compiler.calls_made}, latency={refreshed['latency_ms']}ms, vision re-sealed)\n{dom_txt}",
                held_obj,
                world_dom,
                support_z,
                ev,
            )

        if verb == "probe_contact":
            hid = (pos_args[0] if pos_args else flags.get("target", "")).lstrip("#")
            if hid not in world_dom:
                return 2, f"STDERR [E_ID]: unknown #{hid}. Known: {list(world_dom.keys())}", held_obj, world_dom, support_z, ev
            ent = world_dom[hid]
            res = perc.locate_local_3d_blob(ent.center_xy, support_z, radius_m=0.095, carrying=(held_obj is not None))
            if res is not None:
                refined_p, refined_top = res
                dv = refined_p - ent.pos
                ent.pos = refined_p
                ent.center_xy = refined_p[:2].copy()
                ent.top_z = refined_top
                return (
                    0,
                    f"STDOUT: PROBE #{hid} -> updated_pos=({refined_p[0]:.3f},{refined_p[1]:.3f},{refined_p[2]:.3f}) delta=({dv[0]:+.3f},{dv[1]:+.3f},{dv[2]:+.3f})",
                    held_obj,
                    world_dom,
                    support_z,
                    ev,
                )
            return 0, f"STDOUT: PROBE #{hid} -> unchanged ({ent.pos[0]:.3f},{ent.pos[1]:.3f},{ent.pos[2]:.3f})", held_obj, world_dom, support_z, ev

        if verb == "move_vec":
            dvec = _parse_vec3_opt(flags.get("vec", "(0,0,0.05)"))
            yaw_d = float(flags.get("yaw_delta", "0.0"))
            vel = float(flags.get("vel", "0.20"))
            acc = float(flags.get("acc", "1.4"))
            jerk = float(flags.get("jerk", "9.0"))
            ok, msg = kernel.move_aerial_c2([kernel.tip_pos() + dvec], target_yaw_deg=kernel.cur_yaw_deg + yaw_d, vel=vel, acc=acc, jerk=jerk, blend_r=0.0)
            if not ok:
                return 1, msg, None, world_dom, support_z, ev
            tp = kernel.tip_pos()
            return 0, f"STDOUT: MOVED tip=({tp[0]:.3f},{tp[1]:.3f},{tp[2]:.3f})", held_obj, world_dom, support_z, ev

        if verb == "push_vec":
            if held_obj is not None:
                return 1, f"STDERR [E_HOLDING]: release or carry #{held_obj} before pushing another object", held_obj, world_dom, support_z, ev
            hid = (pos_args[0] if pos_args else flags.get("obj", "")).lstrip("#")
            dest_id = (flags.get("to", "") or (pos_args[1] if len(pos_args) > 1 else "")).lstrip("#")
            if hid not in world_dom or dest_id not in world_dom:
                return 2, f"STDERR [E_ID]: unknown #{hid} or #{dest_id}. Known: {list(world_dom.keys())}", held_obj, world_dom, support_z, ev
            ent = world_dom[hid]
            dest = world_dom[dest_id]
            travel = dest.center_xy - ent.center_xy
            dist = float(np.linalg.norm(travel))
            if dist < 0.025:
                ent.currently_on = dest_id
                self._record_recovery_if_any(kernel)
                return 0, f"STDOUT: #{hid} is already on #{dest_id}", None, world_dom, support_z, ev

            heading = travel / dist
            radius = 0.5 * float(max(ent.extents[0], ent.extents[1]))
            push_z = max(support_z + 0.008, min(support_z + 0.35 * float(ent.extents[2]), ent.top_z - 0.010))
            standoff = float(flags.get("standoff", "0.042"))
            vel = float(flags.get("vel", "0.15"))

            start_xy = ent.center_xy - heading * (radius + standoff)
            end_xy = dest.center_xy - heading * (0.35 * radius)

            kernel.set_gripper(0.0, max_steps=10)
            cloud, _ = perc.full_cloud(carrying=False)
            clear_z = max(
                float(kernel.tip_pos()[2]),
                perc.corridor_clearance_z(cloud, support_z, kernel.tip_pos()[:2], start_xy) + 0.075,
                ent.top_z + 0.09,
            )
            above_start = np.array([start_xy[0], start_xy[1], clear_z], dtype=np.float64)
            push_start = np.array([start_xy[0], start_xy[1], push_z], dtype=np.float64)
            push_end = np.array([end_xy[0], end_xy[1], push_z], dtype=np.float64)

            cur = kernel.tip_pos()
            w_app = [np.array([cur[0], cur[1], clear_z]), above_start] if cur[2] < clear_z - 0.02 else [above_start]
            kernel.move_aerial_c2(w_app, target_yaw_deg=0.0, vel=0.22, acc=1.8, jerk=12.0, blend_r=0.03)
            kernel.move_aerial_c2([push_start], target_yaw_deg=0.0, vel=0.14, acc=1.2, jerk=8.0, blend_r=0.0, settle=True)
            kernel.move_aerial_c2([push_end], target_yaw_deg=0.0, vel=vel, acc=1.0, jerk=7.0, blend_r=0.0, settle=True)
            kernel.move_aerial_c2([np.array([end_xy[0], end_xy[1], clear_z])], target_yaw_deg=0.0, vel=0.22, acc=1.8, jerk=12.0, blend_r=0.0)
            kernel.set_gripper(1.0, max_steps=8)

            cloud2, _ = perc.full_cloud(carrying=False)
            dest_col = perc.column_top(cloud2, support_z, dest.center_xy, max(0.055, 0.55 * float(max(dest.extents[:2]))))
            if dest_col > dest.surf_z + 0.015:
                ent.center_xy = dest.center_xy.copy()
                ent.pos = np.array([dest.center_xy[0], dest.center_xy[1], dest_col - 0.01], dtype=np.float64)
                ent.currently_on = dest_id
                self._record_recovery_if_any(kernel)
                return (
                    0,
                    f"STDOUT: PUSHED #{hid} onto #{dest_id} (verified 3D height={dest_col:.3f}m > surf={dest.surf_z:.3f}m)",
                    None,
                    world_dom,
                    support_z,
                    ev,
                )
            # Check where it ended up in 3D depth
            mid_xy = 0.5 * (ent.center_xy + dest.center_xy)
            loc = perc.locate_local_3d_blob(mid_xy, support_z, radius_m=0.12, carrying=False)
            if loc is not None:
                ent.pos, ent.top_z = loc
                ent.center_xy = ent.pos[:2].copy()
            kernel.total_traps += 1
            kernel.consecutive_unrecovered_traps += 1
            return (
                1,
                f"STDERR [TRAP_PUSH_SHORT]: pushed #{hid} toward #{dest_id}, destination column={dest_col:.3f}m still low. "
                f"Retry `push_vec #{hid} --to=#{dest_id}` or `rim_vec #{hid}`.{self._trap_suffix(kernel, compiler)}",
                None,
                world_dom,
                support_z,
                ev,
            )

        if verb in ("grasp_vec", "rim_vec"):
            hid = (pos_args[0] if pos_args else flags.get("target", "")).lstrip("#")
            if hid not in world_dom:
                return 2, f"STDERR [E_ID]: unknown #{hid}. Known: {list(world_dom.keys())}", held_obj, world_dom, support_z, ev
            ent = world_dom[hid]
            use_rim = (verb == "rim_vec") or (ent.is_wide_hollow and ent.handle_grip_xy is None)

            if kernel.openness() < 0.75:
                kernel.set_gripper(1.0)

            cloud, _ = perc.full_cloud(carrying=False)
            offset = _parse_vec3_opt(flags.get("offset", "(0,0,0)"))
            vel = float(flags.get("vel", "0.22"))
            acc = float(flags.get("acc", "1.6"))
            jerk = float(flags.get("jerk", "10.0"))
            blend_r = float(flags.get("blend_r", "0.030"))
            pre_top_z = ent.top_z
            pick_xy = ent.center_xy.copy()

            if use_rim:
                # Flared-wall rim grasp matching LADDER scripted_policy (World-Y wall + rim_roll_deg=-30 -> +30deg tilt)
                inset = float(flags.get("inset", "0.008"))
                roll_deg_mag = abs(float(flags.get("roll", "-30.0")))
                rim_dir = np.array([0.0, -1.0 if float(ent.center_xy[1]) >= 0.0 else 1.0], dtype=np.float64)
                if rim_dir[1] < 0.0:
                    wall_y = float(ent.aabb_min_xy[1]) + inset
                else:
                    wall_y = float(ent.aabb_max_xy[1]) - inset
                rim_xy = np.array([float(ent.center_xy[0]), wall_y], dtype=np.float64) + offset[:2]
                rim_z = max(support_z + 0.008, ent.top_z - 0.004 + float(offset[2]))

                roll_axis = np.cross(np.array([0.0, 0.0, 1.0]), np.array([rim_dir[0], rim_dir[1], 0.0]))
                R_rim = rot_axis_angle(roll_axis, math.radians(roll_deg_mag)) @ kernel.R_home

                hover_z = max(ent.top_z + 0.085, perc.corridor_clearance_z(cloud, support_z, kernel.tip_pos()[:2], rim_xy) + 0.060)
                above_p = np.array([rim_xy[0], rim_xy[1], hover_z], dtype=np.float64)
                close_start_p = np.array([rim_xy[0], rim_xy[1], rim_z + 0.030], dtype=np.float64)

                cur = kernel.tip_pos()
                w_app = [np.array([cur[0], cur[1], hover_z]), above_p] if cur[2] < hover_z - 0.025 else [above_p]
                kernel.move_aerial_c2(w_app, R_override=R_rim, vel=vel, acc=acc, jerk=jerk, blend_r=blend_r)
                kernel.move_aerial_c2([close_start_p], R_override=R_rim, vel=0.14, acc=1.2, jerk=8.0, blend_r=0.0, settle=True)

                # Close jaws while descending 2mm/step (close_above_m=0.03, close_descent_step_m=0.002)
                for step_i in range(15):
                    z_step = max(rim_z, float(close_start_p[2]) - 0.002 * (step_i + 1))
                    cur_xy = kernel.tip_pos()[:2]
                    cmd_xy = rim_xy + np.clip(0.85 * (rim_xy - cur_xy), -0.025, 0.025)
                    kernel._step_tip_rot(np.array([cmd_xy[0], cmd_xy[1], z_step], dtype=np.float64), R_rim, 0.0)
                    if kernel.is_robot_arena and kernel.openness() <= 0.04:
                        break
                # Wait full Genesis loaded-jaw window (no premature max_steps=12 truncation!)
                kernel.set_gripper(0.0)
                grasp_tip_xy = kernel.tip_pos()[:2].copy()
                lift_p = np.array([grasp_tip_xy[0], grasp_tip_xy[1], ent.top_z + 0.14], dtype=np.float64)
                kernel.move_aerial_c2([lift_p], R_override=R_rim, vel=0.22, acc=1.5, jerk=10.0, blend_r=0.0)
                used_yaw_deg = 0.0
            else:
                yaw_arg = flags.get("yaw", "auto")
                yaw_deg = ent.grasp_yaw_deg if yaw_arg == "auto" else float(yaw_arg)
                R_goal = rot_z(math.radians(yaw_deg)) @ kernel.R_home
                if kernel.is_simpler and ent.fail_count >= 1:
                    # Fallback -25deg wrist pitch about base Y for far/+y SimplerEnv reaches (e.g. eggplant)
                    R_goal = rot_axis_angle(np.array([0.0, 1.0, 0.0]), math.radians(-25.0)) @ R_goal

                base_p = ent.pos.copy()
                if ent.is_wide_hollow and ent.handle_grip_xy is not None:
                    base_p[0], base_p[1] = float(ent.handle_grip_xy[0]), float(ent.handle_grip_xy[1])
                grasp_p = base_p + offset
                grasp_p[2] = max(support_z + 0.002, float(grasp_p[2]))

                corridor_z = perc.corridor_clearance_z(cloud, support_z, kernel.tip_pos()[:2], grasp_p[:2])
                hover_z = max(grasp_p[2] + 0.072, ent.top_z + 0.070, corridor_z + 0.055)
                above_p = np.array([grasp_p[0], grasp_p[1], hover_z], dtype=np.float64)

                cur = kernel.tip_pos()
                if cur[2] < hover_z - 0.025 and float(np.linalg.norm(cur[:2] - above_p[:2])) > 0.04:
                    safe_lift = np.array([cur[0], cur[1], max(cur[2] + 0.05, hover_z)], dtype=np.float64)
                    kernel.move_aerial_c2([safe_lift, above_p], R_override=R_goal, vel=vel, acc=acc, jerk=jerk, blend_r=blend_r)
                else:
                    kernel.move_aerial_c2([above_p], R_override=R_goal, vel=vel, acc=acc, jerk=jerk, blend_r=0.0)

                # Precision XY sag-compensated vertical plunge + CENTER + close_the_gap!
                kernel.plunge_and_center(grasp_p, R_goal, support_z)
                kernel.set_gripper(0.0)
                grasp_tip_xy = kernel.tip_pos()[:2].copy()

                lift_dz = 0.085 if kernel.is_simpler else 0.140
                lift_p = np.array([grasp_tip_xy[0], grasp_tip_xy[1], max(grasp_p[2], ent.top_z) + lift_dz], dtype=np.float64)
                kernel.move_aerial_c2([lift_p], R_override=R_goal, vel=0.22, acc=1.5, jerk=10.0, blend_r=0.0)
                used_yaw_deg = yaw_deg

            held, ap_after, depth_cleared = kernel.verify_grasp_after_lift(ent, pick_xy, pre_top_z, support_z)
            if not held:
                kernel.set_gripper(1.0, max_steps=8)
                kernel.is_rim_hold = False
                kernel.total_traps += 1
                kernel.consecutive_unrecovered_traps += 1
                ent.fail_count += 1
                res_hint = ""
                loc = perc.locate_local_3d_blob(ent.center_xy, support_z, radius_m=0.09, carrying=False)
                if loc is not None:
                    ref_p, ref_top = loc
                    dv = ref_p - ent.pos
                    ent.pos = ref_p
                    ent.center_xy = ref_p[:2].copy()
                    ent.top_z = ref_top
                    res_hint = f" | DOM re-centered by ({dv[0]:+.3f},{dv[1]:+.3f},{dv[2]:+.3f})"
                if ent.elongated and (not kernel.is_simpler):
                    ent.grasp_yaw_deg = round(_wrap_yaw_deg(ent.grasp_yaw_deg + 90.0), 1)
                return (
                    1,
                    f"STDERR [TRAP_EMPTY_GRASP]: missed #{hid} (openness={ap_after:.3f}, depth_cleared={depth_cleared}){res_hint}. "
                    f"Retry `{'rim_vec' if use_rim else 'grasp_vec'} #{hid} --vel=0.16`.{self._trap_suffix(kernel, compiler)}",
                    None,
                    world_dom,
                    support_z,
                    ev,
                )

            # Successful grasp!
            raw_off = grasp_tip_xy - ent.center_xy
            if float(np.linalg.norm(raw_off)) > 0.09:
                raw_off = raw_off * (0.09 / float(np.linalg.norm(raw_off)))
            kernel.hold_offset_xy = raw_off
            kernel.grasp_openness = ap_after
            kernel.is_rim_hold = bool(use_rim)
            ent.fail_count = 0
            ent.currently_on = None
            self._record_recovery_if_any(kernel)
            held_obj = hid
            return (
                0,
                f"STDOUT: GRASPED #{hid} (openness={ap_after:.3f}, depth_cleared={depth_cleared}, yaw={used_yaw_deg:.1f}deg, rim={use_rim})",
                held_obj,
                world_dom,
                support_z,
                ev,
            )

        if verb == "carry_vec":
            if held_obj is None:
                return 1, "STDERR [E_NO_PAYLOAD]: not holding anything; call `grasp_vec #<obj>` first", None, world_dom, support_z, ev
            dest_id = (flags.get("to", "") or (pos_args[0] if pos_args else "")).lstrip("#")
            if dest_id not in world_dom:
                return 2, f"STDERR [E_DEST]: unknown #{dest_id}. Known: {list(world_dom.keys())}", held_obj, world_dom, support_z, ev
            dest = world_dom[dest_id]
            held_ent = world_dom[held_obj]
            offset = _parse_vec3_opt(flags.get("offset", "(0,0,0)"))
            vel = float(flags.get("vel", "0.24"))
            acc = float(flags.get("acc", "1.6"))
            jerk = float(flags.get("jerk", "10.0"))
            blend_r = float(flags.get("blend_r", "0.035"))

            cloud, _ = perc.full_cloud(carrying=True)
            spot = perc.find_clear_release_spot(cloud, support_z, dest, held_ent.extents)
            spot[:2] += offset[:2]
            corridor_z = perc.corridor_clearance_z(cloud, support_z, kernel.tip_pos()[:2], spot[:2])

            half_h = 0.5 * float(held_ent.extents[2])
            default_clear = 0.080 if kernel.is_simpler else 0.130
            clear_z = float(flags.get("clear_z", str(default_clear)))
            cruise_z = max(
                float(kernel.tip_pos()[2]),
                corridor_z + 0.060 + half_h,
                dest.top_z + clear_z,
                float(spot[2]) + 0.085 + half_h,
            )

            rel_xy = spot[:2] + kernel.hold_offset_xy + dest.calib_offset_xy
            if dest.is_deep:
                release_z = max(dest.top_z + 0.018 + half_h, float(spot[2]) + half_h) + float(offset[2])
            else:
                release_z = max(support_z + 0.010, float(spot[2]) + half_h + 0.008) + float(offset[2])

            yaw_rel = dest.grasp_yaw_deg if (dest.is_deep and held_ent.elongated) else 0.0
            carry_R_override = kernel.cur_R.copy() if kernel.is_rim_hold else None
            cur = kernel.tip_pos()
            high_start = np.array([cur[0], cur[1], cruise_z], dtype=np.float64)
            high_dest = np.array([rel_xy[0], rel_xy[1], cruise_z], dtype=np.float64)
            release_p = np.array([rel_xy[0], rel_xy[1], release_z], dtype=np.float64)

            wpts_arch = [high_start, high_dest] if cur[2] < cruise_z - 0.02 else [high_dest]
            ok, slip_msg = kernel.move_aerial_c2(
                wpts_arch,
                target_yaw_deg=yaw_rel,
                R_override=carry_R_override,
                vel=vel,
                acc=acc,
                jerk=jerk,
                blend_r=blend_r,
                monitor_held_slip=True,
                settle=False,
            )
            if ok:
                ok, slip_msg = kernel.move_aerial_c2(
                    [release_p],
                    target_yaw_deg=yaw_rel,
                    R_override=carry_R_override,
                    vel=0.16,
                    acc=1.2,
                    jerk=8.0,
                    blend_r=0.0,
                    monitor_held_slip=True,
                    settle=True,
                )
            if not ok:
                dropped = held_obj
                kernel.set_gripper(1.0, max_steps=8)
                kernel.hold_offset_xy = np.zeros(2, dtype=np.float64)
                kernel.is_rim_hold = False
                kernel.total_traps += 1
                kernel.consecutive_unrecovered_traps += 1
                loc = perc.locate_local_3d_blob(kernel.tip_pos()[:2], support_z, radius_m=0.13, carrying=False)
                if loc is not None and dropped in world_dom:
                    world_dom[dropped].pos, world_dom[dropped].top_z = loc
                    world_dom[dropped].center_xy = world_dom[dropped].pos[:2].copy()
                return 1, f"{slip_msg}{self._trap_suffix(kernel, compiler)}", None, world_dom, support_z, ev

            kernel.set_gripper(1.0, max_steps=10)
            kernel.hold_offset_xy = np.zeros(2, dtype=np.float64)
            kernel.is_rim_hold = False
            retreat_p = np.array([rel_xy[0], rel_xy[1], cruise_z], dtype=np.float64)
            kernel.move_aerial_c2([retreat_p], target_yaw_deg=0.0, vel=0.24, acc=1.8, jerk=12.0, blend_r=0.0)

            placed_name = held_obj
            held_obj = None

            # Non-visual 3D placement verification (height check + 3D Depth-Diff Spill Sentinel!)
            cloud2, _ = perc.full_cloud(carrying=False)
            col_r = max(0.055, 0.45 * float(min(dest.extents[0], dest.extents[1])))
            col_after = max(
                perc.column_top(cloud2, support_z, spot[:2], col_r),
                perc.column_top(cloud2, support_z, dest.center_xy, col_r),
            )
            spill_info = perc.detect_placement_anomaly(cloud, cloud2, support_z, dest, spot[:2], held_ent.extents)
            if spill_info is not None:
                ev["spill_trigger"] = 1
                # Hardware-gated 1-frame sparse visual confirmation when 3D depth-diff flags a spill outside dest!
                if self.MAX_SPARSE_RECOMPILES > 0 and compiler.sparse_recompiles < compiler.max_sparse_recompiles:
                    kernel.retreat_for_clear_view()
                    obs_sp = arm.observation
                    img_sp = obs_sp["images"][camera]
                    sp_prompt = ASTRA_PLACEMENT_VERIFY_PROMPT.format(
                        width=img_sp.shape[1],
                        height=img_sp.shape[0],
                        task=arm.task,
                        obj_id=placed_name,
                        dest_id=dest_id,
                        known_ids=list(world_dom.keys()),
                    )
                    sp_res = None
                    try:
                        sp_res = compiler.compile_sparse_placement_check(img_sp, sp_prompt, anomaly_detected=True)
                    except Exception:
                        sp_res = None
                    finally:
                        del img_sp, obs_sp

                    if sp_res is not None and isinstance(sp_res.get("parsed"), dict):
                        p_sp = sp_res["parsed"]
                        if not bool(p_sp.get("placed_inside", False)):
                            ev["spill_confirmed"] = 1
                            kernel.total_traps += 1
                            kernel.consecutive_unrecovered_traps = 0
                            kernel._last_trap_recovery_mode = "sparse"
                            new_dom, new_hint, new_sz = self._compile_world_dom(
                                arm, perc, p_sp, carrying=False, is_recompile=True, trust_vlm_on_dest=True
                            )
                            if new_dom:
                                world_dom = self._merge_refreshed_dom(world_dom, new_dom, preserve_occluded_placed=True)
                                support_z = new_sz
                            if placed_name in new_dom:
                                actual_xy = world_dom[placed_name].center_xy
                            else:
                                actual_xy = spill_info["spill_xy"]
                                if placed_name in world_dom:
                                    world_dom[placed_name].center_xy = spill_info["spill_xy"].copy()
                                    world_dom[placed_name].pos = np.array(
                                        [
                                            spill_info["spill_xy"][0],
                                            spill_info["spill_xy"][1],
                                            max(support_z + 0.006, 0.5 * (support_z + spill_info["spill_top_z"])),
                                        ],
                                        dtype=np.float64,
                                    )
                                    world_dom[placed_name].top_z = spill_info["spill_top_z"]
                            if placed_name in world_dom:
                                world_dom[placed_name].currently_on = None
                            cn = self._calibrate_dest_on_miss(world_dom[dest_id], actual_xy)
                            miss_v = actual_xy - world_dom[dest_id].center_xy
                            llm.trim_history(keep_tail=4)
                            dom_txt = self._format_world_dom(arm.task, new_hint, kernel, world_dom, None, compiler)
                            return (
                                1,
                                f"STDERR [TRAP_PLACE_OUTSIDE_CONFIRMED]: 3D spill sentinel + sparse visual check confirmed "
                                f"#{placed_name} landed OUTSIDE #{dest_id} ({p_sp.get('reason', 'spilled outside')}; "
                                f"miss_vec=({miss_v[0]:+.3f},{miss_v[1]:+.3f})m). Auto-calibrated #{dest_id} ({cn}) "
                                f"(vlm_call #{compiler.calls_made}, vision re-sealed).\n{dom_txt}\n"
                                f"IMMEDIATELY re-grasp #{placed_name} and place it cleanly into #{dest_id} BEFORE moving to any other object!",
                                None,
                                world_dom,
                                support_z,
                                ev,
                            )
                else:
                    # Pure zero-vision mode: update spilled blob directly from 3D depth-diff without VLM
                    kernel.total_traps += 1
                    kernel.consecutive_unrecovered_traps += 1
                    held_ent.center_xy = spill_info["spill_xy"].copy()
                    held_ent.pos = np.array(
                        [spill_info["spill_xy"][0], spill_info["spill_xy"][1], max(support_z + 0.006, 0.5 * (support_z + spill_info["spill_top_z"]))],
                        dtype=np.float64,
                    )
                    held_ent.top_z = spill_info["spill_top_z"]
                    held_ent.currently_on = None
                    cn = self._calibrate_dest_on_miss(dest, spill_info["spill_xy"])
                    return (
                        1,
                        f"STDERR [TRAP_PLACE_SPILL_3D]: 3D depth-diff detected #{placed_name} spilled outside #{dest_id} "
                        f"at ({held_ent.pos[0]:.3f},{held_ent.pos[1]:.3f}); auto-calibrated #{dest_id} ({cn}). "
                        f"Re-grasp #{placed_name} and place into #{dest_id}.{self._trap_suffix(kernel, compiler)}",
                        None,
                        world_dom,
                        support_z,
                        ev,
                    )

            if (not dest.is_deep) and (float(held_ent.extents[2]) > 0.020) and (col_after < support_z + 0.008):
                kernel.total_traps += 1
                kernel.consecutive_unrecovered_traps += 1
                loc = perc.locate_local_3d_blob(spot[:2], support_z, radius_m=0.12, carrying=False)
                if loc is not None:
                    held_ent.pos, held_ent.top_z = loc
                    held_ent.center_xy = held_ent.pos[:2].copy()
                return (
                    1,
                    f"STDERR [TRAP_PLACE_MISSED]: released #{placed_name} over #{dest_id}, but 3D depth column={col_after:.3f}m < expected {float(spot[2]) + 0.25 * float(held_ent.extents[2]):.3f}m! "
                    f"Re-grasp #{placed_name} and place onto #{dest_id}.{self._trap_suffix(kernel, compiler)}",
                    None,
                    world_dom,
                    support_z,
                    ev,
                )

            # Update placed object's settled 3D DOM location cleanly (enables multi-step relays like relay7e!)
            settled = perc.locate_local_3d_blob(spot[:2], support_z, radius_m=0.065, carrying=False)
            if settled is not None:
                held_ent.pos, held_ent.top_z = settled
                held_ent.center_xy = held_ent.pos[:2].copy()
            else:
                held_ent.center_xy = spot[:2].copy()
                held_ent.pos = np.array([spot[0], spot[1], max(support_z + 0.005, float(spot[2]) + 0.45 * float(held_ent.extents[2]))], dtype=np.float64)
                held_ent.top_z = float(spot[2]) + float(held_ent.extents[2])
            held_ent.currently_on = dest_id
            self._record_recovery_if_any(kernel)

            return (
                0,
                f"STDOUT: CARRIED & VERIFIED #{placed_name} onto #{dest_id} -> settled=({held_ent.pos[0]:.3f},{held_ent.pos[1]:.3f},{held_ent.pos[2]:.3f}) col_z={col_after:.3f}m",
                None,
                world_dom,
                support_z,
                ev,
            )

        return 2, f"STDERR [E_VERB]: unknown command {verb!r}", held_obj, world_dom, support_z, ev

    def _log_episode(self, arm: Any, record: Dict[str, Any]) -> None:
        out_path = os.environ.get(self.TELEMETRY_ENV_VAR, self.DEFAULT_TELEMETRY_PATH)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with _LOG_LOCK:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


class WorldShellZeroVisionAgent(WorldShellAgent):
    """Exact controlled ablation: identical upgraded 3D SVD + XY sag + rim/push kernel, ZERO sparse re-compiles."""

    MAX_SPARSE_RECOMPILES = 0
    AGENT_LABEL = "WorldShellZeroVisionAgent"


HybridSparseVectorCLIAgent = WorldShellAgent
ZeroVisionUpgradedVectorCLIAgent = WorldShellZeroVisionAgent
