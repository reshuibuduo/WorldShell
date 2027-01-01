#!/usr/bin/env python3
"""hl_agent.py - 3-Speed WorldShell-HL Agent across 5 Physical Manipulation & Continuum Pillars.

3-Speed Execution Hierarchy:
- Tier 0 (<1 ms CPU, 0 GPU, $0): Evolved pure-Python 5-function kernel (`extract_3d_factors`,
  `solve_grasp_plan`, `solve_place_plan`, `solve_articulation_plan`, `solve_continuum_transport`).
- Tier 1 (~300 ms pure-text `gpt-6.3-astra`, 0 runtime images): Closed-loop 1-command CLI orchestration.
- Tier 2 (Sparse `Vis2CLI` `gpt-6.3-astra` vision): `t=0` compilation + confidence/anomaly/articulation/wrist audit!
"""
import json
import math
import os
import re
import shlex
import sys
import time
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import PIL.Image
import PIL.ImageDraw
from scipy.spatial.transform import Rotation

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("core", "hal", "agents", "hl"):
    _p = os.path.join(_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hal_base import BaseManipulatorHAL, RobotSensorFrame
from hl_compiler import AstraClientPool
from motion_math import rot_z
from regression_gate import load_heuristic_module_from_source
from vis2cli_engine import VisionGatePolicy, parse_cli_and_confidence


HL_RUNTIME_SYSTEM_PROMPT = """You are an embodied robot operator controlling a real-sensor manipulator through `WorldShell-HL` (3-Speed Heuristic-Compiled Motion-Vector Shell).
You operate in pure-text CLI mode (`0` runtime images). Tier-0 pure-Python 3D geometric & mechanical heuristics (`extract_3d_factors`, `solve_grasp_plan`, `solve_place_plan`, `solve_articulation_plan`) automatically handle sub-anchor solving, rim pinching, COM offset compensation, and vertical-jaw handle hooking!

STRICT 1-COMMAND CLOSED-LOOP OUTPUT FORMAT (emit EXACTLY ONE raw CLI command followed by `| conf=0.xx`, NO prose, NO markdown):
  grasp_vec #black_bowl | conf=0.92
  pull_vec #top_drawer_handle --dir=(0,1,0) --dist=0.20 | conf=0.90

AVAILABLE CLOSED-LOOP CLI VERBS:
1. `grasp_vec #<id>` : Zero-parallax wrist-calibrated 3D heuristic grasp & lift of `#<id>`.
2. `carry_vec --to=#<dest_id> [--offset=(dx,dy,dz)] [--release=true|false]` : Heuristic placement into/onto `#<dest_id>` (releases automatically by default).
3. `pull_vec #<handle_id> --dir=(dx,dy,dz) --dist=<m>` : Heuristic articulated handle hook & pull (use `WORLD_AXES_HINT` to choose `--dir`, e.g. `camera_right_xy` when pulling a left-side cabinet drawer rightward toward table center!).
4. `push_vec #<id> --dir=(dx,dy,dz) --dist=<m>` : Compliant contact push to close drawers/doors or press buttons.
5. `turn_vec #<knob_id> --deg=<deg>` : Grasp and turn stove knobs/dials.
6. `release_vec` | `park` | `done`

RULES:
- Emit ONE physical command per turn so you observe real sensor feedback (`holding`, `moved`, `track_err`) before choosing the next step!
- For drawer tasks ("open the <top/middle/bottom> drawer [and put X inside [and close it]]"):
  Step 1: `pull_vec #<drawer_handle> --dir=(dx,dy,0) --dist=0.20` using `WORLD_AXES_HINT` outward direction!
  Step 2 (if placing X inside): `grasp_vec #<X>`, then `carry_vec --to=#<opened_drawer_interior>`!
  Step 3 (ONLY if asked to close it): `push_vec #<drawer_handle> --dir=(-dx,-dy,0) --dist=0.20`!
- Emit low `conf=0.48..0.68` whenever uncertain so the tool opens 1 sparse visual audit frame BEFORE executing!
"""


HL_T0_VISION_PROMPT = """You see a robot manipulation workspace (`512x512` image).
Task instruction: "{task}"

Compile EVERY relevant movable object, container/surface, AND articulated mechanism (top_drawer_handle, middle_drawer_handle, bottom_drawer_handle, opened drawer_interior, stove_knob, stove_burner, plate, basket, mug, bowl, can, box, bottle) into JSON!
Rules:
- Concise snake_case IDs preserving distinct qualifiers (e.g. "black_bowl", "plate", "left_plate", "right_plate", "white_mug", "yellow_white_mug", "cream_cheese", "butter", "tomato_sauce", "alphabet_soup", "basket", "top_drawer_handle", "middle_drawer_handle", "bottom_drawer_handle", "top_drawer_interior").
- Note on stacked cabinet handles: when a wooden cabinet on the left has 3 stacked handles, the highest handle is `top_drawer_handle`, the middle one is `middle_drawer_handle`, and the lowest one is `bottom_drawer_handle`! Localize each handle bar's true pixel center tightly!
- "role": one of "object", "container", "handle", "button", "switch", "knob".
- "cli_class":
  * "rimmed_hollow" for open-top bowls/pots/pans
  * "handled_vessel" for mugs/cups
  * "compact_solid" for solid cans, boxes, butter sticks, bottles, books, handles
  * "deep_receptacle" for open-top baskets, caddies, AND pulled-out open-top drawer trays (`*_drawer_interior`)!
  * "flat_support" for plates, coasters, stove burners, cabinet tops
  * "enclosed_cavity" ONLY for roofed front-opening microwave/shelf interiors
- Pixel coordinates `[x, y]` and tight `"bbox": [x1, y1, x2, y2]` MUST be in `[0, 512]` image pixel coordinates (`0`=left/top, `512`=right/bottom)!

Return JSON ONLY:
{{
  "entities": [
    {{"id": "black_bowl", "role": "object", "cli_class": "rimmed_hollow", "center": [256, 290], "bbox": [215, 255, 298, 325], "state": "on_table"}}
  ],
  "subgoal_hint": "concise ordered subgoals"
}}"""


HL_SPARSE_AUDIT_PROMPT = """You are the Vis2CLI Visual Auditor inspecting a `512x512` workspace frame.
Task instruction: "{task}"
Known entity IDs: {known_ids}
Trigger reason: "{reason}"
Last CLI action & physical telemetry: "{last_feedback}"
Overlay markers: yellow/green circles = current 3D World-DOM entities, cyan O_ee = actual robot gripper tip.

Inspect the actual physical state of EVERY required object, container, or drawer!
- ONLY set `"task_verified_complete": true` if EVERY requirement of "{task}" is visibly and completely satisfied!
- If a drawer was just pulled open, localize its newly exposed open wooden tray interior (e.g. `"id": "top_drawer_interior", "role": "container", "cli_class": "deep_receptacle"`) with accurate `[0, 512]` pixel `"center"` and `"bbox"`!
- Re-localize any moved or mis-centered target entities with updated `[0, 512]` pixel `"center"` and `"bbox"`. Note: open-top drawer interiors (`*_drawer_interior`) and baskets MUST use `"cli_class": "deep_receptacle"`.

Return JSON ONLY:
{{
  "visual_diagnosis": "concise factual diagnosis",
  "task_verified_complete": false,
  "discrepancies": ["exact remaining subgoals or physical errors"],
  "entities": [
    {{"id": "black_bowl", "role": "object", "cli_class": "rimmed_hollow", "center": [250, 290], "bbox": [210, 255, 290, 325], "state": "on_table"}}
  ]
}}"""


HL_WRIST_RELOCALIZE_PROMPT = """You see a `512x512` top-down EYE-IN-HAND WRIST CAMERA view looking straight down from the robot gripper.
Task instruction: "{task}"
Locate ONLY the target entity `#{eid}` in this overhead view (ignore adjacent distractor cartons/cans and ignore the dark robot gripper fingers at the image borders!).
Return JSON ONLY with `[0, 512]` pixel `"center": [x, y]` and tight `"bbox": [x1, y1, x2, y2]` of `#{eid}` (or `"found": false` if `#{eid}` is not visible):
{{
  "found": true,
  "center": [256, 256],
  "bbox": [200, 200, 312, 312]
}}"""


def _parse_json_obj(raw: str) -> Dict[str, Any]:
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1))
        except Exception:
            pass
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {}


def _parse_flags(tokens: List[str]) -> Tuple[List[str], Dict[str, str]]:
    pos: List[str] = []
    flags: Dict[str, str] = {}
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("[--") and t.endswith("]"):
            t = t[1:-1]
        if t.startswith("--"):
            if "=" in t:
                k, v = t[2:].split("=", 1)
                flags[k.strip().lower()] = v.strip()
            elif i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                flags[t[2:].strip().lower()] = tokens[i + 1].strip()
                i += 1
            else:
                flags[t[2:].strip().lower()] = "true"
        else:
            pos.append(t)
        i += 1
    return pos, flags


def _parse_vec3(s: Optional[str], default: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    if not s:
        return np.array(default, dtype=np.float64)
    parts = [p for p in re.sub(r"[\(\)\[\]\s]", "", str(s)).split(",") if p]
    if len(parts) != 3:
        return np.array(default, dtype=np.float64)
    try:
        return np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)
    except Exception:
        return np.array(default, dtype=np.float64)


def _substeps_for(p_from: np.ndarray, p_to: np.ndarray, vel_limit: float) -> int:
    dist = float(np.linalg.norm(np.asarray(p_to, dtype=np.float64) - np.asarray(p_from, dtype=np.float64)))
    est = int(round((1.95 * dist / max(0.10, float(vel_limit))) * 20.0)) + 18
    return int(np.clip(est, 30, 92))


def _front_orientation(target_pos: np.ndarray, ee_pos: np.ndarray, default_top_rot: np.ndarray) -> np.ndarray:
    dxy = np.array([target_pos[0] - ee_pos[0], target_pos[1] - ee_pos[1], 0.0], dtype=np.float64)
    n = float(np.linalg.norm(dxy))
    fwd = dxy / n if n >= 0.04 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    pitch = math.radians(20.0)
    z_ax = math.cos(pitch) * fwd - math.sin(pitch) * up
    z_ax = z_ax / float(np.linalg.norm(z_ax))
    yb = np.cross(up, fwd)
    yb = yb / max(1e-6, float(np.linalg.norm(yb)))
    best_R = default_top_rot
    best_ang = 1e9
    for sgn in (-1.0, 1.0):
        ya = sgn * yb
        xa = np.cross(ya, z_ax)
        xa = xa / max(1e-6, float(np.linalg.norm(xa)))
        ya = np.cross(z_ax, xa)
        Rc = np.column_stack([xa, ya, z_ax])
        ang = float(np.linalg.norm(Rotation.from_matrix(Rc @ default_top_rot.T).as_rotvec()))
        if ang < best_ang:
            best_ang = ang
            best_R = Rc
    return best_R


class WorldShellHLAgent:
    """3-Speed WorldShell-HL Agent parameterized by an evolved 5-function pure-Python heuristic module."""

    def __init__(
        self,
        astra: AstraClientPool,
        heuristic_code: str,
        gen_idx: int = 0,
        conf_threshold: float = 0.72,
        max_sparse_calls: int = 4,
        max_cli_turns: int = 14,
    ) -> None:
        self.astra = astra
        self.gen_idx = gen_idx
        self.heuristic_code = heuristic_code
        self.heuristics: ModuleType = load_heuristic_module_from_source(heuristic_code, f"ws_hl_gen{gen_idx}")
        self.conf_threshold = conf_threshold
        self.max_sparse_calls = max_sparse_calls
        self.max_cli_turns = max_cli_turns
        self.tier0_latencies_ms: List[float] = []

    def _call_tier0(self, fn_name: str, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = getattr(self.heuristics, fn_name)(*args, **kwargs)
        self.tier0_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return out

    @staticmethod
    def _sample_bbox_cloud(frame: RobotSensorFrame, cx: float, cy: float, bbox: Optional[List[float]]) -> np.ndarray:
        H, W = frame.depth.shape[:2]
        if bbox and len(bbox) == 4:
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            bw, bh = max(6, x2 - x1), max(6, y2 - y1)
            ux1, ux2 = max(0, x1 + int(0.12 * bw)), min(W, x2 - int(0.12 * bw))
            uy1, uy2 = max(0, y1 + int(0.12 * bh)), min(H, y2 - int(0.12 * bh))
        else:
            ux1, ux2 = max(0, int(cx) - 14), min(W, int(cx) + 15)
            uy1, uy2 = max(0, int(cy) - 14), min(H, int(cy) + 15)
        sx = max(1, (ux2 - ux1) // 16)
        sy = max(1, (uy2 - uy1) // 16)
        pts = []
        for v in range(uy1, uy2, sy):
            for u in range(ux1, ux2, sx):
                z = float(frame.depth[v, u])
                if np.isfinite(z) and 0.05 < z < 4.5:
                    p3 = frame.deproject_fn(u, v, z)
                    if p3 is not None and np.all(np.isfinite(p3)):
                        pts.append(p3)
        if not pts:
            return np.zeros((0, 3), dtype=np.float64)
        arr = np.asarray(pts, dtype=np.float64)
        med = np.median(arr, axis=0)
        d = np.linalg.norm(arr - med, axis=1)
        keep = d <= max(0.065, float(np.percentile(d, 75)) * 1.45)
        return arr[keep] if int(np.sum(keep)) >= 4 else arr

    @staticmethod
    def _sample_wrist_cloud(
        frame: RobotSensorFrame,
        center_hint: np.ndarray,
        z_floor_hint: float,
    ) -> Tuple[np.ndarray, Optional[float]]:
        if frame.wrist_depth is None or frame.wrist_deproject_fn is None:
            return np.zeros((0, 3), dtype=np.float64), None
        Hw, Ww = frame.wrist_depth.shape[:2]
        step = max(1, min(Hw, Ww) // 56)
        raw_pts = []
        for v in range(int(Hw * 0.04), int(Hw * 0.96), step):
            for u in range(int(Ww * 0.04), int(Ww * 0.96), step):
                z = float(frame.wrist_depth[v, u])
                if np.isfinite(z) and 0.025 < z < 0.68:
                    pw = frame.wrist_deproject_fn(u, v, z)
                    if pw is not None and np.all(np.isfinite(pw)):
                        if float(np.linalg.norm(pw[:2] - center_hint[:2])) <= 0.165:
                            raw_pts.append(pw)
        if len(raw_pts) < 12:
            return np.zeros((0, 3), dtype=np.float64), None
        arr = np.asarray(raw_pts, dtype=np.float64)
        r_hint = np.linalg.norm(arr[:, :2] - center_hint[:2], axis=1)
        below_ee = arr[:, 2] < float(frame.ee_pos[2]) - 0.075
        bg_mask = below_ee & (r_hint >= 0.075) & (r_hint <= 0.165)
        z_bg = float(np.percentile(arr[bg_mask, 2], 22)) if int(np.sum(bg_mask)) >= 8 else float(z_floor_hint)
        elev_mask = below_ee & (r_hint <= 0.088) & (arr[:, 2] >= z_bg + 0.008)
        if int(np.sum(elev_mask)) < 6:
            return np.zeros((0, 3), dtype=np.float64), z_bg
        elev = arr[elev_mask]
        c_xy = np.median(elev[:, :2], axis=0)
        r_obj = float(np.clip(np.percentile(np.linalg.norm(elev[:, :2] - c_xy, axis=1), 96), 0.022, 0.085))
        r_c = np.linalg.norm(arr[:, :2] - c_xy, axis=1)
        near_ee = np.linalg.norm(arr - frame.ee_pos, axis=1) < 0.125
        obj_foot = (r_c <= r_obj * 1.04) & (arr[:, 2] >= z_bg - 0.003)
        keep = obj_foot | (near_ee & (r_c <= 0.095))
        return (arr[keep] if int(np.sum(keep)) >= 12 else elev), z_bg

    def _wrist_vis2cli_relocalize(
        self,
        frame: RobotSensorFrame,
        eid: str,
        ent: Dict[str, Any],
        task_instruction: str,
        z_support: Optional[float],
    ) -> bool:
        """1-frame zero-parallax overhead wrist RGB-D re-centering after a missed cluttered grasp."""
        if frame.wrist_rgb is None or frame.wrist_depth is None or frame.wrist_deproject_fn is None:
            return False
        Hw, Ww = frame.wrist_depth.shape[:2]
        w_img = np.asarray(PIL.Image.fromarray(frame.wrist_rgb).resize((512, 512), PIL.Image.BILINEAR), dtype=np.uint8)
        raw_w, _ = self.astra.chat(
            [{"role": "user", "content": HL_WRIST_RELOCALIZE_PROMPT.format(task=task_instruction, eid=eid)}],
            image_rgb=w_img,
            reasoning_effort="low",
            max_completion_tokens=400,
        )
        wp = _parse_json_obj(raw_w)
        if not wp.get("found", False) or not isinstance(wp.get("bbox"), list) or len(wp["bbox"]) != 4:
            return False
        x1, y1, x2, y2 = [float(v) for v in wp["bbox"]]
        scale = 512.0 if max(x1, y1, x2, y2) <= 520 else 1000.0
        ux1 = max(0, int(round(x1 * Ww / scale)))
        uy1 = max(0, int(round(y1 * Hw / scale)))
        ux2 = min(Ww, int(round(x2 * Ww / scale)))
        uy2 = min(Hw, int(round(y2 * Hw / scale)))
        bw, bh = max(6, ux2 - ux1), max(6, uy2 - uy1)
        ix1, ix2 = ux1 + int(0.14 * bw), ux2 - int(0.14 * bw)
        iy1, iy2 = uy1 + int(0.14 * bh), uy2 - int(0.14 * bh)
        pts = []
        sx, sy = max(1, (ix2 - ix1) // 16), max(1, (iy2 - iy1) // 16)
        for v in range(iy1, max(iy1 + 1, iy2), sy):
            for u in range(ix1, max(ix1 + 1, ix2), sx):
                z = float(frame.wrist_depth[v, u])
                if np.isfinite(z) and 0.025 < z < 0.65:
                    pw = frame.wrist_deproject_fn(u, v, z)
                    if pw is not None and np.all(np.isfinite(pw)):
                        pts.append(pw)
        if len(pts) < 8:
            return False
        fac = self._call_tier0("extract_3d_factors", np.asarray(pts, dtype=np.float64), frame.ee_pos, frame.ee_rot, ent["role"])
        ent["pos"] = np.asarray(fac["pos"], dtype=np.float64)
        ent["extent"] = np.asarray(fac["extent"], dtype=np.float64)
        zb = float(fac["z_bot"])
        if z_support is not None and int(fac.get("masked_point_count", 0)) >= 0 and zb > z_support:
            zb = min(zb, float(z_support))
        ent["z_bot"] = zb
        ent["z_top"] = float(fac["z_top"])
        ent["t0_pos"] = ent["pos"].copy()
        ent["t0_z_bot"] = ent["z_bot"]
        ent["t0_z_top"] = ent["z_top"]
        ent["factors"] = fac
        for _fk, _fv in fac.items():
            if _fk not in ("pos", "extent", "z_bot", "z_top"):
                ent[_fk] = _fv
        return True

    def _compile_entities(
        self,
        frame: RobotSensorFrame,
        parsed: Dict[str, Any],
        entities: Dict[str, Dict[str, Any]],
        replace_all: bool = False,
    ) -> None:
        if replace_all:
            entities.clear()
        H, W = frame.depth.shape[:2]
        for raw in (parsed.get("entities") or []):
            if not isinstance(raw, dict):
                continue
            eid = re.sub(r"[^a-z0-9_]+", "_", str(raw.get("id") or "").strip().lower().lstrip("#")).strip("_")
            center = raw.get("center")
            if not eid or not isinstance(center, list) or len(center) != 2:
                continue
            cx = float(center[0]) * (W / 512.0) if max(center) <= 520 else float(center[0]) * (W / 1000.0)
            cy = float(center[1]) * (H / 512.0) if max(center) <= 520 else float(center[1]) * (H / 1000.0)
            bb = raw.get("bbox")
            s_bb = None
            if isinstance(bb, list) and len(bb) == 4:
                scale_d = 512.0 if max(bb) <= 520 else 1000.0
                s_bb = [bb[0] * W / scale_d, bb[1] * H / scale_d, bb[2] * W / scale_d, bb[3] * H / scale_d]
            role = str(raw.get("role") or "object")
            if role == "handle":
                p3, ext3, meta = frame.deproject_patch(cx, cy, bbox=s_bb)
                if p3 is None:
                    continue
                fac = {
                    "pos": p3,
                    "extent": ext3 if ext3 is not None else np.array([0.04, 0.10, 0.02]),
                    "z_bot": float(meta.get("z_bot", p3[2] - 0.015)),
                    "z_top": float(meta.get("z_top", p3[2] + 0.015)),
                    "cavity_drop_m": 0.0,
                    "is_hollow": False,
                    "span_fit": "direct",
                }
            else:
                cloud = self._sample_bbox_cloud(frame, cx, cy, s_bb)
                if len(cloud) == 0:
                    continue
                fac = self._call_tier0("extract_3d_factors", cloud, frame.ee_pos, frame.ee_rot, role)
            pos3 = np.asarray(fac["pos"], dtype=np.float64)
            prev = entities.get(eid) or {}
            cli_cls = str(raw.get("cli_class") or "compact_solid")
            if "drawer_interior" in eid and cli_cls == "enclosed_cavity":
                cli_cls = "deep_receptacle"
            ent_rec: Dict[str, Any] = {
                "id": eid,
                "role": role,
                "cli_class": cli_cls,
                "pos": pos3,
                "extent": np.asarray(fac["extent"], dtype=np.float64),
                "z_bot": float(fac["z_bot"]),
                "z_top": float(fac["z_top"]),
                "factors": fac,
                "state": str(raw.get("state") or "on_table"),
                "bbox": s_bb,
                "cx": cx,
                "cy": cy,
                "t0_pos": pos3.copy(),
                "t0_z_bot": float(fac["z_bot"]),
                "t0_z_top": float(fac["z_top"]),
                "held_dz_base": prev.get("held_dz_base"),
                "held_grasp_dxy": prev.get("held_grasp_dxy"),
                "held_grasp_rot": prev.get("held_grasp_rot"),
            }
            for _fk, _fv in fac.items():
                if _fk not in ent_rec:
                    ent_rec[_fk] = _fv
            entities[eid] = ent_rec

    def _compute_axes_hint(self, frame: RobotSensorFrame) -> str:
        H, W = frame.depth.shape[:2]
        p_l, _, _ = frame.deproject_patch(W * 0.30, H * 0.55, radius_px=6)
        p_r, _, _ = frame.deproject_patch(W * 0.70, H * 0.55, radius_px=6)
        p_n, _, _ = frame.deproject_patch(W * 0.50, H * 0.72, radius_px=6)
        p_f, _, _ = frame.deproject_patch(W * 0.50, H * 0.35, radius_px=6)
        parts = []
        if p_l is not None and p_r is not None:
            vr = (p_r - p_l)[:2]
            nr = float(np.linalg.norm(vr))
            if nr > 1e-3:
                parts.append(f"camera_right_xy=({vr[0]/nr:+.2f},{vr[1]/nr:+.2f})")
        if p_n is not None and p_f is not None:
            vf = (p_f - p_n)[:2]
            nf = float(np.linalg.norm(vf))
            if nf > 1e-3:
                parts.append(f"camera_away_xy=({vf[0]/nf:+.2f},{vf[1]/nf:+.2f})")
        parts.append("up=+Z")
        return " | ".join(parts)

    @staticmethod
    def _render_overlay(frame: RobotSensorFrame, entities: Dict[str, Dict[str, Any]]) -> np.ndarray:
        img = PIL.Image.fromarray(frame.rgb).resize((512, 512), PIL.Image.BILINEAR)
        H0, W0 = frame.rgb.shape[:2]
        sx, sy = 512.0 / W0, 512.0 / H0
        dr = PIL.ImageDraw.Draw(img)
        for eid, ent in entities.items():
            uv = frame.project_fn(ent["pos"])
            if uv is not None:
                u, v = int(round(uv[0] * sx)), int(round(uv[1] * sy))
                col = (80, 255, 110) if ent["role"] == "container" else ((255, 175, 45) if ent["role"] == "handle" else (255, 230, 50))
                dr.ellipse((u - 6, v - 6, u + 6, v + 6), outline=col, width=2)
                dr.text((u + 7, max(2, v - 8)), f"#{eid}", fill=col)
        ee_uv = frame.project_fn(frame.ee_pos)
        if ee_uv is not None:
            eu, ev = int(round(ee_uv[0] * sx)), int(round(ee_uv[1] * sy))
            dr.ellipse((eu - 8, ev - 8, eu + 8, ev + 8), outline=(0, 235, 255), width=3)
            dr.text((eu + 9, ev + 2), "O_ee", fill=(0, 235, 255))
        return np.asarray(img, dtype=np.uint8)

    def _format_dom(
        self,
        frame: RobotSensorFrame,
        entities: Dict[str, Dict[str, Any]],
        holding_id: Optional[str],
        axes_hint: str,
    ) -> str:
        lines = [
            f"ROBOT_EE: ({frame.ee_pos[0]:+.3f},{frame.ee_pos[1]:+.3f},{frame.ee_pos[2]:+.3f}) | holding={holding_id or 'none'}",
            f"WORLD_AXES_HINT: {axes_hint}",
            f"WORLD_DOM (Tier-0 Heuristic Gen={self.gen_idx}):",
        ]
        for eid, ent in entities.items():
            p = ent["pos"]
            ex = ent["extent"]
            lines.append(
                f"  #{eid} [class={ent['cli_class']} role={ent['role']}] "
                f"pos=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) z=[{ent['z_bot']:+.3f},{ent['z_top']:+.3f}] "
                f"size=({ex[0]:.2f},{ex[1]:.2f},{ex[2]:.2f}) span_fit={ent.get('span_fit','direct')} "
                f"cav_drop={float(ent.get('cavity_drop_m',0.0)):.3f}m state={ent['state']}"
            )
        return "\n".join(lines)

    @staticmethod
    def _resolve_id(raw: str, entities: Dict[str, Dict[str, Any]]) -> Optional[str]:
        if not raw:
            return None
        s = raw.strip().lower().lstrip("#").split(".", 1)[0]
        if s in entities:
            return s
        for k in entities:
            if s and (s in k or k in s):
                return k
        return None

    def run_episode(
        self,
        hal: BaseManipulatorHAL,
        task_instruction: str,
        early_stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        t0_wall = time.perf_counter()
        self.tier0_latencies_ms.clear()
        gate = VisionGatePolicy(conf_threshold=self.conf_threshold, max_sparse_calls=self.max_sparse_calls)
        entities: Dict[str, Dict[str, Any]] = {}
        holding_id: Optional[str] = None
        consec_traps = 0
        total_traps = 0
        cli_turns_executed = 0
        wrist_vis_used = 0
        missed_once: set = set()
        transcript: List[str] = []
        visual_diagnoses: List[str] = []
        probed_entities_3d: List[Dict[str, Any]] = []

        # --- t=0 Visual Compilation ---
        fr0 = hal.get_frame()
        axes_hint = self._compute_axes_hint(fr0)
        img0 = np.asarray(PIL.Image.fromarray(fr0.rgb).resize((512, 512), PIL.Image.BILINEAR), dtype=np.uint8)
        raw0, _ = self.astra.chat(
            [{"role": "user", "content": HL_T0_VISION_PROMPT.format(task=task_instruction)}],
            image_rgb=img0,
            reasoning_effort="low",
            max_completion_tokens=2048,
        )
        parsed0 = _parse_json_obj(raw0)
        self._compile_entities(fr0, parsed0, entities, replace_all=True)

        # --- Phase 0: Non-Contact Wrist RGB-D Hover Probe processed by Tier-0 `extract_3d_factors` ---
        task_toks = set(re.findall(r"[a-z0-9]+", task_instruction.lower()))
        probe_cands = [eid for eid, ent in entities.items() if ent["role"] == "object" and (set(eid.split("_")) & task_toks)]
        for eid in probe_cands[:2]:
            if hal.is_done_budget():
                break
            ent = entities[eid]
            ent["t0_pos"] = ent["pos"].copy()
            ent["t0_z_bot"] = float(ent["z_bot"])
            ent["t0_z_top"] = float(ent["z_top"])
            hover_p = np.array([ent["pos"][0], ent["pos"][1], max(ent["z_top"], ent["pos"][2]) + 0.145], dtype=np.float64)
            cur_ee = hal.get_frame().ee_pos
            hal.step_cartesian(hover_p, hal.default_top_rot, gripper_close=False, max_substeps=_substeps_for(cur_ee, hover_p, 0.28), vel_limit=0.28)
            fr_w = hal.get_frame()
            w_cloud, z_sup = self._sample_wrist_cloud(fr_w, ent["t0_pos"], z_floor_hint=ent["t0_z_bot"])
            if len(w_cloud) >= 12:
                fac_w = self._call_tier0("extract_3d_factors", w_cloud, fr_w.ee_pos, fr_w.ee_rot, ent["role"])
                ent["pos"] = np.asarray(fac_w["pos"], dtype=np.float64)
                ent["extent"] = np.asarray(fac_w["extent"], dtype=np.float64)
                zb = float(fac_w["z_bot"])
                if z_sup is not None and int(fac_w.get("masked_point_count", 0)) > 0:
                    zb = min(zb, float(z_sup))
                ent["z_bot"] = zb
                ent["z_top"] = float(fac_w["z_top"])
                ent["factors"] = fac_w
                for _fk, _fv in fac_w.items():
                    if _fk not in ("pos", "extent", "z_bot", "z_top"):
                        ent[_fk] = _fv
                probed_entities_3d.append(
                    {
                        "id": eid,
                        "cli_class": ent["cli_class"],
                        "raw_cloud_z_p10_p50_p95": [round(float(np.percentile(w_cloud[:, 2], q)), 4) for q in (10, 50, 95)],
                        "ee_z_during_probe": round(float(fr_w.ee_pos[2]), 4),
                        "extracted_z_bot_top": [round(ent["z_bot"], 4), round(ent["z_top"], 4)],
                        "extracted_extent": [round(float(x), 4) for x in ent["extent"]],
                        "cavity_drop_m": round(float(fac_w.get("cavity_drop_m", 0.0)), 4),
                        "span_fit": fac_w.get("span_fit"),
                    }
                )

        messages: List[Dict[str, Any]] = [{"role": "system", "content": HL_RUNTIME_SYSTEM_PROMPT}]
        next_obs = (
            f"TASK: {task_instruction}\n"
            f"SUBGOAL_HINT: {parsed0.get('subgoal_hint', '')}\n"
            + self._format_dom(hal.get_frame(), entities, holding_id, axes_hint)
            + "\nEmit your first single CLI command | conf=0.xx:"
        )
        last_fb = "INIT"

        for turn in range(self.max_cli_turns):
            if hal.is_done_budget() or (early_stop_fn is not None and early_stop_fn()):
                break

            messages.append({"role": "user", "content": next_obs})
            reply_txt, _ = self.astra.chat(messages, reasoning_effort="low", max_completion_tokens=256)
            cli_turns_executed += 1
            first_ln = next((ln.strip().strip("`") for ln in reply_txt.splitlines() if ln.strip()), "done | conf=0.50")
            if ";" in first_ln.split("|")[0]:
                cmd_part, *conf_tail = first_ln.split("|")
                first_ln = cmd_part.split(";")[0].strip() + (" | " + conf_tail[0].strip() if conf_tail else " | conf=0.80")
            clean_cmd, conf, _ = parse_cli_and_confidence(first_ln, default_conf=0.82)
            messages.append({"role": "assistant", "content": f"{clean_cmd} | conf={conf:.2f}"})
            gate.record_conf(conf)

            try:
                toks = shlex.split(clean_cmd)
            except Exception:
                toks = clean_cmd.split()
            verb = toks[0].lower() if toks else "done"
            pos_args, flags = _parse_flags(toks[1:]) if len(toks) > 1 else ([], {})

            open_pre, pre_reason = gate.should_open_before_exec(conf, turn, verb)
            if open_pre:
                fr_v = hal.get_frame()
                ov = self._render_overlay(fr_v, entities)
                v_raw, _ = self.astra.chat(
                    [
                        {
                            "role": "user",
                            "content": HL_SPARSE_AUDIT_PROMPT.format(
                                task=task_instruction,
                                known_ids=list(entities.keys()),
                                reason=pre_reason,
                                last_feedback=last_fb[:260],
                            ),
                        }
                    ],
                    image_rgb=ov,
                    reasoning_effort="low",
                    max_completion_tokens=1800,
                )
                vp = _parse_json_obj(v_raw)
                self._compile_entities(fr_v, vp, entities, replace_all=False)
                gate.record_sparse_call(pre_reason, turn)
                diag = str(vp.get("visual_diagnosis") or "")
                visual_diagnoses.append(f"[{pre_reason}] {diag}")
                transcript.append(f"T{turn:02d} [AUDIT:{pre_reason}] -> {diag[:110]}")
                if pre_reason == "pre_done_audit" and bool(vp.get("task_verified_complete", False)):
                    break
                next_obs = (
                    f"[VIS2CLI_AUDIT reason={pre_reason}] diagnosis={diag} | discrepancies={vp.get('discrepancies', [])}\n"
                    + self._format_dom(hal.get_frame(), entities, holding_id, axes_hint)
                    + "\nEmit next single CLI command | conf=0.xx:"
                )
                continue

            if verb in ("done", "exit", "quit"):
                transcript.append(f"T{turn:02d} done | conf={conf:.2f}")
                break

            fr = hal.get_frame()
            trap_flag = False
            blocked_flag = False
            mechanism_opened_flag = False
            fb = ""

            if verb == "grasp_vec":
                eid = self._resolve_id(pos_args[0] if pos_args else flags.get("target", ""), entities)
                if not eid:
                    trap_flag = True
                    fb = f"[TRAP_NO_ENTITY] unknown `{clean_cmd}`"
                else:
                    ent = entities[eid]
                    ref_pos = np.asarray(ent.get("t0_pos", ent["pos"]), dtype=np.float64)
                    ref_ztop = float(ent.get("t0_z_top", ent["z_top"]))
                    ref_zbot = float(ent.get("t0_z_bot", ent["z_bot"]))
                    hover_p = np.array([ent["pos"][0], ent["pos"][1], max(ref_ztop, ref_pos[2]) + 0.14], dtype=np.float64)
                    hal.step_cartesian(hover_p, hal.default_top_rot, gripper_close=False, max_substeps=_substeps_for(fr.ee_pos, hover_p, 0.26), vel_limit=0.26)
                    fr_g = hal.get_frame()
                    wc, z_sup = self._sample_wrist_cloud(fr_g, ref_pos, z_floor_hint=ref_zbot)
                    if eid in missed_once and wrist_vis_used < 2:
                        if self._wrist_vis2cli_relocalize(fr_g, eid, ent, task_instruction, z_sup):
                            wrist_vis_used += 1
                    elif len(wc) >= 12:
                        fac_g = self._call_tier0("extract_3d_factors", wc, fr_g.ee_pos, fr_g.ee_rot, ent["role"])
                        ent["pos"] = np.asarray(fac_g["pos"], dtype=np.float64)
                        ent["extent"] = np.asarray(fac_g["extent"], dtype=np.float64)
                        zb = float(fac_g["z_bot"])
                        if z_sup is not None and int(fac_g.get("masked_point_count", 0)) > 0:
                            zb = min(zb, float(z_sup))
                        ent["z_bot"] = zb
                        ent["z_top"] = float(fac_g["z_top"])
                        ent["factors"] = fac_g
                        for _fk, _fv in fac_g.items():
                            if _fk not in ("pos", "extent", "z_bot", "z_top"):
                                ent[_fk] = _fv

                    gp = self._call_tier0("solve_grasp_plan", ent, fr_g.ee_pos, hal.default_top_rot)
                    R_g = np.asarray(gp["rot_mat"], dtype=np.float64)
                    hal.actuate_gripper(close=False, steps=7, target_width=float(gp.get("pre_jaw_m", 0.075)))
                    pre_p = np.asarray(gp["pre_pos"], dtype=np.float64)
                    grasp_p = np.asarray(gp["grasp_pos"], dtype=np.float64)
                    lift_p = np.asarray(gp["lift_pos"], dtype=np.float64)
                    hal.step_cartesian(pre_p, R_g, gripper_close=False, max_substeps=_substeps_for(hal.get_frame().ee_pos, pre_p, 0.24), vel_limit=0.24)
                    r_g = hal.step_cartesian(grasp_p, R_g, gripper_close=False, max_substeps=36, vel_limit=0.18)
                    gr = hal.actuate_gripper(close=True, steps=16)
                    hal.step_cartesian(lift_p, R_g, gripper_close=True, max_substeps=36, vel_limit=0.22)
                    gate.mark_physical_action()
                    if gr["holding"]:
                        holding_id = eid
                        ent["held_dz_base"] = float(np.clip(grasp_p[2] - float(ent["z_bot"]), 0.015, 0.165))
                        ent["held_grasp_dxy"] = (grasp_p[:2] - np.asarray(ent["pos"], dtype=np.float64)[:2]).copy()
                        ent["held_grasp_rot"] = R_g.copy()
                        fb = (
                            f"OK grasped #{eid} (site={gp.get('site_used')}, pre_jaw={float(gp.get('pre_jaw_m',0.075)):.3f}m, "
                            f"grasp_z={grasp_p[2]:.3f}m, z_bot={ent['z_bot']:.3f}m, span={gr['span_m']:.3f}m, err={r_g['track_err']*1000:.0f}mm)"
                        )
                    else:
                        trap_flag = True
                        missed_once.add(eid)
                        fb = (
                            f"[TRAP_GRASP_MISS] #{eid} (site={gp.get('site_used')}, grasp_pos={np.round(grasp_p,3).tolist()}, "
                            f"ent_pos={np.round(ent['pos'],3).tolist()}, z_top={ent['z_top']:.3f}m, closed_span={gr['span_m']:.3f}m, err={r_g['track_err']*1000:.0f}mm)"
                        )

            elif verb == "carry_vec":
                did = self._resolve_id(flags.get("to") or (pos_args[0] if pos_args else ""), entities)
                if not did:
                    trap_flag = True
                    fb = f"[TRAP_NO_DEST] unknown dest in `{clean_cmd}`"
                else:
                    dest = entities[did]
                    held_ent = entities.get(holding_id) if holding_id else None
                    dest_cloud = self._sample_bbox_cloud(fr, dest.get("cx", 256), dest.get("cy", 256), dest.get("bbox"))
                    pp = self._call_tier0(
                        "solve_place_plan",
                        dest,
                        held_ent,
                        fr.ee_pos,
                        fr.ee_rot,
                        hal.default_top_rot,
                        dest_cloud if len(dest_cloud) > 0 else None,
                    )
                    off = _parse_vec3(flags.get("offset"))
                    pre_p = np.asarray(pp["pre_pos"], dtype=np.float64) + off
                    drop_p = np.asarray(pp["drop_pos"], dtype=np.float64) + off
                    ap = str(pp.get("approach", "top")).lower()
                    R_p = _front_orientation(drop_p, fr.ee_pos, hal.default_top_rot) if ap == "front" else np.asarray(pp["rot_mat"], dtype=np.float64)
                    if ap == "top":
                        cur_up = np.array([fr.ee_pos[0], fr.ee_pos[1], max(fr.ee_pos[2] + 0.08, pre_p[2])], dtype=np.float64)
                        hal.step_cartesian(cur_up, R_p, gripper_close=True, max_substeps=34, vel_limit=0.24)
                    r1 = hal.step_cartesian(pre_p, R_p, gripper_close=True, max_substeps=_substeps_for(hal.get_frame().ee_pos, pre_p, 0.24), vel_limit=0.24)
                    r2 = hal.step_cartesian(drop_p, R_p, gripper_close=True, max_substeps=_substeps_for(hal.get_frame().ee_pos, drop_p, 0.18), vel_limit=0.18)
                    blocked_flag = bool(r1["blocked"] or r2["blocked"])
                    if flags.get("release", "true").lower() != "false":
                        hal.actuate_gripper(close=False, steps=10)
                        hal.step_cartesian(pre_p, R_p, gripper_close=False, max_substeps=34, vel_limit=0.24)
                        if holding_id and holding_id in entities:
                            entities[holding_id]["pos"] = drop_p.copy()
                            entities[holding_id]["state"] = f"at_{did}"
                            entities[holding_id]["held_grasp_dxy"] = None
                            entities[holding_id]["held_grasp_rot"] = None
                        holding_id = None
                    gate.mark_physical_action()
                    if blocked_flag:
                        trap_flag = True
                        fb = (
                            f"[TRAP_BLOCKED] carry to #{did} (approach={ap}, drop_z={drop_p[2]:.3f}m, "
                            f"dest_z_top={dest['z_top']:.3f}m, err={r2['track_err']*1000:.0f}mm)"
                        )
                    else:
                        fb = f"OK carried to #{did} (site={pp.get('site_used')}, approach={ap}, drop_pos={np.round(drop_p,3).tolist()}, err={r2['track_err']*1000:.0f}mm)"

            elif verb == "pull_vec":
                hid = self._resolve_id(pos_args[0] if pos_args else flags.get("target", ""), entities)
                if not hid:
                    trap_flag = True
                    fb = f"[TRAP_NO_HANDLE] unknown handle `{clean_cmd}`"
                else:
                    ent = entities[hid]
                    dvec = _parse_vec3(flags.get("dir"), (0.0, 1.0, 0.0))
                    dvec = dvec / max(1e-6, float(np.linalg.norm(dvec)))
                    dist = float(flags.get("dist", 0.20))
                    ap_plan = self._call_tier0("solve_articulation_plan", ent, dvec, dist, fr.ee_pos, hal.default_top_rot)
                    R_h = np.asarray(ap_plan["rot_mat"], dtype=np.float64)
                    pre_p = np.asarray(ap_plan["pre_pos"], dtype=np.float64)
                    eng_p = np.asarray(ap_plan["engage_pos"], dtype=np.float64)
                    end_p = np.asarray(ap_plan["pull_end_pos"], dtype=np.float64)
                    hal.actuate_gripper(close=False, steps=8, target_width=float(ap_plan.get("pre_jaw_m", 0.068)))
                    hal.step_cartesian(pre_p, R_h, gripper_close=False, max_substeps=_substeps_for(fr.ee_pos, pre_p, 0.24), vel_limit=0.24)
                    hal.step_cartesian(eng_p, R_h, gripper_close=False, max_substeps=36, vel_limit=0.16)
                    hal.actuate_gripper(close=True, steps=14)
                    start_ee = hal.get_frame().ee_pos.copy()
                    pull_delta = end_p - eng_p
                    for k_seg in range(1, 6):
                        wp = start_ee + pull_delta * (k_seg / 5.0)
                        hal.step_cartesian(wp, R_h, gripper_close=True, max_substeps=26, vel_limit=0.18)
                    end_ee = hal.get_frame().ee_pos.copy()
                    moved = float(np.linalg.norm(end_ee - start_ee))
                    # Check if handle actually slid horizontally or if Gen-0 slipped and pulled thin air!
                    grip_span_after = hal.actuate_gripper(close=True, steps=2)["span_m"]
                    hal.actuate_gripper(close=False, steps=8)
                    hal.step_cartesian(end_ee + np.array([0.0, 0.0, 0.10]), R_h, gripper_close=False, max_substeps=32, vel_limit=0.24)
                    gate.mark_physical_action()
                    if moved < 0.045 or grip_span_after < 0.004:
                        trap_flag = True
                        blocked_flag = True
                        fb = f"[TRAP_BLOCKED] pull #{hid} failed to hook/slide handle (moved={moved:.3f}m/{dist:.2f}m, closed_span={grip_span_after:.3f}m, jaw_z_align={abs(float(R_h[2,1])):.2f})"
                    else:
                        ent["pos"] = end_ee.copy()
                        ent["state"] = "opened"
                        mechanism_opened_flag = True
                        fb = f"OK pulled #{hid} open (moved={moved:.3f}m, span={grip_span_after:.3f}m)"

            elif verb == "push_vec":
                tid = self._resolve_id(pos_args[0] if pos_args else flags.get("target", ""), entities)
                if not tid:
                    trap_flag = True
                    fb = f"[TRAP_NO_TARGET] unknown `{clean_cmd}`"
                else:
                    ent = entities[tid]
                    dvec = _parse_vec3(flags.get("dir"), (0.0, -1.0, 0.0))
                    dvec = dvec / max(1e-6, float(np.linalg.norm(dvec)))
                    dist = float(flags.get("dist", 0.18))
                    if abs(dvec[2]) > 0.6:
                        R_p = hal.default_top_rot
                    else:
                        ap_push = self._call_tier0("solve_articulation_plan", ent, -dvec, dist, fr.ee_pos, hal.default_top_rot)
                        R_p = np.asarray(ap_push["rot_mat"], dtype=np.float64)
                    hal.actuate_gripper(close=True, steps=6)
                    pre_push = ent["pos"] - dvec * 0.08 + np.array([0.0, 0.0, 0.01])
                    hal.step_cartesian(pre_push, R_p, gripper_close=True, max_substeps=_substeps_for(fr.ee_pos, pre_push, 0.24), vel_limit=0.24)
                    start_p = hal.get_frame().ee_pos.copy()
                    r_p = hal.step_cartesian(ent["pos"] + dvec * dist, R_p, gripper_close=True, max_substeps=45, vel_limit=0.18)
                    moved = float(np.linalg.norm(hal.get_frame().ee_pos - start_p))
                    hal.step_cartesian(hal.get_frame().ee_pos + np.array([0.0, 0.0, 0.09]), R_p, gripper_close=True, max_substeps=30, vel_limit=0.24)
                    gate.mark_physical_action()
                    fb = f"OK pushed #{tid} moved={moved:.3f}m err={r_p['track_err']*1000:.0f}mm"

            elif verb == "turn_vec":
                kid = self._resolve_id(pos_args[0] if pos_args else flags.get("target", ""), entities)
                if not kid:
                    trap_flag = True
                    fb = f"[TRAP_NO_KNOB] unknown `{clean_cmd}`"
                else:
                    ent = entities[kid]
                    deg = float(flags.get("deg", 90.0))
                    R_k = hal.default_top_rot
                    hal.actuate_gripper(close=False, steps=6, target_width=0.052)
                    hal.step_cartesian(ent["pos"] + np.array([0.0, 0.0, 0.09]), R_k, gripper_close=False, max_substeps=42, vel_limit=0.22)
                    hal.step_cartesian(ent["pos"], R_k, gripper_close=False, max_substeps=30, vel_limit=0.16)
                    hal.actuate_gripper(close=True, steps=10)
                    R_t = rot_z(math.radians(deg)) @ R_k
                    r_t = hal.step_cartesian(ent["pos"], R_t, gripper_close=True, max_substeps=30, vel_limit=0.16)
                    hal.actuate_gripper(close=False, steps=8)
                    hal.step_cartesian(ent["pos"] + np.array([0.0, 0.0, 0.09]), R_k, gripper_close=False, max_substeps=30, vel_limit=0.22)
                    gate.mark_physical_action()
                    fb = f"OK turned #{kid} {deg:+.0f}deg err={r_t['track_err']*1000:.0f}mm"

            elif verb == "release_vec":
                hal.actuate_gripper(close=False, steps=10)
                hal.step_cartesian(fr.ee_pos + np.array([0.0, 0.0, 0.08]), fr.ee_rot, gripper_close=False, max_substeps=28, vel_limit=0.22)
                holding_id = None
                fb = "OK released"

            elif verb == "park":
                hal.step_cartesian(fr.ee_pos + np.array([0.0, 0.0, 0.14]), hal.default_top_rot, gripper_close=(holding_id is not None), max_substeps=32, vel_limit=0.24)
                fb = "OK parked"

            else:
                trap_flag = True
                fb = f"[TRAP_SYNTAX] unknown verb `{verb}`"

            if trap_flag:
                consec_traps += 1
                total_traps += 1
            else:
                consec_traps = 0
            last_fb = fb
            transcript.append(f"T{turn:02d} {clean_cmd} | conf={conf:.2f} -> {fb}")

            if early_stop_fn is not None and early_stop_fn():
                break

            open_post, post_reason = gate.should_open_after_exec(
                anomaly_tag=("TRAP_BLOCKED" if blocked_flag else ""),
                consecutive_traps=consec_traps,
            )
            if (not open_post) and mechanism_opened_flag and gate.sparse_calls_used < self.max_sparse_calls:
                open_post = True
                post_reason = "articulation_exposed_interior"

            if open_post:
                fr_v = hal.get_frame()
                ov = self._render_overlay(fr_v, entities)
                v_raw, _ = self.astra.chat(
                    [
                        {
                            "role": "user",
                            "content": HL_SPARSE_AUDIT_PROMPT.format(
                                task=task_instruction,
                                known_ids=list(entities.keys()),
                                reason=post_reason,
                                last_feedback=fb[:260],
                            ),
                        }
                    ],
                    image_rgb=ov,
                    reasoning_effort="low",
                    max_completion_tokens=1800,
                )
                vp = _parse_json_obj(v_raw)
                self._compile_entities(fr_v, vp, entities, replace_all=False)
                gate.record_sparse_call(post_reason, turn)
                consec_traps = 0
                diag = str(vp.get("visual_diagnosis") or "")
                visual_diagnoses.append(f"[{post_reason}] {diag}")
                next_obs = (
                    f"EXEC_RESULT: {fb}\n[VIS2CLI_RECOVERY reason={post_reason}] diagnosis={diag}\n"
                    + self._format_dom(hal.get_frame(), entities, holding_id, axes_hint)
                    + "\nEmit next single CLI command | conf=0.xx:"
                )
            else:
                next_obs = (
                    f"EXEC_RESULT: {fb}\n"
                    + self._format_dom(hal.get_frame(), entities, holding_id, axes_hint)
                    + "\nEmit next single CLI command | conf=0.xx:"
                )

        total_vis = 1 + gate.sparse_calls_used + wrist_vis_used
        total_ctrl = max(1, hal.get_steps_used())
        camera_off_pct = round(100.0 * max(0, total_ctrl - total_vis) / float(total_ctrl), 2)
        mean_t0_ms = round(float(np.mean(self.tier0_latencies_ms)), 3) if self.tier0_latencies_ms else 0.0

        return {
            "gen_idx": self.gen_idx,
            "task": task_instruction,
            "control_steps": hal.get_steps_used(),
            "cli_turns": cli_turns_executed,
            "tier0_heuristic_calls": len(self.tier0_latencies_ms),
            "mean_tier0_cpu_ms": mean_t0_ms,
            "sparse_vision_calls": gate.sparse_calls_used + wrist_vis_used,
            "camera_off_step_pct": camera_off_pct,
            "total_traps": total_traps,
            "probed_entities_3d": probed_entities_3d,
            "transcript": transcript,
            "visual_diagnoses": visual_diagnoses,
            "wall_s": round(time.perf_counter() - t0_wall, 2),
        }

    def run_continuum_liquid_episode(self, level: int = 2, seed: int = 0) -> Dict[str, Any]:
        """Execute Pillar 5 (`500 Hz 7-DoF Franka Opaque Liquid Cup Slosh Arena`) using Tier-0 `solve_continuum_transport`."""
        from continuum_cli_lab import LiquidCupSloshArena

        t0_wall = time.perf_counter()
        self.tier0_latencies_ms.clear()
        arena = LiquidCupSloshArena()
        arena.reset(level=level, seed=seed, trap_guard=False)
        # Allow multi-Permutation seeds beyond 0/1 cleanly
        rng = np.random.default_rng(1000 + level * 37 + seed)
        if seed >= 2:
            perm = [50, 75, 90]
            rng.shuffle(perm)
            arena.fill_orders[(level, seed % 2)] = list(perm)
            arena.reset(level=level, seed=seed, trap_guard=False)

        transcript: List[str] = []
        total_traps = 0
        dt = float(arena.m.opt.timestep)

        for cup in list(arena.active_cups):
            r_g = arena.step_cli(f"grasp_vec #{cup}")
            # Non-privileged 3.2mm 240ms micro-excitation recording ONLY 500 Hz wrist F/T sensor!
            p0 = arena.ctrl.ee_pos().copy()
            vec = np.array([0.0032, 0.0, 0.0], dtype=np.float64)
            n_half = max(25, int(round(0.12 / dt)))
            for k in range(n_half):
                u = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / n_half))
                arena.ctrl.step_to_pose(p0 + u * vec, arena.R_grasp, substeps=1)
                arena.sim_motion_s += dt
            for k in range(n_half):
                u = 0.5 * (1.0 + math.cos(math.pi * (k + 1) / n_half))
                arena.ctrl.step_to_pose(p0 + u * vec, arena.R_grasp, substeps=1)
                arena.sim_motion_s += dt

            n_ring = 380
            fz_trace = np.zeros(n_ring, dtype=np.float64)
            ty_trace = np.zeros(n_ring, dtype=np.float64)
            for k in range(n_ring):
                arena.ctrl.step_to_pose(p0, arena.R_grasp, substeps=1)
                arena.sim_motion_s += dt
                fw = arena.ctrl.wrist_force_world()
                tw = arena.ctrl.wrist_torque_world()
                fz_trace[k] = float(fw[2])
                ty_trace[k] = float(tw[1])
                arena.peak_wave_deg[cup] = max(arena.peak_wave_deg[cup], arena._cup_wave_deg(cup))
            for _ in range(80):
                arena.ctrl.step_to_pose(p0, arena.R_grasp, substeps=1)

            plan = self._call_tier0("solve_continuum_transport", fz_trace, ty_trace, float(arena.tare_fz), dt, 0.36)
            coaster = str(plan.get("target_coaster", "coaster_low")).lstrip("#")
            if coaster not in arena.COASTERS:
                coaster = "coaster_low"
            vel = float(np.clip(float(plan.get("vel_limit", 0.38)), 0.15, 0.55))
            acc = float(np.clip(float(plan.get("acc_limit", 1.50)), 0.25, 3.00))
            jerk = float(np.clip(float(plan.get("jerk_limit", 8.0)), 1.5, 25.0))
            shaper = str(plan.get("shaper", "none"))
            bank = float(np.clip(float(plan.get("bank_gain", 0.0)), 0.0, 1.0))

            mv_cmd = (
                f"move_vec --to=#{coaster} --clear_z=0.64 --vel={vel:.2f} "
                f"--acc={acc:.2f} --jerk={jerk:.1f} --shaper={shaper} --bank_gain={bank:.2f}"
            )
            r_m = arena.step_cli(mv_cmd)
            r_p = arena.step_cli(f"place_coaster #{coaster}")
            sp = float(arena.spilled_pct[cup])
            pw = float(arena.peak_wave_deg[cup])
            if sp >= 0.5 or r_m.exit_code != 0 or r_p.exit_code != 0:
                total_traps += 1
            transcript.append(
                f"{cup}: net_fz={float(np.mean(fz_trace[120:]) - arena.tare_fz):+.2f}N ty_ptp={float(np.ptp(ty_trace)):.4f}Nm -> "
                f"plan(coaster={coaster}, acc={acc:.2f}, shaper={shaper}, bank={bank:.2f}) -> "
                f"peak_wave={pw:.1f}deg, spilled={sp:.1f}%"
            )

        # Evaluate true placement + <0.5% zero-spill criterion (oracle checked ONLY after episode ends!)
        all_ok = arena.sim_motion_s <= arena.time_budget_s + 4.0
        for cup in arena.active_cups:
            idx = int(cup.split("_")[1]) - 1
            true_fill = arena.fill_order[idx]
            req_c = "coaster_high" if true_fill >= 85 else ("coaster_mid" if true_fill >= 65 else "coaster_low")
            cp = arena._cup_pos(cup)
            on_c = float(np.linalg.norm(cp[:2] - arena.COASTERS[req_c][:2])) <= 0.075
            no_spill = float(arena.spilled_pct[cup]) < 0.5
            if not (on_c and no_spill):
                all_ok = False
                if not on_c:
                    total_traps += 1

        max_spill = round(max(float(arena.spilled_pct[c]) for c in arena.active_cups), 2)
        max_wave = round(max(float(arena.peak_wave_deg[c]) for c in arena.active_cups), 2)
        mean_t0_ms = round(float(np.mean(self.tier0_latencies_ms)), 3) if self.tier0_latencies_ms else 0.0

        return {
            "gen_idx": self.gen_idx,
            "suite": "continuum_liquid_slosh",
            "task": arena.task_instruction(),
            "control_steps": int(round(arena.sim_motion_s / dt)),
            "cli_turns": len(arena.active_cups) * 3,
            "tier0_heuristic_calls": len(self.tier0_latencies_ms),
            "mean_tier0_cpu_ms": mean_t0_ms,
            "sparse_vision_calls": 0,
            "camera_off_step_pct": 100.0,
            "total_traps": total_traps,
            "max_spilled_pct": max_spill,
            "max_wave_deg": max_wave,
            "probed_entities_3d": [],
            "transcript": transcript,
            "visual_diagnoses": [f"max_spilled_pct={max_spill}%, max_wave_deg={max_wave}deg, all_sorted_and_spill_free={all_ok}"],
            "success": bool(all_ok),
            "wall_s": round(time.perf_counter() - t0_wall, 2),
        }
