#!/usr/bin/env python3
"""hl_agent.py - 3-Speed WorldShell-HL Agent coupling `gpt-6.3-astra` with HL-Evolved Pure-Python Heuristics.

3-Speed Execution Hierarchy:
- Tier 0 (<1 ms CPU, 0 GPU, $0): Evolved pure-Python 3D point-cloud detectors & grasp/place planners (`gen_k.py`),
  verified by `ASTNonPrivilegedGuard` + `PhysicalRegressionGate`.
- Tier 1 (~300 ms pure-text `gpt-6.3-astra`, 0 runtime images): High-level closed-loop 1-step CLI orchestration
  (`grasp_vec`, `carry_vec`, `pull_vec`, `push_vec`, `turn_vec`, `done | conf=0.xx`).
- Tier 2 (Sparse `Vis2CLI` `gpt-6.3-astra` vision): `t=0` compilation + tool-side confidence/anomaly/pre-done audit!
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
from vis2cli_engine import DynamicCLIRuntime, VisionGatePolicy, parse_cli_and_confidence


HL_RUNTIME_SYSTEM_PROMPT = """You are an embodied robot operator controlling a real-sensor manipulator through `WorldShell-HL` (3-Speed Heuristic-Compiled Motion-Vector Shell).
You operate in pure-text CLI mode (`0` runtime images). Tier-0 pure-Python 3D geometric heuristics (`extract_3d_factors`, `solve_grasp_plan`, `solve_place_plan`) automatically handle point-cloud sub-anchor solving and trajectory synthesis when you invoke a CLI verb!

STRICT 1-COMMAND CLOSED-LOOP OUTPUT FORMAT (emit EXACTLY ONE raw CLI command followed by `| conf=0.xx`, NO prose, NO markdown):
  grasp_vec #black_bowl | conf=0.92
  pull_vec #bottom_drawer_handle --dir=(-1,0,0) --dist=0.18 | conf=0.88

AVAILABLE CLOSED-LOOP CLI VERBS:
1. `grasp_vec #<id>` : Phase-0 / wrist-calibrated 3D heuristic grasp & lift of `#<id>`.
2. `carry_vec --to=#<dest_id> [--offset=(dx,dy,dz)] [--release=true|false]` : Heuristic placement into/onto `#<dest_id>` (automatically releases by default!).
3. `pull_vec #<handle_id> --dir=(dx,dy,dz) --dist=<m> [--approach=front|top]` : Compliant impedance pull to open drawers/doors.
4. `push_vec #<id> --dir=(dx,dy,dz) --dist=<m> [--approach=front|top]` : Compliant contact press/slide/close for drawers, doors, buttons, or switches.
5. `turn_vec #<knob_id> --deg=<deg> [--approach=top|front]` : Grasp and turn stove knobs/dials.
6. `release_vec` | `park` | `done`

RULES:
- Emit ONE physical command per turn so you observe real sensor feedback (`holding`, `state`, `track_err`) before choosing the next step!
- For "put X in drawer/microwave/cabinet and close it": ALWAYS `pull_vec` the door/drawer handle open FIRST before `grasp_vec`, then `carry_vec --to=#<interior>`, then `push_vec` the handle/door shut!
- Emit low `conf=0.45..0.68` whenever uncertain about alignment or state so the tool opens 1 sparse visual audit frame BEFORE executing!
"""


HL_T0_VISION_PROMPT = """You see a robot manipulation workspace (`512x512` image).
Task instruction: "{task}"

Compile EVERY relevant movable object, container/surface, AND articulated mechanism (drawer handle, drawer interior, stove knob, stove burner, plate, basket, caddy compartment, mug, bowl, can, box) into JSON!
Rules:
- Concise snake_case IDs preserving distinct color/position qualifiers (e.g. "alphabet_soup", "tomato_sauce", "cream_cheese_box", "butter", "basket", "black_bowl", "bottom_drawer_handle", "bottom_drawer_interior", "top_drawer_handle", "stove_knob", "stove_burner", "moka_pot", "white_mug", "yellow_white_mug", "left_plate", "right_plate", "chocolate_pudding", "book", "caddy_back_compartment").
- "role": one of "object", "container", "handle", "button", "switch", "knob".
- "cli_class": one of "compact_solid", "rimmed_hollow", "handled_vessel", "deep_receptacle", "flat_support", "enclosed_cavity".
- Pixel coordinates `[x, y]` and tight `"bbox": [x1, y1, x2, y2]` MUST be in `[0, 512]` image pixel coordinates (`0`=left/top, `512`=right/bottom)!

Return JSON ONLY:
{{
  "entities": [
    {{"id": "black_bowl", "role": "object", "cli_class": "rimmed_hollow", "center": [256, 310], "bbox": [215, 275, 298, 345], "state": "on_table"}}
  ],
  "subgoal_hint": "concise ordered subgoals"
}}"""


HL_SPARSE_AUDIT_PROMPT = """You are the Vis2CLI Visual Auditor inspecting a `512x512` workspace frame.
Task instruction: "{task}"
Known entity IDs: {known_ids}
Trigger reason: "{reason}"
Last CLI action & physical telemetry: "{last_feedback}"
Overlay markers: yellow/green circles = current 3D World-DOM entities, cyan O_ee = actual robot gripper tip.

Inspect the actual physical state of EVERY required object, container, drawer, stove, mug, can, or box!
- ONLY set `"task_verified_complete": true` if EVERY requirement of "{task}" is visibly and completely satisfied!
- Re-localize any moved, missed, or newly exposed entities (such as an opened `bottom_drawer_interior`) with updated `[0, 512]` pixel `"center"` and `"bbox"`!

Return JSON ONLY:
{{
  "visual_diagnosis": "concise factual diagnosis of current physical state and why any previous action missed",
  "task_verified_complete": false,
  "discrepancies": ["exact remaining subgoals or physical errors"],
  "entities": [
    {{"id": "black_bowl", "role": "object", "cli_class": "rimmed_hollow", "center": [250, 310], "bbox": [210, 275, 290, 345], "state": "on_table"}}
  ]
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
    """3-Speed WorldShell-HL Agent parameterized by an evolved pure-Python heuristic module."""

    def __init__(
        self,
        astra: AstraClientPool,
        heuristic_code: str,
        gen_idx: int = 0,
        conf_threshold: float = 0.72,
        max_sparse_calls: int = 4,
        max_cli_turns: int = 16,
    ) -> None:
        self.astra = astra
        self.gen_idx = gen_idx
        self.heuristic_code = heuristic_code
        self.heuristics: ModuleType = load_heuristic_module_from_source(heuristic_code, f"ws_hl_gen{gen_idx}")
        self.conf_threshold = conf_threshold
        self.max_sparse_calls = max_sparse_calls
        self.max_cli_turns = max_cli_turns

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
    def _sample_wrist_cloud(frame: RobotSensorFrame, center_hint: np.ndarray, z_floor_hint: float) -> np.ndarray:
        if frame.wrist_depth is None or frame.wrist_deproject_fn is None:
            return np.zeros((0, 3), dtype=np.float64)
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
            return np.zeros((0, 3), dtype=np.float64)
        arr = np.asarray(raw_pts, dtype=np.float64)
        r_hint = np.linalg.norm(arr[:, :2] - center_hint[:2], axis=1)
        below_ee = arr[:, 2] < float(frame.ee_pos[2]) - 0.075
        bg_mask = below_ee & (r_hint >= 0.075) & (r_hint <= 0.165)
        z_bg = float(np.percentile(arr[bg_mask, 2], 25)) if int(np.sum(bg_mask)) >= 8 else float(z_floor_hint)
        elev_mask = below_ee & (r_hint <= 0.095) & (arr[:, 2] >= z_bg + 0.008)
        if int(np.sum(elev_mask)) < 6:
            return np.zeros((0, 3), dtype=np.float64)
        elev = arr[elev_mask]
        c_xy = np.median(elev[:, :2], axis=0)
        r_obj = float(np.clip(np.percentile(np.linalg.norm(elev[:, :2] - c_xy, axis=1), 96), 0.022, 0.088))
        r_c = np.linalg.norm(arr[:, :2] - c_xy, axis=1)
        # Keep full object footprint (including low-Z hollow interior floor!) + near-EE points (so extract_3d_factors must handle self-gripper masking!)
        near_ee = np.linalg.norm(arr - frame.ee_pos, axis=1) < 0.125
        obj_foot = (r_c <= r_obj * 1.04) & (arr[:, 2] >= z_bg - 0.003)
        keep = obj_foot | (near_ee & (r_c <= 0.095))
        return arr[keep] if int(np.sum(keep)) >= 12 else elev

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
            cloud = self._sample_bbox_cloud(frame, cx, cy, s_bb)
            if len(cloud) == 0:
                continue
            role = str(raw.get("role") or "object")
            fac = self.heuristics.extract_3d_factors(cloud, frame.ee_pos, frame.ee_rot, role)
            pos3 = np.asarray(fac["pos"], dtype=np.float64)
            prev = entities.get(eid) or {}
            ent_rec = {
                "id": eid,
                "role": role,
                "cli_class": str(raw.get("cli_class") or "compact_solid"),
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
                col = (80, 255, 110) if ent["role"] == "container" else (255, 230, 50)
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
            fac = ent.get("factors") or {}
            lines.append(
                f"  #{eid} [class={ent['cli_class']} role={ent['role']}] "
                f"pos=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) z=[{ent['z_bot']:+.3f},{ent['z_top']:+.3f}] "
                f"size=({ex[0]:.2f},{ex[1]:.2f},{ex[2]:.2f}) span_fit={fac.get('span_fit','direct')} "
                f"cav_drop={float(fac.get('cavity_drop_m',0.0)):.3f}m state={ent['state']}"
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
        gate = VisionGatePolicy(conf_threshold=self.conf_threshold, max_sparse_calls=self.max_sparse_calls)
        entities: Dict[str, Dict[str, Any]] = {}
        holding_id: Optional[str] = None
        consec_traps = 0
        total_traps = 0
        tier0_heuristic_calls = 0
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
        tier0_heuristic_calls += len(entities)

        # --- Phase 0: Non-Contact Wrist RGB-D Hover Probe processed by Tier-0 `extract_3d_factors`! ---
        task_toks = set(re.findall(r"[a-z0-9]+", task_instruction.lower()))
        probe_cands = []
        for eid, ent in entities.items():
            if ent["role"] == "object" and (set(eid.split("_")) & task_toks):
                probe_cands.append(eid)
        for eid in probe_cands[:2]:
            if hal.is_done_budget():
                break
            ent = entities[eid]
            ent["t0_pos"] = ent["pos"].copy()
            ent["t0_z_bot"] = float(ent["z_bot"])
            ent["t0_z_top"] = float(ent["z_top"])
            hover_p = np.array([ent["pos"][0], ent["pos"][1], max(ent["z_top"], ent["pos"][2]) + 0.145], dtype=np.float64)
            hal.step_cartesian(hover_p, hal.default_top_rot, gripper_close=False, max_substeps=42, vel_limit=0.28)
            fr_w = hal.get_frame()
            w_cloud = self._sample_wrist_cloud(fr_w, ent["t0_pos"], z_floor_hint=ent["t0_z_bot"])
            if len(w_cloud) >= 12:
                fac_w = self.heuristics.extract_3d_factors(w_cloud, fr_w.ee_pos, fr_w.ee_rot, ent["role"])
                tier0_heuristic_calls += 1
                ent["pos"] = np.asarray(fac_w["pos"], dtype=np.float64)
                ent["extent"] = np.asarray(fac_w["extent"], dtype=np.float64)
                ent["z_bot"] = float(fac_w["z_bot"])
                ent["z_top"] = float(fac_w["z_top"])
                ent["factors"] = fac_w
                for _fk, _fv in fac_w.items():
                    if _fk not in ("pos", "extent", "z_bot", "z_top"):
                        ent[_fk] = _fv
                probed_entities_3d.append(
                    {
                        "id": eid,
                        "cli_class": ent["cli_class"],
                        "raw_cloud_z_p10_p50_p95": [
                            round(float(np.percentile(w_cloud[:, 2], q)), 4) for q in (10, 50, 95)
                        ],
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
            first_ln = next((ln.strip().strip("`") for ln in reply_txt.splitlines() if ln.strip()), "done | conf=0.50")
            # Enforce 1-command closed-loop discipline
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
            fb = ""

            if verb == "grasp_vec":
                eid = self._resolve_id(pos_args[0] if pos_args else flags.get("target", ""), entities)
                if not eid:
                    trap_flag = True
                    fb = f"[TRAP_NO_ENTITY] unknown `{clean_cmd}`"
                else:
                    ent = entities[eid]
                    ent["requested_site"] = flags.get("site", "")
                    ref_pos = np.asarray(ent.get("t0_pos", ent["pos"]), dtype=np.float64)
                    ref_ztop = float(ent.get("t0_z_top", ent["z_top"]))
                    ref_zbot = float(ent.get("t0_z_bot", ent["z_bot"]))
                    # Refresh wrist 3D factors right above target before computing Tier-0 heuristic grasp plan!
                    hover_p = np.array([ent["pos"][0], ent["pos"][1], max(ref_ztop, ref_pos[2]) + 0.135], dtype=np.float64)
                    hal.step_cartesian(hover_p, hal.default_top_rot, gripper_close=False, max_substeps=42, vel_limit=0.26)
                    fr_g = hal.get_frame()
                    wc = self._sample_wrist_cloud(fr_g, ref_pos, z_floor_hint=ref_zbot)
                    if len(wc) >= 12:
                        fac_g = self.heuristics.extract_3d_factors(wc, fr_g.ee_pos, fr_g.ee_rot, ent["role"])
                        ent["pos"] = np.asarray(fac_g["pos"], dtype=np.float64)
                        ent["extent"] = np.asarray(fac_g["extent"], dtype=np.float64)
                        ent["z_bot"] = float(fac_g["z_bot"])
                        ent["z_top"] = float(fac_g["z_top"])
                        ent["factors"] = fac_g
                        for _fk, _fv in fac_g.items():
                            if _fk not in ("pos", "extent", "z_bot", "z_top"):
                                ent[_fk] = _fv

                    gp = self.heuristics.solve_grasp_plan(ent, fr_g.ee_pos, hal.default_top_rot)
                    tier0_heuristic_calls += 1
                    R_g = np.asarray(gp["rot_mat"], dtype=np.float64)
                    hal.actuate_gripper(close=False, steps=7, target_width=float(gp.get("pre_jaw_m", 0.075)))
                    hal.step_cartesian(np.asarray(gp["pre_pos"], dtype=np.float64), R_g, gripper_close=False, vel_limit=0.22)
                    grasp_p = np.asarray(gp["grasp_pos"], dtype=np.float64)
                    r_g = hal.step_cartesian(grasp_p, R_g, gripper_close=False, vel_limit=0.18)
                    gr = hal.actuate_gripper(close=True, steps=15)
                    hal.step_cartesian(np.asarray(gp["lift_pos"], dtype=np.float64), R_g, gripper_close=True, vel_limit=0.22)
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
                    pp = self.heuristics.solve_place_plan(
                        dest, held_ent, fr.ee_pos, fr.ee_rot, hal.default_top_rot, dest_cloud if len(dest_cloud) > 0 else None
                    )
                    tier0_heuristic_calls += 1
                    off = _parse_vec3(flags.get("offset"))
                    pre_p = np.asarray(pp["pre_pos"], dtype=np.float64) + off
                    drop_p = np.asarray(pp["drop_pos"], dtype=np.float64) + off
                    ap = str(pp.get("approach", "top")).lower()
                    R_p = _front_orientation(drop_p, fr.ee_pos, hal.default_top_rot) if ap == "front" else np.asarray(pp["rot_mat"], dtype=np.float64)
                    if ap == "top":
                        cur_up = np.array([fr.ee_pos[0], fr.ee_pos[1], max(fr.ee_pos[2] + 0.06, pre_p[2] - 0.03)], dtype=np.float64)
                        hal.step_cartesian(cur_up, R_p, gripper_close=True, vel_limit=0.22)
                    r1 = hal.step_cartesian(pre_p, R_p, gripper_close=True, vel_limit=0.22)
                    r2 = hal.step_cartesian(drop_p, R_p, gripper_close=True, vel_limit=0.17)
                    blocked_flag = bool(r1["blocked"] or r2["blocked"])
                    if flags.get("release", "true").lower() != "false":
                        hal.actuate_gripper(close=False, steps=10)
                        hal.step_cartesian(pre_p, R_p, gripper_close=False, vel_limit=0.22)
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
                    dvec = _parse_vec3(flags.get("dir"), (-1.0, 0.0, 0.0))
                    dvec = dvec / max(1e-6, float(np.linalg.norm(dvec)))
                    dist = float(flags.get("dist", 0.18))
                    R_h = _front_orientation(ent["pos"], fr.ee_pos, hal.default_top_rot)
                    fwd = R_h[:, 2]
                    hal.actuate_gripper(close=False, steps=6, target_width=0.065)
                    hal.step_cartesian(ent["pos"] - fwd * 0.10, R_h, gripper_close=False, vel_limit=0.22)
                    hal.step_cartesian(ent["pos"] + fwd * 0.015, R_h, gripper_close=False, vel_limit=0.16)
                    gr_h = hal.actuate_gripper(close=True, steps=12)
                    if not gr_h["holding"]:
                        hal.actuate_gripper(close=False, steps=5)
                        hal.step_cartesian(ent["pos"] + fwd * 0.035, R_h, gripper_close=False, max_substeps=20, vel_limit=0.14)
                        hal.actuate_gripper(close=True, steps=12)
                    start_ee = hal.get_frame().ee_pos.copy()
                    for k_seg in range(1, 5):
                        wp = start_ee + dvec * (dist * k_seg / 4.0)
                        hal.step_cartesian(wp, R_h, gripper_close=True, max_substeps=22, vel_limit=0.18)
                    moved = float(np.linalg.norm(hal.get_frame().ee_pos - start_ee))
                    hal.actuate_gripper(close=False, steps=8)
                    hal.step_cartesian(hal.get_frame().ee_pos + np.array([0.0, 0.0, 0.08]), R_h, gripper_close=False, vel_limit=0.22)
                    ent["pos"] = hal.get_frame().ee_pos.copy()
                    gate.mark_physical_action()
                    if moved < 0.035:
                        trap_flag = True
                        blocked_flag = True
                        fb = f"[TRAP_BLOCKED] pull #{hid} moved={moved:.3f}m/{dist:.2f}m"
                    else:
                        fb = f"OK pulled #{hid} moved={moved:.3f}m"

            elif verb == "push_vec":
                tid = self._resolve_id(pos_args[0] if pos_args else flags.get("target", ""), entities)
                if not tid:
                    trap_flag = True
                    fb = f"[TRAP_NO_TARGET] unknown `{clean_cmd}`"
                else:
                    ent = entities[tid]
                    dvec = _parse_vec3(flags.get("dir"), (0.0, 0.0, -1.0))
                    dvec = dvec / max(1e-6, float(np.linalg.norm(dvec)))
                    dist = float(flags.get("dist", 0.12))
                    R_p = hal.default_top_rot if abs(dvec[2]) > 0.6 else _front_orientation(ent["pos"], fr.ee_pos, hal.default_top_rot)
                    hal.actuate_gripper(close=True, steps=6)
                    hal.step_cartesian(ent["pos"] - dvec * 0.07 + np.array([0.0, 0.0, 0.02]), R_p, gripper_close=True, vel_limit=0.22)
                    start_p = hal.get_frame().ee_pos.copy()
                    r_p = hal.step_cartesian(ent["pos"] + dvec * dist, R_p, gripper_close=True, max_substeps=36, vel_limit=0.18)
                    moved = float(np.linalg.norm(hal.get_frame().ee_pos - start_p))
                    hal.step_cartesian(hal.get_frame().ee_pos + np.array([0.0, 0.0, 0.08]), R_p, gripper_close=True, vel_limit=0.22)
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
                    hal.step_cartesian(ent["pos"] + np.array([0.0, 0.0, 0.09]), R_k, gripper_close=False, vel_limit=0.22)
                    hal.step_cartesian(ent["pos"], R_k, gripper_close=False, vel_limit=0.16)
                    hal.actuate_gripper(close=True, steps=10)
                    R_t = rot_z(math.radians(deg)) @ R_k
                    r_t = hal.step_cartesian(ent["pos"], R_t, gripper_close=True, max_substeps=28, vel_limit=0.16)
                    hal.actuate_gripper(close=False, steps=8)
                    hal.step_cartesian(ent["pos"] + np.array([0.0, 0.0, 0.09]), R_k, gripper_close=False, vel_limit=0.22)
                    gate.mark_physical_action()
                    fb = f"OK turned #{kid} {deg:+.0f}deg err={r_t['track_err']*1000:.0f}mm"

            elif verb == "release_vec":
                hal.actuate_gripper(close=False, steps=10)
                hal.step_cartesian(fr.ee_pos + np.array([0.0, 0.0, 0.08]), fr.ee_rot, gripper_close=False, vel_limit=0.22)
                holding_id = None
                fb = "OK released"

            elif verb == "park":
                hal.step_cartesian(fr.ee_pos + np.array([0.0, 0.0, 0.14]), hal.default_top_rot, gripper_close=(holding_id is not None), vel_limit=0.24)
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

            open_post, post_reason = gate.should_open_after_exec(
                anomaly_tag=("TRAP_BLOCKED" if blocked_flag else ""),
                consecutive_traps=consec_traps,
            )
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

        return {
            "gen_idx": self.gen_idx,
            "task": task_instruction,
            "control_steps": hal.get_steps_used(),
            "tier0_heuristic_calls": tier0_heuristic_calls,
            "sparse_vision_calls": gate.sparse_calls_used,
            "total_traps": total_traps,
            "probed_entities_3d": probed_entities_3d,
            "transcript": transcript,
            "visual_diagnoses": visual_diagnoses,
            "wall_s": round(time.perf_counter() - t0_wall, 2),
        }
