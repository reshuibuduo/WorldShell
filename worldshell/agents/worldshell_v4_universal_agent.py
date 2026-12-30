#!/usr/bin/env python3
"""worldshell_v4_universal_agent.py - Unified WorldShell v4.1 (Vis2CLI + Confidence-Gated Local Qwen4 Vision)
for Tabletop + Articulated + Mobile Manipulation across LIBERO-Long, CALVIN, and RoboCasa365.

Zero privileged simulator state. Zero per-task scripts or hardcoded task branches.
Runs 100% locally against vLLM `Qwen/Qwen4-35B-A3B-FP8` ($0.00 external API cost):
- t=0: 1 local vision frame -> 3D RGB-D World-DOM compilation (objects, containers, handles, buttons, switches, knobs, fixtures).
- Routine execution (>=90-95% of physical steps): 0-image pure-text CLI (`<cmd> | conf=0.xx`).
- Tool-side `VisionGatePolicy`: opens 1 sparse annotated frame ONLY on low confidence (`conf < 0.72`),
  real tracking block (`[TRAP_BLOCKED]`), `2-TRAP`, or `pre_done_audit`; vision emits structured `cli_patch`
  reverse-mutating anchors, motion guardrails, affordances, active verbs, and aliases, then immediately evicts the image!
"""
import json
import math
import os
import re
import shlex
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import PIL.Image
import PIL.ImageDraw
from scipy.spatial.transform import Rotation

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from hal_base import BaseManipulatorHAL, RobotSensorFrame
from llm_clients import PureTextVLLMClient, strip_think_tags
from motion_math import rot_z
import openai
from vis2cli_engine import (
    DynamicCLIRuntime,
    Vis2CLIVisionBackend,
    VisionGatePolicy,
    parse_cli_and_confidence,
)


def _extract_universal_cli_line(raw_out: str, allowed_verbs: List[str]) -> str:
    cleaned = strip_think_tags(raw_out or "").strip()
    fence = re.search(r"```(?:bash|sh|text)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    vset = set(v.lower() for v in allowed_verbs) | {"status", "ls", "done", "exit", "quit", "cal_vision"}
    fallback = ""
    for ln in cleaned.splitlines():
        s = ln.strip().strip("`").strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("$ "):
            s = s[2:].strip()
        if not fallback:
            fallback = s
        first_tok = s.split()[0].lstrip("+$ ").lower() if s.split() else ""
        if first_tok in vset:
            return s
    return fallback or "done | conf=0.50"


def _resolve_vllm_model(base_url: str, requested_model: Optional[str]) -> str:
    try:
        cli = openai.OpenAI(base_url=base_url, api_key="EMPTY", timeout=10.0)
        models = cli.models.list().data
        if models:
            return str(models[0].id)
    except Exception:
        pass
    return requested_model or os.environ.get("CLI_LLM_MODEL", "Qwen/Qwen4-35B-A3B")


BASE_UNIVERSAL_VERBS = [
    "grasp_vec",
    "carry_vec",
    "pull_vec",
    "push_vec",
    "turn_vec",
    "move_vec",
    "release_vec",
    "park",
    "probe_contact",
    "cal_vision",
    "done",
]

UNIVERSAL_SYSTEM_PROMPT = """You are an embodied robot operator controlling a real-sensor manipulator strictly through `WorldShell v4.1` (`Vis2CLI` Universal Motion-Vector CLI).
You operate in pure-text CLI mode (`0` runtime vision tokens). The TOOL automatically opens 1 sparse local visual calibration frame whenever your confidence is low (`conf < 0.72`) OR physical telemetry flags an anomaly (`[TRAP_BLOCKED]`, `2-TRAP`, or pre-`done` audit), and reverse-patches the CLI anchors, motion guardrails, affordances, and aliases for you!

OUTPUT FORMAT (STRICT — emit EXACTLY ONE raw CLI command line followed by `| conf=0.xx`, NO prose, NO markdown, NO `{`):
  grasp_vec #mug --approach=top --vel=0.22 | conf=0.90

CONFIDENCE CALIBRATION RULE:
- Emit high `conf=0.82..0.96` when 3D coordinates are fresh and the subgoal is clear.
- Emit low `conf=0.35..0.65` whenever you are uncertain about handle/button/object alignment, door opening state, or whether a previous action succeeded — the TOOL will open 1 sparse local frame and reverse-patch the CLI BEFORE executing a risky blind move!

AVAILABLE UNIVERSAL VERBS:
1. grasp_vec #<id> [--approach=top|front|side] [--offset=(dx,dy,dz)] [--yaw=<deg|auto>] [--vel=0.22] | conf=0.xx
   Pick up a movable object. ALWAYS use `--approach=top` for freestanding objects on an open table/counter (cans, boxes, bowls, mugs, bottles, blocks); use `--approach=front` ONLY for objects inside an enclosed shelf/microwave/cabinet or vertical door handles.
2. carry_vec --to=#<dest_id> [--approach=top|front] [--offset=(dx,dy,dz)] [--clear_z=0.14] [--release=true|false] [--vel=0.22] | conf=0.xx
   Carry the currently held object to `#<dest_id>` (plate, basket, stove, open drawer, open microwave, caddy compartment, counter) and release.
   Use `--approach=front` when inserting an object horizontally into an enclosed appliance/shelf or a drawer under a cabinet overhang (e.g. open microwave, cabinet, oven, fridge, bottom/middle drawer).
   Use `--offset=(dx,dy,dz)` for relative placements (e.g. "to the right of the plate", "in the back compartment").
3. pull_vec #<handle_id> --dir=(dx,dy,dz) --dist=<m> [--approach=front|top] [--arc_deg=<deg>] [--release=true] [--vel=0.18] | conf=0.xx
   Grasp a handle/drawer/door/lid/rack and pull smoothly along world vector `--dir` for `--dist` metres (e.g. opening a drawer, cabinet door, microwave door, fridge, blender lid, or sliding door).
4. push_vec #<id> --dir=(dx,dy,dz) --dist=<m> [--approach=top|front] [--offset=(dx,dy,dz)] [--vel=0.18] | conf=0.xx
   Closed-gripper linear contact press, slide, or push: press buttons (`--dir=(0,0,-1) --dist=0.05`), flip switches/levers, slide blocks or sliding doors, or push open drawers/microwave/cabinet/fridge doors shut!
5. turn_vec #<knob_id> --deg=<deg> [--approach=top|front] [--vel=0.18] | conf=0.xx
   Grasp a stove knob, faucet lever, dial, or rotatable object and rotate wrist by `--deg` degrees (positive=CCW, negative=CW).
6. move_vec --vec=(dx,dy,dz) [--vel=0.20] | conf=0.xx
   Incremental Cartesian end-effector displacement while keeping current gripper state.
7. release_vec | conf=0.xx
   Open gripper immediately at current pose and retract slightly upward.
8. park | conf=0.xx
   Retract arm safely upward to clear camera view.
9. probe_contact #<id> | conf=0.xx
   Zero-vision 3D depth re-check of `#<id>` without moving.
10. nav_vec --to=#<fixture_id> | --delta=(dx,dy,dyaw_deg) | conf=0.xx
   (ONLY when mobile base is enabled in ACTIVE_VERBS) Drive mobile base closer to `#<fixture_id>` or by `(dx,dy,dyaw_deg)`.
11. done | conf=0.xx
   Call ONLY when EVERY subgoal of TASK is genuinely satisfied!

RULES:
- Check the 3D World-DOM coordinates carefully! Use world-frame signs from the entity positions (`x, y, z`) and robot `EE` position (`ee_pos`) to pick the right `--dir=(dx,dy,dz)` when pulling toward the robot vs pushing away/sideways/downward!
- For articulated tasks like "put X in drawer/microwave and close it": first ensure the drawer/door is open (`pull_vec` if closed), then `grasp_vec` -> `carry_vec` (use `--approach=front` when a drawer/appliance is covered by an upper shelf/cabinet overhang), then `push_vec` the door/drawer shut!
- For spatial relations ("to the right of #plate", "back compartment of #caddy"), compute `--offset` directly from the world axes shown in `WORLD_AXES_HINT`!
- Respect any `GUARDRAILS`, `SCENE_ALIASES`, `ACTIVE_VERBS`, and entity `constraints` patched by `Vis2CLI`!
"""


UNIVERSAL_T0_NORM1000_PROMPT = """You see a robot manipulation workspace (tabletop, articulated cabinet/drawer/microwave/stove/playtable, or kitchen).
Task instruction: "{task}"

Compile EVERY relevant movable object, container/surface, AND articulated mechanism (drawer handle, cabinet/microwave/fridge door handle, sliding door, button, toggle switch, stove knob, faucet, caddy compartment) needed for the task into JSON for a 3D CLI robot controller!
Rules:
- Concise snake_case IDs matching task nouns (e.g. "alphabet_soup", "tomato_sauce", "basket", "black_bowl", "bottom_drawer_handle", "bottom_drawer_interior", "microwave_door_handle", "microwave_interior", "stove_knob", "stove_burner", "moka_pot_1", "moka_pot_2", "white_mug", "left_plate", "red_block", "blue_block", "pink_block", "sliding_door_handle", "light_switch", "led_button", "drawer_handle").
- "role": one of "object" (movable item), "container" (plate/basket/stove/interior/sink/counter), "handle" (door/drawer/lid handle), "button" (pressable button), "switch" (toggle switch/lever), "knob" (rotatable stove knob/faucet/dial).
- Coordinates MUST be normalized in [0, 1000] (0=left/top, 1000=right/bottom).
- "center": [x, y] on the exact solid graspable or pressable point.
- "bbox": [x1, y1, x2, y2] tight bounding box in [0, 1000].
- "state": short observable state string (e.g. "closed", "open", "off", "on", "left", "right", "on_table", "in_drawer").

Return JSON ONLY:
{{
  "entities": [
    {{"id": "mug", "role": "object", "center": [500, 600], "bbox": [460, 550, 540, 650], "state": "on_table", "affordance": "top_grasp", "constraints": []}}
  ],
  "cli_patch": {{
    "guardrails": {{"vel_scale": 1.0, "clear_z_add": 0.0}},
    "entity_schema": {{}}
  }},
  "subgoal_hint": "concise ordered subgoals"
}}"""


UNIVERSAL_VIS2CLI_PATCH_NORM1000_PROMPT = """You are the Vis2CLI Visual Reverse-Compiler auditing a robot manipulation workspace.
Task instruction: "{task}"
Known entity IDs: {known_ids}
Trigger reason: "{reason}"
Last CLI action & telemetry: "{last_feedback}"
Overlay legend: yellow/green circles = current 3D World-DOM entities, red X_cmd = last commanded target, cyan O_ee = actual robot tip (orange line = tracking block error).

Inspect the image VERY CAREFULLY and reverse-patch the CLI so the blind pure-text controller closes the loop cleanly:
- Check the actual physical state of EVERY required object, door, drawer, button, switch, knob, and container!
- If a drawer/microwave/cabinet door is still open when the task says "close it" (or still closed when inserting an object), report that honestly in `discrepancies` and set `"task_verified_complete": false`.
- If an object slipped, missed its target container/plate/stove/drawer, or `X_cmd` missed a handle/knob/button, emit a corrective `rebind_anchor` offset in metres (e.g. `{{"mug": [0.02, -0.01, 0.0]}}`) and updated pixel `center`/`bbox` in `[0, 1000]`!
- If the arm got blocked or knocked something, patch `guardrails` (`vel_scale`, `clear_z_add`).
- ONLY set `"task_verified_complete": true` if EVERY requirement in the task instruction is visibly and completely satisfied!

Return JSON ONLY with coordinates normalized in [0, 1000] (0=left/top, 1000=right/bottom):
{{
  "visual_diagnosis": "concise factual diagnosis of current scene & any error",
  "task_verified_complete": false,
  "discrepancies": ["list any incomplete subgoals or misalignments"],
  "entities": [
    {{"id": "mug", "role": "object", "center": [480, 560], "bbox": [440, 520, 520, 600], "state": "on_table", "affordance": "top_grasp", "constraints": []}}
  ],
  "cli_patch": {{
    "rebind_anchor": {{}},
    "guardrails": {{}},
    "entity_schema": {{}},
    "verbs_enable": [],
    "verbs_disable": [],
    "define_alias": {{}}
  }}
}}"""


WRIST_VIS2CLI_NORM1000_PROMPT = """You are the WorldShell v5 Eye-in-Hand Local Vis2CLI Calibrator looking through the robot's close-up WRIST camera right before contact.
Task: "{task}"
Target entity to lock onto: "#{eid}" (role="{role}")
Red X_est (if visible) marks the current 3rd-person 3D estimate projected into this wrist view.

Locate the EXACT graspable / pressable center and tight bounding box of "#{eid}" in this close-up wrist image (coordinates normalized in [0, 1000], 0=left/top, 1000=right/bottom).
If "#{eid}" is not visible in this wrist view, return `"entities": []`.
Return JSON ONLY:
{{
  "entities": [
    {{"id": "{eid}", "center": [500, 500], "bbox": [430, 430, 570, 570]}}
  ]
}}"""


def _parse_flags_universal(tokens: List[str]) -> Tuple[List[str], Dict[str, str]]:
    pos = []
    flags = {}
    i = 0
    while i < len(tokens):
        t = tokens[i]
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
    cleaned = re.sub(r"[\(\)\[\]\s]", "", str(s))
    parts = [p for p in cleaned.split(",") if p]
    if len(parts) != 3:
        return np.array(default, dtype=np.float64)
    try:
        return np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)
    except Exception:
        return np.array(default, dtype=np.float64)


def _safe_float(val: Any, default: float) -> float:
    try:
        return float(val)
    except Exception:
        return float(default)


def _render_generic_overlay(
    frame: RobotSensorFrame,
    entities: Dict[str, Dict[str, Any]],
    last_cmd_pos: Optional[np.ndarray],
) -> np.ndarray:
    """Project current #DOM entities, red X_cmd, and cyan O_ee onto the single RGB frame (upscaled >=512px)."""
    rgb = frame.rgb
    H0, W0 = rgb.shape[:2]
    scale = 1.0
    if max(H0, W0) < 480:
        scale = 512.0 / float(max(H0, W0))
        img = PIL.Image.fromarray(rgb).resize((int(round(W0 * scale)), int(round(H0 * scale))), PIL.Image.BILINEAR)
    else:
        img = PIL.Image.fromarray(rgb.copy())

    draw = PIL.ImageDraw.Draw(img)
    for eid, ent in entities.items():
        pos = ent.get("pos")
        if pos is None:
            continue
        uv = frame.project_fn(np.asarray(pos, dtype=np.float64))
        if uv is None:
            continue
        u = int(round(uv[0] * scale))
        v = int(round(uv[1] * scale))
        role = ent.get("role", "object")
        col = (80, 255, 110) if role == "container" else ((255, 180, 40) if role in ("handle", "button", "switch", "knob") else (255, 255, 60))
        r = 7
        draw.ellipse((u - r, v - r, u + r, v + r), outline=col, width=2)
        draw.text((u + 8, max(2, v - 8)), f"#{eid}", fill=col)

    ee_uv = frame.project_fn(frame.ee_pos)
    cmd_uv = frame.project_fn(last_cmd_pos) if last_cmd_pos is not None else None
    if ee_uv is not None:
        eu, ev = int(round(ee_uv[0] * scale)), int(round(ee_uv[1] * scale))
        draw.ellipse((eu - 8, ev - 8, eu + 8, ev + 8), outline=(0, 240, 255), width=3)
        draw.text((eu + 9, ev + 2), "O_ee", fill=(0, 240, 255))
    if cmd_uv is not None:
        cu, cv = int(round(cmd_uv[0] * scale)), int(round(cmd_uv[1] * scale))
        draw.line((cu - 7, cv - 7, cu + 7, cv + 7), fill=(255, 50, 50), width=3)
        draw.line((cu - 7, cv + 7, cu + 7, cv - 7), fill=(255, 50, 50), width=3)
        draw.text((cu + 9, max(2, cv - 12)), "X_cmd", fill=(255, 70, 70))
        if ee_uv is not None:
            eu, ev = int(round(ee_uv[0] * scale)), int(round(ee_uv[1] * scale))
            if math.hypot(cu - eu, cv - ev) > 12:
                draw.line((eu, ev, cu, cv), fill=(255, 140, 0), width=2)

    return np.asarray(img, dtype=np.uint8)


def _orientation_for_approach(
    approach: str,
    target_pos: np.ndarray,
    ee_pos: np.ndarray,
    default_top_rot: np.ndarray,
    yaw_rad: float = 0.0,
    entity_role: str = "object",
) -> np.ndarray:
    """Compute a kinematically safe 3x3 world rotation matrix for top / front / side gripper approaches."""
    ap = (approach or "top").strip().lower()
    if ap == "top":
        return rot_z(yaw_rad) @ default_top_rot
    # For freestanding tabletop objects, 'side' grasp rotates parallel jaws 90 deg around Z from top-down,
    # avoiding unnecessary ~165-deg horizontal forearm pitch into the table surface.
    if ap == "side" and entity_role == "object":
        return rot_z(yaw_rad + math.pi * 0.5) @ default_top_rot

    # Horizontal approach vector from robot/EE toward target in XY plane
    dxy = np.array([target_pos[0] - ee_pos[0], target_pos[1] - ee_pos[1], 0.0], dtype=np.float64)
    n = float(np.linalg.norm(dxy))
    if n < 0.04:
        fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        fwd = dxy / n
    if ap == "side":
        fwd = np.array([-fwd[1], fwd[0], 0.0], dtype=np.float64)

    # Pitch 20 deg downward from horizontal (~70 deg from top-down) so fingertips clear shelves/table cleanly
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    pitch_down = math.radians(20.0)
    z_axis = math.cos(pitch_down) * fwd - math.sin(pitch_down) * up
    z_axis = z_axis / float(np.linalg.norm(z_axis))

    y_base = np.cross(up, fwd)
    yn = float(np.linalg.norm(y_base))
    y_base = y_base / yn if yn > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

    # Evaluate both 180-deg wrist-roll candidates and pick the closest geodesic rotation to default_top_rot
    # (prevents 165-deg upside-down wrist twist into Franka joint-6/7 limits on every robot frame).
    best_R = default_top_rot
    best_ang = 1e9
    for sgn in (-1.0, 1.0):
        y_ax = sgn * y_base
        x_ax = np.cross(y_ax, z_axis)
        xn = float(np.linalg.norm(x_ax))
        if xn < 1e-6:
            continue
        x_ax = x_ax / xn
        y_ax = np.cross(z_axis, x_ax)
        R_cand = np.column_stack([x_ax, y_ax, z_axis])
        ang = float(np.linalg.norm(Rotation.from_matrix(R_cand @ default_top_rot.T).as_rotvec()))
        if ang < best_ang:
            best_ang = ang
            best_R = R_cand

    if abs(yaw_rad) > 1e-4:
        # Roll around approach axis
        best_R = best_R @ Rotation.from_rotvec(np.array([0.0, 0.0, yaw_rad])).as_matrix()
    return best_R


class WorldShellV4UniversalAgent:
    """Unified WorldShell v4.1 Agent operating purely via BaseManipulatorHAL + local vLLM Qwen4."""

    def __init__(
        self,
        vllm_base_url: str = "http://127.0.0.1:8001/v1",
        vllm_model: Optional[str] = None,
        conf_threshold: float = 0.72,
        max_sparse_calls: int = 5,
        max_cli_turns: int = 24,
    ) -> None:
        self.vllm_base_url = vllm_base_url
        self.vllm_model = _resolve_vllm_model(vllm_base_url, vllm_model)
        self.conf_threshold = float(conf_threshold)
        self.max_sparse_calls = int(max_sparse_calls)
        self.max_cli_turns = int(max_cli_turns)

        self.vision = Vis2CLIVisionBackend(
            backend="qwen4_local",
            vllm_base_url=vllm_base_url,
            vllm_model=self.vllm_model,
        )

    def _compute_world_axes_hint(self, frame: RobotSensorFrame) -> str:
        """Compute pure camera-derived right/forward world axes hint so the pure-text LLM knows what 'right/back' means!"""
        H, W = frame.depth.shape[:2]
        # Sample left/right & near/far pixels via deproject_patch (strictly non-privileged camera geometry!)
        p_l, _, _ = frame.deproject_patch(W * 0.30, H * 0.55, radius_px=6)
        p_r, _, _ = frame.deproject_patch(W * 0.70, H * 0.55, radius_px=6)
        p_near, _, _ = frame.deproject_patch(W * 0.50, H * 0.72, radius_px=6)
        p_far, _, _ = frame.deproject_patch(W * 0.50, H * 0.35, radius_px=6)
        parts = []
        if p_l is not None and p_r is not None:
            vr = p_r - p_l
            nr = float(np.linalg.norm(vr[:2]))
            if nr > 1e-3:
                parts.append(f"camera_right_xy=({vr[0]/nr:+.2f},{vr[1]/nr:+.2f})")
        if p_near is not None and p_far is not None:
            vf = p_far - p_near
            nf = float(np.linalg.norm(vf[:2]))
            if nf > 1e-3:
                parts.append(f"camera_away_xy=({vf[0]/nf:+.2f},{vf[1]/nf:+.2f})")
        parts.append("up=+Z")
        return " | ".join(parts)

    def _compile_dom_from_vision(
        self,
        frame: RobotSensorFrame,
        parsed: Dict[str, Any],
        entities: Dict[str, Dict[str, Any]],
        cli_rt: DynamicCLIRuntime,
        replace_all: bool = False,
    ) -> int:
        if replace_all:
            entities.clear()
        H, W = frame.depth.shape[:2]
        updated = 0
        for raw in (parsed.get("entities") or []):
            if not isinstance(raw, dict):
                continue
            eid = str(raw.get("id") or "").strip().lower().lstrip("#")
            eid = re.sub(r"[^a-z0-9_]+", "_", eid).strip("_")
            if not eid:
                continue
            center = raw.get("center")
            bbox = raw.get("bbox")
            if not isinstance(center, list) or len(center) != 2:
                continue
            # Vis2CLIVisionBackend already rescaled [0..1000] to the image dims passed to it;
            # map proportionally to raw depth (W, H)
            cx = float(center[0])
            cy = float(center[1])
            # If vision image was upscaled from raw depth, scale coords back to depth resolution
            vis_w = float(raw.get("_img_w", W))
            vis_h = float(raw.get("_img_h", H))
            if vis_w > 0 and vis_h > 0:
                cx = cx * (W / vis_w)
                cy = cy * (H / vis_h)
            scaled_bbox = None
            if isinstance(bbox, list) and len(bbox) == 4:
                scaled_bbox = [
                    float(bbox[0]) * (W / vis_w),
                    float(bbox[1]) * (H / vis_h),
                    float(bbox[2]) * (W / vis_w),
                    float(bbox[3]) * (H / vis_h),
                ]
            pos3, ext3, meta = frame.deproject_patch(cx, cy, bbox=scaled_bbox)
            if pos3 is None:
                continue
            # Compute pure non-privileged horizontal camera viewing-ray unit vector at (cx, cy) via deproject_fn
            ray_xy = np.zeros(2, dtype=np.float64)
            iu = max(0, min(W - 1, int(round(cx))))
            iv = max(0, min(H - 1, int(round(cy))))
            z_c = float(frame.depth[iv, iu])
            if np.isfinite(z_c) and 0.05 < z_c < 5.5:
                p_a = frame.deproject_fn(iu, iv, z_c)
                p_b = frame.deproject_fn(iu, iv, z_c + 0.10)
                if p_a is not None and p_b is not None:
                    d_xy = p_b[:2] - p_a[:2]
                    dn_xy = float(np.linalg.norm(d_xy))
                    if dn_xy > 1e-4:
                        ray_xy = d_xy / dn_xy
            role_str = str(raw.get("role") or "object")
            ext_arr = ext3 if ext3 is not None else np.array([0.05, 0.05, 0.05])
            # Debias oblique front-wall pixel dominance on deep hollow containers (basket/bowl/drawer/sink)
            if role_str == "container" and scaled_bbox is not None and ext_arr[2] > 0.05 and float(np.linalg.norm(ray_xy)) > 0.5:
                pos3 = pos3.copy()
                pos3[:2] = pos3[:2] + 0.025 * ray_xy
            entities[eid] = {
                "id": eid,
                "role": role_str,
                "pos": pos3,
                "extent": ext_arr,
                "state": str(raw.get("state") or "unknown"),
                "affordance": str(raw.get("affordance") or ""),
                "constraints": list(raw.get("constraints") or []),
                "z_top": float(meta.get("z_top", pos3[2] + 0.02)),
                "z_bot": float(meta.get("z_bot", pos3[2] - 0.02)),
                "yaw_deg": float(meta.get("yaw_deg", 0.0)),
                "normal": meta.get("normal", [0.0, 0.0, 1.0]),
                "ray_xy": ray_xy.tolist(),
                "px": [cx, cy],
                "bbox": scaled_bbox,
            }
            updated += 1
        if isinstance(parsed, dict):
            cli_rt.apply_vis2cli_patch(parsed, list(entities.keys()))
        return updated

    def _format_dom_summary(
        self,
        frame: RobotSensorFrame,
        entities: Dict[str, Dict[str, Any]],
        cli_rt: DynamicCLIRuntime,
        holding_id: Optional[str],
        axes_hint: str,
    ) -> str:
        lines = [
            f"ROBOT_EE: ({frame.ee_pos[0]:+.3f}, {frame.ee_pos[1]:+.3f}, {frame.ee_pos[2]:+.3f}) | gripper_open={frame.gripper_open:.2f} | holding={holding_id or 'none'}",
            f"WORLD_AXES_HINT: {axes_hint}",
        ]
        if frame.base_pos is not None:
            lines.append(f"MOBILE_BASE: ({frame.base_pos[0]:+.3f}, {frame.base_pos[1]:+.3f}) yaw={math.degrees(frame.base_yaw):+.1f}deg")
        lines.append("WORLD_DOM:")
        for eid, ent in entities.items():
            p = ent["pos"] + cli_rt.get_anchor_offset(eid)
            ex = ent["extent"]
            vtags = cli_rt.format_entity_tags(eid)
            vtag_s = f" | {vtags}" if vtags else ""
            lines.append(
                f"  #{eid} [{ent['role']}] pos=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) "
                f"z=[{ent['z_bot']:+.3f},{ent['z_top']:+.3f}] size=({ex[0]:.2f},{ex[1]:.2f},{ex[2]:.2f}) "
                f"state={ent['state']} yaw={ent['yaw_deg']:+.0f}deg{vtag_s}"
            )
        rt_block = cli_rt.format_cli_surface_header()
        if rt_block:
            lines.append(rt_block)
        return "\n".join(lines)

    def _resolve_entity(self, raw_id: str, entities: Dict[str, Dict[str, Any]]) -> Optional[str]:
        if not raw_id:
            return None
        key = raw_id.strip().lower().lstrip("#")
        if key in entities:
            return key
        # Fuzzy substring match fallback
        for k in entities:
            if key in k or k in key:
                return k
        return None

    def _run_sparse_vis2cli(
        self,
        hal: BaseManipulatorHAL,
        task_instruction: str,
        entities: Dict[str, Dict[str, Any]],
        cli_rt: DynamicCLIRuntime,
        gate: VisionGatePolicy,
        reason: str,
        last_feedback: str,
        last_cmd_pos: Optional[np.ndarray],
        turn_idx: int,
    ) -> Dict[str, Any]:
        fr = hal.get_frame()
        overlay = _render_generic_overlay(fr, entities, last_cmd_pos)
        oh, ow = overlay.shape[:2]
        prompt = UNIVERSAL_VIS2CLI_PATCH_NORM1000_PROMPT.format(
            task=task_instruction,
            known_ids=list(entities.keys()),
            reason=reason,
            last_feedback=last_feedback[:300],
        )
        res = self.vision.sparse_vis2cli(
            image_rgb=overlay,
            prompt_px=prompt,
            prompt_norm1000=prompt,
        )
        parsed = res.get("parsed") or {}
        # Tag image dimensions for coordinate mapping back to raw depth
        for e in (parsed.get("entities") or []):
            if isinstance(e, dict):
                e["_img_w"] = ow
                e["_img_h"] = oh
        self._compile_dom_from_vision(fr, parsed, entities, cli_rt, replace_all=False)
        gate.record_sparse_call(reason, turn_idx)
        return {
            "diagnosis": str(parsed.get("visual_diagnosis") or ""),
            "task_verified_complete": bool(parsed.get("task_verified_complete", False)),
            "discrepancies": list(parsed.get("discrepancies") or []),
            "patch_applied": bool(parsed.get("cli_patch")),
            "ms": float(res.get("latency_ms", 0.0)),
        }

    def _wrist_align_target(
        self,
        hal: BaseManipulatorHAL,
        task_instruction: str,
        ent: Dict[str, Any],
        tgt: np.ndarray,
        use_top_traj: bool,
        model_conf: float,
        consec_traps: int,
        wrist_vis_used: int,
        max_wrist_vis: int = 2,
    ) -> Tuple[np.ndarray, int, int]:
        """WorldShell v5 Eye-in-Hand refinement at pre-contact standoff:
        Stage A (0ms): 3D wrist depth foreground locking (eliminates 45-deg 3rd-person parallax).
        Stage B (gated local Qwen4 wrist Vis2CLI): close-up visual handle/object re-centering.
        Returns (refined_tgt, used_3d_hit (0/1), used_vis_call (0/1)).
        """
        fr_w = hal.get_frame()
        if fr_w.wrist_depth is None or fr_w.wrist_deproject_fn is None:
            return tgt, 0, 0

        refined = tgt.copy()
        hit_3d = 0
        used_vis = 0

        # Stage A: zero-VLM 3D wrist foreground point-cloud lock
        fg = fr_w.deproject_wrist_foreground(refined, radius_m=0.085, is_top=use_top_traj)
        if fg is not None and not fg.get("ambiguous", False):
            fg_pos = np.asarray(fg["pos"], dtype=np.float64)
            if use_top_traj and float(np.linalg.norm(fg_pos[:2] - refined[:2])) <= 0.068:
                refined[0] = fg_pos[0]
                refined[1] = fg_pos[1]
                ent["z_top"] = float(fg["z_top"])
                ent["z_bot"] = float(fg["z_bot"])
                if float(fg.get("spread_m", 0.0)) > 0.032:
                    ent["yaw_deg"] = float(fg.get("yaw_deg", ent.get("yaw_deg", 0.0)))
                hit_3d = 1
            elif (not use_top_traj) and float(np.linalg.norm(fg_pos - refined)) <= 0.075:
                refined = 0.25 * refined + 0.75 * fg_pos
                hit_3d = 1

        # Stage B: close-up local Qwen4 wrist Vis2CLI on articulated mechanisms, retries, low confidence, or clutter
        need_vis = (
            ent.get("role") in ("handle", "button", "switch", "knob")
            or consec_traps >= 1
            or model_conf < 0.78
            or (fg is not None and fg.get("ambiguous", False))
        )
        if need_vis and wrist_vis_used < max_wrist_vis and fr_w.wrist_rgb is not None:
            try:
                Hw, Ww = fr_w.wrist_depth.shape[:2]
                w_img = PIL.Image.fromarray(fr_w.wrist_rgb).resize((512, 512), PIL.Image.BILINEAR)
                if fr_w.wrist_project_fn is not None:
                    uv_est = fr_w.wrist_project_fn(refined)
                    if uv_est is not None:
                        su = int(round(uv_est[0] * (512.0 / max(1, Ww))))
                        sv = int(round(uv_est[1] * (512.0 / max(1, Hw))))
                        dr = PIL.ImageDraw.Draw(w_img)
                        dr.line((su - 8, sv - 8, su + 8, sv + 8), fill=(255, 55, 55), width=3)
                        dr.line((su - 8, sv + 8, su + 8, sv - 8), fill=(255, 55, 55), width=3)
                        dr.text((min(450, su + 10), max(4, sv - 10)), "X_est", fill=(255, 70, 70))
                w_prompt = WRIST_VIS2CLI_NORM1000_PROMPT.format(
                    task=task_instruction[:160],
                    eid=ent["id"],
                    role=ent.get("role", "object"),
                )
                w_res = self.vision._call_qwen4_vision(
                    np.asarray(w_img, dtype=np.uint8), w_prompt, max_tokens=256
                )
                used_vis = 1
                w_ents = (w_res.get("parsed") or {}).get("entities") or []
                if w_ents and isinstance(w_ents[0], dict):
                    wc = w_ents[0].get("center")
                    wb = w_ents[0].get("bbox")
                    if isinstance(wc, list) and len(wc) == 2:
                        cx_w = float(wc[0]) * (Ww / 512.0)
                        cy_w = float(wc[1]) * (Hw / 512.0)
                        bb_w = None
                        if isinstance(wb, list) and len(wb) == 4:
                            bb_w = [
                                float(wb[0]) * (Ww / 512.0),
                                float(wb[1]) * (Hw / 512.0),
                                float(wb[2]) * (Ww / 512.0),
                                float(wb[3]) * (Hw / 512.0),
                            ]
                        pw3, _, wmeta = fr_w.deproject_wrist_patch(cx_w, cy_w, bbox=bb_w)
                        if pw3 is not None and float(np.linalg.norm(pw3 - tgt)) <= 0.115:
                            refined = pw3
                            ent["pos"] = pw3.copy()
                            if "z_top" in wmeta and use_top_traj:
                                ent["z_top"] = float(wmeta["z_top"])
                                ent["z_bot"] = min(float(ent.get("z_bot", pw3[2] - 0.02)), float(wmeta["z_bot"]))
            except Exception:
                pass

        return refined, hit_3d, used_vis

    def _execute_compliant_articulation(
        self,
        hal: BaseManipulatorHAL,
        cur_R: np.ndarray,
        dvec: np.ndarray,
        dist: float,
        arc_deg: float,
        gripper_close: bool,
        vel_cmd: float,
    ) -> Dict[str, Any]:
        """WorldShell v5 Compliant Impedance Articulation Kernel (zero privileged joint/hinge knowledge).

        Passively tracks natural hinged-door tangent deflection via proprioceptive displacement feedback,
        and actively probes left/right/down/up/orthogonal escape tangents whenever linear motion jams.
        """
        engage_ee = hal.get_frame().ee_pos.copy()
        cur_dir = dvec / max(1e-6, float(np.linalg.norm(dvec)))
        R_work = cur_R.copy()
        n_seg = 6
        step_len = max(0.022, float(dist) / float(n_seg))
        probes_used = 0
        arc_adaptations = 0
        last_err = 0.0

        def _norm3(v: np.ndarray) -> np.ndarray:
            n = float(np.linalg.norm(v))
            return v / n if n > 1e-6 else cur_dir

        for _ in range(n_seg):
            if hal.is_done_budget():
                break
            seg_ee = hal.get_frame().ee_pos.copy()
            if abs(arc_deg) > 1.0:
                da = math.radians(arc_deg / float(n_seg))
                cur_dir = _norm3(rot_z(da) @ cur_dir)
                R_work = rot_z(da) @ R_work

            wp = seg_ee + cur_dir * step_len
            r_seg = hal.step_cartesian(
                wp, R_work, gripper_close=gripper_close, max_substeps=22, vel_limit=vel_cmd * 0.78
            )
            last_err = float(r_seg["track_err"])
            new_ee = hal.get_frame().ee_pos.copy()
            actual_vec = new_ee - seg_ee
            moved = float(np.linalg.norm(actual_vec))

            if moved >= 0.36 * step_len:
                # Passive compliant tangent tracking along curved door hinge or angled drawer rail
                obs_dir = actual_vec / moved
                if float(np.linalg.norm(cur_dir[:2])) > 0.25 and float(np.linalg.norm(obs_dir[:2])) > 0.25:
                    c2 = cur_dir[:2] / float(np.linalg.norm(cur_dir[:2]))
                    o2 = obs_dir[:2] / float(np.linalg.norm(obs_dir[:2]))
                    dyaw = math.atan2(float(c2[0] * o2[1] - c2[1] * o2[0]), float(np.clip(np.dot(c2, o2), -1.0, 1.0)))
                    dyaw_c = float(np.clip(dyaw, -0.38, 0.38))
                    if abs(dyaw_c) > math.radians(6.0):
                        arc_adaptations += 1
                    R_work = rot_z(0.60 * dyaw_c) @ R_work
                cur_dir = _norm3(0.45 * cur_dir + 0.55 * obs_dir)
            elif probes_used < 2:
                # Jammed against hinge/rail constraint: probe compliant escape tangents
                probes_used += 1
                candidates = [
                    _norm3(rot_z(math.radians(38.0)) @ cur_dir),
                    _norm3(rot_z(math.radians(-38.0)) @ cur_dir),
                    _norm3(0.75 * cur_dir + np.array([0.0, 0.0, -0.65])),
                    _norm3(0.75 * cur_dir + np.array([0.0, 0.0, 0.65])),
                    _norm3(rot_z(math.radians(85.0)) @ cur_dir),
                    _norm3(rot_z(math.radians(-85.0)) @ cur_dir),
                ]
                best_move = 0.0
                best_dir = cur_dir
                for cand in candidates:
                    if hal.is_done_budget():
                        break
                    b_ee = hal.get_frame().ee_pos.copy()
                    hal.step_cartesian(
                        b_ee + cand * 0.038, R_work, gripper_close=gripper_close, max_substeps=9, vel_limit=vel_cmd * 0.75
                    )
                    p_ee = hal.get_frame().ee_pos.copy()
                    pmv = float(np.linalg.norm(p_ee - b_ee))
                    if pmv > best_move:
                        best_move = pmv
                        best_dir = (p_ee - b_ee) / pmv if pmv > 1e-4 else cand
                    if pmv >= 0.015:
                        break
                if best_move >= 0.008:
                    if float(np.linalg.norm(cur_dir[:2])) > 0.25 and float(np.linalg.norm(best_dir[:2])) > 0.25:
                        c2 = cur_dir[:2] / float(np.linalg.norm(cur_dir[:2]))
                        o2 = best_dir[:2] / float(np.linalg.norm(best_dir[:2]))
                        dyaw = float(np.clip(math.atan2(float(c2[0] * o2[1] - c2[1] * o2[0]), float(np.clip(np.dot(c2, o2), -1.0, 1.0))), -0.55, 0.55))
                        R_work = rot_z(0.65 * dyaw) @ R_work
                    cur_dir = _norm3(best_dir)
                    arc_adaptations += 1

        final_ee = hal.get_frame().ee_pos.copy()
        total_disp = float(np.linalg.norm(final_ee - engage_ee))
        return {
            "total_disp": total_disp,
            "final_pos": final_ee,
            "final_R": R_work,
            "track_err": last_err,
            "arc_adaptations": arc_adaptations,
            "blocked": bool(total_disp < max(0.030, 0.26 * float(dist))),
        }

    def run_episode(
        self,
        hal: BaseManipulatorHAL,
        task_instruction: str,
        early_stop_fn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run one complete episode/subtask strictly through WorldShell v4.1 (`Vis2CLI` + confidence gate)."""
        t0_wall = time.perf_counter()
        verbs = list(BASE_UNIVERSAL_VERBS)
        if hal.has_mobile_base:
            verbs.insert(-1, "nav_vec")

        cli_rt = DynamicCLIRuntime(base_verbs=verbs)
        gate = VisionGatePolicy(
            conf_threshold=self.conf_threshold,
            max_sparse_calls=self.max_sparse_calls,
            min_conf_cooldown_turns=1,
        )
        entities: Dict[str, Dict[str, Any]] = {}
        holding_id: Optional[str] = None
        last_cmd_pos: Optional[np.ndarray] = None
        last_feedback = "INIT"
        consec_traps = 0
        total_traps = 0
        cli_patches_applied = 0
        pure_text_turns = 0
        total_turns = 0
        wrist_align_3d_hits = 0
        wrist_vis2cli_calls = 0
        compliant_arc_adaptations = 0
        ttft_list: List[float] = []
        transcript: List[str] = []

        # --- t=0 Compilation (1 local Qwen4 Vision call, $0.00 cost) ---
        fr0 = hal.get_frame()
        axes_hint = self._compute_world_axes_hint(fr0)
        # Upscale small images (e.g. CALVIN 200x200) cleanly to 512px for Qwen4 Vision clarity
        h0, w0 = fr0.rgb.shape[:2]
        if max(h0, w0) < 480:
            sc = 512.0 / float(max(h0, w0))
            vis_rgb0 = np.asarray(
                PIL.Image.fromarray(fr0.rgb).resize((int(round(w0 * sc)), int(round(h0 * sc))), PIL.Image.BILINEAR),
                dtype=np.uint8,
            )
        else:
            vis_rgb0 = fr0.rgb
        vh0, vw0 = vis_rgb0.shape[:2]

        prompt0 = UNIVERSAL_T0_NORM1000_PROMPT.format(task=task_instruction)
        t0_res = self.vision.compile_t0(
            image_rgb=vis_rgb0,
            prompt_px=prompt0,
            prompt_norm1000=prompt0,
        )
        parsed0 = t0_res.get("parsed") or {}
        for e in (parsed0.get("entities") or []):
            if isinstance(e, dict):
                e["_img_w"] = vw0
                e["_img_h"] = vh0
        n_ent = self._compile_dom_from_vision(fr0, parsed0, entities, cli_rt, replace_all=True)
        gate.calls_t0 = 1
        subgoal_hint = str(parsed0.get("subgoal_hint") or "")

        # Initialize fresh pure-text LLM history (0 runtime images!)
        llm = PureTextVLLMClient(
            system_prompt=UNIVERSAL_SYSTEM_PROMPT,
            base_url=self.vllm_base_url,
            model=self.vllm_model,
            max_tokens=160,
        )
        init_msg = (
            f"TASK: {task_instruction}\n"
            f"SUBGOAL_HINT: {subgoal_hint}\n"
            + self._format_dom_summary(fr0, entities, cli_rt, holding_id, axes_hint)
            + "\nEmit your first CLI command followed by `| conf=0.xx`."
        )
        next_user_msg = init_msg

        for turn in range(self.max_cli_turns):
            if hal.is_done_budget():
                break
            if early_stop_fn is not None and early_stop_fn():
                break

            # Trim only long histories (>16 messages) so multi-stage progress memory is never lost
            if len(llm.messages) > 16:
                llm.trim_history(keep_tail=6)

            dec = llm.step_cli(next_user_msg)
            ttft_list.append(float(dec.ttft_ms))
            first_line = _extract_universal_cli_line(dec.raw_output, verbs)
            clean_cmd, model_conf, _ = parse_cli_and_confidence(first_line, default_conf=0.80)
            clean_cmd = cli_rt.expand_alias(clean_cmd)
            if llm.messages and llm.messages[-1].get("role") == "assistant":
                llm.messages[-1]["content"] = f"{clean_cmd} | conf={model_conf:.2f}"
            gate.record_conf(model_conf)

            try:
                toks = shlex.split(clean_cmd)
            except Exception:
                toks = clean_cmd.split()
            verb = toks[0].lower() if toks else "status"
            pos_args, flags = _parse_flags_universal(toks[1:]) if len(toks) > 1 else ([], {})

            # --- Tool-side pre-execution VisionGatePolicy check ---
            open_pre, pre_reason = gate.should_open_before_exec(model_conf, turn, verb)
            if open_pre:
                vinfo = self._run_sparse_vis2cli(
                    hal, task_instruction, entities, cli_rt, gate, pre_reason, last_feedback, last_cmd_pos, turn
                )
                if vinfo["patch_applied"]:
                    cli_patches_applied += 1
                transcript.append(f"T{turn:02d} [GATE:{pre_reason} conf={model_conf:.2f}] -> {vinfo['diagnosis'][:90]}")
                if pre_reason == "pre_done_audit" and vinfo["task_verified_complete"]:
                    break
                fr_now = hal.get_frame()
                next_user_msg = (
                    f"[VIS2CLI_CALIBRATION reason={pre_reason}] diagnosis={vinfo['diagnosis']} | "
                    f"discrepancies={vinfo['discrepancies']} | verified_complete={vinfo['task_verified_complete']}\n"
                    + self._format_dom_summary(fr_now, entities, cli_rt, holding_id, axes_hint)
                    + "\nIssue next CLI command | conf=0.xx:"
                )
                continue

            if verb in ("done", "exit", "quit"):
                transcript.append(f"T{turn:02d} done | conf={model_conf:.2f}")
                break

            # --- Execute Physical Motion-Vector CLI Command (0 runtime vision tokens!) ---
            total_turns += 1
            pure_text_turns += 1
            fr = hal.get_frame()
            vel_scale = float(cli_rt.vel_scale)
            clear_z_add = float(cli_rt.clear_z_add)
            vel_cmd = _safe_float(flags.get("vel"), 0.22) * vel_scale
            trap_flag = False
            blocked_flag = False
            fb = ""

            if verb == "grasp_vec":
                eid = self._resolve_entity(pos_args[0] if pos_args else flags.get("target", ""), entities)
                if not eid:
                    trap_flag = True
                    fb = f"[TRAP_NO_ENTITY] unknown target in `{clean_cmd}`. Known: {list(entities.keys())}"
                else:
                    ent = entities[eid]
                    off = _parse_vec3(flags.get("offset"))
                    tgt = ent["pos"] + cli_rt.get_anchor_offset(eid) + off
                    approach = flags.get("approach", "top").lower()
                    yaw_raw = flags.get("yaw", "auto")
                    yaw_rad = math.radians(ent["yaw_deg"]) if yaw_raw == "auto" else math.radians(_safe_float(yaw_raw, 0.0))
                    R_des = _orientation_for_approach(
                        approach, tgt, fr.ee_pos, hal.default_top_rot, yaw_rad=yaw_rad, entity_role=ent["role"]
                    )
                    hal.actuate_gripper(close=False, steps=6)

                    use_top_traj = (approach == "top") or (approach == "side" and ent["role"] == "object")
                    if use_top_traj:
                        # Debias oblique front-top visible patch into volumetric 3D interior
                        ray_xy = np.asarray(ent.get("ray_xy", [0.0, 0.0]), dtype=np.float64)
                        tgt_xy = tgt[:2].copy()
                        if ent["role"] == "object" and float(np.linalg.norm(ray_xy)) > 0.5:
                            inward = min(0.018, 0.30 * float(np.min(ent["extent"][:2])))
                            tgt_xy = tgt_xy + ray_xy * inward
                        pre = np.array([tgt_xy[0], tgt_xy[1], max(tgt[2], ent["z_top"]) + 0.12 + clear_z_add])
                    else:
                        # Front/side standoff along reverse approach vector
                        fwd = R_des[:, 2]
                        pre = tgt - fwd * 0.10 + np.array([0.0, 0.0, 0.01])

                    r1 = hal.step_cartesian(pre, R_des, gripper_close=False, vel_limit=vel_cmd)
                    # WorldShell v5 Eye-in-Hand wrist RGB-D 3D + local Vis2CLI alignment at standoff!
                    tgt_w, w3d, wvis = self._wrist_align_target(
                        hal, task_instruction, ent, tgt, use_top_traj, model_conf, consec_traps, wrist_vis2cli_calls
                    )
                    wrist_align_3d_hits += w3d
                    wrist_vis2cli_calls += wvis
                    if yaw_raw == "auto" and use_top_traj and w3d:
                        yaw_rad = math.radians(ent["yaw_deg"])
                        R_des = _orientation_for_approach(
                            approach, tgt_w, hal.get_frame().ee_pos, hal.default_top_rot, yaw_rad=yaw_rad, entity_role=ent["role"]
                        )

                    if use_top_traj:
                        if w3d or wvis:
                            tgt_xy = tgt_w[:2].copy()
                        z_grasp = max(ent["z_bot"] + 0.010, min(tgt_w[2] - 0.016, ent["z_top"] - 0.020))
                        if abs(off[2]) > 1e-4:
                            z_grasp = z_grasp + off[2]
                        grasp_p = np.array([tgt_xy[0], tgt_xy[1], z_grasp])
                    else:
                        fwd = R_des[:, 2]
                        grasp_p = tgt_w + fwd * 0.015

                    last_cmd_pos = grasp_p.copy()
                    r2 = hal.step_cartesian(grasp_p, R_des, gripper_close=False, vel_limit=vel_cmd * 0.85)
                    gr = hal.actuate_gripper(close=True, steps=14)
                    lift_p = grasp_p + np.array([0.0, 0.0, 0.10 + clear_z_add]) if use_top_traj else grasp_p
                    if use_top_traj:
                        hal.step_cartesian(lift_p, R_des, gripper_close=True, vel_limit=vel_cmd)
                    gate.mark_physical_action()
                    blocked_flag = bool(r1["blocked"] or r2["blocked"])
                    if gr["holding"] or (ent["role"] in ("handle", "knob") and not r2["blocked"]):
                        holding_id = eid
                        if ent["role"] == "object":
                            cli_rt.clear_entity_anchor(eid)
                        fb = f"OK grasped #{eid} span={gr['span_m']:.3f}m track_err={r2['track_err']*1000:.0f}mm (wrist_3d={w3d},vis={wvis})"
                    else:
                        trap_flag = True
                        fb = f"[TRAP_GRASP_MISS] #{eid} closed_span={gr['span_m']:.3f}m track_err={r2['track_err']*1000:.0f}mm"

            elif verb == "carry_vec":
                dest_raw = flags.get("to") or (pos_args[0] if pos_args else "")
                did = self._resolve_entity(dest_raw, entities)
                if not did:
                    trap_flag = True
                    fb = f"[TRAP_NO_DEST] unknown destination `{dest_raw}`. Known: {list(entities.keys())}"
                else:
                    dest = entities[did]
                    off = _parse_vec3(flags.get("offset"))
                    tgt = dest["pos"] + cli_rt.get_anchor_offset(did) + off
                    approach = flags.get("approach", "top").lower()
                    cz = _safe_float(flags.get("clear_z"), 0.14) + clear_z_add
                    do_rel = flags.get("release", "true").lower() != "false"
                    R_des = _orientation_for_approach(approach, tgt, fr.ee_pos, hal.default_top_rot, yaw_rad=0.0)

                    if approach == "top":
                        cur_up = fr.ee_pos + np.array([0.0, 0.0, max(0.06, cz * 0.6)])
                        pre = np.array([tgt[0], tgt[1], max(tgt[2], dest["z_top"]) + cz])
                        drop_p = np.array([tgt[0], tgt[1], max(tgt[2] + 0.03, dest["z_top"] + 0.025)])
                        hal.step_cartesian(cur_up, R_des, gripper_close=True, vel_limit=vel_cmd)
                        r1 = hal.step_cartesian(pre, R_des, gripper_close=True, vel_limit=vel_cmd)
                        r2 = hal.step_cartesian(drop_p, R_des, gripper_close=True, vel_limit=vel_cmd * 0.8)
                    else:
                        # Horizontal insertion into open microwave/cabinet/caddy
                        fwd = R_des[:, 2]
                        pre = tgt - fwd * 0.15
                        drop_p = tgt + np.array([0.0, 0.0, 0.015])
                        r1 = hal.step_cartesian(pre, R_des, gripper_close=True, vel_limit=vel_cmd)
                        r2 = hal.step_cartesian(drop_p, R_des, gripper_close=True, vel_limit=vel_cmd * 0.75)

                    last_cmd_pos = drop_p.copy()
                    blocked_flag = bool(r1["blocked"] or r2["blocked"])
                    if do_rel:
                        hal.actuate_gripper(close=False, steps=10)
                        if approach == "top":
                            hal.step_cartesian(pre, R_des, gripper_close=False, vel_limit=vel_cmd)
                        else:
                            hal.step_cartesian(pre, R_des, gripper_close=False, vel_limit=vel_cmd)
                        if holding_id and holding_id in entities:
                            entities[holding_id]["pos"] = drop_p.copy()
                            entities[holding_id]["state"] = f"at_{did}"
                            cli_rt.clear_entity_anchor(holding_id)
                        holding_id = None
                    gate.mark_physical_action()
                    if blocked_flag:
                        trap_flag = True
                        fb = f"[TRAP_BLOCKED] carry to #{did} track_err={r2['track_err']*1000:.0f}mm"
                    else:
                        fb = f"OK carried to #{did} (approach={approach}) track_err={r2['track_err']*1000:.0f}mm"

            elif verb == "pull_vec":
                hid = self._resolve_entity(pos_args[0] if pos_args else flags.get("target", ""), entities)
                if not hid:
                    trap_flag = True
                    fb = f"[TRAP_NO_HANDLE] unknown handle in `{clean_cmd}`"
                else:
                    ent = entities[hid]
                    off = _parse_vec3(flags.get("offset"))
                    tgt = ent["pos"] + cli_rt.get_anchor_offset(hid) + off
                    dvec = _parse_vec3(flags.get("dir"), (0.0, -1.0, 0.0))
                    dn = float(np.linalg.norm(dvec))
                    dvec = dvec / dn if dn > 1e-6 else np.array([0.0, -1.0, 0.0])
                    dist = _safe_float(flags.get("dist"), 0.16)
                    arc_deg = _safe_float(flags.get("arc_deg"), 0.0)
                    approach = flags.get("approach", "front").lower()
                    do_rel = flags.get("release", "true").lower() != "false"
                    R_des = _orientation_for_approach(approach, tgt, fr.ee_pos, hal.default_top_rot)

                    hal.actuate_gripper(close=False, steps=6)
                    fwd = R_des[:, 2]
                    pre = tgt - fwd * 0.10 if approach != "top" else tgt + np.array([0.0, 0.0, 0.11])
                    hal.step_cartesian(pre, R_des, gripper_close=False, vel_limit=vel_cmd)
                    # WorldShell v5 Eye-in-Hand handle lock before engagement
                    tgt, w3d, wvis = self._wrist_align_target(
                        hal, task_instruction, ent, tgt, (approach == "top"), model_conf, consec_traps, wrist_vis2cli_calls
                    )
                    wrist_align_3d_hits += w3d
                    wrist_vis2cli_calls += wvis
                    reach_p = (tgt + fwd * 0.012) if approach != "top" else (tgt - np.array([0.0, 0.0, 0.012]))
                    r_reach = hal.step_cartesian(reach_p, R_des, gripper_close=False, vel_limit=vel_cmd * 0.8)
                    gr_h = hal.actuate_gripper(close=True, steps=12)
                    # If jaws closed completely empty in front of a recessed handle, advance +2.2cm and re-grip once
                    if not gr_h["holding"] and not r_reach["blocked"]:
                        hal.actuate_gripper(close=False, steps=6)
                        deeper_p = reach_p + (fwd * 0.022 if approach != "top" else np.array([0.0, 0.0, -0.018]))
                        r_reach = hal.step_cartesian(deeper_p, R_des, gripper_close=False, max_substeps=20, vel_limit=vel_cmd * 0.7)
                        hal.actuate_gripper(close=True, steps=12)

                    # WorldShell v5 Compliant Impedance Arc / Tangent Search Pull
                    art = self._execute_compliant_articulation(
                        hal, cur_R=R_des, dvec=dvec, dist=dist, arc_deg=arc_deg, gripper_close=True, vel_cmd=vel_cmd
                    )
                    compliant_arc_adaptations += int(art["arc_adaptations"])
                    cur_R = art["final_R"]
                    last_cmd_pos = art["final_pos"].copy()

                    if do_rel:
                        hal.actuate_gripper(close=False, steps=8)
                        hal.step_cartesian(hal.get_frame().ee_pos + np.array([0.0, 0.0, 0.08]), cur_R, gripper_close=False, vel_limit=vel_cmd)
                        holding_id = None
                    else:
                        holding_id = hid
                    gate.mark_physical_action()
                    ent["pos"] = last_cmd_pos.copy()
                    blocked_flag = bool(r_reach["blocked"] or art["blocked"])
                    if blocked_flag:
                        trap_flag = True
                        fb = f"[TRAP_BLOCKED] pull #{hid} moved={art['total_disp']:.3f}m/{dist:.2f}m arc_adapt={art['arc_adaptations']}"
                    else:
                        fb = f"OK pulled #{hid} moved={art['total_disp']:.3f}m arc_adapt={art['arc_adaptations']} (wrist={w3d+wvis})"

            elif verb == "push_vec":
                tid = self._resolve_entity(pos_args[0] if pos_args else flags.get("target", ""), entities)
                if not tid:
                    trap_flag = True
                    fb = f"[TRAP_NO_TARGET] unknown target in `{clean_cmd}`"
                else:
                    ent = entities[tid]
                    off = _parse_vec3(flags.get("offset"))
                    tgt = ent["pos"] + cli_rt.get_anchor_offset(tid) + off
                    dvec = _parse_vec3(flags.get("dir"), (0.0, 0.0, -1.0))
                    dn = float(np.linalg.norm(dvec))
                    dvec = dvec / dn if dn > 1e-6 else np.array([0.0, 0.0, -1.0])
                    dist = _safe_float(flags.get("dist"), 0.08)
                    approach = flags.get("approach", "top" if abs(dvec[2]) > 0.6 else "front").lower()
                    R_des = _orientation_for_approach(approach, tgt, fr.ee_pos, hal.default_top_rot)
                    hal.actuate_gripper(close=True, steps=6)

                    # Start behind target opposite push direction, align with wrist camera, then push compliantly
                    pre_start = tgt - dvec * 0.08 + np.array([0.0, 0.0, 0.03 if abs(dvec[2]) < 0.5 else 0.0])
                    hal.step_cartesian(pre_start, R_des, gripper_close=True, vel_limit=vel_cmd)
                    tgt, w3d, wvis = self._wrist_align_target(
                        hal, task_instruction, ent, tgt, (approach == "top"), model_conf, consec_traps, wrist_vis2cli_calls
                    )
                    wrist_align_3d_hits += w3d
                    wrist_vis2cli_calls += wvis
                    contact_start = tgt - dvec * 0.018
                    hal.step_cartesian(contact_start, R_des, gripper_close=True, vel_limit=vel_cmd * 0.85)

                    if dist >= 0.07 and abs(dvec[2]) < 0.75:
                        art = self._execute_compliant_articulation(
                            hal, cur_R=R_des, dvec=dvec, dist=dist, arc_deg=0.0, gripper_close=True, vel_cmd=vel_cmd
                        )
                        compliant_arc_adaptations += int(art["arc_adaptations"])
                        end_p = art["final_pos"].copy()
                        blocked_flag = bool(art["blocked"])
                        disp_m = float(art["total_disp"])
                        err_mm = art["track_err"] * 1000.0
                    else:
                        end_p = tgt + dvec * dist
                        r_push = hal.step_cartesian(end_p, R_des, gripper_close=True, max_substeps=32, vel_limit=vel_cmd * 0.75)
                        blocked_flag = bool(r_push["blocked"])
                        disp_m = dist
                        err_mm = r_push["track_err"] * 1000.0

                    last_cmd_pos = end_p.copy()
                    hal.step_cartesian(hal.get_frame().ee_pos + np.array([0.0, 0.0, 0.08]), R_des, gripper_close=True, vel_limit=vel_cmd)
                    gate.mark_physical_action()
                    ent["pos"] = end_p.copy()
                    if blocked_flag:
                        trap_flag = True
                        fb = f"[TRAP_BLOCKED] push #{tid} moved={disp_m:.3f}m track_err={err_mm:.0f}mm"
                    else:
                        fb = f"OK pushed #{tid} moved={disp_m:.3f}m track_err={err_mm:.0f}mm"

            elif verb == "turn_vec":
                kid = self._resolve_entity(pos_args[0] if pos_args else flags.get("target", ""), entities)
                if not kid:
                    trap_flag = True
                    fb = f"[TRAP_NO_KNOB] unknown knob in `{clean_cmd}`"
                else:
                    ent = entities[kid]
                    tgt = ent["pos"] + cli_rt.get_anchor_offset(kid) + _parse_vec3(flags.get("offset"))
                    deg = _safe_float(flags.get("deg"), 90.0)
                    approach = flags.get("approach", "top").lower()
                    R_des = _orientation_for_approach(approach, tgt, fr.ee_pos, hal.default_top_rot)
                    hal.actuate_gripper(close=False, steps=6)
                    pre = tgt + np.array([0.0, 0.0, 0.09]) if approach == "top" else tgt - R_des[:, 2] * 0.08
                    hal.step_cartesian(pre, R_des, gripper_close=False, vel_limit=vel_cmd)
                    tgt, w3d, wvis = self._wrist_align_target(
                        hal, task_instruction, ent, tgt, (approach == "top"), model_conf, consec_traps, wrist_vis2cli_calls
                    )
                    wrist_align_3d_hits += w3d
                    wrist_vis2cli_calls += wvis
                    hal.step_cartesian(tgt, R_des, gripper_close=False, vel_limit=vel_cmd * 0.8)
                    hal.actuate_gripper(close=True, steps=10)
                    # Rotate wrist around tool approach axis
                    R_turn = R_des @ Rotation.from_rotvec(np.array([0.0, 0.0, math.radians(deg)])).as_matrix()
                    last_cmd_pos = tgt.copy()
                    r_t = hal.step_cartesian(tgt, R_turn, gripper_close=True, max_substeps=26, vel_limit=vel_cmd * 0.7)
                    hal.actuate_gripper(close=False, steps=8)
                    hal.step_cartesian(pre, R_des, gripper_close=False, vel_limit=vel_cmd)
                    gate.mark_physical_action()
                    fb = f"OK turned #{kid} by {deg:+.0f}deg track_err={r_t['track_err']*1000:.0f}mm"

            elif verb == "move_vec":
                vec = _parse_vec3(flags.get("vec") or (pos_args[0] if pos_args else None))
                tgt = fr.ee_pos + vec
                last_cmd_pos = tgt.copy()
                r_m = hal.step_cartesian(tgt, fr.ee_rot, gripper_close=(holding_id is not None), vel_limit=vel_cmd)
                gate.mark_physical_action()
                blocked_flag = bool(r_m["blocked"])
                if blocked_flag:
                    trap_flag = True
                    fb = f"[TRAP_BLOCKED] move_vec track_err={r_m['track_err']*1000:.0f}mm"
                else:
                    fb = f"OK moved by ({vec[0]:+.3f},{vec[1]:+.3f},{vec[2]:+.3f}) track_err={r_m['track_err']*1000:.0f}mm"

            elif verb == "release_vec":
                hal.actuate_gripper(close=False, steps=10)
                hal.step_cartesian(fr.ee_pos + np.array([0.0, 0.0, 0.08]), fr.ee_rot, gripper_close=False, vel_limit=vel_cmd)
                holding_id = None
                gate.mark_physical_action()
                fb = "OK released gripper and retracted +8cm"

            elif verb == "park":
                p_park = fr.ee_pos + np.array([0.0, 0.0, 0.14])
                hal.step_cartesian(p_park, hal.default_top_rot, gripper_close=(holding_id is not None), vel_limit=vel_cmd)
                fb = "OK parked EE clear"

            elif verb == "nav_vec" and hal.has_mobile_base:
                to_id = self._resolve_entity(flags.get("to", ""), entities)
                if to_id and fr.base_pos is not None:
                    ent_p = entities[to_id]["pos"]
                    dxy = ent_p[:2] - fr.base_pos[:2]
                    dist_xy = float(np.linalg.norm(dxy))
                    # Stand 0.65m in front of fixture
                    step_d = max(0.0, dist_xy - 0.65)
                    dx = float(dxy[0] / max(dist_xy, 1e-4) * step_d)
                    dy = float(dxy[1] / max(dist_xy, 1e-4) * step_d)
                    r_nav = hal.step_mobile_base(dx, dy, 0.0)
                else:
                    dv = _parse_vec3(flags.get("delta"))
                    r_nav = hal.step_mobile_base(float(dv[0]), float(dv[1]), math.radians(float(dv[2])))
                gate.mark_physical_action()
                fb = f"OK nav_vec {r_nav}"

            elif verb == "probe_contact":
                eid = self._resolve_entity(pos_args[0] if pos_args else "", entities)
                if eid and entities[eid].get("px"):
                    cx, cy = entities[eid]["px"]
                    p3, _, _ = fr.deproject_patch(cx, cy, bbox=entities[eid].get("bbox"))
                    if p3 is not None:
                        entities[eid]["pos"] = p3
                    fb = f"OK probed #{eid} pos={np.round(entities[eid]['pos'], 3).tolist()}"
                else:
                    fb = "OK probe_contact (no pixel box)"
            else:
                trap_flag = True
                fb = f"[TRAP_SYNTAX] unsupported verb `{verb}` in `{clean_cmd}`"

            if trap_flag:
                consec_traps += 1
                total_traps += 1
            else:
                consec_traps = 0

            last_feedback = fb
            transcript.append(f"T{turn:02d} {clean_cmd} | conf={model_conf:.2f} -> {fb[:80]}")

            # --- Tool-side post-execution VisionGatePolicy check ---
            open_post, post_reason = gate.should_open_after_exec(
                anomaly_tag=("TRAP_BLOCKED" if blocked_flag else ""),
                consecutive_traps=consec_traps,
            )
            fr_after = hal.get_frame()
            if open_post:
                vinfo = self._run_sparse_vis2cli(
                    hal, task_instruction, entities, cli_rt, gate, post_reason, fb, last_cmd_pos, turn
                )
                if vinfo["patch_applied"]:
                    cli_patches_applied += 1
                consec_traps = 0
                fr_after = hal.get_frame()
                next_user_msg = (
                    f"EXEC_RESULT: {fb}\n"
                    f"[VIS2CLI_AUTO_RECOVERY reason={post_reason}] diagnosis={vinfo['diagnosis']} | "
                    f"discrepancies={vinfo['discrepancies']}\n"
                    + self._format_dom_summary(fr_after, entities, cli_rt, holding_id, axes_hint)
                    + "\nIssue next CLI command | conf=0.xx:"
                )
            else:
                next_user_msg = (
                    f"EXEC_RESULT: {fb}\n"
                    + self._format_dom_summary(fr_after, entities, cli_rt, holding_id, axes_hint)
                    + "\nIssue next CLI command | conf=0.xx:"
                )

        wall_s = time.perf_counter() - t0_wall
        vlm_calls = 1 + gate.sparse_calls_used + wrist_vis2cli_calls
        ctrl_steps = max(1, hal.get_steps_used())
        # Pure-text step ratio: physical steps driven without any runtime vision call
        pure_pct = 100.0 * max(0, ctrl_steps - gate.sparse_calls_used - wrist_vis2cli_calls) / float(ctrl_steps)
        return {
            "agent": "WorldShellV5UniversalAgent",
            "suite": hal.suite_name,
            "task": task_instruction,
            "vision_backend": "qwen4_local",
            "vlm_calls": vlm_calls,
            "local_qwen4_vision_calls": vlm_calls,
            "vlm_cost_usd": 0.0,
            "sparse_calls_used": gate.sparse_calls_used,
            "wrist_align_3d_hits": wrist_align_3d_hits,
            "wrist_vis2cli_calls": wrist_vis2cli_calls,
            "compliant_arc_adaptations": compliant_arc_adaptations,
            "calls_conf_gate": gate.calls_conf_gate,
            "calls_blocked": gate.calls_blocked,
            "calls_2trap": gate.calls_2trap,
            "calls_audit": gate.calls_audit,
            "cli_patches_applied": cli_rt.patches_applied,
            "cli_turns": total_turns,
            "control_steps": hal.get_steps_used(),
            "pure_text_step_pct": round(pure_pct, 2),
            "mean_ttft_ms": round(float(np.mean(ttft_list)) if ttft_list else 0.0, 1),
            "total_traps": total_traps,
            "entities_compiled": n_ent,
            "wall_s": round(wall_s, 2),
            "transcript_head": transcript[:14],
        }
