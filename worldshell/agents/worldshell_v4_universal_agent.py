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

from cli_ontology import (
    ATOMIC_CLI_UNITS,
    CLIOntologyEngine,
    compute_jaw_align_yaw,
    measure_3d_physical_factors,
    resolve_entity_sub_anchor,
    split_cli_pipeline,
    update_entity_from_wrist_probe,
)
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
    "grasp_rim",
    "place_free_slot",
    "insert_cavity",
    "pose_unit",
    "jaw_unit",
    "wrist_unit",
    "compliance_unit",
    "sense_unit",
    "def_class",
    "def_cli",
    "park",
    "probe_contact",
    "cal_vision",
    "done",
]

UNIVERSAL_SYSTEM_PROMPT = """You are an embodied robot operator controlling a real-sensor manipulator strictly through `WorldShell v5` (Self-Growing Multi-Factor `Vis2CLI` + Composable Fundamental CLI Atomic Units).
You operate in pure-text CLI mode (`0` runtime vision tokens). The TOOL automatically uses the `eye_in_hand` wrist RGB-D sensor at pre-contact standoff AND opens 1 sparse global visual frame whenever your confidence is low (`conf < 0.72`) OR physical telemetry flags an anomaly (`[TRAP_BLOCKED]`, `2-TRAP`, or pre-`done` audit), reverse-patching CLI classes, factors, sub-anchors, guardrails, and verbs!

OUTPUT FORMAT (STRICT — emit ONE closed-loop CLI command per turn followed by `| conf=0.xx`, NO prose, NO markdown, NO `{`, NO square brackets `[` around flags):
  grasp_vec #black_bowl.rim --approach=top --vel=0.20 | conf=0.90
  pull_vec #bottom_drawer_handle --dir=(-1,0,0) --dist=0.18 --approach=front | conf=0.88

CONFIDENCE CALIBRATION RULE:
- Emit high `conf=0.82..0.96` when 3D coordinates & CLI factors are fresh and the subgoal is clear.
- Emit low `conf=0.35..0.65` whenever uncertain about handle/button/object alignment, door opening state, or previous step outcome — the TOOL opens 1 sparse frame BEFORE executing a risky move!

PRIMARY CLOSED-LOOP CLASS-AWARE VECTOR VERBS (ALWAYS PREFER THESE FOR CONTACT, PICK, PLACE, PUSH & PULL!):
1. `grasp_vec #<id>[.center|.rim|.handle|.side] [--approach=top|front|side] [--width=<m>] [--offset=(dx,dy,dz)] [--yaw=<deg|auto|radial>] [--vel=0.22]`
   Automatically consults `#id`'s CLI Class (`span_fit=rim_required` on bowls/pots/pans/wide items >7.2cm pinches `.rim` radially with pre-shaped `pre_jaw` and wrist RGB-D lock!). ALWAYS use `--approach=top` for freestanding tabletop items.
2. `carry_vec --to=#<dest>[.free_slot|.cavity|.center] [--approach=top|front] [--offset=(dx,dy,dz)] [--clear_z=0.14] [--release=true|false]`
   Using `.free_slot` places into an unoccupied low-Z region inside a basket/plate/drawer so a 2nd object never bounces off the 1st! Use `.cavity` `--approach=front` for drawers under cabinets, microwaves, ovens, shelves.
3. `pull_vec #<handle_id> --dir=(dx,dy,dz) --dist=<m> [--approach=front|top] [--arc_deg=<deg>] [--release=true]`
   Wrist-aligned compliant impedance pull with automatic recessed-handle re-grip (adapts along hinged door arcs & drawer rails).
4. `push_vec #<id> --dir=(dx,dy,dz) --dist=<m> [--approach=top|front] [--offset=(dx,dy,dz)]`
   Closed-loop wrist-aligned press/slide/close: press buttons (`--dir=(0,0,-1) --dist=0.05`), flip switches/levers, slide blocks or sliding doors, or compliantly push open doors/drawers shut!
5. `turn_vec #<knob_id> --deg=<deg> [--approach=top|front]` | `move_vec --vec=(dx,dy,dz)` | `release_vec` | `park` | `probe_contact #<id>` | `done`

TIER-0 FUNDAMENTAL CLI ATOMIC UNITS & SELF-GROWTH META-UNITS (use to compose multi-factor skills with `;`, in-hand wrist rotations, jaw pre-shaping, or new reusable verbs — NEVER replace a single `push_vec`/`pull_vec` with blind open-loop `pose_unit --rel` guesses!):
- `jaw_unit [--state=open|close] [--width=<0.00..0.08>] [--force=gentle|firm|max]` : Pre-shape parallel jaw aperture in metres or close/open jaws.
- `pose_unit [--anchor=#id[.site]] [--rel=(dx,dy,dz)] [--offset=(ox,oy,oz)] [--approach=top|front|side] [--pitch=<deg>] [--roll=<deg>] [--yaw=<deg|auto|radial>] [--speed=<m/s>]` : SE(3) micro-step relative to sub-anchors (`.center`, `.rim`, `.handle`, `.cavity`, `.free_slot`, `.side`).
- `wrist_unit [--dyaw=<deg>] [--dpitch=<deg>] [--droll=<deg>]` : Pure 3-axis wrist rotation around TCP (ideal for rotating held blocks/objects!).
- `compliance_unit --dir=(dx,dy,dz) --dist=<m> [--mode=hinge_arc|linear_rail|probe_contact] [--arc_deg=<deg>]` : Compliant contact displacement.
- `sense_unit --target=#id [--cam=wrist|global]` | `base_unit --to=#id [--standoff=0.65]` (mobile base).
- `def_class <class_name> --base=<parent> [--grasp_site=rim|center|handle|cavity|free_slot] [--pre_jaw=0.05] [--keywords=k1,k2]`
- `def_cli <verb_name> --body="grasp_vec $target.center ; wrist_unit --dyaw=90 ; release_vec"`

RULES:
- CLOSED-LOOP 1-STEP DISCIPLINE: Emit ONE primary physical action (`grasp_vec`, `carry_vec`, `pull_vec`, `push_vec`, `turn_vec`) per turn so you observe real sensor feedback (`holding`, `state=at_...`, `track_err`) before issuing the next step! (`carry_vec` already releases by default unless `--release=false`; do NOT append redundant `; release_vec`!)
- Follow `PHASE0_BASE_CLI_BLUEPRINT` ordering! Inspect each entity's `[class=... span_fit=... pre_jaw=... sites=...]` factors in `WORLD_DOM`: when `span_fit=rim_required` (bowls/pots/wide vessels), target `.rim` (`grasp_vec #black_bowl.rim`). When placing items into a container (`#basket`, `#plate`), target `.free_slot`!
- For "put X in drawer/microwave/cabinet and close it": ALWAYS `pull_vec` the door/drawer handle open FIRST before `grasp_vec`, then `carry_vec --to=#...interior.cavity --approach=front`, then `push_vec` the door/drawer shut!
"""


UNIVERSAL_T0_NORM1000_PROMPT = """You see a robot manipulation workspace (tabletop, articulated cabinet/drawer/microwave/stove/playtable, or kitchen).
Task instruction: "{task}"

Compile EVERY relevant movable object, container/surface, AND articulated mechanism (drawer handle, cabinet/microwave/fridge door handle, sliding door, button, toggle switch, stove knob, faucet, caddy compartment) into JSON for WorldShell's Self-Growing Multi-Factor 3D CLI!
Rules:
- Concise snake_case IDs matching task nouns, ALWAYS preserving distinct color/position qualifiers when multiple similar items exist (e.g. "alphabet_soup", "tomato_sauce", "basket", "black_bowl", "bottom_drawer_handle", "bottom_drawer_interior", "top_drawer_handle", "microwave_door_handle", "microwave_interior", "stove_knob", "stove_burner", "moka_pot_1", "moka_pot_2", "white_mug", "yellow_white_mug", "left_plate", "right_plate", "red_block", "blue_block", "pink_block", "sliding_door_handle", "light_switch", "led_button", "drawer_handle").
- "role": one of "object", "container", "handle", "button", "switch", "knob".
- "cli_class": physical class from ["compact_solid", "rimmed_hollow", "handled_vessel", "elongated_item", "deep_receptacle", "flat_support", "enclosed_cavity", "prismatic_drawer", "revolute_door_z", "revolute_door_xy", "press_actuator", "rotary_actuator"] OR a newly coined snake_case class name defined in `"define_classes"` if the object/mechanism has special geometry!
- Coordinates MUST be normalized in [0, 1000] (0=left/top, 1000=right/bottom), with tight `"bbox": [x1, y1, x2, y2]` and `"center": [x, y]`.

Return JSON ONLY:
{{
  "entities": [
    {{"id": "black_bowl", "role": "object", "cli_class": "rimmed_hollow", "center": [500, 600], "bbox": [430, 540, 570, 660], "state": "on_table", "affordance": "rim_pinch", "constraints": []}}
  ],
  "cli_patch": {{
    "guardrails": {{"vel_scale": 1.0, "clear_z_add": 0.0}},
    "entity_schema": {{}},
    "define_classes": {{}},
    "define_cli_verbs": {{}}
  }},
  "subgoal_hint": "concise ordered subgoals"
}}"""


UNIVERSAL_VIS2CLI_PATCH_NORM1000_PROMPT = """You are the Vis2CLI Visual Reverse-Compiler auditing a robot manipulation workspace.
Task instruction: "{task}"
Known entity IDs: {known_ids}
Trigger reason: "{reason}"
Last CLI action & telemetry: "{last_feedback}"
Overlay legend: yellow/green circles = current 3D World-DOM entities, red X_cmd = last commanded target, cyan O_ee = actual robot tip (orange line = tracking block error).

Inspect the image VERY CAREFULLY and reverse-patch the CLI (including growing new CLI classes or atomic-unit verbs if needed!):
- Check the actual physical state of EVERY required object, door, drawer, button, switch, knob, and container!
- If grasping a wide/hollow object failed because jaws hit its rim or couldn't span its center, set its `"cli_class": "rimmed_hollow"` (or define a custom class in `"define_classes"` with `"grasp_site": "rim"`, `"pre_jaw_m": 0.05`).
- If an object slipped, missed its container, or `X_cmd` missed a handle/knob/button, emit `rebind_anchor` offset in metres and updated `[0, 1000]` `center`/`bbox`.
- Optionally synthesize a reusable composite atomic-unit skill in `"define_cli_verbs"` using valid shell CLI flag syntax ONLY (e.g. `"pick_rim": "jaw_unit --width=0.052 ; pose_unit --anchor=$target.rim --rel=(0,0,0.10) --yaw=radial ; pose_unit --anchor=$target.rim --rel=(0,0,-0.018) --yaw=radial ; jaw_unit --state=close ; pose_unit --rel=(0,0,0.12)"` — NEVER Python dot-calls like `pose_unit.approach(...)`)!
- ONLY set `"task_verified_complete": true` if EVERY requirement in the task instruction is visibly and completely satisfied!

Return JSON ONLY with coordinates normalized in [0, 1000] (0=left/top, 1000=right/bottom):
{{
  "visual_diagnosis": "concise factual diagnosis of current scene & any error",
  "task_verified_complete": false,
  "discrepancies": ["list any incomplete subgoals or misalignments"],
  "entities": [
    {{"id": "mug", "role": "object", "cli_class": "handled_vessel", "center": [480, 560], "bbox": [440, 520, 520, 600], "state": "on_table", "affordance": "rim_grasp", "constraints": []}}
  ],
  "cli_patch": {{
    "rebind_anchor": {{}},
    "guardrails": {{}},
    "entity_schema": {{}},
    "define_classes": {{}},
    "define_cli_verbs": {{}},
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


PHASE0_BASE_CLI_SYNTH_PROMPT = """You are the WorldShell Phase-0 Environment & Task CLI Architect.
Before ANY physical manipulation begins, we probed the robot embodiment, camera-to-world axes, and 3D workspace (including non-contact `eye_in_hand` wrist RGB-D hover scans over key task targets).
Your job: calibrate entity physical classes (`entity_class_overrides`) and outline the grounded **Base CLI Plan** using WorldShell's closed-loop primitives and atomic units!

TASK: "{task}"
EMBODIMENT: {embodiment_spec}
WORLD_AXES_HINT: {axes_hint}
PROBED_ENTITIES_3D_FACTORS:
{probed_entities_block}

AVAILABLE_BASE_PRIMITIVES & ATOMIC_UNITS (chainable with `;`, `$target` / `$dest` placeholders — NEVER hardcode `--pos=`):
- Closed-loop wrist-aligned primitives (PREFERRED for contact!):
  * `grasp_vec #<id>[.center|.rim|.handle|.side] [--approach=top|front] [--width=<m>]`
  * `carry_vec --to=#<dest>[.free_slot|.cavity|.center] [--approach=top|front] [--clear_z=0.14]`
  * `pull_vec #<handle> --dir=(dx,dy,dz) --dist=<m> [--approach=front|top]`
  * `push_vec #<id> --dir=(dx,dy,dz) --dist=<m> [--approach=top|front]`
  * `turn_vec #<knob> --deg=<deg>` | `release_vec`{mobile_base_hint}
- Fine Tier-0 atomic units (combine with closed-loop primitives for multi-factor skills, e.g. in-place rotation or pre-shaped rim pinch!):
  * `jaw_unit [--state=open|close] [--width=<0.00..0.08>] [--force=gentle|firm|max]`
  * `pose_unit [--anchor=$target[.center|.rim|.handle|.cavity|.free_slot]] [--rel=(dx,dy,dz)] [--approach=top|front] [--yaw=auto|radial|minor_axis]`
  * `wrist_unit [--dyaw=<deg>] [--dpitch=<deg>] [--droll=<deg>]`
  * `compliance_unit --dir=(dx,dy,dz) --dist=<m> [--mode=hinge_arc|linear_rail|probe_contact]`
  * `sense_unit --target=$target [--cam=wrist|global]`

EXISTING_CLASSES: {class_names}
EXISTING_COMPOSITE_VERBS: {verb_names}

Design rules:
1. Wide (`min_xy_m > 0.072`) or hollow (`cavity_drop_m >= 0.018`, bowl/mug/pot/pan) objects -> class `rimmed_hollow` or `handled_vessel` (`.rim` pinch). Sealed cans/boxes/blocks (`min_xy_m <= 0.068`, `cavity_drop_m < 0.014`) -> `compact_solid` (`.center`).
2. Containers (`basket`, `plate`, `tray`, `caddy`) -> `deep_receptacle` or `flat_support` (`.free_slot`). Enclosed interiors under a roof (`drawer_interior`, `microwave_interior`, `cabinet_interior`, `oven_interior`) -> `enclosed_cavity` (`.cavity`, `--approach=front`).
3. ARTICULATED ORDERING INVARIANT: Whenever a task places an item INSIDE a drawer, cabinet, microwave, or oven, Step 1 of `"base_cli_plan"` MUST open the handle (`pull_vec #<handle> ...`) BEFORE grasping the object (`grasp_vec`), then `carry_vec --to=#<interior>.cavity --approach=front`, then `push_vec` to close if requested!
4. Do NOT reinvent single-step `push_vec` or `pull_vec` with raw open-loop `pose_unit --rel=(...)` offsets! Only add `"define_cli_verbs"` when composing a genuine multi-unit skill (e.g. `rotate_block_ccw`: `"grasp_vec $target.center ; wrist_unit --dyaw=90 ; pose_unit --rel=(0,0,-0.09) ; jaw_unit --state=open ; pose_unit --rel=(0,0,0.10)"`). Use `WORLD_AXES_HINT` to map "left/right/back/front" into exact `(dx,dy,dz)` vectors in `"base_cli_plan"`!

Return JSON ONLY:
{{
  "entity_class_overrides": {{"entity_id": "class_name"}},
  "define_classes": {{}},
  "define_cli_verbs": {{}},
  "base_cli_plan": "concise 1-4 step CLI blueprint using exact #entity[.site] and WORLD_AXES_HINT directions"
}}"""


def _parse_flags_universal(tokens: List[str]) -> Tuple[List[str], Dict[str, str]]:
    pos = []
    flags = {}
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
        ontology: CLIOntologyEngine,
        replace_all: bool = False,
    ) -> int:
        if replace_all:
            entities.clear()
        if isinstance(parsed, dict):
            ontology.apply_vision_ontology_growth(parsed)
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
            cx = float(center[0])
            cy = float(center[1])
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
            if role_str == "container" and scaled_bbox is not None and ext_arr[2] > 0.05 and float(np.linalg.norm(ray_xy)) > 0.5:
                pos3 = pos3.copy()
                pos3[:2] = pos3[:2] + 0.025 * ray_xy
            pf = measure_3d_physical_factors(frame, cx, cy, scaled_bbox, pos3, ext_arr)
            cname, cspec = ontology.classify_entity(
                eid,
                role_str,
                ext_arr,
                explicit_class=str(raw.get("cli_class") or ""),
                physical_factors=pf,
            )
            prev_ent = entities.get(eid) or {}
            prev_pos = prev_ent.get("pos")
            moved_far = (prev_pos is not None) and (float(np.linalg.norm(pos3 - np.asarray(prev_pos, dtype=np.float64))) > 0.024)
            keep_probe = bool(prev_ent.get("probed", False)) and (not moved_far)
            entities[eid] = {
                "id": eid,
                "role": role_str,
                "cli_class": cname,
                "class_spec": cspec,
                "physical_factors": pf,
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
                "probed": keep_probe,
                "probed_rim_pos": prev_ent.get("probed_rim_pos") if keep_probe else None,
                "probed_rim_radial_xy": prev_ent.get("probed_rim_radial_xy") if keep_probe else None,
                "held_dz_base": prev_ent.get("held_dz_base"),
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
        ontology: CLIOntologyEngine,
        holding_id: Optional[str],
        axes_hint: str,
    ) -> str:
        lines = [
            f"ROBOT_EE: ({frame.ee_pos[0]:+.3f}, {frame.ee_pos[1]:+.3f}, {frame.ee_pos[2]:+.3f}) | gripper_open={frame.gripper_open:.2f} | holding={holding_id or 'none'}",
            f"WORLD_AXES_HINT: {axes_hint}",
        ]
        if frame.base_pos is not None:
            lines.append(f"MOBILE_BASE: ({frame.base_pos[0]:+.3f}, {frame.base_pos[1]:+.3f}) yaw={math.degrees(frame.base_yaw):+.1f}deg")
        lines.append("WORLD_DOM (with CLI Class & Physical Factors):")
        for eid, ent in entities.items():
            p = ent["pos"] + cli_rt.get_anchor_offset(eid)
            ex = ent["extent"]
            cs = ent.get("class_spec") or {}
            cname = ent.get("cli_class", ent["role"])
            sites_s = ",".join(f".{s}" for s in (cs.get("sites") or ["center"]))
            span_f = cs.get("span_fit", "direct")
            pjaw = float(cs.get("pre_jaw_m", 0.075))
            comp = cs.get("compliance", "none")
            comp_s = f" compliance={comp}" if comp != "none" else ""
            pf = ent.get("physical_factors") or {}
            cav_d = float(pf.get("cavity_drop_m", 0.0))
            cav_s = f" cavity_drop={cav_d:.3f}m" if cav_d >= 0.010 else ""
            prb_s = " [PROBED]" if ent.get("probed") else ""
            vtags = cli_rt.format_entity_tags(eid)
            vtag_s = f" | {vtags}" if vtags else ""
            lines.append(
                f"  #{eid}{prb_s} [class={cname} role={ent['role']}] pos=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) "
                f"z=[{ent['z_bot']:+.3f},{ent['z_top']:+.3f}] size=({ex[0]:.2f},{ex[1]:.2f},{ex[2]:.2f}){cav_s} "
                f"span_fit={span_f} pre_jaw={pjaw:.3f}m sites=[{sites_s}]{comp_s} "
                f"state={ent['state']} yaw={ent['yaw_deg']:+.0f}deg{vtag_s}"
            )
        lines.append(ontology.format_ontology_header())
        rt_block = cli_rt.format_cli_surface_header()
        if rt_block:
            lines.append(rt_block)
        return "\n".join(lines)

    def _resolve_entity(self, raw_id: str, entities: Dict[str, Dict[str, Any]]) -> Optional[str]:
        eid, _ = self._resolve_entity_and_site(raw_id, entities)
        return eid

    def _resolve_entity_and_site(self, raw_id: str, entities: Dict[str, Dict[str, Any]]) -> Tuple[Optional[str], str]:
        if not raw_id:
            return None, ""
        s = raw_id.strip().lower().lstrip("#")
        site = ""
        if "." in s:
            base, cand_site = s.split(".", 1)
            if cand_site in ("center", "rim", "handle", "cavity", "free_slot", "side", "top", "auto"):
                s = base
                site = cand_site
        if s in entities:
            return s, site
        for k in entities:
            if s and (s in k or k in s):
                return k, site
        return None, site

    def _run_sparse_vis2cli(
        self,
        hal: BaseManipulatorHAL,
        task_instruction: str,
        entities: Dict[str, Dict[str, Any]],
        cli_rt: DynamicCLIRuntime,
        ontology: CLIOntologyEngine,
        gate: VisionGatePolicy,
        reason: str,
        last_feedback: str,
        last_cmd_pos: Optional[np.ndarray],
        turn_idx: int,
    ) -> Dict[str, Any]:
        fr = hal.get_frame()
        overlay_cmd_pos = None if reason == "pre_done_audit" else last_cmd_pos
        overlay = _render_generic_overlay(fr, entities, overlay_cmd_pos)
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
        self._compile_dom_from_vision(fr, parsed, entities, cli_rt, ontology, replace_all=False)
        for gv in ontology.composite_verbs:
            if gv not in cli_rt.enabled_verbs:
                cli_rt.enabled_verbs.append(gv)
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
            "blocked": bool(total_disp < min(0.030, 0.32 * float(dist))),
        }

    def _phase0_probe_and_synthesize_base_cli(
        self,
        hal: BaseManipulatorHAL,
        task_instruction: str,
        entities: Dict[str, Dict[str, Any]],
        cli_rt: DynamicCLIRuntime,
        ontology: CLIOntologyEngine,
        axes_hint: str = "",
    ) -> Dict[str, Any]:
        """Phase 0: Non-Destructive Environment & Task Probing -> Synthesize Base CLI BEFORE Manipulation!

        Step 0A: Embodiment + global 3D physical factor inspection (`span_fit`, `cavity_drop_m`, `reach_xy_m`).
        Step 0B: Active non-contact `eye_in_hand` sensor hover probe over 1-2 high-priority / geometrically
                 nontrivial task entities (+14.5cm above tabletop objects or 13cm standoff facing handles,
                 `gripper_close=False`, zero object disturbance!) to measure zero-parallax 3D extent,
                 hollow cavity relief, and `.rim` / `.handle` sub-anchors.
        Step 0C: 1 pure-text `Qwen4` Phase-0 CLI Architect call (`0` images) synthesizing scene/task-grounded
                 CLI classes, overrides, and composite atomic-unit Base CLI verbs (`define_cli_verbs`)!
        """
        steps_before = hal.get_steps_used()
        fr0 = hal.get_frame()
        has_wrist = fr0.wrist_depth is not None and fr0.wrist_deproject_fn is not None
        embodiment_spec = (
            f"suite={hal.suite_name} | mobile_base={hal.has_mobile_base} | "
            f"wrist_rgbd={has_wrist} | max_jaw_span=0.078m | "
            f"ee_start=({fr0.ee_pos[0]:+.3f},{fr0.ee_pos[1]:+.3f},{fr0.ee_pos[2]:+.3f})"
        )

        # --- Step 0B: Budget- & Geometry-Aware Active Non-Contact Sensor Hover Probe ---
        probed_ids: List[str] = []
        rem_steps = max(0, int(getattr(hal, "max_steps", 400)) - hal.get_steps_used())
        tight_budget = rem_steps <= 370
        if has_wrist and entities:
            task_toks = set(re.findall(r"[a-z0-9]+", task_instruction.lower()))
            scored: List[Tuple[float, str]] = []
            for eid, ent in entities.items():
                if ent.get("probed"):
                    continue
                pf = ent.get("physical_factors") or {}
                reach_xy = float(pf.get("reach_xy_m", np.linalg.norm(ent["pos"][:2] - fr0.ee_pos[:2])))
                if reach_xy > 0.72:
                    continue
                cspec = ent.get("class_spec") or {}
                is_wide_or_hollow = (
                    ent.get("cli_class") in ("rimmed_hollow", "handled_vessel")
                    or cspec.get("span_fit") == "rim_required"
                    or float(pf.get("cavity_drop_m", 0.0)) >= 0.014
                    or float(pf.get("min_xy_m", 0.0)) >= 0.068
                )
                eid_toks = set(eid.split("_"))
                sc = 0.0
                if eid_toks & task_toks:
                    sc += 4.0
                if is_wide_or_hollow:
                    sc += 3.5
                if ent.get("role") in ("handle", "knob", "button", "switch"):
                    sc += 2.5
                elif ent.get("role") == "object":
                    sc += 1.2
                # Always probe at least the #1 primary task target (`max_probes=1` on tight budgets, `2` otherwise)!
                if sc >= 3.5:
                    scored.append((sc, eid))
            scored.sort(key=lambda x: -x[0])
            max_probes = 1 if tight_budget else 2
            for _, eid in scored[:max_probes]:
                if hal.is_done_budget():
                    break
                ent = entities[eid]
                is_top = ent.get("role") not in ("handle",)
                fr_cur = hal.get_frame()
                if is_top:
                    R_hover = hal.default_top_rot
                    hover_p = np.array(
                        [ent["pos"][0], ent["pos"][1], max(float(ent["z_top"]), float(ent["pos"][2])) + 0.145],
                        dtype=np.float64,
                    )
                else:
                    R_hover = _orientation_for_approach("front", ent["pos"], fr_cur.ee_pos, hal.default_top_rot)
                    hover_p = ent["pos"] - R_hover[:, 2] * 0.13 + np.array([0.0, 0.0, 0.015], dtype=np.float64)
                hal.step_cartesian(hover_p, R_hover, gripper_close=False, max_substeps=24, vel_limit=0.28)
                if update_entity_from_wrist_probe(ent, hal.get_frame(), ontology, is_top=is_top):
                    probed_ids.append(eid)

        # --- Step 0C: Synthesize Task-Grounded Base CLI via Pure-Text Qwen4 Architect ---
        ent_lines = []
        for eid, ent in entities.items():
            pf = ent.get("physical_factors") or {}
            cs = ent.get("class_spec") or {}
            ex = ent["extent"]
            ent_lines.append(
                f"- #{eid} (role={ent['role']}, class={ent['cli_class']}, probed={bool(ent.get('probed'))}): "
                f"size=({ex[0]:.3f},{ex[1]:.3f},{ex[2]:.3f})m, cavity_drop={float(pf.get('cavity_drop_m',0.0)):.3f}m, "
                f"span_fit={cs.get('span_fit','direct')}, pre_jaw={float(cs.get('pre_jaw_m',0.075)):.3f}m, "
                f"sites={cs.get('sites',['center'])}, reach_xy={float(pf.get('reach_xy_m',0.0)):.2f}m"
            )
        probed_block = "\n".join(ent_lines) if ent_lines else "(no entities detected yet)"
        synth_prompt = PHASE0_BASE_CLI_SYNTH_PROMPT.format(
            task=task_instruction,
            embodiment_spec=embodiment_spec,
            axes_hint=axes_hint or "up=+Z",
            probed_entities_block=probed_block,
            mobile_base_hint=(" | `base_unit --to=#<id>` (ONLY when reach_xy > 0.78m)" if hal.has_mobile_base else " (FIXED-BASE ARM: NEVER emit base_unit or nav_vec!)"),
            class_names=list(ontology.classes.keys())[:18],
            verb_names=list(ontology.composite_verbs.keys())[:12],
        )

        t_s0 = time.perf_counter()
        synth_classes: List[str] = []
        synth_verbs: List[str] = []
        base_cli_plan = ""
        try:
            oai = openai.OpenAI(base_url=self.vllm_base_url, api_key="EMPTY", timeout=20.0)
            resp = oai.chat.completions.create(
                model=self.vllm_model,
                messages=[{"role": "user", "content": synth_prompt}],
                temperature=0.05,
                max_tokens=768,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            raw_txt = strip_think_tags(resp.choices[0].message.content or "").strip()
            fence_m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_txt, flags=re.DOTALL)
            if fence_m:
                p0_data = json.loads(fence_m.group(1))
            else:
                m_json = re.search(r"\{.*\}", raw_txt, flags=re.DOTALL)
                p0_data = json.loads(m_json.group(0)) if m_json else {}
            if isinstance(p0_data, dict):
                dc = p0_data.get("define_classes")
                if isinstance(dc, dict):
                    for cname, cspec in list(dc.items())[:4]:
                        if isinstance(cspec, dict):
                            reg_c = ontology.register_class(cname, cspec, source="phase0")
                            if reg_c:
                                synth_classes.append(reg_c)
                ov = p0_data.get("entity_class_overrides")
                if isinstance(ov, dict):
                    for raw_eid, target_cls in ov.items():
                        eid_m = self._resolve_entity(str(raw_eid), entities)
                        tcls = re.sub(r"[^a-z0-9_]+", "_", str(target_cls).strip().lower()).strip("_")
                        if eid_m and tcls in ontology.classes:
                            ent_m = entities[eid_m]
                            cn_new, cs_new = ontology.classify_entity(
                                eid_m,
                                ent_m["role"],
                                ent_m["extent"],
                                explicit_class=tcls,
                                physical_factors=ent_m.get("physical_factors"),
                            )
                            ent_m["cli_class"] = cn_new
                            ent_m["class_spec"] = cs_new
                dv = p0_data.get("define_cli_verbs")
                if isinstance(dv, dict):
                    for vname, vspec in list(dv.items())[:4]:
                        reg_v = ""
                        if isinstance(vspec, str) and "--pos=" not in vspec:
                            reg_v = ontology.register_composite_verb(vname, vspec, source="phase0")
                        elif isinstance(vspec, dict) and vspec.get("body") and "--pos=" not in str(vspec.get("body")):
                            reg_v = ontology.register_composite_verb(
                                vname,
                                str(vspec["body"]),
                                params=vspec.get("params"),
                                description=str(vspec.get("description", "")),
                                source="phase0",
                            )
                        if reg_v:
                            if reg_v not in cli_rt.enabled_verbs:
                                cli_rt.enabled_verbs.append(reg_v)
                            synth_verbs.append(reg_v)
                base_cli_plan = str(p0_data.get("base_cli_plan") or "").strip()[:220]
        except Exception:
            pass
        synth_ms = round((time.perf_counter() - t_s0) * 1000.0, 1)
        return {
            "embodiment_spec": embodiment_spec,
            "probed_ids": probed_ids,
            "probe_steps": hal.get_steps_used() - steps_before,
            "synth_ms": synth_ms,
            "synthesized_classes": synth_classes,
            "synthesized_verbs": synth_verbs,
            "base_cli_plan": base_cli_plan,
        }

    def _expand_cli_pipeline(
        self,
        cmd_line: str,
        ontology: CLIOntologyEngine,
        cli_rt: DynamicCLIRuntime,
        max_depth: int = 2,
    ) -> Tuple[List[str], List[str]]:
        """Split `;`-chained CLI commands and recursively expand composite Base/Grown CLI verbs into atomic units.
        Returns (expanded_segments, invoked_composite_verb_names).
        """
        raw_segs = split_cli_pipeline(cmd_line)
        invoked_composites: List[str] = []
        for _ in range(max_depth):
            next_segs: List[str] = []
            changed = False
            for seg in raw_segs:
                seg_exp = cli_rt.expand_alias(seg)
                try:
                    stoks = shlex.split(seg_exp)
                except Exception:
                    stoks = seg_exp.split()
                if not stoks:
                    continue
                sv = stoks[0].lower()
                spos, sflags = _parse_flags_universal(stoks[1:]) if len(stoks) > 1 else ([], {})
                expanded = ontology.expand_composite_call(sv, spos, sflags)
                if expanded:
                    if sv not in invoked_composites:
                        invoked_composites.append(sv)
                    next_segs.extend(expanded)
                    changed = True
                else:
                    next_segs.append(seg_exp)
            raw_segs = next_segs
            if not changed:
                break
        return raw_segs, invoked_composites

    def run_episode(
        self,
        hal: BaseManipulatorHAL,
        task_instruction: str,
        early_stop_fn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run one complete episode/subtask strictly through WorldShell v5.1:
        Phase 0 (Probe Environment & Task -> Form Base CLI) -> Pure-Text Multi-Unit CLI Execution + Sparse Vis2CLI.
        """
        t0_wall = time.perf_counter()
        ontology = CLIOntologyEngine()
        verbs = list(BASE_UNIVERSAL_VERBS)
        if hal.has_mobile_base:
            verbs.extend(["nav_vec", "base_unit"])
        for gv in ontology.composite_verbs:
            if gv not in verbs:
                verbs.append(gv)

        cli_rt = DynamicCLIRuntime(base_verbs=verbs)
        gate = VisionGatePolicy(
            conf_threshold=self.conf_threshold,
            max_sparse_calls=self.max_sparse_calls,
            min_conf_cooldown_turns=1,
        )
        entities: Dict[str, Dict[str, Any]] = {}
        holding_id: Optional[str] = None
        last_anchored_id: Optional[str] = None
        last_cmd_pos: Optional[np.ndarray] = None
        last_feedback = "INIT"
        consec_traps = 0
        total_traps = 0
        cli_patches_applied = 0
        pure_text_turns = 0
        total_turns = 0
        atomic_units_executed = 0
        ontology_promoted = 0
        wrist_align_3d_hits = 0
        wrist_vis2cli_calls = 0
        compliant_arc_adaptations = 0
        ttft_list: List[float] = []
        transcript: List[str] = []

        # --- Phase 0 (Part 1): t=0 Global RGB-D Perception (1 local Qwen4 Vision call, $0.00 cost) ---
        fr0 = hal.get_frame()
        axes_hint = self._compute_world_axes_hint(fr0)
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
        n_ent = self._compile_dom_from_vision(fr0, parsed0, entities, cli_rt, ontology, replace_all=True)
        gate.calls_t0 = 1
        subgoal_hint = str(parsed0.get("subgoal_hint") or "")

        # --- Phase 0 (Part 2 & 3): Active Non-Contact Environment Probe -> Synthesize Base CLI First! ---
        phase0_info = self._phase0_probe_and_synthesize_base_cli(
            hal, task_instruction, entities, cli_rt, ontology, axes_hint=axes_hint
        )
        wrist_align_3d_hits += len(phase0_info["probed_ids"])
        transcript.append(
            f"P00 [PROBE->BASE_CLI] probed={phase0_info['probed_ids']} "
            f"+classes={phase0_info['synthesized_classes']} +verbs={phase0_info['synthesized_verbs']} "
            f"plan={phase0_info['base_cli_plan'][:80]}"
        )

        # Initialize fresh pure-text LLM history (0 runtime images!)
        llm = PureTextVLLMClient(
            system_prompt=UNIVERSAL_SYSTEM_PROMPT,
            base_url=self.vllm_base_url,
            model=self.vllm_model,
            max_tokens=180,
        )
        fr_ready = hal.get_frame()
        p0_header = (
            f"PHASE0_PROBED_EMBODIMENT: {phase0_info['embodiment_spec']} | probed_entities={phase0_info['probed_ids']}\n"
        )
        if phase0_info["base_cli_plan"]:
            p0_header += f"PHASE0_BASE_CLI_BLUEPRINT: {phase0_info['base_cli_plan']}\n"
        init_msg = (
            f"TASK: {task_instruction}\n"
            f"SUBGOAL_HINT: {subgoal_hint}\n"
            + p0_header
            + self._format_dom_summary(fr_ready, entities, cli_rt, ontology, holding_id, axes_hint)
            + "\nBase CLI is ready. Emit your first CLI command (or `;`-chained atomic-unit pipeline) followed by `| conf=0.xx`."
        )
        next_user_msg = init_msg

        for turn in range(self.max_cli_turns):
            if hal.is_done_budget():
                break
            if early_stop_fn is not None and early_stop_fn():
                break

            if len(llm.messages) > 16:
                llm.trim_history(keep_tail=6)

            allowed_now = sorted(set(verbs) | set(cli_rt.enabled_verbs) | set(ontology.composite_verbs.keys()) | set(ATOMIC_CLI_UNITS))
            dec = llm.step_cli(next_user_msg)
            ttft_list.append(float(dec.ttft_ms))
            first_line = _extract_universal_cli_line(dec.raw_output, allowed_now)
            clean_cmd, model_conf, _ = parse_cli_and_confidence(first_line, default_conf=0.80)
            clean_cmd = cli_rt.expand_alias(clean_cmd)
            if llm.messages and llm.messages[-1].get("role") == "assistant":
                llm.messages[-1]["content"] = f"{clean_cmd} | conf={model_conf:.2f}"
            gate.record_conf(model_conf)

            raw_first_seg = split_cli_pipeline(clean_cmd)[0] if split_cli_pipeline(clean_cmd) else clean_cmd
            try:
                first_toks = shlex.split(raw_first_seg)
            except Exception:
                first_toks = raw_first_seg.split()
            first_verb = first_toks[0].lower() if first_toks else "status"

            # --- Tool-side pre-execution VisionGatePolicy check ---
            open_pre, pre_reason = gate.should_open_before_exec(model_conf, turn, first_verb)
            if open_pre:
                vinfo = self._run_sparse_vis2cli(
                    hal, task_instruction, entities, cli_rt, ontology, gate, pre_reason, last_feedback, last_cmd_pos, turn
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
                    + self._format_dom_summary(fr_now, entities, cli_rt, ontology, holding_id, axes_hint)
                    + "\nIssue next CLI command | conf=0.xx:"
                )
                continue

            if first_verb in ("done", "exit", "quit"):
                transcript.append(f"T{turn:02d} done | conf={model_conf:.2f}")
                break

            # --- Execute Physical CLI Pipeline (Atomic Units + Composite Base CLI + Class-Aware Vector Verbs) ---
            total_turns += 1
            pure_text_turns += 1
            pipeline_segs, invoked_composites = self._expand_cli_pipeline(clean_cmd, ontology, cli_rt)
            trap_flag = False
            blocked_flag = False
            verified_transition = False
            macro_verbs_run = 0
            TIER1_MACROS = {"grasp_vec", "carry_vec", "pull_vec", "push_vec", "turn_vec"}
            fb_parts: List[str] = []

            for seg_idx, seg_cmd in enumerate(pipeline_segs):
                if hal.is_done_budget() or (early_stop_fn is not None and early_stop_fn()):
                    break
                try:
                    toks = shlex.split(seg_cmd)
                except Exception:
                    toks = seg_cmd.split()
                if not toks:
                    continue
                verb = toks[0].lower()
                # Closed-loop invariant: execute at most ONE Tier-1 macro per turn (allowing an immediate post-grasp wrist_unit rotation),
                # returning live sensor feedback before any second macro runs!
                if macro_verbs_run >= 1 and verb != "wrist_unit":
                    fb_parts.append("(deferred next macro to closed-loop turn)")
                    break
                if verb in TIER1_MACROS:
                    macro_verbs_run += 1
                pos_args, flags = _parse_flags_universal(toks[1:]) if len(toks) > 1 else ([], {})
                if verb in ("done", "exit", "quit"):
                    break

                fr = hal.get_frame()
                vel_scale = float(cli_rt.vel_scale)
                clear_z_add = float(cli_rt.clear_z_add)
                vel_cmd = _safe_float(flags.get("vel") or flags.get("speed"), 0.22) * vel_scale
                seg_fb = ""

                # =========================================================================
                # TIER-0 FUNDAMENTAL CLI ATOMIC UNITS & SELF-GROWING META-PRIMITIVES
                # =========================================================================
                if verb == "def_class":
                    atomic_units_executed += 1
                    cname_raw = pos_args[0] if pos_args else flags.get("name", "")
                    kws = [x.strip() for x in flags.get("keywords", "").split(",") if x.strip()]
                    sites_l = [x.strip() for x in flags.get("sites", "").split(",") if x.strip()]
                    cspec_new: Dict[str, Any] = {
                        "base": flags.get("base", "compact_solid"),
                        "grasp_site": flags.get("grasp_site"),
                        "pre_jaw_m": _safe_float(flags.get("pre_jaw"), 0.060) if "pre_jaw" in flags else None,
                        "approach": flags.get("approach"),
                        "compliance": flags.get("compliance"),
                        "yaw_mode": flags.get("yaw_mode"),
                        "sites": sites_l or None,
                        "keywords": kws,
                    }
                    reg_c = ontology.register_class(cname_raw, cspec_new, source="llm_def_class")
                    if reg_c:
                        for eid_k, ent_k in entities.items():
                            if any(kw in eid_k for kw in kws):
                                cn2, cs2 = ontology.classify_entity(
                                    eid_k, ent_k["role"], ent_k["extent"], explicit_class=reg_c, physical_factors=ent_k.get("physical_factors")
                                )
                                ent_k["cli_class"] = cn2
                                ent_k["class_spec"] = cs2
                        seg_fb = f"OK def_class {reg_c}"
                    else:
                        trap_flag = True
                        seg_fb = f"[TRAP_SYNTAX] invalid def_class `{seg_cmd}`"

                elif verb == "def_cli":
                    atomic_units_executed += 1
                    vname_raw = pos_args[0] if pos_args else flags.get("name", "")
                    body_raw = flags.get("body", "")
                    reg_v = ontology.register_composite_verb(vname_raw, body_raw, source="llm_def_cli")
                    if reg_v:
                        if reg_v not in cli_rt.enabled_verbs:
                            cli_rt.enabled_verbs.append(reg_v)
                        seg_fb = f"OK def_cli {reg_v}"
                    else:
                        trap_flag = True
                        seg_fb = f"[TRAP_SYNTAX] invalid def_cli `{seg_cmd}`"

                elif verb == "jaw_unit":
                    atomic_units_executed += 1
                    st_jaw = (flags.get("state") or (pos_args[0] if pos_args else "")).strip().lower()
                    force_lvl = flags.get("force", "firm").lower()
                    if "width" in flags and st_jaw != "close":
                        w_m = float(np.clip(_safe_float(flags.get("width"), 0.065), 0.002, 0.080))
                        gr = hal.actuate_gripper(close=False, steps=8, target_width=w_m)
                        seg_fb = f"OK jaw_unit width={gr['span_m']:.3f}m"
                    elif st_jaw == "close":
                        steps_c = 18 if force_lvl == "max" else (14 if force_lvl == "firm" else 10)
                        gr = hal.actuate_gripper(close=True, steps=steps_c)
                        gate.mark_physical_action()
                        if gr["holding"]:
                            verified_transition = True
                            if last_anchored_id and last_anchored_id in entities:
                                holding_id = last_anchored_id
                            else:
                                best_d, best_id = 0.11, None
                                ee_now = hal.get_frame().ee_pos
                                for k_e, v_e in entities.items():
                                    d_e = float(np.linalg.norm(v_e["pos"] - ee_now))
                                    if d_e < best_d:
                                        best_d, best_id = d_e, k_e
                                holding_id = best_id or holding_id
                            seg_fb = f"OK jaw_unit closed holding={holding_id or 'contact'} span={gr['span_m']:.3f}m"
                        else:
                            # If last_anchored_id was a recessed handle/knob, auto-advance +2.2cm along tool forward axis and re-grip once!
                            if last_anchored_id and entities.get(last_anchored_id, {}).get("role") in ("handle", "knob"):
                                fr_h = hal.get_frame()
                                hal.actuate_gripper(close=False, steps=5)
                                deeper_h = fr_h.ee_pos + fr_h.ee_rot[:, 2] * 0.022
                                hal.step_cartesian(deeper_h, fr_h.ee_rot, gripper_close=False, max_substeps=18, vel_limit=0.16)
                                gr2 = hal.actuate_gripper(close=True, steps=steps_c)
                                holding_id = last_anchored_id
                                seg_fb = f"OK jaw_unit engaged #{last_anchored_id} span={gr2['span_m']:.3f}m"
                            else:
                                trap_flag = True
                                seg_fb = f"[TRAP_GRASP_MISS] jaw_unit closed empty span={gr['span_m']:.3f}m"
                    else:
                        gr = hal.actuate_gripper(close=False, steps=10)
                        if holding_id and holding_id in entities:
                            entities[holding_id]["pos"] = hal.get_frame().ee_pos.copy()
                        holding_id = None
                        gate.mark_physical_action()
                        seg_fb = f"OK jaw_unit opened span={gr['span_m']:.3f}m"

                elif verb == "pose_unit":
                    atomic_units_executed += 1
                    anc_raw = flags.get("anchor") or (pos_args[0] if pos_args else "")
                    rel_v = _parse_vec3(flags.get("rel"))
                    off_v = _parse_vec3(flags.get("offset"))
                    stiff = flags.get("stiffness", "med").lower()
                    v_lim = vel_cmd * (0.72 if stiff == "soft" else (1.12 if stiff == "stiff" else 0.92))
                    grip_keep = (holding_id is not None) or (fr.gripper_open < 0.22)
                    if anc_raw:
                        aid, asite = self._resolve_entity_and_site(anc_raw, entities)
                        if not aid:
                            trap_flag = True
                            seg_fb = f"[TRAP_NO_ENTITY] unknown anchor `{anc_raw}`"
                        else:
                            last_anchored_id = aid
                            ent_a = entities[aid]
                            cs_a = ent_a.get("class_spec") or {}
                            sub_p, sub_info = resolve_entity_sub_anchor(
                                ent_a, asite, fr, cli_rt.get_anchor_offset(aid), default_top_rot=hal.default_top_rot
                            )
                            # Enclosed cavities (drawer/microwave/oven/shelf under an upper ceiling) physically forbid vertical top descent!
                            ap_u = flags.get("approach", str(cs_a.get("approach") or "top")).lower()
                            if ent_a.get("cli_class") == "enclosed_cavity" and ap_u == "top":
                                ap_u = "front"
                            yaw_u = flags.get("yaw", str(cs_a.get("yaw_mode") or "auto")).lower()
                            if yaw_u == "radial" and sub_info.get("yaw_rad") is not None:
                                y_rad = float(sub_info["yaw_rad"])
                            elif yaw_u in ("auto", "minor_axis"):
                                if sub_info.get("yaw_rad") is not None:
                                    y_rad = float(sub_info["yaw_rad"])
                                else:
                                    maj = math.radians(float(ent_a.get("yaw_deg", 0.0)))
                                    minor_xy = np.array([-math.sin(maj), math.cos(maj)], dtype=np.float64)
                                    y_rad = compute_jaw_align_yaw(minor_xy, hal.default_top_rot)
                            else:
                                y_rad = math.radians(_safe_float(yaw_u, 0.0))
                            R_u = _orientation_for_approach(
                                ap_u, sub_p, fr.ee_pos, hal.default_top_rot, yaw_rad=y_rad, entity_role=ent_a["role"]
                            )
                            if "pitch" in flags or "roll" in flags:
                                dp = math.radians(_safe_float(flags.get("pitch"), 0.0))
                                dr = math.radians(_safe_float(flags.get("roll"), 0.0))
                                R_u = R_u @ Rotation.from_euler("xy", [dp, dr]).as_matrix()
                            if ap_u != "top" and np.linalg.norm(off_v) > 1e-5:
                                # Frame-aware front offset: offset[0] along approach fwd, offset[1] lateral, offset[2] world Z
                                fwd_u = R_u[:, 2]
                                lat_u = np.cross(np.array([0.0, 0.0, 1.0]), fwd_u)
                                ln = float(np.linalg.norm(lat_u))
                                lat_u = lat_u / ln if ln > 1e-4 else np.array([0.0, 1.0, 0.0])
                                tgt_u = sub_p + fwd_u * off_v[0] + lat_u * off_v[1] + np.array([0.0, 0.0, off_v[2]]) + rel_v
                            else:
                                tgt_u = sub_p + off_v + rel_v
                            last_cmd_pos = tgt_u.copy()
                            r_u = hal.step_cartesian(tgt_u, R_u, gripper_close=grip_keep, vel_limit=v_lim)
                            gate.mark_physical_action()
                            if r_u["blocked"]:
                                blocked_flag = True
                                trap_flag = True
                                seg_fb = f"[TRAP_BLOCKED] pose_unit #{aid}.{sub_info['site']} err={r_u['track_err']*1000:.0f}mm"
                            else:
                                seg_fb = f"OK pose_unit #{aid}.{sub_info['site']} err={r_u['track_err']*1000:.0f}mm"
                    else:
                        tgt_u = fr.ee_pos + rel_v + off_v
                        last_cmd_pos = tgt_u.copy()
                        r_u = hal.step_cartesian(tgt_u, fr.ee_rot, gripper_close=grip_keep, vel_limit=v_lim)
                        gate.mark_physical_action()
                        if r_u["blocked"]:
                            blocked_flag = True
                            trap_flag = True
                            seg_fb = f"[TRAP_BLOCKED] pose_unit rel err={r_u['track_err']*1000:.0f}mm"
                        else:
                            seg_fb = f"OK pose_unit rel err={r_u['track_err']*1000:.0f}mm"

                elif verb == "wrist_unit":
                    atomic_units_executed += 1
                    dy = math.radians(_safe_float(flags.get("dyaw"), 0.0))
                    dp = math.radians(_safe_float(flags.get("dpitch"), 0.0))
                    dr = math.radians(_safe_float(flags.get("droll"), 0.0))
                    R_w = rot_z(dy) @ fr.ee_rot @ Rotation.from_euler("xy", [dp, dr]).as_matrix()
                    grip_keep = (holding_id is not None) or (fr.gripper_open < 0.22)
                    r_w = hal.step_cartesian(fr.ee_pos, R_w, gripper_close=grip_keep, max_substeps=28, vel_limit=vel_cmd * 0.75)
                    gate.mark_physical_action()
                    seg_fb = f"OK wrist_unit err={r_w['track_err']*1000:.0f}mm"

                elif verb == "compliance_unit":
                    atomic_units_executed += 1
                    dvec = _parse_vec3(flags.get("dir"), (0.0, -1.0, 0.0))
                    dn = float(np.linalg.norm(dvec))
                    dvec = dvec / dn if dn > 1e-6 else np.array([0.0, -1.0, 0.0])
                    dist = _safe_float(flags.get("dist"), 0.14)
                    arc_deg = _safe_float(flags.get("arc_deg"), 0.0)
                    grip_keep = (holding_id is not None) or (fr.gripper_open < 0.25)
                    art = self._execute_compliant_articulation(
                        hal, cur_R=fr.ee_rot, dvec=dvec, dist=dist, arc_deg=arc_deg, gripper_close=grip_keep, vel_cmd=vel_cmd
                    )
                    compliant_arc_adaptations += int(art["arc_adaptations"])
                    last_cmd_pos = art["final_pos"].copy()
                    gate.mark_physical_action()
                    if art["blocked"]:
                        blocked_flag = True
                        trap_flag = True
                        seg_fb = f"[TRAP_BLOCKED] compliance_unit moved={art['total_disp']:.3f}m/{dist:.2f}m"
                    else:
                        verified_transition = True
                        seg_fb = f"OK compliance_unit moved={art['total_disp']:.3f}m arc_adapt={art['arc_adaptations']}"

                elif verb == "sense_unit":
                    atomic_units_executed += 1
                    sid = self._resolve_entity(flags.get("target") or (pos_args[0] if pos_args else ""), entities)
                    if not sid:
                        seg_fb = "OK sense_unit (no target)"
                    else:
                        ent_s = entities[sid]
                        if flags.get("hover", "false").lower() == "true":
                            hp = np.array([ent_s["pos"][0], ent_s["pos"][1], max(ent_s["z_top"], ent_s["pos"][2]) + 0.14])
                            hal.step_cartesian(hp, hal.default_top_rot, gripper_close=(holding_id is not None), max_substeps=24, vel_limit=0.26)
                        cam_mode = flags.get("cam", "wrist").lower()
                        ok_w = False
                        if cam_mode == "wrist":
                            ok_w = update_entity_from_wrist_probe(
                                ent_s, hal.get_frame(), ontology, is_top=(ent_s["role"] != "handle")
                            )
                            if ok_w:
                                wrist_align_3d_hits += 1
                        if not ok_w and ent_s.get("px"):
                            cx_s, cy_s = ent_s["px"]
                            p3_s, ext_s, _ = hal.get_frame().deproject_patch(cx_s, cy_s, bbox=ent_s.get("bbox"))
                            if p3_s is not None:
                                ent_s["pos"] = p3_s
                                if ext_s is not None:
                                    ent_s["extent"] = ext_s
                        seg_fb = f"OK sense_unit #{sid} class={ent_s['cli_class']} wrist={int(ok_w)}"

                elif verb in ("base_unit", "nav_vec"):
                    if not hal.has_mobile_base:
                        seg_fb = "OK fixed-base manipulator (no base move needed)"
                    else:
                        atomic_units_executed += 1
                        to_id = self._resolve_entity(flags.get("to") or (pos_args[0] if pos_args else ""), entities)
                        standoff = _safe_float(flags.get("standoff"), 0.65)
                        if to_id and fr.base_pos is not None:
                            ent_p = entities[to_id]["pos"]
                            dxy = ent_p[:2] - fr.base_pos[:2]
                            dist_xy = float(np.linalg.norm(dxy))
                            step_d = max(0.0, dist_xy - standoff)
                            dx = float(dxy[0] / max(dist_xy, 1e-4) * step_d)
                            dy = float(dxy[1] / max(dist_xy, 1e-4) * step_d)
                            des_yaw = math.atan2(float(dxy[1]), float(dxy[0]))
                            dyaw = (des_yaw - float(fr.base_yaw) + math.pi) % (2.0 * math.pi) - math.pi
                            r_nav = hal.step_mobile_base(dx, dy, float(dyaw))
                        else:
                            dv = _parse_vec3(flags.get("delta"))
                            r_nav = hal.step_mobile_base(float(dv[0]), float(dv[1]), math.radians(float(dv[2])))
                        gate.mark_physical_action()
                        seg_fb = f"OK base_unit {r_nav}"

                # =========================================================================
                # TIER-1 CLASS-AWARE PHYSICAL VECTOR VERBS
                # =========================================================================
                elif verb == "grasp_vec":
                    raw_t = pos_args[0] if pos_args else flags.get("target", "")
                    eid, req_site = self._resolve_entity_and_site(raw_t, entities)
                    if not eid:
                        trap_flag = True
                        seg_fb = f"[TRAP_NO_ENTITY] unknown target in `{seg_cmd}`. Known: {list(entities.keys())}"
                    else:
                        last_anchored_id = eid
                        ent = entities[eid]
                        cspec = ent.get("class_spec") or {}
                        off = _parse_vec3(flags.get("offset"))
                        sub_p, sub_info = resolve_entity_sub_anchor(
                            ent, req_site, fr, cli_rt.get_anchor_offset(eid), default_top_rot=hal.default_top_rot
                        )
                        tgt = sub_p + off
                        approach = flags.get("approach", str(cspec.get("approach") or "top")).lower()
                        yaw_raw = flags.get("yaw", str(cspec.get("yaw_mode") or "auto")).lower()
                        if sub_info["used_rim"] and sub_info.get("yaw_rad") is not None and yaw_raw in ("auto", "radial", "minor_axis"):
                            yaw_rad = float(sub_info["yaw_rad"])
                        elif yaw_raw in ("auto", "minor_axis"):
                            maj = math.radians(float(ent.get("yaw_deg", 0.0)))
                            minor_xy = np.array([-math.sin(maj), math.cos(maj)], dtype=np.float64)
                            yaw_rad = compute_jaw_align_yaw(minor_xy, hal.default_top_rot)
                        elif yaw_raw == "radial" and sub_info.get("yaw_rad") is not None:
                            yaw_rad = float(sub_info["yaw_rad"])
                        else:
                            yaw_rad = math.radians(_safe_float(yaw_raw, 0.0))

                        R_des = _orientation_for_approach(
                            approach, tgt, fr.ee_pos, hal.default_top_rot, yaw_rad=yaw_rad, entity_role=ent["role"]
                        )
                        pre_jaw = _safe_float(flags.get("width"), float(sub_info.get("pre_jaw_m", 0.072)))
                        hal.actuate_gripper(close=False, steps=7, target_width=pre_jaw)

                        use_top_traj = (approach == "top") or (approach == "side" and ent["role"] == "object")
                        if use_top_traj:
                            ray_xy = np.asarray(ent.get("ray_xy", [0.0, 0.0]), dtype=np.float64)
                            tgt_xy = tgt[:2].copy()
                            if (not sub_info["used_rim"]) and (not ent.get("probed")) and ent["role"] == "object" and float(np.linalg.norm(ray_xy)) > 0.5:
                                inward = min(0.018, 0.30 * float(np.min(ent["extent"][:2])))
                                tgt_xy = tgt_xy + ray_xy * inward
                            pre = np.array([tgt_xy[0], tgt_xy[1], max(tgt[2], ent["z_top"]) + float(cspec.get("clear_z_m", 0.12)) + clear_z_add])
                        else:
                            fwd = R_des[:, 2]
                            pre = tgt - fwd * 0.10 + np.array([0.0, 0.0, 0.01])

                        r1 = hal.step_cartesian(pre, R_des, gripper_close=False, vel_limit=vel_cmd)

                        w3d, wvis = 0, 0
                        if sub_info["used_rim"] and use_top_traj:
                            # Refresh overhead rim point directly from wrist point-cloud ring so we never pull off the thin wall!
                            if update_entity_from_wrist_probe(ent, hal.get_frame(), ontology, is_top=True):
                                w3d = 1
                                wrist_align_3d_hits += 1
                                sub_p2, sub_info2 = resolve_entity_sub_anchor(
                                    ent, "rim", hal.get_frame(), cli_rt.get_anchor_offset(eid), default_top_rot=hal.default_top_rot
                                )
                                tgt_w = sub_p2 + off
                                tgt_xy = tgt_w[:2].copy()
                                if sub_info2.get("yaw_rad") is not None:
                                    yaw_rad = float(sub_info2["yaw_rad"])
                                    R_des = _orientation_for_approach(
                                        approach, tgt_w, hal.get_frame().ee_pos, hal.default_top_rot, yaw_rad=yaw_rad, entity_role=ent["role"]
                                    )
                            else:
                                tgt_w = tgt.copy()
                        else:
                            tgt_w, w3d, wvis = self._wrist_align_target(
                                hal, task_instruction, ent, tgt, use_top_traj, model_conf, consec_traps, wrist_vis2cli_calls
                            )
                            wrist_align_3d_hits += w3d
                            wrist_vis2cli_calls += wvis
                            if yaw_raw in ("auto", "minor_axis") and use_top_traj and w3d:
                                maj = math.radians(float(ent.get("yaw_deg", 0.0)))
                                minor_xy = np.array([-math.sin(maj), math.cos(maj)], dtype=np.float64)
                                yaw_rad = compute_jaw_align_yaw(minor_xy, hal.default_top_rot)
                                R_des = _orientation_for_approach(
                                    approach, tgt_w, hal.get_frame().ee_pos, hal.default_top_rot, yaw_rad=yaw_rad, entity_role=ent["role"]
                                )

                        if use_top_traj:
                            if w3d or wvis:
                                tgt_xy = tgt_w[:2].copy()
                            if sub_info["used_rim"]:
                                z_grasp = max(ent["z_bot"] + 0.010, float(tgt_w[2]) - 0.004)
                            else:
                                z_grasp = max(ent["z_bot"] + 0.010, min(tgt_w[2] - 0.016, ent["z_top"] - 0.020))
                            if abs(off[2]) > 1e-4:
                                z_grasp = z_grasp + off[2]
                            grasp_p = np.array([tgt_xy[0], tgt_xy[1], z_grasp])
                        else:
                            fwd = R_des[:, 2]
                            grasp_p = tgt_w + fwd * 0.015

                        last_cmd_pos = grasp_p.copy()
                        r2 = hal.step_cartesian(grasp_p, R_des, gripper_close=False, vel_limit=vel_cmd * 0.85)
                        gr = hal.actuate_gripper(close=True, steps=15)
                        lift_p = grasp_p + np.array([0.0, 0.0, float(cspec.get("clear_z_m", 0.11)) + clear_z_add]) if use_top_traj else grasp_p
                        if use_top_traj:
                            hal.step_cartesian(lift_p, R_des, gripper_close=True, vel_limit=vel_cmd)
                        gate.mark_physical_action()
                        blocked_flag = blocked_flag or bool(r1["blocked"] or r2["blocked"])
                        if gr["holding"] or (ent["role"] in ("handle", "knob") and not r2["blocked"]):
                            holding_id = eid
                            verified_transition = True
                            if ent["role"] == "object":
                                cli_rt.clear_entity_anchor(eid)
                                # Record TCP height above object's bottom base so carry_vec never slams tall pots/cans into stove/table!
                                ent["held_dz_base"] = float(np.clip(grasp_p[2] - float(ent.get("z_bot", grasp_p[2] - 0.025)), 0.015, 0.165))
                                # Expire pre-grasp static rim probe because the object is now moving!
                                ent["probed"] = False
                                ent["probed_rim_pos"] = None
                                ent["probed_rim_radial_xy"] = None
                            seg_fb = (
                                f"OK grasped #{eid}.{sub_info['site']} [class={ent['cli_class']}] "
                                f"span={gr['span_m']:.3f}m err={r2['track_err']*1000:.0f}mm (wrist={w3d+wvis})"
                            )
                        else:
                            trap_flag = True
                            seg_fb = f"[TRAP_GRASP_MISS] #{eid}.{sub_info['site']} closed_span={gr['span_m']:.3f}m err={r2['track_err']*1000:.0f}mm"

                elif verb == "carry_vec":
                    dest_raw = flags.get("to") or (pos_args[0] if pos_args else "")
                    did, req_dsite = self._resolve_entity_and_site(dest_raw, entities)
                    if not did:
                        trap_flag = True
                        seg_fb = f"[TRAP_NO_DEST] unknown destination `{dest_raw}`. Known: {list(entities.keys())}"
                    else:
                        dest = entities[did]
                        dspec = dest.get("class_spec") or {}
                        # Default containers to .free_slot (multi-item bounce prevention) and cavities to .cavity!
                        eff_site = req_dsite or str(dspec.get("grasp_site") or "center")
                        sub_p, sub_info = resolve_entity_sub_anchor(
                            dest, eff_site, fr, cli_rt.get_anchor_offset(did), default_top_rot=hal.default_top_rot
                        )
                        off = _parse_vec3(flags.get("offset"))
                        tgt = sub_p + off
                        default_ap = "front" if dest.get("cli_class") == "enclosed_cavity" else "top"
                        approach = flags.get("approach", default_ap).lower()
                        # Physical roof-overhang guardrail: enclosed cavities cannot be entered vertically from top!
                        if dest.get("cli_class") == "enclosed_cavity" and approach == "top":
                            approach = "front"
                        cz = _safe_float(flags.get("clear_z"), float(dspec.get("clear_z_m", 0.14))) + clear_z_add
                        do_rel = flags.get("release", "true").lower() != "false"
                        held_dz = 0.022
                        if holding_id and holding_id in entities and entities[holding_id].get("held_dz_base") is not None:
                            held_dz = float(entities[holding_id]["held_dz_base"])
                        if approach == "top":
                            # Preserve current downward wrist yaw during aerial carry so held bowls/pots never twist 90 deg in mid-air!
                            R_des = fr.ee_rot.copy() if float(fr.ee_rot[2, 2]) < -0.75 else _orientation_for_approach("top", tgt, fr.ee_pos, hal.default_top_rot, yaw_rad=0.0)
                            surf_z = max(float(tgt[2]), float(dest["z_top"]))
                            if dest.get("cli_class") == "deep_receptacle":
                                # For tall-walled baskets/caddies/bins, dest["z_top"] is ALREADY the upper rim/handle 12cm above floor!
                                floor_z = float(dest.get("z_bot", surf_z - 0.08))
                                drop_z = max(floor_z + held_dz + 0.025, surf_z + 0.016)
                            else:
                                # Flat support (plate, stove burner, table): keep held object's bottom 1.6cm above support surface
                                drop_z = surf_z + held_dz + 0.016
                            pre_z = max(surf_z + cz, drop_z + 0.07)
                            cur_up = np.array([fr.ee_pos[0], fr.ee_pos[1], max(fr.ee_pos[2] + 0.06, pre_z - 0.04)])
                            pre = np.array([tgt[0], tgt[1], pre_z])
                            drop_p = np.array([tgt[0], tgt[1], drop_z])
                            hal.step_cartesian(cur_up, R_des, gripper_close=True, vel_limit=vel_cmd)
                            r1 = hal.step_cartesian(pre, R_des, gripper_close=True, vel_limit=vel_cmd)
                            r2 = hal.step_cartesian(drop_p, R_des, gripper_close=True, vel_limit=vel_cmd * 0.8)
                        else:
                            R_des = _orientation_for_approach(approach, tgt, fr.ee_pos, hal.default_top_rot, yaw_rad=0.0)
                            fwd = R_des[:, 2]
                            pre = tgt - fwd * 0.15
                            drop_p = tgt + np.array([0.0, 0.0, max(0.015, 0.45 * held_dz)])
                            r1 = hal.step_cartesian(pre, R_des, gripper_close=True, vel_limit=vel_cmd)
                            r2 = hal.step_cartesian(drop_p, R_des, gripper_close=True, vel_limit=vel_cmd * 0.75)

                        last_cmd_pos = drop_p.copy()
                        seg_blk = bool(r1["blocked"] or r2["blocked"])
                        blocked_flag = blocked_flag or seg_blk
                        if do_rel:
                            hal.actuate_gripper(close=False, steps=10)
                            hal.step_cartesian(pre, R_des, gripper_close=False, vel_limit=vel_cmd)
                            if holding_id and holding_id in entities:
                                entities[holding_id]["pos"] = drop_p.copy()
                                entities[holding_id]["state"] = f"at_{did}"
                                cli_rt.clear_entity_anchor(holding_id)
                            holding_id = None
                        gate.mark_physical_action()
                        if seg_blk:
                            trap_flag = True
                            seg_fb = f"[TRAP_BLOCKED] carry to #{did}.{sub_info['site']} err={r2['track_err']*1000:.0f}mm"
                        else:
                            seg_fb = f"OK carried to #{did}.{sub_info['site']} (approach={approach}) err={r2['track_err']*1000:.0f}mm"

                elif verb == "pull_vec":
                    hid = self._resolve_entity(pos_args[0] if pos_args else flags.get("target", ""), entities)
                    if not hid:
                        trap_flag = True
                        seg_fb = f"[TRAP_NO_HANDLE] unknown handle in `{seg_cmd}`"
                    else:
                        ent = entities[hid]
                        cspec = ent.get("class_spec") or {}
                        off = _parse_vec3(flags.get("offset"))
                        tgt = ent["pos"] + cli_rt.get_anchor_offset(hid) + off
                        dvec = _parse_vec3(flags.get("dir"), (0.0, -1.0, 0.0))
                        dn = float(np.linalg.norm(dvec))
                        dvec = dvec / dn if dn > 1e-6 else np.array([0.0, -1.0, 0.0])
                        dist = _safe_float(flags.get("dist"), 0.16)
                        arc_deg = _safe_float(flags.get("arc_deg"), 0.0)
                        approach = flags.get("approach", str(cspec.get("approach") or "front")).lower()
                        do_rel = flags.get("release", "true").lower() != "false"
                        R_des = _orientation_for_approach(approach, tgt, fr.ee_pos, hal.default_top_rot)

                        hal.actuate_gripper(close=False, steps=6, target_width=float(cspec.get("pre_jaw_m", 0.065)))
                        fwd = R_des[:, 2]
                        pre = tgt - fwd * 0.10 if approach != "top" else tgt + np.array([0.0, 0.0, 0.11])
                        hal.step_cartesian(pre, R_des, gripper_close=False, vel_limit=vel_cmd)
                        tgt, w3d, wvis = self._wrist_align_target(
                            hal, task_instruction, ent, tgt, (approach == "top"), model_conf, consec_traps, wrist_vis2cli_calls
                        )
                        wrist_align_3d_hits += w3d
                        wrist_vis2cli_calls += wvis
                        reach_p = (tgt + fwd * 0.012) if approach != "top" else (tgt - np.array([0.0, 0.0, 0.012]))
                        r_reach = hal.step_cartesian(reach_p, R_des, gripper_close=False, vel_limit=vel_cmd * 0.8)
                        gr_h = hal.actuate_gripper(close=True, steps=12)
                        if not gr_h["holding"] and not r_reach["blocked"]:
                            hal.actuate_gripper(close=False, steps=6)
                            deeper_p = reach_p + (fwd * 0.022 if approach != "top" else np.array([0.0, 0.0, -0.018]))
                            r_reach = hal.step_cartesian(deeper_p, R_des, gripper_close=False, max_substeps=20, vel_limit=vel_cmd * 0.7)
                            hal.actuate_gripper(close=True, steps=12)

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
                        seg_blk = bool(r_reach["blocked"] or art["blocked"])
                        blocked_flag = blocked_flag or seg_blk
                        if seg_blk:
                            trap_flag = True
                            seg_fb = f"[TRAP_BLOCKED] pull #{hid} moved={art['total_disp']:.3f}m/{dist:.2f}m arc_adapt={art['arc_adaptations']}"
                        else:
                            verified_transition = True
                            seg_fb = f"OK pulled #{hid} moved={art['total_disp']:.3f}m arc_adapt={art['arc_adaptations']} (wrist={w3d+wvis})"

                elif verb == "push_vec":
                    tid = self._resolve_entity(pos_args[0] if pos_args else flags.get("target", ""), entities)
                    if not tid:
                        trap_flag = True
                        seg_fb = f"[TRAP_NO_TARGET] unknown target in `{seg_cmd}`"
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
                            seg_blk = bool(art["blocked"])
                            disp_m = float(art["total_disp"])
                            err_mm = art["track_err"] * 1000.0
                        else:
                            end_p = tgt + dvec * dist
                            r_push = hal.step_cartesian(end_p, R_des, gripper_close=True, max_substeps=32, vel_limit=vel_cmd * 0.75)
                            seg_blk = bool(r_push["blocked"])
                            disp_m = dist
                            err_mm = r_push["track_err"] * 1000.0

                        blocked_flag = blocked_flag or seg_blk
                        last_cmd_pos = end_p.copy()
                        hal.step_cartesian(hal.get_frame().ee_pos + np.array([0.0, 0.0, 0.08]), R_des, gripper_close=True, vel_limit=vel_cmd)
                        gate.mark_physical_action()
                        ent["pos"] = end_p.copy()
                        if seg_blk:
                            trap_flag = True
                            seg_fb = f"[TRAP_BLOCKED] push #{tid} moved={disp_m:.3f}m err={err_mm:.0f}mm"
                        else:
                            verified_transition = True
                            seg_fb = f"OK pushed #{tid} moved={disp_m:.3f}m err={err_mm:.0f}mm"

                elif verb == "turn_vec":
                    kid = self._resolve_entity(pos_args[0] if pos_args else flags.get("target", ""), entities)
                    if not kid:
                        trap_flag = True
                        seg_fb = f"[TRAP_NO_KNOB] unknown knob in `{seg_cmd}`"
                    else:
                        ent = entities[kid]
                        tgt = ent["pos"] + cli_rt.get_anchor_offset(kid) + _parse_vec3(flags.get("offset"))
                        deg = _safe_float(flags.get("deg"), 90.0)
                        approach = flags.get("approach", "top").lower()
                        R_des = _orientation_for_approach(approach, tgt, fr.ee_pos, hal.default_top_rot)
                        hal.actuate_gripper(close=False, steps=6, target_width=0.052)
                        pre = tgt + np.array([0.0, 0.0, 0.09]) if approach == "top" else tgt - R_des[:, 2] * 0.08
                        hal.step_cartesian(pre, R_des, gripper_close=False, vel_limit=vel_cmd)
                        tgt, w3d, wvis = self._wrist_align_target(
                            hal, task_instruction, ent, tgt, (approach == "top"), model_conf, consec_traps, wrist_vis2cli_calls
                        )
                        wrist_align_3d_hits += w3d
                        wrist_vis2cli_calls += wvis
                        hal.step_cartesian(tgt, R_des, gripper_close=False, vel_limit=vel_cmd * 0.8)
                        hal.actuate_gripper(close=True, steps=10)
                        R_turn = R_des @ Rotation.from_rotvec(np.array([0.0, 0.0, math.radians(deg)])).as_matrix()
                        last_cmd_pos = tgt.copy()
                        r_t = hal.step_cartesian(tgt, R_turn, gripper_close=True, max_substeps=26, vel_limit=vel_cmd * 0.7)
                        hal.actuate_gripper(close=False, steps=8)
                        hal.step_cartesian(pre, R_des, gripper_close=False, vel_limit=vel_cmd)
                        gate.mark_physical_action()
                        seg_fb = f"OK turned #{kid} by {deg:+.0f}deg err={r_t['track_err']*1000:.0f}mm"

                elif verb == "move_vec":
                    vec = _parse_vec3(flags.get("vec") or (pos_args[0] if pos_args else None))
                    tgt = fr.ee_pos + vec
                    last_cmd_pos = tgt.copy()
                    r_m = hal.step_cartesian(tgt, fr.ee_rot, gripper_close=(holding_id is not None), vel_limit=vel_cmd)
                    gate.mark_physical_action()
                    if r_m["blocked"]:
                        blocked_flag = True
                        trap_flag = True
                        seg_fb = f"[TRAP_BLOCKED] move_vec err={r_m['track_err']*1000:.0f}mm"
                    else:
                        seg_fb = f"OK moved by ({vec[0]:+.3f},{vec[1]:+.3f},{vec[2]:+.3f}) err={r_m['track_err']*1000:.0f}mm"

                elif verb == "release_vec":
                    hal.actuate_gripper(close=False, steps=10)
                    hal.step_cartesian(fr.ee_pos + np.array([0.0, 0.0, 0.08]), fr.ee_rot, gripper_close=False, vel_limit=vel_cmd)
                    holding_id = None
                    gate.mark_physical_action()
                    seg_fb = "OK released gripper and retracted +8cm"

                elif verb == "park":
                    p_park = fr.ee_pos + np.array([0.0, 0.0, 0.14])
                    hal.step_cartesian(p_park, hal.default_top_rot, gripper_close=(holding_id is not None), vel_limit=vel_cmd)
                    seg_fb = "OK parked EE clear"

                elif verb == "probe_contact":
                    eid_p = self._resolve_entity(pos_args[0] if pos_args else "", entities)
                    if eid_p:
                        ent_p = entities[eid_p]
                        ok_wp = update_entity_from_wrist_probe(ent_p, fr, ontology, is_top=(ent_p["role"] != "handle"))
                        if not ok_wp and ent_p.get("px"):
                            cx_p, cy_p = ent_p["px"]
                            p3_p, _, _ = fr.deproject_patch(cx_p, cy_p, bbox=ent_p.get("bbox"))
                            if p3_p is not None:
                                ent_p["pos"] = p3_p
                        seg_fb = f"OK probed #{eid_p} pos={np.round(ent_p['pos'], 3).tolist()}"
                    else:
                        seg_fb = "OK probe_contact (no target)"
                else:
                    trap_flag = True
                    seg_fb = f"[TRAP_SYNTAX] unsupported verb `{verb}` in `{seg_cmd}`"

                fb_parts.append(seg_fb)
                if trap_flag:
                    break

            fb = " ; ".join(fb_parts) if fb_parts else "NOOP"
            if verified_transition and not trap_flag:
                ontology_promoted += ontology.promote_verified_growth(executed_verbs=invoked_composites)

            if trap_flag:
                consec_traps += 1
                total_traps += 1
            else:
                consec_traps = 0

            last_feedback = fb
            transcript.append(f"T{turn:02d} {clean_cmd} | conf={model_conf:.2f} -> {fb[:95]}")

            # --- Tool-side post-execution VisionGatePolicy check ---
            open_post, post_reason = gate.should_open_after_exec(
                anomaly_tag=("TRAP_BLOCKED" if blocked_flag else ""),
                consecutive_traps=consec_traps,
            )
            fr_after = hal.get_frame()
            if open_post:
                vinfo = self._run_sparse_vis2cli(
                    hal, task_instruction, entities, cli_rt, ontology, gate, post_reason, fb, last_cmd_pos, turn
                )
                if vinfo["patch_applied"]:
                    cli_patches_applied += 1
                consec_traps = 0
                fr_after = hal.get_frame()
                next_user_msg = (
                    f"EXEC_RESULT: {fb}\n"
                    f"[VIS2CLI_AUTO_RECOVERY reason={post_reason}] diagnosis={vinfo['diagnosis']} | "
                    f"discrepancies={vinfo['discrepancies']}\n"
                    + self._format_dom_summary(fr_after, entities, cli_rt, ontology, holding_id, axes_hint)
                    + "\nIssue next CLI command | conf=0.xx:"
                )
            else:
                next_user_msg = (
                    f"EXEC_RESULT: {fb}\n"
                    + self._format_dom_summary(fr_after, entities, cli_rt, ontology, holding_id, axes_hint)
                    + "\nIssue next CLI command | conf=0.xx:"
                )

        wall_s = time.perf_counter() - t0_wall
        vlm_calls = 1 + gate.sparse_calls_used + wrist_vis2cli_calls
        ctrl_steps = max(1, hal.get_steps_used())
        pure_pct = 100.0 * max(0, ctrl_steps - gate.sparse_calls_used - wrist_vis2cli_calls) / float(ctrl_steps)
        return {
            "agent": "WorldShellV5_1_ProbeFirstSelfGrowingAgent",
            "suite": hal.suite_name,
            "task": task_instruction,
            "vision_backend": "qwen4_local",
            "vlm_calls": vlm_calls,
            "local_qwen4_vision_calls": vlm_calls,
            "vlm_cost_usd": 0.0,
            "phase0_probed_entities": phase0_info["probed_ids"],
            "phase0_probe_steps": phase0_info["probe_steps"],
            "phase0_synth_ms": phase0_info["synth_ms"],
            "phase0_synthesized_classes": phase0_info["synthesized_classes"],
            "phase0_synthesized_verbs": phase0_info["synthesized_verbs"],
            "grown_classes_session": ontology.grown_classes_session,
            "grown_verbs_session": ontology.grown_verbs_session,
            "ontology_promoted": ontology_promoted,
            "atomic_units_executed": atomic_units_executed,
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
            "transcript_head": transcript[:16],
        }
