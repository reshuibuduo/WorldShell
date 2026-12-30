#!/usr/bin/env python3
"""worldshell_v4_ladder_agent.py - WorldShell v4 (Vis2CLI + Confidence-Gated Local Qwen4 Vision) for LADDER.

Unified LADDER `--agent` entry (`WorldShellV4Agent`) for `SimplerEnv-Long` (54 tasks / 1,296 eps),
`RobotArena-Long`, and `RoboLab-Long`:
1. Every routine pure-text CLI turn emits `<cmd> | conf=0.xx` (`0` runtime vision tokens to LLM!).
2. `VisionGatePolicy` (TOOL-side gate) opens 1 sparse local `Qwen/Qwen4-35B-A3B` Vision frame (~0.9s, $0.00 cost)
   ONLY when:
   - `model_conf < conf_threshold` (pre-action uncertainty interception), OR
   - real physical telemetry flags `[TRAP_BLOCKED]` (`track_err > 35mm`), `[TRAP_PLACE_SPILL_3D]`, or `2-TRAP`, OR
   - unverified `done` (Pre-`done` Self-Audit).
3. Annotated 1-frame overlay projects `#entity` markers, `X_cmd`, and `O_ee` (+ error arrow) via generic
   camera intrinsics/extrinsics.
4. Vision reverse-mutates the active CLI (`Vis2CLI` `cli_patch`: persistent `rebind_anchor`, live `guardrails`
   for vel/acc/jerk/clear_z, entity affordances/constraints/margins, dynamic `verbs_enable/disable`, and
   scene-scoped `define_alias`), then immediately evicts the image from history!

Switchable via env vars:
- `WORLDSHELL_VISION_BACKEND=qwen4_local | astra_t0_qwen4_sparse | astra_all` (default: `qwen4_local` = $0.00!)
- `WORLDSHELL_CONF_THRESHOLD=0.72`
- `WORLDSHELL_MAX_SPARSE=5`
"""
import json
import math
import os
import re
import shlex
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from llm_clients import PureTextVLLMClient
from motion_math import compute_trajectory_smoothness_metrics, rot_axis_angle, rot_z
from vis2cli_engine import (
    DynamicCLIRuntime,
    Vis2CLIVisionBackend,
    VisionGatePolicy,
    VisualOverlayRenderer,
    parse_cli_and_confidence,
)
from worldshell_agent import (
    ASTRA_COMPILE_PROMPT,
    HybridSmoothSE3Kernel,
    Perception3DSVD,
    WorldEntity3D,
    _parse_flags,
    _parse_vec3_opt,
    _wrap_yaw_deg,
)

_LOG_LOCK = threading.Lock()

BASE_LADDER_VERBS = [
    "grasp_vec",
    "rim_vec",
    "push_vec",
    "carry_vec",
    "move_vec",
    "probe_contact",
    "cal_vision",
    "done",
]


LADDER_V4_SYSTEM_PROMPT = """You are an embodied robot operator controlling a robotic manipulator strictly through `WorldShell v4` (`Vis2CLI` Motion-Vector CLI).
You operate in pure-text CLI mode (`0` vision tokens). The TOOL automatically opens 1 sparse local visual calibration frame whenever your confidence is low OR physical telemetry detects an anomaly (`[TRAP_BLOCKED]`, 3D spill, `2-TRAP`, or pre-`done` audit), and reverse-patches the CLI anchors, motion guardrails, affordances, and aliases for you!

OUTPUT FORMAT (STRICT — emit EXACTLY ONE raw CLI command line followed by `| conf=0.xx`, NO prose, NO markdown, NO `{`):
  grasp_vec #carrot --vel=0.22 --acc=1.5 --jerk=9.5 --blend_r=0.030 | conf=0.92

CONFIDENCE CALIBRATION RULE:
- Emit high `conf=0.85..0.98` when 3D coordinates are fresh and routine subgoals are proceeding cleanly.
- Emit low `conf=0.35..0.65` whenever you are uncertain about object pose, rim clearance, occlusion, or whether a previous drop/push succeeded — the TOOL will automatically open 1 sparse local frame and reverse-patch the CLI BEFORE executing a risky blind move!

AVAILABLE COMMANDS:
1. grasp_vec #<obj_id> --vel=0.22 --acc=1.5 --jerk=9.5 --blend_r=0.030 [--offset=(dx,dy,dz)] [--yaw=<deg|auto>] | conf=0.xx
2. rim_vec #<wide_obj_id> --roll=-30 --inset=0.008 --vel=0.16 | conf=0.xx
   For wide hollow bowls/pots whose span exceeds parallel jaws.
3. push_vec #<wide_obj_id> --to=#<flat_surface_id> --vel=0.15 | conf=0.xx
4. carry_vec --to=#<dest_id> --vel=0.24 --acc=1.6 --jerk=10.0 --blend_r=0.035 [--offset=(dx,dy,dz)] [--clear_z=0.10] | conf=0.xx
5. move_vec --vec=(dx,dy,dz) [--vel=0.20] | conf=0.xx
6. probe_contact #<obj_id> | conf=0.xx
   Zero-vision 3D depth-blob re-centering.
7. done | conf=0.xx
   Call ONLY when EVERY subgoal of TASK is complete!

RULES:
- Execute ALL subgoals in the EXACT order required by TASK (including relays like table->plate->bin).
- Skip objects already marked `on=#<its_target_dest>` unless TASK requires moving them again.
- Respect any `SCENE_ALIASES`, `GUARDRAILS`, `ACTIVE_VERBS`, and entity `constraints` injected by `Vis2CLI`!
- For objects marked `[WIDE_HOLLOW]`, prefer `rim_vec` -> `carry_vec` first.
"""


LADDER_QWEN4_T0_NORM1000_PROMPT = """You see a robot manipulation workspace.
Task instruction: "{task}"

Compile EVERY movable object and destination container/surface mentioned in the task into JSON for a 3D CLI robot controller, AND bind initial physical affordances & CLI constraints from the visual appearance!
Rules:
- Use concise snake_case IDs matching the task nouns (e.g. "carrot", "spoon", "eggplant", "apple", "banana", "lemon", "orange", "plate", "bin", "blue_towel", "purple_cloth", "yellow_cloth", "metal_pot", "blue_bowl"). Append _1, _2 for duplicates.
- "role": "object" for items to be moved; "container" for destinations (plates/bins/cloths/towels/pots/pans). If a bowl/pot is itself being moved, its role is "object".
- Coordinates MUST be normalized in [0, 1000] (0=left/top, 1000=right/bottom).
- "center": [x, y] on a solid graspable point (handle/rim for hollow bowls; center for destinations).
- "bbox": [x1, y1, x2, y2] tight bounding box in [0, 1000].

Return JSON ONLY:
{{
  "entities": [
    {{"id": "carrot", "role": "object", "center": [500, 600], "bbox": [450, 560, 550, 640], "on_dest": null, "affordance": "elongated_pick", "constraints": []}}
  ],
  "cli_patch": {{
    "guardrails": {{"vel_scale": 1.0, "clear_z_add": 0.0}},
    "entity_schema": {{}}
  }},
  "subgoal_hint": "ordered list of subgoals (obj -> dest)"
}}"""


LADDER_VIS2CLI_PATCH_NORM1000_PROMPT = """You are the Vis2CLI Visual Reverse-Compiler auditing a robot manipulation workspace.
Task instruction: "{task}"
Known entity IDs: {known_ids}
Trigger reason: "{reason}"
Last CLI action & telemetry: "{last_feedback}"
Overlay legend: yellow/green circles = current 3D World-DOM entities, red X_cmd = last commanded target, cyan O_ee = actual robot tip (orange line = tracking block error).

Inspect the image VERY CAREFULLY and reverse-patch the CLI so the blind pure-text controller closes the loop cleanly:
- Check if ANY required object fell/bounced OUTSIDE its destination bin/plate/cloth/towel (resting beside a bin or plate on the table is NOT inside/on it -> `on_dest: null`, `task_verified_complete: false`!).
- For objects genuinely dropped inside a deep walled bin and hidden by its walls (no longer visible on the table), do NOT invent a false table position; omit them or keep `on_dest: "<bin_id>"`.
- If `X_cmd` missed a container center or object, emit a corrective `rebind_anchor` offset in metres (e.g. `{{"bin": [0.025, -0.015, 0.0]}}`) and tighten `entity_schema` `margin_scale` (e.g. `0.35`).
- If collisions/knocks/slips occurred, patch `guardrails` (`vel_scale`, `acc_scale`, `clear_z_add`) or prune unsafe verbs (`verbs_disable`).
- If multiple remaining objects share the same calibrated destination, you may bind a scene-scoped alias in `define_alias`.
- ONLY set `"task_verified_complete": true` if EVERY required subgoal is genuinely complete with ZERO spilled/unmoved objects!

Return JSON ONLY with coordinates normalized in [0, 1000] (0=left/top, 1000=right/bottom):
{{
  "visual_diagnosis": "concise factual diagnosis of scene & any error",
  "task_verified_complete": false,
  "discrepancies": ["list any misplaced or unmoved objects"],
  "entities": [
    {{"id": "orange", "role": "object", "center": [400, 500], "bbox": [370, 470, 430, 530], "on_dest": null, "affordance": "round_fruit", "constraints": ["TOP_DOWN_GRASP"]}}
  ],
  "cli_patch": {{
    "rebind_anchor": {{}},
    "entity_schema": {{}},
    "guardrails": {{"vel_scale": 1.0, "acc_scale": 1.0, "clear_z_add": 0.0}},
    "verbs_enable": [],
    "verbs_disable": [],
    "define_alias": {{}}
  }},
  "subgoal_hint": "ordered list of ONLY remaining/failed subgoals"
}}"""


def _make_ladder_project_fn(arm: Any, camera: str):
    frame = arm._episode.observation.cameras.get(camera)
    img = (arm.observation.get("images") or {}).get(camera)
    if frame is None or img is None:
        return None
    H_img, W_img = img.shape[0], img.shape[1]
    H_d, W_d = frame.shape[0], frame.shape[1]
    sx = W_img / float(max(1, W_d))
    sy = H_img / float(max(1, H_d))
    T_bc = np.asarray(frame.base_from_camera, dtype=np.float64)
    R_cb = T_bc[:3, :3].T
    t_cb = -R_cb @ T_bc[:3, 3]
    K = getattr(frame, "intrinsics", None)
    if K is None:
        return None
    K = np.asarray(K, dtype=np.float64)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    def _proj(xyz: np.ndarray) -> Optional[Tuple[int, int]]:
        p_c = R_cb @ np.asarray(xyz, dtype=np.float64).reshape(3) + t_cb
        if p_c[2] <= 0.05:
            return None
        u_d = fx * p_c[0] / p_c[2] + cx
        v_d = fy * p_c[1] / p_c[2] + cy
        return (int(round(u_d * sx)), int(round(v_d * sy)))

    return _proj


class WorldShellV4Agent:
    """WorldShell v4 LADDER `--agent`: Vis2CLI Bidirectional Reverse-Compilation + Confidence-Gated Local Qwen4 Vision."""

    AGENT_LABEL = "WorldShellV4Agent"
    TELEMETRY_ENV_VAR = "WORLDSHELL_TELEMETRY"
    DEFAULT_TELEMETRY_PATH = "results/worldshell_v4_telemetry.jsonl"

    def _compile_world_dom(
        self,
        perc: Perception3DSVD,
        parsed: Any,
        carrying: bool = False,
        is_recompile: bool = False,
        trust_vlm_on_dest: bool = False,
    ) -> Tuple[Dict[str, WorldEntity3D], str, float]:
        raw_entities = parsed.get("entities", parsed if isinstance(parsed, list) else []) if isinstance(parsed, (dict, list)) else []
        subgoal_hint = parsed.get("subgoal_hint", "") if isinstance(parsed, dict) else ""
        _, support_z = perc.full_cloud(carrying=carrying)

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
            norm_items.append({"id": hid, "role": role, "center": center, "bbox": bbox, "on_dest": on_dest})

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

    @staticmethod
    def _merge_dom(
        old_dom: Dict[str, WorldEntity3D], new_dom: Dict[str, WorldEntity3D], preserve_occluded_placed: bool = True
    ) -> Dict[str, WorldEntity3D]:
        merged: Dict[str, WorldEntity3D] = {}
        for k, v in old_dom.items():
            if v.role == "container" or (preserve_occluded_placed and v.currently_on is not None):
                merged[k] = v
        for k, v in new_dom.items():
            if k in old_dom and old_dom[k].role == "container" and v.role == "container":
                v.calib_offset_xy = old_dom[k].calib_offset_xy.copy()
                v.release_margin_scale = old_dom[k].release_margin_scale
            merged[k] = v
        return merged

    def _format_shell(
        self,
        task: str,
        subgoal_hint: str,
        kernel: HybridSmoothSE3Kernel,
        world_dom: Dict[str, WorldEntity3D],
        held_obj: Optional[str],
        gate: VisionGatePolicy,
        cli_rt: DynamicCLIRuntime,
    ) -> str:
        tip = kernel.tip_pos()
        lines = [
            f"=== WORLDSHELL v4 [Vis2CLI | ConfGate<{gate.conf_threshold:.2f} | VisionBudget: {gate.budget_remaining}/{gate.max_sparse_calls} | Runtime LLM Vision: 0 imgs] ===",
            f"TASK: {task}",
        ]
        if subgoal_hint:
            lines.append(f"REMAINING_SUBGOALS: {subgoal_hint}")
        lines.append(cli_rt.format_cli_surface_header())
        lines.append(
            f"ARM: tip=({tip[0]:.3f},{tip[1]:.3f},{tip[2]:.3f}) yaw={kernel.cur_yaw_deg:.1f}deg "
            f"held={held_obj or 'none'} traps={kernel.consecutive_unrecovered_traps}"
        )
        lines.append("WORLD-DOM (3D Base-Frame Metres, Visually Bound Affordances & Constraints):")
        for hid, e in world_dom.items():
            tags = [e.role]
            if e.is_wide_hollow:
                tags.append(f"WIDE_HOLLOW:{e.extents[1]*1000:.0f}mm")
            if e.is_deep:
                tags.append("DEEP_CONTAINER")
            if e.currently_on:
                tags.append(f"on=#{e.currently_on}")
            v_tags = cli_rt.format_entity_tags(hid)
            if v_tags:
                tags.append(v_tags)
            lines.append(
                f"  #{hid} [{' | '.join(tags)}]: pos=({e.pos[0]:.3f},{e.pos[1]:.3f},{e.pos[2]:.3f}) "
                f"ext=({e.extents[0]:.3f},{e.extents[1]:.3f},{e.extents[2]:.3f}) top_z={e.top_z:.3f} yaw_pca={e.grasp_yaw_deg:.1f}deg"
            )
        return "\n".join(lines)

    def _run_vis2cli_calibration(
        self,
        reason: str,
        turn_idx: int,
        last_feedback: str,
        arm: Any,
        camera: str,
        perc: Perception3DSVD,
        kernel: HybridSmoothSE3Kernel,
        vback: Vis2CLIVisionBackend,
        gate: VisionGatePolicy,
        cli_rt: DynamicCLIRuntime,
        llm: PureTextVLLMClient,
        world_dom: Dict[str, WorldEntity3D],
        support_z: float,
        held_obj: Optional[str],
        last_cmd_xyz: Optional[np.ndarray],
    ) -> Tuple[Dict[str, WorldEntity3D], float, Dict[str, Any], str]:
        if held_obj is None and reason != "trap_blocked":
            if kernel.openness() < 0.75:
                kernel.set_gripper(1.0, is_rehome=True)
            kernel.retreat_for_clear_view()

        obs_now = arm.observation
        img_now = obs_now["images"][camera]
        proj_fn = _make_ladder_project_fn(arm, camera)
        ents_vis = {hid: {"pos": e.pos, "role": e.role} for hid, e in world_dom.items()}
        annotated = VisualOverlayRenderer.render_annotated_frame(
            img_now, project_fn=proj_fn, entities_3d=ents_vis, last_cmd_xyz=last_cmd_xyz, actual_ee_map={"ee": kernel.tip_pos()}
        )
        del img_now, obs_now

        prompt_n1000 = LADDER_VIS2CLI_PATCH_NORM1000_PROMPT.format(
            task=arm.task,
            known_ids=list(world_dom.keys()),
            reason=reason,
            last_feedback=last_feedback[:260],
        )
        prompt_px = prompt_n1000.replace(
            "normalized in [0, 1000] (0=left/top, 1000=right/bottom)",
            f"in pixels {annotated.shape[1]}x{annotated.shape[0]} (x right, y down)",
        )
        try:
            res = vback.sparse_vis2cli(annotated, prompt_px, prompt_n1000)
        except Exception as e:
            del annotated
            return world_dom, support_z, {}, f"STDERR [VIS2CLI_ERR]: {e}"
        del annotated
        gate.record_sparse_call(reason, turn_idx)

        parsed = res.get("parsed") if isinstance(res.get("parsed"), dict) else {}
        patch_notes = cli_rt.apply_vis2cli_patch(parsed, list(world_dom.keys()))
        prev_on = {k: v.currently_on for k, v in world_dom.items() if v.role == "object"}

        new_dom, new_hint, new_sz = self._compile_world_dom(
            perc, parsed, carrying=(held_obj is not None), is_recompile=True, trust_vlm_on_dest=True
        )
        if new_dom:
            # Geometric backup self-calibration if vision flagged a spilled item without explicit rebind_anchor
            for oid, ne in new_dom.items():
                if ne.role != "object":
                    continue
                pd = prev_on.get(oid)
                if pd and pd in world_dom and ne.currently_on != pd:
                    world_dom[pd].release_margin_scale = max(0.10, min(world_dom[pd].release_margin_scale, cli_rt.get_margin_scale(pd)) * 0.45)
                    miss_xy = ne.center_xy - world_dom[pd].center_xy
                    if 0.025 <= float(np.linalg.norm(miss_xy)) <= 0.24:
                        world_dom[pd].calib_offset_xy = np.clip(world_dom[pd].calib_offset_xy - 0.20 * miss_xy, -0.028, 0.028)
            world_dom = self._merge_dom(world_dom, new_dom, preserve_occluded_placed=True)
            support_z = new_sz

        kernel.consecutive_unrecovered_traps = 0
        kernel._last_trap_recovery_mode = "sparse"
        if len(llm.messages) > 16:
            llm.trim_history(keep_tail=6)

        diag = str(parsed.get("visual_diagnosis", "") or "").strip()
        p_str = "; ".join(patch_notes) if patch_notes else "dom_refreshed"
        shell_txt = self._format_shell(arm.task, new_hint, kernel, world_dom, held_obj, gate, cli_rt)
        banner = (
            f"STDOUT [VIS2CLI_CALIBRATED | reason={reason} | backend={res['backend']} | {res['latency_ms']}ms | "
            f"cost=${res.get('cost_usd', 0.0):.4f} | image evicted -> pure-text resumed]\n"
            f"DIAGNOSIS: {diag or 'scene refreshed'}\n"
            f"CLI_PATCH: {p_str}\n{shell_txt}"
        )
        return world_dom, support_z, parsed, banner

    def run(self, arm: Any) -> None:
        t_ep_start = time.perf_counter()
        obs0 = arm.observation
        if not obs0.get("depth"):
            return
        camera = "scene" if "scene" in obs0["depth"] else next(iter(obs0["depth"]))
        img0 = obs0["images"][camera]

        perc = Perception3DSVD(arm, camera)
        kernel = HybridSmoothSE3Kernel(arm, perc)
        vback = Vis2CLIVisionBackend(
            backend=os.environ.get("WORLDSHELL_VISION_BACKEND", "qwen4_local"),
            vllm_base_url=os.environ.get("CLI_LLM_BASE_URL", "http://127.0.0.1:8001/v1"),
            vllm_model=os.environ.get("CLI_LLM_MODEL", "Qwen/Qwen4-35B-A3B"),
            astra_model=os.environ.get("ASTRA_PRE_MODEL", "gpt-6.3-astra"),
        )
        gate = VisionGatePolicy(
            conf_threshold=float(os.environ.get("WORLDSHELL_CONF_THRESHOLD", "0.72")),
            max_sparse_calls=int(os.environ.get("WORLDSHELL_MAX_SPARSE", "5")),
        )
        cli_rt = DynamicCLIRuntime(BASE_LADDER_VERBS)

        # Phase 1: t=0 Live RGB-D Scene + Affordance Compilation
        prompt0_px = ASTRA_COMPILE_PROMPT.format(
            width=img0.shape[1], height=img0.shape[0], task=arm.task, extra_note="Initial t=0 workspace snapshot."
        )
        prompt0_n1000 = LADDER_QWEN4_T0_NORM1000_PROMPT.format(task=arm.task)
        try:
            compiled = vback.compile_t0(img0, prompt0_px, prompt0_n1000)
            gate.calls_t0 += 1
        except Exception as e:
            self._log_episode(arm, {"agent": self.AGENT_LABEL, "error": f"t0_failed: {e}", **vback.telemetry()})
            return
        finally:
            del img0, obs0

        world_dom, subgoal_hint, support_z = self._compile_world_dom(perc, compiled["parsed"], carrying=False)
        cli_rt.apply_vis2cli_patch(compiled["parsed"], list(world_dom.keys()))
        if not world_dom:
            self._log_episode(arm, {"agent": self.AGENT_LABEL, "error": "empty_world_dom", **vback.telemetry()})
            return

        # Phase 2: Pure-Text CLI Loop + Tool-Side Confidence/Anomaly Vision Gate (`Vis2CLI`)
        llm = PureTextVLLMClient(
            system_prompt=LADDER_V4_SYSTEM_PROMPT,
            base_url=os.environ.get("CLI_LLM_BASE_URL", "http://127.0.0.1:8001/v1"),
            model=os.environ.get("CLI_LLM_MODEL", "Qwen/Qwen4-35B-A3B"),
            max_tokens=110,
        )

        held_obj: Optional[str] = None
        last_cmd_xyz: Optional[np.ndarray] = None
        last_feedback = "t=0 boot"
        ttfts: List[float] = []
        step_latencies: List[float] = []
        transcript: List[Dict[str, Any]] = []
        logged_error: Optional[str] = None

        next_msg = self._format_shell(arm.task, subgoal_hint, kernel, world_dom, held_obj, gate, cli_rt) + "\n$ "
        try:
            for turn_idx in range(44):
                raw_meta = getattr(arm._episode.observation, "metadata", None) or {}
                if raw_meta.get("done", False):
                    break
                try:
                    dec = llm.step_cli(next_msg)
                except Exception as e:
                    logged_error = f"vllm_error: {e}"
                    break
                ttfts.append(dec.ttft_ms)
                step_latencies.append(dec.total_ms)

                cmd_clean, model_conf, conf_reason = parse_cli_and_confidence(dec.command)
                cmd_expanded = cli_rt.expand_alias(cmd_clean)
                gate.record_conf(model_conf)
                first_verb = cmd_expanded.split()[0].lstrip("+$ ").lower() if cmd_expanded.split() else ""

                open_pre, pre_reason = gate.should_open_before_exec(model_conf, turn_idx, first_verb)
                if open_pre:
                    world_dom, support_z, parsed_v, banner = self._run_vis2cli_calibration(
                        reason=pre_reason,
                        turn_idx=turn_idx,
                        last_feedback=f"Intercepted `{cmd_expanded}` (conf={model_conf:.2f}, {conf_reason}); prev={last_feedback}",
                        arm=arm,
                        camera=camera,
                        perc=perc,
                        kernel=kernel,
                        vback=vback,
                        gate=gate,
                        cli_rt=cli_rt,
                        llm=llm,
                        world_dom=world_dom,
                        support_z=support_z,
                        held_obj=held_obj,
                        last_cmd_xyz=last_cmd_xyz,
                    )
                    if pre_reason == "pre_done_audit":
                        discrepancies = parsed_v.get("discrepancies") or []
                        if isinstance(discrepancies, str):
                            discrepancies = [discrepancies] if discrepancies.strip() else []
                        if bool(parsed_v.get("task_verified_complete", False)) and not discrepancies:
                            transcript.append({"turn": turn_idx, "cmd": dec.command, "conf": model_conf, "out": "SESSION_DONE_VIS2CLI_VERIFIED"})
                            break
                        out_msg = f"STDERR [AUDIT_REJECTED_DONE]: Sparse Vis2CLI audit found discrepancies: {discrepancies[:3]}\n{banner}"
                    else:
                        out_msg = f"STDOUT [CONF_GATE_OPENED]: Opened 1 sparse visual frame BEFORE `{cmd_expanded}` ({pre_reason}). Re-emit next command.\n{banner}"
                    last_feedback = out_msg[:200]
                    transcript.append({"turn": turn_idx, "cmd": dec.command, "conf": model_conf, "gate": pre_reason, "ttft_ms": dec.ttft_ms, "out": out_msg[:240]})
                    next_msg = f"{out_msg}\n$ "
                    continue

                if first_verb in ("done", "exit", "quit"):
                    transcript.append({"turn": turn_idx, "cmd": dec.command, "conf": model_conf, "ttft_ms": dec.ttft_ms, "out": "SESSION_DONE"})
                    break

                rc, out_msg, held_obj, world_dom, support_z, anom_tag, cmd_xyz_new = self._exec_cmd(
                    cmd_expanded, arm, perc, kernel, cli_rt, world_dom, support_z, held_obj
                )
                if cmd_xyz_new is not None:
                    last_cmd_xyz = cmd_xyz_new
                if first_verb in ("grasp_vec", "rim_vec", "push_vec", "carry_vec", "move_vec"):
                    gate.mark_physical_action()
                last_feedback = f"{cmd_expanded} -> {out_msg[:180]}"

                open_post, post_reason = gate.should_open_after_exec(anom_tag, kernel.consecutive_unrecovered_traps)
                if open_post:
                    world_dom, support_z, _, banner = self._run_vis2cli_calibration(
                        reason=post_reason,
                        turn_idx=turn_idx,
                        last_feedback=last_feedback,
                        arm=arm,
                        camera=camera,
                        perc=perc,
                        kernel=kernel,
                        vback=vback,
                        gate=gate,
                        cli_rt=cli_rt,
                        llm=llm,
                        world_dom=world_dom,
                        support_z=support_z,
                        held_obj=held_obj,
                        last_cmd_xyz=last_cmd_xyz,
                    )
                    out_msg = f"{out_msg}\n{banner}"

                transcript.append({"turn": turn_idx, "cmd": dec.command, "conf": model_conf, "rc": rc, "anom": anom_tag, "ttft_ms": dec.ttft_ms, "out": out_msg[:240]})
                next_msg = f"{out_msg}\n$ "
        finally:
            smooth = compute_trajectory_smoothness_metrics(np.asarray(kernel.tip_trace), dt=kernel.dt_nominal)
            tot_steps = max(1, kernel.control_steps)
            pure_step_pct = round(100.0 * kernel.pure_text_control_steps / tot_steps, 2)
            suite_tag = "robolab" if kernel.is_franka else ("simpler" if kernel.is_simpler else "robot_arena")
            payload: Dict[str, Any] = {
                "agent": self.AGENT_LABEL,
                "suite_tag": suite_tag,
                "task": arm.task,
                **vback.telemetry(),
                **gate.telemetry(),
                "cli_patches_applied": cli_rt.patches_applied,
                "runtime_vision_tokens_to_llm": 0,
                "cli_turns": len(ttfts),
                "mean_ttft_ms": round(float(np.mean(ttfts)), 2) if ttfts else 0.0,
                "mean_cli_step_ms": round(float(np.mean(step_latencies)), 2) if step_latencies else 0.0,
                "control_steps": kernel.control_steps,
                "pure_text_step_pct": pure_step_pct,
                "total_traps": kernel.total_traps,
                "smoothness": smooth,
                "wall_s": round(time.perf_counter() - t_ep_start, 2),
                "transcript_head": transcript[:24],
            }
            if logged_error:
                payload["error"] = logged_error
            self._log_episode(arm, payload)

    def _exec_cmd(
        self,
        cmd_line: str,
        arm: Any,
        perc: Perception3DSVD,
        kernel: HybridSmoothSE3Kernel,
        cli_rt: DynamicCLIRuntime,
        world_dom: Dict[str, WorldEntity3D],
        support_z: float,
        held_obj: Optional[str],
    ) -> Tuple[int, str, Optional[str], Dict[str, WorldEntity3D], float, str, Optional[np.ndarray]]:
        clean = re.split(r"\s+#\s", cmd_line.strip(), maxsplit=1)[0].strip()
        try:
            tokens = shlex.split(clean)
        except ValueError as e:
            return 2, f"STDERR [E_SYNTAX]: {e}", held_obj, world_dom, support_z, "", None
        if not tokens:
            return 2, "STDERR [E_EMPTY]: emit a valid command", held_obj, world_dom, support_z, "", None

        verb = tokens[0].lstrip("+$ ").lower()
        if cli_rt.is_verb_disabled(verb):
            return 2, f"STDERR [E_VERB_DISABLED_BY_VIS2CLI]: `{verb}` disabled; active={cli_rt.enabled_verbs}", held_obj, world_dom, support_z, "", None

        pos_args, flags = _parse_flags(tokens[1:])

        if verb in ("status", "ls"):
            return 0, "STDOUT: OK", held_obj, world_dom, support_z, "", None

        if verb == "probe_contact":
            hid = (pos_args[0] if pos_args else flags.get("target", "")).lstrip("#")
            if hid not in world_dom:
                return 2, f"STDERR [E_ID]: unknown #{hid}", held_obj, world_dom, support_z, "", None
            ent = world_dom[hid]
            res = perc.locate_local_3d_blob(ent.center_xy, support_z, radius_m=0.095, carrying=(held_obj is not None))
            if res is not None:
                ent.pos, ent.top_z = res
                ent.center_xy = ent.pos[:2].copy()
                return 0, f"STDOUT: PROBE #{hid} -> ({ent.pos[0]:.3f},{ent.pos[1]:.3f},{ent.pos[2]:.3f})", held_obj, world_dom, support_z, "", ent.pos.copy()
            return 0, f"STDOUT: PROBE #{hid} -> unchanged", held_obj, world_dom, support_z, "", ent.pos.copy()

        if verb == "move_vec":
            dvec = _parse_vec3_opt(flags.get("vec", "(0,0,0.05)"))
            vel = float(flags.get("vel", "0.20")) * cli_rt.vel_scale
            tgt = kernel.tip_pos() + dvec
            ok, msg = kernel.move_aerial_c2([tgt], target_yaw_deg=kernel.cur_yaw_deg + float(flags.get("yaw_delta", "0.0")), vel=vel, acc=1.4 * cli_rt.acc_scale, jerk=9.0 * cli_rt.jerk_scale, blend_r=0.0)
            if not ok:
                return 1, msg, None, world_dom, support_z, "TRAP_MID_CARRY_SLIP", tgt
            err_mm = float(np.linalg.norm(kernel.tip_pos() - tgt)) * 1000.0
            anom = "TRAP_BLOCKED" if err_mm > 35.0 else ""
            return (1 if anom else 0), f"{'STDERR [TRAP_BLOCKED]' if anom else 'STDOUT'}: MOVED track_err={err_mm:.1f}mm", held_obj, world_dom, support_z, anom, tgt

        if verb == "push_vec":
            if held_obj is not None:
                return 1, f"STDERR [E_HOLDING]: release #{held_obj} before pushing", held_obj, world_dom, support_z, "", None
            hid = (pos_args[0] if pos_args else flags.get("obj", "")).lstrip("#")
            dest_id = (flags.get("to", "") or (pos_args[1] if len(pos_args) > 1 else "")).lstrip("#")
            if hid not in world_dom or dest_id not in world_dom:
                return 2, f"STDERR [E_ID]: unknown #{hid} or #{dest_id}", held_obj, world_dom, support_z, "", None
            ent, dest = world_dom[hid], world_dom[dest_id]
            dest_xy = dest.center_xy + cli_rt.get_anchor_offset(dest_id)[:2]
            travel = dest_xy - ent.center_xy
            dist = float(np.linalg.norm(travel))
            if dist < 0.025:
                ent.currently_on = dest_id
                return 0, f"STDOUT: #{hid} already on #{dest_id}", None, world_dom, support_z, "", dest.pos.copy()
            heading = travel / dist
            radius = 0.5 * float(max(ent.extents[0], ent.extents[1]))
            push_z = max(support_z + 0.008, min(support_z + 0.35 * float(ent.extents[2]), ent.top_z - 0.010))
            vel = float(flags.get("vel", "0.15")) * cli_rt.vel_scale
            start_xy = ent.center_xy - heading * (radius + 0.042)
            end_xy = dest_xy - heading * (0.35 * radius)

            kernel.set_gripper(0.0, max_steps=10)
            cloud, _ = perc.full_cloud(carrying=False)
            clear_z = max(float(kernel.tip_pos()[2]), perc.corridor_clearance_z(cloud, support_z, kernel.tip_pos()[:2], start_xy) + 0.075 + cli_rt.clear_z_add, ent.top_z + 0.09 + cli_rt.clear_z_add)
            above_s = np.array([start_xy[0], start_xy[1], clear_z])
            push_s = np.array([start_xy[0], start_xy[1], push_z])
            push_e = np.array([end_xy[0], end_xy[1], push_z])
            kernel.move_aerial_c2([above_s], target_yaw_deg=0.0, vel=0.22 * cli_rt.vel_scale, acc=1.8 * cli_rt.acc_scale, jerk=12.0 * cli_rt.jerk_scale, blend_r=0.03)
            kernel.move_aerial_c2([push_s], target_yaw_deg=0.0, vel=0.14 * cli_rt.vel_scale, acc=1.2 * cli_rt.acc_scale, jerk=8.0 * cli_rt.jerk_scale, blend_r=0.0, settle=True)
            kernel.move_aerial_c2([push_e], target_yaw_deg=0.0, vel=vel, acc=1.0 * cli_rt.acc_scale, jerk=7.0 * cli_rt.jerk_scale, blend_r=0.0, settle=True)
            kernel.move_aerial_c2([np.array([end_xy[0], end_xy[1], clear_z])], target_yaw_deg=0.0, vel=0.22 * cli_rt.vel_scale, acc=1.8 * cli_rt.acc_scale, jerk=12.0 * cli_rt.jerk_scale, blend_r=0.0)
            kernel.set_gripper(1.0, max_steps=8)
            cloud2, _ = perc.full_cloud(carrying=False)
            dest_col = perc.column_top(cloud2, support_z, dest_xy, max(0.055, 0.55 * float(max(dest.extents[:2]))))
            if dest_col > dest.surf_z + 0.015:
                ent.center_xy = dest_xy.copy()
                ent.pos = np.array([dest_xy[0], dest_xy[1], dest_col - 0.01])
                ent.currently_on = dest_id
                cli_rt.clear_entity_anchor(hid)
                kernel.consecutive_unrecovered_traps = 0
                return 0, f"STDOUT: PUSHED #{hid} onto #{dest_id} (col_z={dest_col:.3f}m)", None, world_dom, support_z, "", push_e
            kernel.total_traps += 1
            kernel.consecutive_unrecovered_traps += 1
            return 1, f"STDERR [TRAP_PUSH_SHORT]: dest col_z={dest_col:.3f}m still low", None, world_dom, support_z, "TRAP_PUSH_SHORT", push_e

        if verb in ("grasp_vec", "rim_vec"):
            hid = (pos_args[0] if pos_args else flags.get("target", "")).lstrip("#")
            if hid not in world_dom:
                return 2, f"STDERR [E_ID]: unknown #{hid}", held_obj, world_dom, support_z, "", None
            ent = world_dom[hid]
            use_rim = (verb == "rim_vec") or (ent.is_wide_hollow and ent.handle_grip_xy is None)
            if kernel.openness() < 0.75:
                kernel.set_gripper(1.0)

            cloud, _ = perc.full_cloud(carrying=False)
            offset = _parse_vec3_opt(flags.get("offset", "(0,0,0)")) + cli_rt.get_anchor_offset(hid)
            vel = float(flags.get("vel", "0.22")) * cli_rt.vel_scale
            acc = float(flags.get("acc", "1.6")) * cli_rt.acc_scale
            jerk = float(flags.get("jerk", "10.0")) * cli_rt.jerk_scale
            blend_r = float(flags.get("blend_r", "0.030"))
            pre_top_z = ent.top_z
            pick_xy = ent.center_xy.copy()

            if use_rim:
                inset = float(flags.get("inset", "0.008"))
                roll_mag = abs(float(flags.get("roll", "-30.0")))
                rim_dir = np.array([0.0, -1.0 if float(ent.center_xy[1]) >= 0.0 else 1.0])
                wall_y = (float(ent.aabb_min_xy[1]) + inset) if rim_dir[1] < 0.0 else (float(ent.aabb_max_xy[1]) - inset)
                rim_xy = np.array([float(ent.center_xy[0]), wall_y]) + offset[:2]
                rim_z = max(support_z + 0.008, ent.top_z - 0.004 + float(offset[2]))
                cmd_tgt = np.array([rim_xy[0], rim_xy[1], rim_z])
                roll_axis = np.cross(np.array([0.0, 0.0, 1.0]), np.array([rim_dir[0], rim_dir[1], 0.0]))
                R_rim = rot_axis_angle(roll_axis, math.radians(roll_mag)) @ kernel.R_home
                hover_z = max(ent.top_z + 0.085, perc.corridor_clearance_z(cloud, support_z, kernel.tip_pos()[:2], rim_xy) + 0.060) + cli_rt.clear_z_add
                above_p = np.array([rim_xy[0], rim_xy[1], hover_z])
                close_s = np.array([rim_xy[0], rim_xy[1], rim_z + 0.030])
                cur = kernel.tip_pos()
                w_app = [np.array([cur[0], cur[1], hover_z]), above_p] if cur[2] < hover_z - 0.025 else [above_p]
                kernel.move_aerial_c2(w_app, R_override=R_rim, vel=vel, acc=acc, jerk=jerk, blend_r=blend_r)
                kernel.move_aerial_c2([close_s], R_override=R_rim, vel=0.14 * cli_rt.vel_scale, acc=1.2 * cli_rt.acc_scale, jerk=8.0 * cli_rt.jerk_scale, blend_r=0.0, settle=True)
                for step_i in range(15):
                    z_step = max(rim_z, float(close_s[2]) - 0.002 * (step_i + 1))
                    cur_xy = kernel.tip_pos()[:2]
                    cmd_xy = rim_xy + np.clip(0.85 * (rim_xy - cur_xy), -0.025, 0.025)
                    kernel._step_tip_rot(np.array([cmd_xy[0], cmd_xy[1], z_step]), R_rim, 0.0)
                    if kernel.is_robot_arena and kernel.openness() <= 0.04:
                        break
                kernel.set_gripper(0.0)
                track_err_mm = float(np.linalg.norm(kernel.tip_pos() - cmd_tgt)) * 1000.0
                grasp_tip_xy = kernel.tip_pos()[:2].copy()
                kernel.move_aerial_c2([np.array([grasp_tip_xy[0], grasp_tip_xy[1], ent.top_z + 0.14 + cli_rt.clear_z_add])], R_override=R_rim, vel=0.22 * cli_rt.vel_scale, acc=1.5 * cli_rt.acc_scale, jerk=10.0 * cli_rt.jerk_scale, blend_r=0.0)
                used_yaw = 0.0
            else:
                yaw_arg = flags.get("yaw", "auto")
                yaw_deg = ent.grasp_yaw_deg if yaw_arg == "auto" else float(yaw_arg)
                R_goal = rot_z(math.radians(yaw_deg)) @ kernel.R_home
                if kernel.is_simpler and ent.fail_count >= 1:
                    R_goal = rot_axis_angle(np.array([0.0, 1.0, 0.0]), math.radians(-25.0)) @ R_goal
                base_p = ent.pos.copy()
                if ent.is_wide_hollow and ent.handle_grip_xy is not None:
                    base_p[0], base_p[1] = float(ent.handle_grip_xy[0]), float(ent.handle_grip_xy[1])
                grasp_p = base_p + offset
                grasp_p[2] = max(support_z + 0.002, float(grasp_p[2]))
                cmd_tgt = grasp_p.copy()
                corridor_z = perc.corridor_clearance_z(cloud, support_z, kernel.tip_pos()[:2], grasp_p[:2])
                hover_z = max(grasp_p[2] + 0.072, ent.top_z + 0.070, corridor_z + 0.055) + cli_rt.clear_z_add
                above_p = np.array([grasp_p[0], grasp_p[1], hover_z])
                cur = kernel.tip_pos()
                if cur[2] < hover_z - 0.025 and float(np.linalg.norm(cur[:2] - above_p[:2])) > 0.04:
                    kernel.move_aerial_c2([np.array([cur[0], cur[1], max(cur[2] + 0.05, hover_z)]), above_p], R_override=R_goal, vel=vel, acc=acc, jerk=jerk, blend_r=blend_r)
                else:
                    kernel.move_aerial_c2([above_p], R_override=R_goal, vel=vel, acc=acc, jerk=jerk, blend_r=0.0)
                kernel.plunge_and_center(grasp_p, R_goal, support_z)
                track_err_mm = float(np.linalg.norm(kernel.tip_pos() - grasp_p)) * 1000.0
                kernel.set_gripper(0.0)
                grasp_tip_xy = kernel.tip_pos()[:2].copy()
                lift_dz = (0.085 if kernel.is_simpler else 0.140) + cli_rt.clear_z_add
                kernel.move_aerial_c2([np.array([grasp_tip_xy[0], grasp_tip_xy[1], max(grasp_p[2], ent.top_z) + lift_dz])], R_override=R_goal, vel=0.22 * cli_rt.vel_scale, acc=1.5 * cli_rt.acc_scale, jerk=10.0 * cli_rt.jerk_scale, blend_r=0.0)
                used_yaw = yaw_deg

            held, ap_after, depth_cleared = kernel.verify_grasp_after_lift(ent, pick_xy, pre_top_z, support_z)
            if not held:
                kernel.set_gripper(1.0, max_steps=8)
                kernel.is_rim_hold = False
                kernel.total_traps += 1
                kernel.consecutive_unrecovered_traps += 1
                ent.fail_count += 1
                loc = perc.locate_local_3d_blob(ent.center_xy, support_z, radius_m=0.09, carrying=False)
                if loc is not None:
                    ent.pos, ent.top_z = loc
                    ent.center_xy = ent.pos[:2].copy()
                if ent.elongated and (not kernel.is_simpler):
                    ent.grasp_yaw_deg = round(_wrap_yaw_deg(ent.grasp_yaw_deg + 90.0), 1)
                anom = "TRAP_BLOCKED" if track_err_mm > 38.0 else "TRAP_EMPTY_GRASP"
                return 1, f"STDERR [{anom}]: missed #{hid} (openness={ap_after:.3f}, depth_cleared={depth_cleared}, track_err={track_err_mm:.1f}mm).", None, world_dom, support_z, anom, cmd_tgt

            raw_off = grasp_tip_xy - ent.center_xy
            if float(np.linalg.norm(raw_off)) > 0.09:
                raw_off *= 0.09 / float(np.linalg.norm(raw_off))
            kernel.hold_offset_xy = raw_off
            kernel.grasp_openness = ap_after
            kernel.is_rim_hold = bool(use_rim)
            ent.fail_count = 0
            ent.currently_on = None
            kernel.consecutive_unrecovered_traps = 0
            return 0, f"STDOUT: GRASPED #{hid} (openness={ap_after:.3f}, depth_cleared={depth_cleared}, track_err={track_err_mm:.1f}mm, yaw={used_yaw:.1f}deg)", hid, world_dom, support_z, "", cmd_tgt

        if verb == "carry_vec":
            if held_obj is None:
                return 1, "STDERR [E_NO_PAYLOAD]: not holding anything", None, world_dom, support_z, "", None
            dest_id = (flags.get("to", "") or (pos_args[0] if pos_args else "")).lstrip("#")
            if dest_id not in world_dom:
                return 2, f"STDERR [E_DEST]: unknown #{dest_id}", held_obj, world_dom, support_z, "", None
            dest = world_dom[dest_id]
            held_ent = world_dom[held_obj]
            dest.release_margin_scale = min(dest.release_margin_scale, cli_rt.get_margin_scale(dest_id))

            offset = _parse_vec3_opt(flags.get("offset", "(0,0,0)")) + cli_rt.get_anchor_offset(dest_id)
            vel = float(flags.get("vel", "0.24")) * cli_rt.vel_scale
            acc = float(flags.get("acc", "1.6")) * cli_rt.acc_scale
            jerk = float(flags.get("jerk", "10.0")) * cli_rt.jerk_scale
            blend_r = float(flags.get("blend_r", "0.035"))

            cloud_pre, _ = perc.full_cloud(carrying=True)
            spot = perc.find_clear_release_spot(cloud_pre, support_z, dest, held_ent.extents)
            spot[:2] += offset[:2]
            corridor_z = perc.corridor_clearance_z(cloud_pre, support_z, kernel.tip_pos()[:2], spot[:2])
            half_h = 0.5 * float(held_ent.extents[2])
            clear_z = float(flags.get("clear_z", str(0.080 if kernel.is_simpler else 0.130))) + cli_rt.clear_z_add
            cruise_z = max(float(kernel.tip_pos()[2]), corridor_z + 0.060 + half_h + cli_rt.clear_z_add, dest.top_z + clear_z, float(spot[2]) + 0.085 + half_h)

            rel_xy = spot[:2] + kernel.hold_offset_xy + dest.calib_offset_xy
            if dest.is_deep:
                release_z = max(dest.top_z + 0.018 + half_h, float(spot[2]) + half_h) + float(offset[2])
            else:
                release_z = max(support_z + 0.010, float(spot[2]) + half_h + 0.008) + float(offset[2])
            release_p = np.array([rel_xy[0], rel_xy[1], release_z])

            yaw_rel = dest.grasp_yaw_deg if (dest.is_deep and held_ent.elongated) else 0.0
            carry_R = kernel.cur_R.copy() if kernel.is_rim_hold else None
            cur = kernel.tip_pos()
            wpts = [np.array([cur[0], cur[1], cruise_z]), np.array([rel_xy[0], rel_xy[1], cruise_z])] if cur[2] < cruise_z - 0.02 else [np.array([rel_xy[0], rel_xy[1], cruise_z])]
            ok, slip_msg = kernel.move_aerial_c2(wpts, target_yaw_deg=yaw_rel, R_override=carry_R, vel=vel, acc=acc, jerk=jerk, blend_r=blend_r, monitor_held_slip=True)
            if ok:
                ok, slip_msg = kernel.move_aerial_c2([release_p], target_yaw_deg=yaw_rel, R_override=carry_R, vel=0.16 * cli_rt.vel_scale, acc=1.2 * cli_rt.acc_scale, jerk=8.0 * cli_rt.jerk_scale, blend_r=0.0, monitor_held_slip=True, settle=True)
            if not ok:
                dropped = held_obj
                kernel.set_gripper(1.0, max_steps=8)
                kernel.hold_offset_xy = np.zeros(2)
                kernel.is_rim_hold = False
                kernel.total_traps += 1
                kernel.consecutive_unrecovered_traps += 1
                loc = perc.locate_local_3d_blob(kernel.tip_pos()[:2], support_z, radius_m=0.13, carrying=False)
                if loc is not None and dropped in world_dom:
                    world_dom[dropped].pos, world_dom[dropped].top_z = loc
                    world_dom[dropped].center_xy = world_dom[dropped].pos[:2].copy()
                return 1, slip_msg, None, world_dom, support_z, "TRAP_MID_CARRY_SLIP", release_p

            track_err_mm = float(np.linalg.norm(kernel.tip_pos() - release_p)) * 1000.0
            kernel.set_gripper(1.0, max_steps=10)
            kernel.hold_offset_xy = np.zeros(2)
            kernel.is_rim_hold = False
            kernel.move_aerial_c2([np.array([rel_xy[0], rel_xy[1], cruise_z])], target_yaw_deg=0.0, vel=0.24 * cli_rt.vel_scale, acc=1.8 * cli_rt.acc_scale, jerk=12.0 * cli_rt.jerk_scale, blend_r=0.0)
            placed_name = held_obj
            held_obj = None

            # Zero-VLM 3D Depth-Diff Spill Sentinel!
            cloud2, _ = perc.full_cloud(carrying=False)
            col_r = max(0.055, 0.45 * float(min(dest.extents[0], dest.extents[1])))
            col_after = max(perc.column_top(cloud2, support_z, spot[:2], col_r), perc.column_top(cloud2, support_z, dest.center_xy, col_r))
            spill_info = perc.detect_placement_anomaly(cloud_pre, cloud2, support_z, dest, spot[:2], held_ent.extents)
            if spill_info is not None:
                kernel.total_traps += 1
                kernel.consecutive_unrecovered_traps += 1
                held_ent.center_xy = spill_info["spill_xy"].copy()
                held_ent.pos = np.array([spill_info["spill_xy"][0], spill_info["spill_xy"][1], max(support_z + 0.006, 0.5 * (support_z + spill_info["spill_top_z"]))])
                held_ent.top_z = spill_info["spill_top_z"]
                held_ent.currently_on = None
                return 1, f"STDERR [TRAP_PLACE_SPILL_3D]: 3D depth-diff detected #{placed_name} spilled outside #{dest_id} near ({held_ent.pos[0]:.3f},{held_ent.pos[1]:.3f}) track_err={track_err_mm:.1f}mm.", None, world_dom, support_z, "TRAP_PLACE_SPILL_3D", release_p

            if (not dest.is_deep) and (float(held_ent.extents[2]) > 0.020) and (col_after < support_z + 0.008):
                kernel.total_traps += 1
                kernel.consecutive_unrecovered_traps += 1
                loc = perc.locate_local_3d_blob(spot[:2], support_z, radius_m=0.12, carrying=False)
                if loc is not None:
                    held_ent.pos, held_ent.top_z = loc
                    held_ent.center_xy = held_ent.pos[:2].copy()
                return 1, f"STDERR [TRAP_PLACE_MISSED]: released #{placed_name} over #{dest_id}, col_z={col_after:.3f}m too low.", None, world_dom, support_z, "TRAP_PLACE_SPILL_3D", release_p

            settled = perc.locate_local_3d_blob(spot[:2], support_z, radius_m=0.065, carrying=False)
            if settled is not None:
                held_ent.pos, held_ent.top_z = settled
                held_ent.center_xy = held_ent.pos[:2].copy()
            else:
                held_ent.center_xy = spot[:2].copy()
                held_ent.pos = np.array([spot[0], spot[1], max(support_z + 0.005, float(spot[2]) + 0.45 * float(held_ent.extents[2]))])
                held_ent.top_z = float(spot[2]) + float(held_ent.extents[2])
            held_ent.currently_on = dest_id
            cli_rt.clear_entity_anchor(placed_name)
            kernel.consecutive_unrecovered_traps = 0
            return 0, f"STDOUT: CARRIED #{placed_name} onto #{dest_id} -> settled=({held_ent.pos[0]:.3f},{held_ent.pos[1]:.3f},{held_ent.pos[2]:.3f}) col_z={col_after:.3f}m track_err={track_err_mm:.1f}mm", None, world_dom, support_z, "", release_p

        return 2, f"STDERR [E_VERB]: unknown command {verb!r}", held_obj, world_dom, support_z, "", None

    def _log_episode(self, arm: Any, record: Dict[str, Any]) -> None:
        out_path = os.environ.get(self.TELEMETRY_ENV_VAR, self.DEFAULT_TELEMETRY_PATH)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with _LOG_LOCK:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
