#!/usr/bin/env python3
"""worldshell_v4_dex_agent.py - WorldShell v4 (Bidirectional Vis2CLI + Confidence-Gated Local Qwen4 Vision) on 58-DoF DexArena.

Key v4 Architectural Upgrades (100% general, zero per-seed hacks, zero hardcoded "Call done" rails):
1. Model outputs calibrated self-confidence on EVERY pure-text CLI turn (`<cmd> | conf=0.88`).
2. `VisionGatePolicy` (TOOL-side gate) decides whether to open 1 sparse local `Qwen4-35B-A3B` Vision frame:
   - Before execution: intercepts if `model_conf < conf_threshold` OR unverified `done` (Pre-`done` Audit).
   - After execution: triggers on real physical OS anomalies (`[TRAP_BLOCKED]` when `track_err > 35mm`,
     `2-TRAP`, or unseated release).
3. Annotated 1-frame overlay projects `#DOM`, `X_cmd`, and `O_left / O_right` (+ error vector) using
   official `base_camera` intrinsics/extrinsics.
4. `Qwen4` Vision Encoder (~0.9s local GPU, $0.00 cost) emits structured `cli_patch` that REVERSE-MUTATES
   the active CLI (`rebind_anchor`, `entity_schema`, `guardrails` for vel/acc/clear_z/grip/require_park,
   `verbs_enable/disable`, `define_alias`), then immediately strips the image from history so subsequent
   turns resume ~80ms pure-text execution!
"""
import argparse
import json
import math
import os
import re
import shlex
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
import torch

sys.path.insert(0, "/content/DexArena")
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import gymnasium as gym
import tasks  # noqa: F401
from utils.camera_configs import build_family_base_camera

from dex_sharpa_cli_agent import (
    DEX_ASTRA_COMPILE_PROMPT,
    DexPerception3D,
    SharpaMotionKernel,
    _make_left_bolt_upright_rot,
    _make_palm_down_rot,
    _make_right_nut_level_rot,
    _parse_flags,
    _parse_vec3,
    make_human_angled_rot,
)
from llm_clients import PureTextVLLMClient
from motion_math import compute_trajectory_smoothness_metrics
from vis2cli_engine import (
    DynamicCLIRuntime,
    Vis2CLIVisionBackend,
    VisionGatePolicy,
    VisualOverlayRenderer,
    parse_cli_and_confidence,
)


BASE_DEX_VERBS = [
    "grasp_vec",
    "move_vec",
    "release_vec",
    "twist_vec",
    "park",
    "probe_vec",
    "cal_vision",
    "done",
]


WORLDSHELL_V4_DEX_SYSTEM_PROMPT = """You are a bimanual 58-DoF dexterous manipulator operator controlling left and right 7-DoF Panda arms with 22-DoF Sharpa 5-finger hands via `WorldShell v4` (`Vis2CLI` Universal Physical ISA).
You operate in pure-text CLI mode (`0` runtime vision tokens). The TOOL automatically opens a sparse local visual calibration frame whenever your confidence is low OR physical telemetry detects an anomaly (`[TRAP_BLOCKED]`, slip, miss, or pre-`done` audit), and reverse-patches the CLI anchors, guardrails, and affordances for you.

OUTPUT FORMAT (STRICT — emit EXACTLY ONE raw CLI command line followed by `| conf=0.xx`, NO prose, NO markdown, NO `{`):
  grasp_vec #bolt --hand=left --mode=power --grip=0.84 | conf=0.92

CONFIDENCE CALIBRATION RULE:
- Emit high `conf=0.85..0.98` when 3D coordinates are fresh and previous actions succeeded cleanly.
- Emit low `conf=0.35..0.65` whenever you are uncertain about current object orientation, arm collision clearance, or whether a subtle placement/rotation succeeded — the TOOL will automatically open 1 sparse visual frame and reverse-patch the CLI before risking a blind mistake!

UNIVERSAL PHYSICAL ISA:
1. grasp_vec #<obj> --hand=<left|right> --mode=<pinch|power> --grip=<0.74..0.92> [--flip_axis=0|1] [--offset=(dx,dy,dz)] | conf=0.xx
2. move_vec --hand=<left|right> --to=#<dest> [--align_axis=(0,0,1)] [--level_face=0|1] [--clear_z=0.145] [--vel=0.16] [--offset=(dx,dy,dz)] | conf=0.xx
3. release_vec --hand=<left|right> [--park=0|1] | conf=0.xx
4. twist_vec #<obj> --hand=<left|right> --axis=(0,0,1) --deg=540 --strokes=8 --grip=0.90 | conf=0.xx
5. park --hand=<left|right> | conf=0.xx
   Retracts the specified arm outward clear of the opposing arm and camera view.
6. probe_vec #<obj> | conf=0.xx
   Zero-vision 3D depth measurement around `#<obj>`.
7. done | conf=0.xx
   Emit ONLY when ALL 3 subgoals (bolt upright in disc, nut seated coaxially on bolt, nut twisted >=180deg CCW) are completed.

TASK GOAL:
1. Stand `#bolt` vertically upright inside `#bolt_goal_disc` using left hand (`grasp_vec` -> `move_vec --align_axis=(0,0,1)` -> `release_vec --park=1`).
2. Seat `#nut` coaxially onto upright `#bolt` using right hand (`grasp_vec` -> `move_vec --level_face=1` -> `release_vec`).
3. Rotate `#nut` CCW (+Z) around `#bolt` by >=180 degrees (`twist_vec #nut --hand=right --axis=(0,0,1) --deg=540 --strokes=8 --grip=0.90`), then verify and emit `done`.
"""


DEX_QWEN4_T0_NORM1000_PROMPT = """You see a bimanual robot assembly tabletop with a metallic cylindrical bolt, a flat green circular goal disc on the table, and a bright orange/gold hex nut.
Return JSON ONLY using normalized coordinates in [0, 1000] (0=left/top, 1000=right/bottom):
{
  "bolt": {"center": [x, y], "bbox": [x1, y1, x2, y2], "head_uv": [hx, hy], "tip_uv": [tx, ty], "upright": false, "affordance": "cylindrical_shaft", "constraints": ["HEAVY_POWER_GRIP"]},
  "bolt_goal_disc": {"center": [x, y], "bbox": [x1, y1, x2, y2], "affordance": "upright_target_zone", "constraints": []},
  "nut": {"center": [x, y], "bbox": [x1, y1, x2, y2], "affordance": "hex_ring_pinch", "constraints": ["LEVEL_COAXIAL_SEAT"]},
  "cli_patch": {"guardrails": {"vel_scale": 1.0, "clear_z_add": 0.0, "grip_delta": 0.0}}
}"""


DEX_VIS2CLI_PATCH_PROMPT_NORM1000 = """You are the Vis2CLI Visual Reverse-Compiler auditing a bimanual robot nut-bolt assembly workspace.
Trigger reason: "{reason}"
Last CLI action & telemetry: "{last_feedback}"
Overlay legend on image: yellow/green circles = current 3D World-DOM (#bolt, #nut, #bolt_goal_disc), red X_cmd = last commanded target, cyan O_left/O_right = actual hand positions (orange arrow = tracking block error).

Inspect the image VERY CAREFULLY and reverse-patch the CLI so the blind pure-text controller can succeed on its next turns:
- Is #bolt standing vertically upright inside the green disc?
- Is the orange #nut seated coaxially on TOP of the upright bolt (NOT on the table)?
- Is one robot arm blocking or colliding with the other arm? If so, set `require_park_ee: ["left"]` (or `"right"`).
- Did `X_cmd` miss #bolt or #nut? If so, emit a small `rebind_anchor` offset in metres (e.g. `{"bolt": [0.005, -0.005, 0.0]}`) or adjust `guardrails` (`vel_scale`, `clear_z_add`, `grip_delta`).
- Update entity affordances/constraints (e.g. when bolt is upright, mark `#bolt` affordance `coaxial_pillar` with constraint `DO_NOT_BUMP_LATERALLY`).

Return JSON ONLY using normalized coordinates in [0, 1000] (0=left/top, 1000=right/bottom):
{
  "visual_diagnosis": "concise factual diagnosis of current physical state and any error",
  "task_verified_complete": false,
  "discrepancies": ["list any uncompleted stages"],
  "bolt": {"center": [x, y], "bbox": [x1, y1, x2, y2], "upright": true},
  "bolt_goal_disc": {"center": [x, y], "bbox": [x1, y1, x2, y2]},
  "nut": {"center": [x, y], "bbox": [x1, y1, x2, y2], "seated_on_bolt": false},
  "cli_patch": {
    "rebind_anchor": {},
    "entity_schema": {
      "bolt": {"affordance": "coaxial_pillar", "constraints": ["DO_NOT_BUMP_LATERALLY"]}
    },
    "guardrails": {"vel_scale": 1.0, "clear_z_add": 0.0, "grip_delta": 0.0, "require_park_ee": []},
    "verbs_enable": [],
    "verbs_disable": [],
    "define_alias": {}
  },
  "subgoal_hint": "next remaining stage(s) to execute"
}"""


def _safe_float(val: Any, default: float) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _make_dex_project_fn(perc: DexPerception3D, obs: Dict[str, Any]):
    _, _, K, ext = perc.capture_rgbd(obs)
    R_wc = ext[:3, :3]
    t_wc = ext[:3, 3]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    def _proj(xyz: np.ndarray) -> Optional[Tuple[int, int]]:
        p_cam = R_wc @ np.asarray(xyz, dtype=np.float64).reshape(3) + t_wc
        if p_cam[2] <= 0.05:
            return None
        u = fx * p_cam[0] / p_cam[2] + cx
        v = fy * p_cam[1] / p_cam[2] + cy
        return (int(round(u)), int(round(v)))

    return _proj


class WorldShellV4DexAgent:
    """WorldShell v4 (`Vis2CLI` + Confidence-Gated Local Qwen4 Vision) on `NutBoltLong-Sharpa-v1`."""

    def __init__(
        self,
        vision_backend: str = "astra_t0_qwen4_sparse",
        conf_threshold: float = 0.72,
        max_sparse_calls: int = 5,
    ) -> None:
        self.vision_backend_name = vision_backend
        self.conf_threshold = float(conf_threshold)
        self.max_sparse_calls = int(max_sparse_calls)

    def _format_shell_state(
        self,
        dom: Dict[str, Any],
        kernel: SharpaMotionKernel,
        gate: VisionGatePolicy,
        cli_rt: DynamicCLIRuntime,
        held: Dict[str, Optional[str]],
    ) -> str:
        b = dom.get("bolt", {})
        d = dom.get("bolt_goal_disc", {})
        n = dom.get("nut", {})
        bp = b.get("pos", np.zeros(3))
        ba = b.get("axis", np.array([1.0, 0.0, 0.0]))
        dp = d.get("pos", np.array([-0.12, 0.0, 0.0]))
        np_ = n.get("pos", np.zeros(3))
        lp = kernel.palm_pose("left")[0]
        rp = kernel.palm_pose("right")[0]

        lines = [
            f"=== WORLDSHELL v4 [Vis2CLI | ConfGate<{gate.conf_threshold:.2f} | VisionBudget: {gate.budget_remaining}/{gate.max_sparse_calls} | PureTextRuntime: 0 imgs] ===",
            cli_rt.format_cli_surface_header(),
            f"STATE: left_held={held['left'] or 'none'} right_held={held['right'] or 'none'} "
            f"left_palm=({lp[0]:.2f},{lp[1]:.2f},{lp[2]:.2f}) right_palm=({rp[0]:.2f},{rp[1]:.2f},{rp[2]:.2f}) "
            f"traps={kernel.consecutive_unrecovered_traps}",
            f"  #bolt: pos=({bp[0]:.3f},{bp[1]:.3f},{bp[2]:.3f}) axis=({ba[0]:+.2f},{ba[1]:+.2f},{ba[2]:+.2f}) upright={b.get('upright', False)} {cli_rt.format_entity_tags('bolt')}",
            f"  #bolt_goal_disc: center=({dp[0]:.3f},{dp[1]:.3f},0.000) radius=0.100m {cli_rt.format_entity_tags('bolt_goal_disc')}",
            f"  #nut: pos=({np_[0]:.3f},{np_[1]:.3f},{np_[2]:.3f}) seated={n.get('seated', False)} {cli_rt.format_entity_tags('nut')}",
        ]
        return "\n".join(lines)

    def _run_vis2cli_sparse_calibration(
        self,
        reason: str,
        turn_idx: int,
        last_feedback: str,
        perc: DexPerception3D,
        kernel: SharpaMotionKernel,
        vback: Vis2CLIVisionBackend,
        gate: VisionGatePolicy,
        cli_rt: DynamicCLIRuntime,
        llm: PureTextVLLMClient,
        dom: Dict[str, Any],
        held: Dict[str, Optional[str]],
        last_cmd_xyz: Optional[np.ndarray],
    ) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
        """Open 1 annotated sparse visual frame -> reverse-patch CLI (`Vis2CLI`) -> evict image from history!"""
        # Park empty hands only on audit / 2-trap (keep current arm pose visible on TRAP_BLOCKED so vision sees interference!)
        if reason != "trap_blocked":
            for side in ("left", "right"):
                if held[side] is None:
                    kernel.set_hand_smooth(side, "flat_open", steps=6, is_rehome=True)
                    kernel.park_arm(side, is_rehome=True)

        rgb_now, _, _, _ = perc.capture_rgbd(kernel.obs)
        proj_fn = _make_dex_project_fn(perc, kernel.obs)
        ents_vis = {
            "bolt": {"pos": dom["bolt"]["pos"], "role": "object"},
            "bolt_goal_disc": {"pos": dom["bolt_goal_disc"]["pos"], "role": "container"},
            "nut": {"pos": dom["nut"]["pos"], "role": "object"},
        }
        ee_vis = {
            "L": kernel.pocket_world_pos("left"),
            "R": kernel.pocket_world_pos("right"),
        }
        annotated = VisualOverlayRenderer.render_annotated_frame(
            rgb_now, project_fn=proj_fn, entities_3d=ents_vis, last_cmd_xyz=last_cmd_xyz, actual_ee_map=ee_vis
        )
        del rgb_now

        prompt_n1000 = DEX_VIS2CLI_PATCH_PROMPT_NORM1000.replace("{reason}", reason).replace(
            "{last_feedback}", last_feedback[:260]
        )
        prompt_px = prompt_n1000.replace(
            "normalized coordinates in [0, 1000] (0=left/top, 1000=right/bottom)",
            f"pixel coordinates in {annotated.shape[1]}x{annotated.shape[0]} (x right, y down)",
        )
        res = vback.sparse_vis2cli(annotated, prompt_px, prompt_n1000)
        del annotated
        gate.record_sparse_call(reason, turn_idx)

        parsed = res.get("parsed") if isinstance(res.get("parsed"), dict) else {}
        patch_notes = cli_rt.apply_vis2cli_patch(parsed, list(dom.keys()))

        # Refresh 3D World-DOM from sparse frame + verify upright bolt & seated nut geometrically
        new_dom = perc.compile_dom_from_astra(kernel.obs, parsed)
        pillar = perc.probe_upright_bolt_pillar(kernel.obs, new_dom["bolt_goal_disc"]["pos"][:2], radius_m=0.14)
        if pillar is not None:
            new_dom["bolt"]["pos"], new_dom["bolt"]["top_z"] = pillar
            new_dom["bolt"]["axis"] = np.array([0.0, 0.0, 1.0])
            new_dom["bolt"]["upright"] = True
            # Check nut seated on upright bolt via 3D collar span
            pts = perc.full_table_cloud(kernel.obs, exclude_hands=True, stride=1)
            b_xy = pillar[0][:2]
            collar = pts[(np.linalg.norm(pts[:, :2] - b_xy[None, :], axis=1) < 0.036) & (pts[:, 2] >= 0.056) & (pts[:, 2] <= 0.086)]
            collar_span = float(np.max(np.ptp(collar[:, :2], axis=0))) if collar.shape[0] >= 10 else 0.0
            new_dom["nut"]["seated"] = collar_span >= 0.034
        else:
            new_dom["bolt"]["upright"] = False
            new_dom["nut"]["seated"] = False

        # Auto-execute mandatory park guardrail if vision requested clearing a blocking arm
        for side in list(cli_rt.require_park_ee):
            if side in ("left", "right") and held.get(side) is None:
                kernel.set_hand_smooth(side, "flat_open", steps=6, is_rehome=True)
                kernel.park_arm(side, is_rehome=True)
        cli_rt.require_park_ee = []

        kernel.consecutive_unrecovered_traps = 0
        kernel._last_trap_recovery_mode = "sparse"
        llm.trim_history(keep_tail=4)

        diag = str(parsed.get("visual_diagnosis", "") or "").strip()
        p_str = "; ".join(patch_notes) if patch_notes else "no_param_change"
        banner = (
            f"STDOUT [VIS2CLI_CALIBRATED | reason={reason} | backend={res['backend']} | {res['latency_ms']}ms | "
            f"cost=${res.get('cost_usd', 0.0):.4f} | image evicted -> pure-text resumed]\n"
            f"DIAGNOSIS: {diag or 'scene refreshed'}\n"
            f"CLI_PATCH: {p_str}\n"
            + self._format_shell_state(new_dom, kernel, gate, cli_rt, held)
        )
        return new_dom, parsed, banner

    def run_episode(self, seed: int, save_video_path: Optional[str] = None) -> Dict[str, Any]:
        t0_wall = time.perf_counter()
        cam_cfg = build_family_base_camera("screwing")
        env = gym.make(
            "NutBoltLong-Sharpa-v1",
            num_envs=1,
            obs_mode="rgbd",
            control_mode="pd_joint_pos",
            reward_mode="sparse",
            render_mode="rgb_array",
            sim_backend="cpu",
            sensor_configs={"base_camera": dict(pose=cam_cfg.pose, width=384, height=384, fov=cam_cfg.fov)},
        )
        obs, info = env.reset(seed=seed)
        perc = DexPerception3D(env.unwrapped)
        kernel = SharpaMotionKernel(env, obs, info, record_frames=bool(save_video_path))
        vback = Vis2CLIVisionBackend(
            backend=self.vision_backend_name,
            vllm_base_url=os.environ.get("CLI_LLM_BASE_URL", "http://127.0.0.1:8001/v1"),
            vllm_model=os.environ.get("CLI_LLM_MODEL", "Qwen/Qwen4-35B-A3B"),
            astra_model=os.environ.get("ASTRA_PRE_MODEL", "gpt-6.3-astra"),
        )
        gate = VisionGatePolicy(conf_threshold=self.conf_threshold, max_sparse_calls=self.max_sparse_calls)
        cli_rt = DynamicCLIRuntime(BASE_DEX_VERBS)

        # Phase 1: t=0 Scene & Initial CLI Affordance Compilation
        rgb0, _, _, _ = perc.capture_rgbd(kernel.obs)
        prompt0_px = DEX_ASTRA_COMPILE_PROMPT.format(
            width=rgb0.shape[1], height=rgb0.shape[0], extra_note="Initial t=0 workspace frame."
        )
        compiled = vback.compile_t0(rgb0, prompt0_px, DEX_QWEN4_T0_NORM1000_PROMPT)
        gate.calls_t0 += 1
        dom = perc.compile_dom_from_astra(kernel.obs, compiled["parsed"])
        cli_rt.apply_vis2cli_patch(compiled["parsed"], list(dom.keys()))
        del rgb0

        # Phase 2: Pure-Text CLI Loop (`0` vision tokens) + Confidence-Gated Tool Vision (`Vis2CLI`)
        llm = PureTextVLLMClient(
            system_prompt=WORLDSHELL_V4_DEX_SYSTEM_PROMPT,
            base_url=os.environ.get("CLI_LLM_BASE_URL", "http://127.0.0.1:8001/v1"),
            model=os.environ.get("CLI_LLM_MODEL", "Qwen/Qwen4-35B-A3B"),
            max_tokens=110,
        )

        held: Dict[str, Optional[str]] = {"left": None, "right": None}
        last_move_ctx: Dict[str, Dict[str, Any]] = {"left": {}, "right": {}}
        last_cmd_xyz: Optional[np.ndarray] = None
        last_feedback = "t=0 boot"
        ttfts: List[float] = []
        step_ms: List[float] = []
        transcript: List[Dict[str, Any]] = []
        logged_error: Optional[str] = None

        next_msg = self._format_shell_state(dom, kernel, gate, cli_rt, held) + "\n$ "
        try:
            for turn_idx in range(28):
                if kernel.done:
                    break
                try:
                    dec = llm.step_cli(next_msg)
                except Exception as e:
                    logged_error = f"vllm_error: {e}"
                    break
                ttfts.append(dec.ttft_ms)
                step_ms.append(dec.total_ms)

                cmd_clean, model_conf, conf_reason = parse_cli_and_confidence(dec.command)
                cmd_expanded = cli_rt.expand_alias(cmd_clean)
                gate.record_conf(model_conf)
                first_verb = cmd_expanded.split()[0].lstrip("+$ ").lower() if cmd_expanded.split() else ""

                # TOOL-SIDE PRE-EXECUTION CONFIDENCE / AUDIT GATE!
                open_pre, pre_reason = gate.should_open_before_exec(model_conf, turn_idx, first_verb)
                if open_pre:
                    dom, parsed_v, banner = self._run_vis2cli_sparse_calibration(
                        reason=pre_reason,
                        turn_idx=turn_idx,
                        last_feedback=f"Intercepted `{cmd_expanded}` (conf={model_conf:.2f}, {conf_reason}); prev={last_feedback}",
                        perc=perc,
                        kernel=kernel,
                        vback=vback,
                        gate=gate,
                        cli_rt=cli_rt,
                        llm=llm,
                        dom=dom,
                        held=held,
                        last_cmd_xyz=last_cmd_xyz,
                    )
                    if pre_reason == "pre_done_audit":
                        if bool(parsed_v.get("task_verified_complete", False)) and dom["bolt"].get("upright") and dom["nut"].get("seated"):
                            transcript.append({"turn": turn_idx, "cmd": dec.command, "conf": model_conf, "out": "SESSION_DONE_VIS2CLI_VERIFIED"})
                            break
                        out_msg = (
                            f"STDERR [AUDIT_REJECTED_DONE]: Sparse Vis2CLI audit found task INCOMPLETE! "
                            f"Re-execute remaining stage(s) using updated DOM & CLI guardrails.\n{banner}"
                        )
                    else:
                        out_msg = (
                            f"STDOUT [CONF_GATE_OPENED]: Tool opened 1 sparse visual frame BEFORE executing `{cmd_expanded}` "
                            f"(reason={pre_reason}). Re-emit your next CLI command with updated DOM & guardrails.\n{banner}"
                        )
                    last_feedback = out_msg[:200]
                    transcript.append({"turn": turn_idx, "cmd": dec.command, "conf": model_conf, "gate": pre_reason, "ttft_ms": dec.ttft_ms, "out": out_msg[:240]})
                    next_msg = f"{out_msg}\n$ "
                    continue

                if first_verb in ("done", "exit", "quit"):
                    transcript.append({"turn": turn_idx, "cmd": dec.command, "conf": model_conf, "ttft_ms": dec.ttft_ms, "out": "SESSION_DONE"})
                    break

                rc, out_msg, dom, anomaly_tag, cmd_xyz_new = self._exec_universal_cmd(
                    cmd_expanded, perc, kernel, cli_rt, dom, held, last_move_ctx
                )
                if cmd_xyz_new is not None:
                    last_cmd_xyz = cmd_xyz_new
                if first_verb in ("grasp_vec", "move_vec", "release_vec", "twist_vec", "park"):
                    gate.mark_physical_action()
                last_feedback = f"{cmd_expanded} -> {out_msg[:180]}"

                # TOOL-SIDE POST-EXECUTION ANOMALY GATE (`TRAP_BLOCKED` / `2-TRAP`)!
                open_post, post_reason = gate.should_open_after_exec(anomaly_tag, kernel.consecutive_unrecovered_traps)
                if open_post and not kernel.done:
                    dom, _, banner = self._run_vis2cli_sparse_calibration(
                        reason=post_reason,
                        turn_idx=turn_idx,
                        last_feedback=last_feedback,
                        perc=perc,
                        kernel=kernel,
                        vback=vback,
                        gate=gate,
                        cli_rt=cli_rt,
                        llm=llm,
                        dom=dom,
                        held=held,
                        last_cmd_xyz=last_cmd_xyz,
                    )
                    out_msg = f"{out_msg}\n{banner}"

                transcript.append(
                    {"turn": turn_idx, "cmd": dec.command, "conf": model_conf, "rc": rc, "anom": anomaly_tag, "ttft_ms": dec.ttft_ms, "out": out_msg[:240]}
                )
                next_msg = f"{out_msg}\n$ "
        finally:
            if save_video_path and kernel.frames:
                os.makedirs(os.path.dirname(save_video_path), exist_ok=True)
                imageio.mimsave(save_video_path, kernel.frames, fps=15)
            cum_rot_native = float(kernel.info.get("cum_rotation", torch.tensor([0.0])).item())
            smooth = compute_trajectory_smoothness_metrics(np.asarray(kernel.active_trace), dt=kernel.dt)
            env.close()

        tot_steps = max(1, kernel.control_steps)
        pure_pct = round(100.0 * kernel.pure_text_control_steps / tot_steps, 2)
        net_rot_pass = (kernel.audit_peak_ccw_rad >= math.pi - 1e-3) and (cum_rot_native >= math.pi - 1e-3)
        v_tel = vback.telemetry()
        g_tel = gate.telemetry()
        return {
            "seed": seed,
            "system": "WorldShell v4 (Vis2CLI + ConfGate)",
            "native_success": bool(kernel.native_success),
            "net_rot_pass": bool(net_rot_pass),
            "dual_verified_success": bool(kernel.native_success and net_rot_pass),
            "stage_bolt_placed": bool(kernel.stage_bolt_ok),
            "stage_nut_placed": bool(kernel.stage_nut_ok),
            "stage_turned": bool(kernel.stage_turn_ok),
            "cum_rotation_native_rad": round(cum_rot_native, 4),
            "audit_net_ccw_rad": round(kernel.audit_net_ccw_rad, 4),
            "audit_peak_ccw_rad": round(kernel.audit_peak_ccw_rad, 4),
            **v_tel,
            **g_tel,
            "cli_patches_applied": cli_rt.patches_applied,
            "runtime_vision_tokens_to_llm": 0,
            "cli_turns": len(ttfts),
            "mean_ttft_ms": round(float(np.mean(ttfts)), 2) if ttfts else 0.0,
            "mean_cli_step_ms": round(float(np.mean(step_ms)), 2) if step_ms else 0.0,
            "control_steps": kernel.control_steps,
            "pure_text_step_pct": pure_pct,
            "total_traps": kernel.total_traps,
            "smoothness": smooth,
            "wall_s": round(time.perf_counter() - t0_wall, 2),
            "error": logged_error,
            "transcript": transcript,
        }

    def _exec_universal_cmd(
        self,
        cmd_line: str,
        perc: DexPerception3D,
        kernel: SharpaMotionKernel,
        cli_rt: DynamicCLIRuntime,
        dom: Dict[str, Any],
        held: Dict[str, Optional[str]],
        last_move_ctx: Dict[str, Dict[str, Any]],
    ) -> Tuple[int, str, Dict[str, Any], str, Optional[np.ndarray]]:
        clean = re.split(r"\s+#\s", cmd_line.strip(), maxsplit=1)[0].strip()
        try:
            tokens = shlex.split(clean)
        except ValueError as e:
            return 2, f"STDERR [E_SYNTAX]: {e}", dom, "", None
        if not tokens:
            return 2, "STDERR [E_EMPTY]: emit a valid command", dom, "", None

        verb = tokens[0].lstrip("+$ ").lower()
        if cli_rt.is_verb_disabled(verb):
            return 2, f"STDERR [E_VERB_DISABLED_BY_VIS2CLI]: `{verb}` disabled in current visual state; active={cli_rt.enabled_verbs}", dom, "", None

        pos_args, flags = _parse_flags(tokens[1:])

        if verb in ("status", "ls"):
            return 0, "STDOUT: OK", dom, "", None

        if verb == "park":
            side = flags.get("hand", flags.get("ee", pos_args[0] if pos_args else "left")).lower()
            if side not in ("left", "right"):
                return 2, f"STDERR [E_HAND]: park requires --hand=left|right (got {side})", dom, "", None
            if held[side] is None:
                kernel.set_hand_smooth(side, "flat_open", steps=6)
            kernel.park_arm(side)
            return 0, f"STDOUT: PARKED {side} arm outward clear of workspace (palm={kernel.palm_pose(side)[0].round(3).tolist()})", dom, "", None

        if verb == "probe_vec":
            hid = (pos_args[0] if pos_args else "bolt").lstrip("#")
            if hid not in dom:
                return 2, f"STDERR [E_ID]: unknown #{hid}", dom, "", None
            ent = dom[hid]
            if ent.get("upright"):
                res = perc.probe_upright_bolt_pillar(kernel.obs, ent["pos"][:2], radius_m=0.12)
                if res is not None:
                    ent["pos"], ent["top_z"] = res
                    return 0, f"STDOUT: PROBE #{hid} (upright 3D pillar) -> pos=({ent['pos'][0]:.3f},{ent['pos'][1]:.3f},{ent['pos'][2]:.3f}) top_z={ent['top_z']:.3f}", dom, "", ent["pos"].copy()
            res = perc.probe_object_blob(kernel.obs, ent["pos"][:2], radius_m=0.10)
            if res is not None:
                p_ref, tz = res
                ent["pos"] = np.array([p_ref[0], p_ref[1], min(float(p_ref[2]), 0.018 if hid == "bolt" else 0.010)], dtype=np.float64)
                ent["top_z"] = tz
                return 0, f"STDOUT: PROBE #{hid} -> pos=({ent['pos'][0]:.3f},{ent['pos'][1]:.3f},{ent['pos'][2]:.3f}) top_z={ent['top_z']:.3f}", dom, "", ent["pos"].copy()
            return 0, f"STDOUT: PROBE #{hid} -> unchanged", dom, "", None

        if verb == "grasp_vec":
            hid = (pos_args[0] if pos_args else "").lstrip("#")
            if hid not in dom or hid == "bolt_goal_disc":
                return 2, f"STDERR [E_ID]: unknown graspable #{hid}", dom, "", None
            side = flags.get("hand", "left" if hid == "bolt" else "right").lower()
            if side not in ("left", "right"):
                return 2, f"STDERR [E_HAND]: hand must be left|right", dom, "", None
            ent = dom[hid]
            vel = _safe_float(flags.get("vel", "0.22"), 0.22) * cli_rt.vel_scale
            offset = _parse_vec3(flags.get("offset", "(0,0,0)")) + cli_rt.get_anchor_offset(hid)

            if side == "left":
                grip = float(np.clip(_safe_float(flags.get("grip", "0.84"), 0.84) + cli_rt.grip_delta, 0.72, 0.96))
                if _safe_int(flags.get("flip_axis", "0"), 0) == 1 and "axis" in ent:
                    ent["axis"] = -ent["axis"]
                u_xy = np.asarray(ent.get("axis", [1.0, 0.0, 0.0])[:2], dtype=np.float64)
                nu = float(np.linalg.norm(u_xy))
                u_xy = u_xy / nu if nu > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
                fwd1 = np.array([-u_xy[1], u_xy[0]], dtype=np.float64)
                if fwd1[0] < 0.0:
                    fwd1 = -fwd1
                    kernel.bolt_flip_up = True
                else:
                    kernel.bolt_flip_up = False
                R_grasp = make_human_angled_rot(fwd1, pitch_from_vert_deg=48.0)
                grasp_xy = ent["pos"][:2] + 0.006 * u_xy + offset[:2]
                grasp_z = max(0.015, min(0.022, float(ent["pos"][2]) - 0.001 + float(offset[2])))
                cmd_tgt = np.array([grasp_xy[0], grasp_xy[1], grasp_z], dtype=np.float64)

                kernel.LEFT_BOLT_POCKET_LOCAL = kernel.presets["left"]["pocket"].copy()
                kernel.set_hand_smooth("left", "bolt_open_c", steps=8)
                kernel.move_pocket_se3("left", [np.array([grasp_xy[0], grasp_xy[1], 0.115 + cli_rt.clear_z_add])], R_grasp, vel=max(0.24, vel), settle_steps=4)
                kernel.move_pocket_se3("left", [cmd_tgt], R_grasp, vel=0.15 * cli_rt.vel_scale, settle_steps=8)
                track_err_mm = float(np.linalg.norm(kernel.pocket_world_pos("left")[:2] - cmd_tgt[:2])) * 1000.0
                kernel.set_hand_smooth("left", "bolt_power", grip=grip, steps=18)
                kernel.move_pocket_se3("left", [np.array([grasp_xy[0], grasp_xy[1], 0.160 + cli_rt.clear_z_add])], R_grasp, vel=0.22 * cli_rt.vel_scale, settle_steps=4)

                load = kernel.finger_joint_tracking_load("left")
                leftover = perc.probe_object_blob(kernel.obs, ent["pos"][:2], radius_m=0.06, z_min=0.006, z_max=0.06)
                depth_cleared = leftover is None
                ok = (depth_cleared and load > 0.045) or (load > 0.115)
            else:
                n_ref = perc.probe_object_blob(kernel.obs, ent["pos"][:2], radius_m=0.055, z_min=0.004, z_max=0.035)
                if n_ref is not None:
                    ent["pos"], ent["top_z"] = n_ref
                grip = float(np.clip(0.78 + cli_rt.grip_delta, 0.72, 0.90))
                R_nut = make_human_angled_rot(np.array([0.85, 0.52]), pitch_from_vert_deg=56.0)
                R_lvl = _make_right_nut_level_rot(np.array([0.85, 0.52]), kernel.presets["right"]["nut_z_in_palm"], pitch_deg=56.0)
                g_xy = ent["pos"][:2] + offset[:2]
                g_z = max(0.007, min(0.012, 0.008 + float(offset[2])))
                cmd_tgt = np.array([g_xy[0], g_xy[1], g_z], dtype=np.float64)

                kernel.RIGHT_TRIPOD_LOCAL = kernel.presets["right"]["pocket"].copy()
                kernel.set_hand_smooth("right", "tripod_open", steps=8)
                kernel.move_pocket_se3("right", [np.array([g_xy[0], g_xy[1], 0.095 + cli_rt.clear_z_add])], R_nut, vel=max(0.26, vel), settle_steps=4)
                kernel.move_pocket_se3("right", [cmd_tgt], R_nut, vel=0.16 * cli_rt.vel_scale, settle_steps=8)
                track_err_mm = float(np.linalg.norm(kernel.pocket_world_pos("right")[:2] - cmd_tgt[:2])) * 1000.0
                kernel.set_hand_smooth("right", "tripod_pinch", grip=grip, steps=18)
                kernel.RIGHT_TRIPOD_LOCAL = kernel.presets["right"]["pocket_carry"].copy()
                kernel.move_pocket_se3("right", [np.array([g_xy[0], g_xy[1], 0.145 + cli_rt.clear_z_add])], R_lvl, vel=0.22 * cli_rt.vel_scale, settle_steps=4)

                load = kernel.finger_joint_tracking_load("right")
                leftover = perc.probe_object_blob(kernel.obs, ent["pos"][:2], radius_m=0.055, z_min=0.005, z_max=0.035)
                depth_cleared = leftover is None
                ok = (depth_cleared and load > 0.045) or (load > 0.120)

            if track_err_mm > 60.0 and not ok:
                kernel.total_traps += 1
                kernel.consecutive_unrecovered_traps += 1
                return 1, f"STDERR [TRAP_BLOCKED]: {side} hand stalled during grasp (xy_err={track_err_mm:.1f}mm > 60mm, load={load:.3f}).", dom, "TRAP_BLOCKED", cmd_tgt
            if not ok:
                kernel.set_hand_smooth(side, "bolt_open_c" if side == "left" else "tripod_open", steps=8)
                kernel.total_traps += 1
                kernel.consecutive_unrecovered_traps += 1
                loc = perc.probe_object_blob(kernel.obs, ent["pos"][:2], radius_m=0.10)
                if loc is not None:
                    ent["pos"] = np.array([loc[0][0], loc[0][1], min(float(loc[0][2]), 0.018 if hid == "bolt" else 0.010)], dtype=np.float64)
                    ent["top_z"] = loc[1]
                return 1, f"STDERR [TRAP_EMPTY_GRASP]: missed #{hid} with {side} hand (load={load:.3f}, depth_cleared={depth_cleared}, track_err={track_err_mm:.1f}mm).", dom, "TRAP_EMPTY_GRASP", cmd_tgt
            held[side] = hid
            return 0, f"STDOUT: GRASPED #{hid} with {side} hand (load={load:.3f}, depth_cleared={depth_cleared}, track_err={track_err_mm:.1f}mm)", dom, "", cmd_tgt

        if verb == "move_vec":
            side = flags.get("hand", "left" if held["left"] else "right").lower()
            obj_id = held.get(side)
            if obj_id is None:
                return 1, f"STDERR [E_NO_PAYLOAD]: {side} hand is empty; call `grasp_vec` first", dom, "", None
            dest_id = (flags.get("to", "") or (pos_args[0] if pos_args else "")).lstrip("#")
            if dest_id not in dom:
                return 2, f"STDERR [E_DEST]: unknown #{dest_id}", dom, "", None
            vel = _safe_float(flags.get("vel", "0.18"), 0.18) * cli_rt.vel_scale
            offset = _parse_vec3(flags.get("offset", "(0,0,0)")) + cli_rt.get_anchor_offset(dest_id)
            align_axis = flags.get("align_axis", "")
            level_face = _safe_int(flags.get("level_face", "0"), 0) == 1

            if side == "left" and align_axis:
                disc_xy = dom[dest_id]["pos"][:2] + offset[:2]
                R_up = _make_left_bolt_upright_rot(flip_up=kernel.bolt_flip_up)
                touch_z = (0.043 if kernel.bolt_flip_up else 0.028) + float(offset[2])
                cmd_tgt = np.array([disc_xy[0], disc_xy[1], touch_z], dtype=np.float64)
                kernel.move_pocket_se3("left", [np.array([disc_xy[0], disc_xy[1], 0.155 + cli_rt.clear_z_add])], R_up, vel=max(0.18, vel), settle_steps=5)
                kernel.move_pocket_se3("left", [np.array([disc_xy[0], disc_xy[1], touch_z + 0.014])], R_up, vel=0.12 * cli_rt.vel_scale, settle_steps=4)
                kernel.move_pocket_se3("left", [cmd_tgt], R_up, vel=0.035, settle_steps=10)
                xy_err_mm = float(np.linalg.norm(kernel.pocket_world_pos("left")[:2] - cmd_tgt[:2])) * 1000.0
                last_move_ctx["left"] = {"mode": "upright", "dest": dest_id, "xy": disc_xy, "R": R_up, "z": touch_z}
                if xy_err_mm > 60.0:
                    kernel.total_traps += 1
                    kernel.consecutive_unrecovered_traps += 1
                    return 1, f"STDERR [TRAP_BLOCKED]: left arm stalled moving #{obj_id} to #{dest_id} (xy_err={xy_err_mm:.1f}mm > 60mm).", dom, "TRAP_BLOCKED", cmd_tgt
                return 0, f"STDOUT: MOVED #{obj_id} aligned {align_axis} onto #{dest_id} at ({disc_xy[0]:.3f},{disc_xy[1]:.3f},{touch_z:.3f}) xy_err={xy_err_mm:.1f}mm | left_held={obj_id}", dom, "", cmd_tgt

            if side == "right" and (level_face or dom[dest_id].get("upright")):
                pillar = perc.probe_upright_bolt_pillar(kernel.obs, dom[dest_id]["pos"][:2], radius_m=0.12)
                if pillar is not None:
                    dom[dest_id]["pos"], dom[dest_id]["top_z"] = pillar
                bx, by = float(dom[dest_id]["pos"][0]) + float(offset[0]), float(dom[dest_id]["pos"][1]) + float(offset[1])
                clear_z = max(_safe_float(flags.get("clear_z", "0.145"), 0.145), 0.145) + cli_rt.clear_z_add
                seat_z = 0.074 + float(offset[2])
                cmd_over = np.array([bx, by, clear_z], dtype=np.float64)
                cmd_seat = np.array([bx, by, seat_z], dtype=np.float64)

                kernel.RIGHT_TRIPOD_LOCAL = kernel.presets["right"]["pocket_carry"].copy()
                R_lvl = _make_right_nut_level_rot(np.array([0.85, 0.52]), kernel.presets["right"]["nut_z_in_palm"], pitch_deg=56.0)
                kernel.move_pocket_se3("right", [cmd_over], R_lvl, vel=0.24 * cli_rt.vel_scale, settle_steps=6)
                over_err_mm = float(np.linalg.norm(kernel.pocket_world_pos("right")[:2] - cmd_over[:2])) * 1000.0
                if over_err_mm > 55.0:
                    kernel.total_traps += 1
                    kernel.consecutive_unrecovered_traps += 1
                    return 1, f"STDERR [TRAP_BLOCKED]: right arm physically blocked en route to #{dest_id} (xy_err={over_err_mm:.1f}mm > 55mm, actual={kernel.pocket_world_pos('right').round(3).tolist()} vs cmd={cmd_over.round(3).tolist()}). Check opposing arm clearance!", dom, "TRAP_BLOCKED", cmd_over
                kernel.move_pocket_se3("right", [np.array([bx, by, 0.095])], R_lvl, vel=max(0.12, vel), settle_steps=6)
                kernel.move_pocket_se3("right", [cmd_seat], R_lvl, vel=0.045, settle_steps=6)
                track_err_mm = float(np.linalg.norm(kernel.pocket_world_pos("right") - cmd_seat)) * 1000.0
                last_move_ctx["right"] = {"mode": "coaxial", "dest": dest_id, "xy": np.array([bx, by]), "R": R_lvl, "clear_z": clear_z}
                return 0, f"STDOUT: MOVED #{obj_id} coaxially onto #{dest_id} at ({bx:.3f},{by:.3f},{seat_z:.3f}) track_err={track_err_mm:.1f}mm", dom, "", cmd_seat

            tx, ty = float(dom[dest_id]["pos"][0]) + float(offset[0]), float(dom[dest_id]["pos"][1]) + float(offset[1])
            _, R_cur = kernel.palm_pose(side)
            cmd_tgt = np.array([tx, ty, 0.065 + float(offset[2])], dtype=np.float64)
            kernel.move_pocket_se3(side, [np.array([tx, ty, 0.145 + cli_rt.clear_z_add]), cmd_tgt], R_cur, vel=vel, settle_steps=5)
            track_err_mm = float(np.linalg.norm(kernel.pocket_world_pos(side) - cmd_tgt)) * 1000.0
            last_move_ctx[side] = {"mode": "generic", "dest": dest_id, "xy": np.array([tx, ty]), "R": R_cur, "z": 0.065}
            anom = "TRAP_BLOCKED" if track_err_mm > 35.0 else ""
            return (1 if anom else 0), f"{'STDERR [TRAP_BLOCKED]' if anom else 'STDOUT'}: MOVED #{obj_id} to #{dest_id} track_err={track_err_mm:.1f}mm", dom, anom, cmd_tgt

        if verb == "release_vec":
            side = flags.get("hand", "left" if held["left"] else "right").lower()
            park = _safe_int(flags.get("park", "0"), 0) == 1
            obj_id = held.get(side)
            ctx = last_move_ctx.get(side, {})
            if side == "left":
                kernel.set_hand_smooth("left", "bolt_open_c", steps=14)
                R_up = ctx.get("R", _make_left_bolt_upright_rot(flip_up=kernel.bolt_flip_up))
                xy = ctx.get("xy", dom["bolt_goal_disc"]["pos"][:2])
                z0 = float(ctx.get("z", 0.040))
                ret = np.array([xy[0], xy[1], z0]) - 0.085 * R_up[:, 2] + np.array([0.0, 0.0, 0.055])
                kernel.move_pocket_se3("left", [ret, ret + np.array([0.0, 0.0, 0.11])], R_up, vel=0.22, settle_steps=4)
                kernel.set_hand_smooth("left", "flat_open", steps=6)
                if park:
                    kernel.park_arm("left")
                held["left"] = None
                for _ in range(10):
                    kernel.step_action()
                if ctx.get("mode") == "upright" and obj_id == "bolt":
                    pillar = perc.probe_upright_bolt_pillar(kernel.obs, xy, radius_m=0.12)
                    if pillar is None:
                        kernel.total_traps += 1
                        kernel.consecutive_unrecovered_traps += 1
                        pts_f = perc.full_table_cloud(kernel.obs, exclude_hands=True, stride=1)
                        near_f = pts_f[(np.linalg.norm(pts_f[:, :2] - xy[None, :], axis=1) < 0.24) & (pts_f[:, 2] >= 0.006) & (pts_f[:, 2] <= 0.065)]
                        if near_f.shape[0] >= 25:
                            dom["bolt"] = perc._fit_fallen_bolt_from_pts(near_f, np.median(near_f, axis=0))
                        dom["bolt"]["upright"] = False
                        return 1, f"STDERR [TRAP_OBJECT_TIPPED]: #{obj_id} did not remain upright (no 3D pillar >78mm). Refit pos=({dom['bolt']['pos'][0]:.3f},{dom['bolt']['pos'][1]:.3f}).", dom, "TRAP_OBJECT_TIPPED", np.array([xy[0], xy[1], 0.04])
                    dom["bolt"]["pos"], dom["bolt"]["top_z"] = pillar
                    dom["bolt"]["axis"] = np.array([0.0, 0.0, 1.0])
                    dom["bolt"]["upright"] = True
                    kernel.consecutive_unrecovered_traps = 0
                    return 0, f"STDOUT: RELEASED #{obj_id} upright at ({pillar[0][0]:.3f},{pillar[0][1]:.3f}) top_z={pillar[1]:.3f}m | STATE: bolt_upright=True nut_seated={dom['nut'].get('seated', False)}", dom, "", pillar[0].copy()
                return 0, f"STDOUT: RELEASED left hand (park={park})", dom, "", None
            else:
                kernel.set_hand_smooth("right", "tripod_open", steps=10)
                R_lvl = ctx.get("R", _make_right_nut_level_rot(np.array([0.85, 0.52]), kernel.presets["right"]["nut_z_in_palm"], pitch_deg=56.0))
                xy = ctx.get("xy", dom["bolt"]["pos"][:2])
                cz = float(ctx.get("clear_z", 0.145))
                kernel.move_pocket_se3("right", [np.array([xy[0], xy[1], max(cz, 0.165)]), np.array([xy[0], xy[1] - 0.10, 0.220])], R_lvl, vel=0.26, settle_steps=3)
                if park:
                    kernel.park_arm("right")
                held["right"] = None
                for _ in range(14):
                    kernel.step_action()
                if ctx.get("mode") == "coaxial" and obj_id == "nut":
                    pts = perc.full_table_cloud(kernel.obs, exclude_hands=True, stride=1)
                    collar = pts[(np.linalg.norm(pts[:, :2] - xy[None, :], axis=1) < 0.036) & (pts[:, 2] >= 0.056) & (pts[:, 2] <= 0.086)]
                    collar_span = float(np.max(np.ptp(collar[:, :2], axis=0))) if collar.shape[0] >= 10 else 0.0
                    fallen = pts[(np.linalg.norm(pts[:, :2] - xy[None, :], axis=1) > 0.036) & (np.linalg.norm(pts[:, :2] - xy[None, :], axis=1) < 0.30) & (pts[:, 2] >= 0.004) & (pts[:, 2] <= 0.030)]
                    if collar_span < 0.034:
                        kernel.total_traps += 1
                        kernel.consecutive_unrecovered_traps += 1
                        if fallen.shape[0] >= 18:
                            c_xy = np.median(fallen[:, :2], axis=0)
                            dom["nut"]["pos"] = np.array([float(c_xy[0]), float(c_xy[1]), 0.008])
                        dom["nut"]["seated"] = False
                        return 1, f"STDERR [TRAP_PLACE_SPILL_3D]: #{obj_id} not seated on bolt (collar_span={collar_span:.3f}m < 0.034m; fallen_pos=({dom['nut']['pos'][0]:.3f},{dom['nut']['pos'][1]:.3f})).", dom, "TRAP_PLACE_SPILL_3D", np.array([xy[0], xy[1], 0.07])
                    dom["nut"]["pos"] = np.array([float(xy[0]), float(xy[1]), 0.068])
                    dom["nut"]["seated"] = True
                    kernel.consecutive_unrecovered_traps = 0
                    return 0, f"STDOUT: RELEASED #{obj_id} coaxially seated at ({xy[0]:.3f},{xy[1]:.3f},0.068) collar_span={collar_span:.3f}m | STATE: bolt_upright=True nut_seated=True", dom, "", np.array([xy[0], xy[1], 0.068])
                return 0, f"STDOUT: RELEASED right hand (park={park})", dom, "", None

        if verb == "twist_vec":
            hid = (pos_args[0] if pos_args else "nut").lstrip("#")
            strokes = max(6, _safe_int(flags.get("strokes", "8"), 8))
            grip = float(np.clip(_safe_float(flags.get("grip", "0.90"), 0.90) + cli_rt.grip_delta, 0.82, 0.98))
            center = dom["bolt"]["pos"][:2] if dom.get("bolt", {}).get("upright") else dom.get(hid, {}).get("pos", np.zeros(3))[:2]
            off = cli_rt.get_anchor_offset(hid)
            bx, by = float(center[0]) + float(off[0]), float(center[1]) + float(off[1])
            turn_z = 0.052 + float(off[2])
            hover_z = 0.145 + cli_rt.clear_z_add

            kernel.RIGHT_TRIPOD_LOCAL = kernel.presets["right"]["pocket_turn"].copy()
            base_yaw_rad = math.atan2(0.52, 0.85)
            yaw_lo = base_yaw_rad - math.radians(45.0)
            yaw_hi = base_yaw_rad + math.radians(45.0)
            contact_strokes = 0
            loads: List[float] = []
            max_err_mm = 0.0

            for _ in range(strokes):
                if kernel.done:
                    break
                R_start = _make_palm_down_rot(np.array([math.cos(yaw_lo), math.sin(yaw_lo)]))
                R_end = _make_palm_down_rot(np.array([math.cos(yaw_hi), math.sin(yaw_hi)]))
                kernel.set_hand_smooth("right", "turn_open", steps=7)
                kernel.move_pocket_se3("right", [np.array([bx, by, hover_z])], R_start, vel=0.32 * cli_rt.vel_scale, settle_steps=3)
                kernel.move_pocket_se3("right", [np.array([bx, by, turn_z])], R_start, vel=0.16 * cli_rt.vel_scale, settle_steps=5)
                max_err_mm = max(max_err_mm, float(np.linalg.norm(kernel.pocket_world_pos("right")[:2] - np.array([bx, by]))) * 1000.0)
                kernel.set_hand_smooth("right", "turn_pinch", grip=grip, steps=10)
                ld = kernel.finger_joint_tracking_load("right")
                loads.append(ld)
                if ld > 0.020:
                    contact_strokes += 1
                loc = kernel.RIGHT_TRIPOD_LOCAL
                sag_int = np.zeros(3, dtype=np.float64)
                for tk in range(1, 31):
                    s = tk / 30.0
                    u = 10 * s**3 - 15 * s**4 + 6 * s**5
                    yaw_k = yaw_lo + u * (yaw_hi - yaw_lo)
                    Rk = _make_palm_down_rot(np.array([math.cos(yaw_k), math.sin(yaw_k)]))
                    tgt_pkt = np.array([bx, by, turn_z], dtype=np.float64)
                    sag_int = np.clip(sag_int + 0.22 * (tgt_pkt - kernel.pocket_world_pos("right")), -0.055, 0.055)
                    pk_palm = (tgt_pkt + sag_int) - Rk @ loc
                    q_seed = kernel.agent.robot.get_qpos().cpu().numpy()[0].astype(np.float64)
                    q_seed[kernel.ik.arm_qidx["left"]] = kernel.cmd_left_arm
                    q_seed[kernel.ik.arm_qidx["right"]] = kernel.cmd_right_arm
                    kernel.cmd_right_arm, _, _ = kernel.ik.solve_arm_ik("right", pk_palm, Rk, q_seed, iters=16)
                    kernel.step_action()
                    if kernel.done:
                        break
                kernel.set_hand_smooth("right", "turn_open", steps=8)
                kernel.move_pocket_se3("right", [np.array([bx, by, hover_z])], R_end, vel=0.30 * cli_rt.vel_scale, settle_steps=2)

            for _ in range(8):
                kernel.step_action()
            mean_ld = float(np.mean(loads)) if loads else 0.0
            cmd_tgt = np.array([bx, by, turn_z], dtype=np.float64)
            if max_err_mm > 55.0 and not kernel.done:
                kernel.total_traps += 1
                kernel.consecutive_unrecovered_traps += 1
                return 1, f"STDERR [TRAP_BLOCKED]: twist_vec xy_err={max_err_mm:.1f}mm > 55mm ({contact_strokes}/{strokes} loaded strokes, mean_load={mean_ld:.3f}).", dom, "TRAP_BLOCKED", cmd_tgt
            if contact_strokes >= 2 or kernel.done:
                kernel.consecutive_unrecovered_traps = 0
                # Honest proprioceptive report ONLY — NO hardcoded "Call done"! Model decides & sets confidence.
                return 0, f"STDOUT: TWISTED #{hid} about +Z ({contact_strokes}/{strokes} loaded CCW strokes, mean_load={mean_ld:.3f}, max_track_err={max_err_mm:.1f}mm).", dom, "", cmd_tgt
            kernel.total_traps += 1
            kernel.consecutive_unrecovered_traps += 1
            return 1, f"STDERR [TRAP_TWIST_NO_CONTACT]: low contact ({contact_strokes}/{strokes}, mean_load={mean_ld:.3f}).", dom, "TRAP_TWIST_NO_CONTACT", cmd_tgt

        return 2, f"STDERR [E_VERB]: unknown verb {verb!r}", dom, "", None


def _worker(item: Tuple[int, str, float, int, Optional[str]]) -> Dict[str, Any]:
    seed, vback, conf_th, max_sp, vid = item
    return WorldShellV4DexAgent(
        vision_backend=vback, conf_threshold=conf_th, max_sparse_calls=max_sp
    ).run_episode(seed=seed, save_video_path=vid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="0-4")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--vision_backend", choices=["qwen4_local", "astra_t0_qwen4_sparse", "astra_all"], default="astra_t0_qwen4_sparse")
    ap.add_argument("--conf_threshold", type=float, default=0.72)
    ap.add_argument("--max_sparse_calls", type=int, default=5)
    ap.add_argument("--out_jsonl", type=str, default="results/worldshell_v4_dex.jsonl")
    ap.add_argument("--video_dir", type=str, default="results/worldshell_v4_dex_videos")
    ap.add_argument("--record_first_n", type=int, default=4)
    args = ap.parse_args()

    seeds: List[int] = []
    for part in args.seeds.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            seeds.extend(range(int(a), int(b) + 1))
        elif part:
            seeds.append(int(part))

    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    if os.path.exists(args.out_jsonl):
        os.remove(args.out_jsonl)

    items = [
        (
            s,
            args.vision_backend,
            args.conf_threshold,
            args.max_sparse_calls,
            os.path.join(args.video_dir, f"worldshell_v4_nutbolt_s{s:02d}.mp4") if i < args.record_first_n else None,
        )
        for i, s in enumerate(seeds)
    ]
    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for fut in as_completed([ex.submit(_worker, it) for it in items]):
            r = fut.result()
            results.append(r)
            with open(args.out_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(
                f"[seed={r['seed']:02d}] dual_ok={r['dual_verified_success']} (nat={r['native_success']}, ccw={math.degrees(r['audit_peak_ccw_rad']):.1f}deg) "
                f"st=({int(r['stage_bolt_placed'])},{int(r['stage_nut_placed'])},{int(r['stage_turned'])}) "
                f"vlm={r['vlm_calls']}(q4={r['local_qwen4_vision_calls']},conf={r['calls_conf_gate']},blk={r['calls_blocked']},aud={r['calls_audit']}) "
                f"patches={r['cli_patches_applied']} cost=${r['vlm_cost_usd']:.4f} ttft={r['mean_ttft_ms']}ms wall={r['wall_s']}s",
                flush=True,
            )

    results.sort(key=lambda x: x["seed"])
    n = max(1, len(results))
    summary = {
        "system": "WorldShell v4 (Vis2CLI + ConfGate)",
        "vision_backend": args.vision_backend,
        "conf_threshold": args.conf_threshold,
        "episodes": len(results),
        "dual_verified_success": f"{sum(r['dual_verified_success'] for r in results)}/{len(results)}",
        "native_success": f"{sum(r['native_success'] for r in results)}/{len(results)}",
        "stage1_pct": round(100.0 * sum(r["stage_bolt_placed"] for r in results) / n, 2),
        "stage2_pct": round(100.0 * sum(r["stage_nut_placed"] for r in results) / n, 2),
        "stage3_pct": round(100.0 * sum(r["stage_turned"] for r in results) / n, 2),
        "mean_vlm_calls": round(float(np.mean([r["vlm_calls"] for r in results])), 2),
        "mean_local_qwen4_vis": round(float(np.mean([r["local_qwen4_vision_calls"] for r in results])), 2),
        "total_vlm_cost_usd": round(float(sum(r["vlm_cost_usd"] for r in results)), 4),
        "mean_cli_patches": round(float(np.mean([r["cli_patches_applied"] for r in results])), 2),
        "mean_pure_text_step_pct": round(float(np.mean([r["pure_text_step_pct"] for r in results])), 2),
        "mean_ttft_ms": round(float(np.mean([r["mean_ttft_ms"] for r in results])), 2),
    }
    print("=== WORLDSHELL v4 DEXARENA SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
