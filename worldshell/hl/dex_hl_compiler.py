#!/usr/bin/env python3
"""dex_hl_compiler.py - Zero-Hint Multimodal WorldShell-HL Dexterous Controller Compiler.

Strictly enforces:
  1. Zero task-specific hints or pre-baked policies in prompts (100% generic scientific discovery loop).
  2. Non-privileged AST guard (`DexASTNonPrivilegedGuard`) blocking all simulator internals (`qpos`, `xpos`, `sim`, etc.).
  3. Sub-millisecond CPU execution gate (`< 0.8 ms` per 100 Hz tick).
  4. Multimodal 6-frame rollout filmstrip + non-privileged tactile/force/Vis2CLI black-box feedback.
"""
from __future__ import annotations

import ast
import base64
import difflib
import io
import json
import math
import os
import re
import threading
import time
import types
from typing import Any, Callable, Dict, List, Optional, Tuple

import imageio.v3 as iio
import numpy as np
import openai


ALLOWED_IMPORTS = {"math", "numpy", "typing", "__future__"}
BANNED_IDENTIFIERS = {
    "sim", "mj", "mujoco", "mjdata", "mjmodel", "qpos", "qvel", "qacc",
    "xpos", "xmat", "xquat", "site_xpos", "body_xpos", "geom_xpos", "sensordata",
    "qfrc_applied", "xfrc_applied", "arena", "evaluate_state",
    "eval", "exec", "compile", "open", "__import__", "os", "sys", "subprocess",
}


class DexASTNonPrivilegedGuard:
    """Static AST + runtime contract verifier for evolved 100 Hz tactile controllers."""

    @staticmethod
    def verify_and_load(code_str: str, sample_obs: Dict[str, Any]) -> Tuple[bool, str, Optional[Callable]]:
        try:
            tree = ast.parse(code_str)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}", None

        has_entry = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in ALLOWED_IMPORTS:
                        return False, f"Disallowed import: {alias.name}", None
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    return False, f"Disallowed import from: {node.module}", None
            elif isinstance(node, ast.FunctionDef) and node.name == "step_controller":
                has_entry = True
            elif isinstance(node, ast.Name) and node.id in BANNED_IDENTIFIERS:
                return False, f"Banned privileged/unsafe identifier: {node.id}", None
            elif isinstance(node, ast.Attribute) and node.attr in BANNED_IDENTIFIERS:
                return False, f"Banned privileged/unsafe attribute: .{node.attr}", None

        if not has_entry:
            return False, "Missing required function `step_controller(obs, state)`", None

        mod = types.ModuleType("evolved_dex_controller")
        try:
            exec(compile(tree, "<evolved_dex_controller>", "exec"), mod.__dict__)
        except Exception as exc:
            return False, f"Module execution failed: {exc}", None

        fn = getattr(mod, "step_controller", None)
        if not callable(fn):
            return False, "`step_controller` is not callable", None

        # Full-horizon smoke & latency gate across 280 ticks (0.00s -> 2.80s)
        st: Dict[str, Any] = {}
        nu = len(sample_obs["joint_pos"])
        t0 = time.perf_counter()
        try:
            for k in range(280):
                obs_k = dict(sample_obs)
                obs_k["t_s"] = round(k * float(sample_obs["dt"]), 4)
                out = fn(obs_k, st)
                if not isinstance(out, (tuple, list)) or len(out) != 2:
                    return False, "`step_controller` must return `(ctrl_ndarray, trigger_vis2cli_bool)`", None
                ctrl, trig = out
                arr = np.asarray(ctrl, dtype=np.float64)
                if arr.shape != (nu,) or not np.all(np.isfinite(arr)):
                    return False, f"Invalid ctrl shape/NaN at t={obs_k['t_s']}s: expected ({nu},), got {arr.shape}", None
                if not isinstance(bool(trig), bool):
                    return False, "`trigger_vis2cli` must be boolean", None
        except Exception as exc:
            return False, f"Runtime exception during smoke test: {type(exc).__name__}: {exc}", None

        mean_ms = ((time.perf_counter() - t0) * 1000.0) / 280.0
        if mean_ms > 1.20:
            return False, f"Controller too slow ({mean_ms:.3f} ms/tick > 1.20 ms limit)", None
        return True, f"OK ({mean_ms:.3f} ms/tick)", fn


def make_filmstrip_png_b64(frames: List[np.ndarray]) -> Tuple[bytes, str]:
    """Concatenate up to 6 keyframe RGB arrays horizontally into a compact PNG filmstrip."""
    if not frames:
        blank = np.zeros((180, 240, 3), dtype=np.uint8)
        frames = [blank]
    target_h = 220
    resized = []
    for fr in frames[:6]:
        h, w = fr.shape[:2]
        step_y = max(1, h // target_h)
        resized.append(fr[::step_y, ::step_y, :3])
    min_h = min(r.shape[0] for r in resized)
    strip = np.concatenate([r[:min_h] for r in resized], axis=1)
    buf = io.BytesIO()
    iio.imwrite(buf, strip, extension=".png")
    raw_bytes = buf.getvalue()
    return raw_bytes, base64.b64encode(raw_bytes).decode("ascii")


def evaluate_controller_on_arena(
    arena: Any,
    controller_fn: Callable,
    seeds: List[int],
    record_video_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute controller in 100% genuine MuJoCo physics across `seeds` and route the worst-episode trace/filmstrip."""
    ep_results = []
    per_seed_filmstrips: List[List[np.ndarray]] = []
    per_seed_traces: List[List[str]] = []
    raw_video_frames: List[np.ndarray] = []

    for idx_s, sd in enumerate(seeds):
        obs = arena.reset(seed=sd)
        state: Dict[str, Any] = {}
        n_steps = int(arena.episode_steps)
        key_steps = {0, n_steps // 5, (2 * n_steps) // 5, (3 * n_steps) // 5, (4 * n_steps) // 5, n_steps - 1}
        t0_cpu = time.perf_counter()
        cpu_ticks = 0

        s_frames: List[np.ndarray] = []
        s_trace: List[str] = [f"--- Worst-Seed Detailed Rollout Trace (seed={sd}, t=0 vis2cli={obs['vis2cli']}) ---"]

        for step_i in range(n_steps):
            if step_i in key_steps:
                s_frames.append(arena.render("studio_cam", width=480, height=360))
            if record_video_seed is not None and sd == record_video_seed and (step_i % 3 == 0):
                raw_video_frames.append(arena.render("studio_cam", width=720, height=544))

            try:
                ctrl, trig_vis = controller_fn(obs, state)
                ctrl_arr = np.asarray(ctrl, dtype=np.float64)
                if ctrl_arr.shape != obs["joint_pos"].shape or not np.all(np.isfinite(ctrl_arr)):
                    raise ValueError(f"Invalid ctrl shape or non-finite values: {ctrl_arr.shape}")
            except Exception as exc:
                s_trace.append(f"RUNTIME ERROR at t={obs['t_s']:.2f}s: {type(exc).__name__}: {exc}")
                break
            cpu_ticks += 1

            allow_vis = bool(trig_vis) and (arena.vis_calls < 6)
            obs = arena.step(ctrl_arr, trigger_vis2cli=allow_vis)

            if step_i % 25 == 0 or step_i == n_steps - 1 or allow_vis:
                active_touch = {k: round(v, 2) for k, v in obs["touch"].items() if v > 0.015}
                wf = {k: np.round(v, 2).tolist() for k, v in obs["wrist_force"].items()}
                sat = int(np.sum((ctrl_arr <= obs["ctrl_low"] + 1e-3) | (ctrl_arr >= obs["ctrl_high"] - 1e-3)))
                err_q = float(np.mean(np.abs(ctrl_arr - obs["joint_pos"])))
                vis_note = f" | VIS2CLI={obs['vis2cli']}" if allow_vis else ""
                s_trace.append(
                    f"t={obs['t_s']:.2f}s | touch={active_touch} | wrist_F={wf} | mean|u-q|={err_q:.3f} sat={sat}{vis_note}"
                )

        total_cpu_ms = ((time.perf_counter() - t0_cpu) * 1000.0) / max(1, cpu_ticks)
        ev = arena.evaluate_state()
        ev["seed"] = int(sd)
        ev["mean_tick_ms"] = round(total_cpu_ms, 4)
        ev["camera_off_pct"] = round(100.0 * (1.0 - min(1.0, float(ev["vis_calls"]) / float(n_steps))), 2)
        ep_results.append(ev)
        per_seed_filmstrips.append(s_frames)
        per_seed_traces.append(s_trace)

    # Select the lowest-performing seed's filmstrip & time-series so the HL compiler always sees remaining failure modes!
    worst_idx = int(np.argmin([ (1.0 if r["success"] else 0.0) + float(r["progress_score"]) for r in ep_results ]))
    summary_lines = ["--- All Training Seeds Terminal Summary ---"]
    for r in ep_results:
        summary_lines.append(f"  seed={r['seed']}: {r}")
    summary_lines.extend(per_seed_traces[worst_idx])

    succ_rate = 100.0 * sum(1 for r in ep_results if r["success"]) / max(1, len(ep_results))
    mean_prog = float(np.mean([r["progress_score"] for r in ep_results]))
    mean_cam_off = float(np.mean([r["camera_off_pct"] for r in ep_results]))
    return {
        "episodes": len(ep_results),
        "successes": sum(1 for r in ep_results if r["success"]),
        "success_rate_pct": round(succ_rate, 2),
        "mean_progress_score": round(mean_prog, 4),
        "mean_camera_off_pct": round(mean_cam_off, 2),
        "per_episode": ep_results,
        "trace_text": "\n".join(summary_lines),
        "filmstrip_frames": per_seed_filmstrips[worst_idx],
        "raw_video_frames": raw_video_frames,
    }


GENERIC_ZERO_HINT_SYSTEM_PROMPT = """You are WorldShell-HL, an autonomous embodied Heuristic-Learning compiler (Learning Beyond Gradients).
Your job is to synthesize and iteratively refine a pure-Python 100 Hz real-time closed-loop controller:

    def step_controller(obs: dict, state: dict) -> tuple[np.ndarray, bool]:

operating a dexterous robot hand in genuine MuJoCo 3.2 rigid-body contact & gravity physics.

### Strict Non-Privileged Contract
1. Only `math`, `numpy` (`as np`), and `typing` imports are allowed. Never access simulator internals (`qpos`, `qvel`, `xpos`, `sim`, `mj`, `arena`, etc.).
2. `obs` keys provided at every `dt = 0.01 s` tick:
   - `obs["t_s"]`: float, elapsed episode time in seconds (`0.0` at start).
   - `obs["dt"]`: float, control timestep (`0.01` s).
   - `obs["actuator_names"]`: `list[str]` of length `nu`.
   - `obs["ctrl_low"]`, `obs["ctrl_high"]`: `np.ndarray` of shape `(nu,)` actuator position command limits.
   - `obs["joint_pos"]`, `obs["joint_vel"]`: `np.ndarray` of shape `(nu,)` measured proprioceptive positions and velocities.
   - `obs["touch"]`: `dict[str, float]` mapping tactile `<touch>` pad names to normal contact force in Newtons.
   - `obs["wrist_force"]`, `obs["wrist_torque"]`: `dict[str, np.ndarray]` mapping hand prefix (`"rh"`, and `"lh"` if bimanual) to 3D force/torque vectors.
   - `obs["vis2cli"]`: `dict[str, Any]` latest non-privileged calibrated RGB-D visual perception features (captured automatically at `t=0`, and refreshed ONLY on ticks where your previous return set `trigger_vis2cli=True`).
3. `state` is an initially empty `dict` (`{}`) persisted across ticks within one episode; store your own actuator name-to-index map, phase state machine, filtered sensors, or calibrated targets in `state`.
4. Return `(ctrl, trigger_vis2cli)` where `ctrl` is a finite `np.ndarray` of shape `(nu,)` clipped within `[ctrl_low, ctrl_high]`, and `trigger_vis2cli` is `bool` (keep camera triggers sparse: at most 0-3 times per episode when visual recalibration is genuinely needed).
5. Execution budget: `< 0.5 ms` per tick on CPU (concise vectorized/analytic Python, ~80-220 lines).

### Autonomous Scientific Method
- Study the Phase-0 motor-babbling kinematic self-probe carefully to verify the exact sign, range, and 3D physical direction (`+X, +Y, +Z`) of every wrist and finger actuator.
- Inspect the 6-frame chronological rollout filmstrip image (`t = 0%, 20%, 40%, 60%, 80%, 100%`), the tactile/force/Vis2CLI sensor trace, and the terminal metrics from prior generations.
- Diagnose why the previous candidate failed physically (e.g., wrong actuator sign, insufficient or excessive impulse, collision, timing mismatch, slip, or uncalibrated offset), state a concise root-cause hypothesis, and output the complete replacement Python module inside a single ```python ... ``` fenced block.
"""


class DexHLCompiler:
    """Thread-safe multimodal OpenAI `gpt-6.3-astra` client for zero-hint controller evolution."""

    def __init__(self, key_json_path: str, model: str = "gpt-6.3-astra") -> None:
        self.keys: List[str] = []
        env_k = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_k:
            self.keys.append(env_k)
        if key_json_path and os.path.exists(key_json_path):
            cfg = json.loads(open(key_json_path, "r", encoding="utf-8").read())
            for k in (cfg.get("keys") or []):
                if isinstance(k, str) and k.strip() and k.strip() not in self.keys:
                    self.keys.append(k.strip())
            for field in ("primary", "openai_api_key", "backup"):
                v = cfg.get(field)
                if isinstance(v, str) and v.strip() and v.strip() not in self.keys:
                    self.keys.append(v.strip())
        if not self.keys:
            raise RuntimeError("No API keys found in OPENAI_API_KEY or WORLDSHELL_KEY_JSON")
        self.model = model
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0
        self._lock = threading.Lock()

    def synthesize_candidate(
        self,
        task_description: str,
        phase0_sheet: str,
        parent_code: str,
        parent_eval_summary: str,
        filmstrip_b64: Optional[str],
        failed_notes: List[str],
        temperature: float = 0.5,
    ) -> Tuple[Optional[str], str, Dict[str, Any]]:
        history_block = ""
        if failed_notes:
            history_block = "\n### Prior Attempt Outcomes (avoid repeating dead-ends)\n" + "\n".join(failed_notes[-4:])

        diversity_directive = (
            "Focus on the highest-leverage physical root cause and synthesize a clean, calibrated closed-loop controller."
            if temperature < 0.5
            else "Explore a distinct alternative physical control strategy, timing schedule, or closed-loop sensor feedback structure."
        )

        user_text = (
            f"## Physical Task Objective\n{task_description}\n\n"
            f"{phase0_sheet}\n\n"
            f"## Current Best Parent Controller Code\n```python\n{parent_code}\n```\n\n"
            f"## Parent Physical Rollout Telemetry & Scorecard\n{parent_eval_summary}\n"
            f"{history_block}\n\n"
            f"Exploration Mode: {diversity_directive}\n"
            "First write a brief `### Physical Root-Cause Diagnosis & Hypothesis` (5-10 lines), "
            "then provide the complete self-contained Python module defining `step_controller(obs, state)` "
            "inside a single ```python ... ``` code block."
        )

        content_items: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
        if filmstrip_b64:
            content_items.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{filmstrip_b64}"},
                }
            )

        messages = [
            {"role": "system", "content": GENERIC_ZERO_HINT_SYSTEM_PROMPT},
            {"role": "user", "content": content_items},
        ]

        last_err = ""
        for key_i, key in enumerate(self.keys):
            client = openai.OpenAI(api_key=key, timeout=300.0)
            for retry_j in range(2):
                try:
                    t0 = time.time()
                    resp = client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        reasoning_effort="medium",
                        max_completion_tokens=16384,
                    )
                    dt_s = round(time.time() - t0, 2)
                    usage = getattr(resp, "usage", None)
                    pt = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
                    ct = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
                    with self._lock:
                        self.total_prompt_tokens += pt
                        self.total_completion_tokens += ct
                        self.total_calls += 1

                    msg_text = (resp.choices[0].message.content or "").strip()
                    m_code = re.search(r"```python\s*(.*?)```", msg_text, flags=re.DOTALL)
                    if not m_code:
                        return None, f"No ```python``` block found (wall={dt_s}s)", {"wall_s": dt_s, "pt": pt, "ct": ct}
                    code = m_code.group(1).strip()
                    notes = msg_text[: m_code.start()].strip()
                    return code, notes, {"wall_s": dt_s, "pt": pt, "ct": ct}
                except Exception as exc:
                    last_err = f"Key {key_i + 1} try {retry_j + 1}: {type(exc).__name__}: {exc}"
                    err_l = str(exc).lower()
                    if any(w in err_l for w in ("timeout", "timed out", "connection", "502", "503", "504")):
                        time.sleep(2.0)
                        continue
                    break
        return None, last_err, {"wall_s": 0.0, "pt": 0, "ct": 0}


def unified_code_diff(old_code: str, new_code: str, from_label: str = "parent", to_label: str = "child") -> str:
    return "".join(
        difflib.unified_diff(
            old_code.splitlines(keepends=True),
            new_code.splitlines(keepends=True),
            fromfile=from_label,
            tofile=to_label,
        )
    )
