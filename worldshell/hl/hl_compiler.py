#!/usr/bin/env python3
"""hl_compiler.py - WorldShell-HL Outer-Loop 5-Pillar Heuristic Evolution Compiler powered by `gpt-6.3-astra`.

Implements Heuristic Learning (`Learning Beyond Gradients`) across 5 Embodied Physical Pillars:
  Rollout Failure Traces -> Root-Cause Diagnosis -> Pure-Python 5-Function Heuristic Synthesis ->
  AST Non-Privileged Linter + 7-Gate Physical Regression Suite -> Promoted `gen_{k+1}.py`!
"""
import base64
import difflib
import io
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import openai
import PIL.Image

try:
    from .regression_gate import (
        PhysicalRegressionGate,
        make_adjacent_clutter_isolation_test,
        make_articulated_vertical_jaw_hook_test,
        make_continuum_90pct_antislosh_fft_test,
        make_hollow_bowl_vs_solid_box_test,
        make_place_clearance_and_slot_test,
        make_rim_held_place_centering_test,
        make_self_gripper_mask_test,
    )
except ImportError:
    from regression_gate import (
        PhysicalRegressionGate,
        make_adjacent_clutter_isolation_test,
        make_articulated_vertical_jaw_hook_test,
        make_continuum_90pct_antislosh_fft_test,
        make_hollow_bowl_vs_solid_box_test,
        make_place_clearance_and_slot_test,
        make_rim_held_place_centering_test,
        make_self_gripper_mask_test,
    )


_PRICE_IN = 2.50 / 1_000_000.0
_PRICE_CACHED = 0.25 / 1_000_000.0
_PRICE_OUT = 10.00 / 1_000_000.0


class AstraClientPool:
    """Multi-key failover OpenAI `gpt-6.3-astra` client supporting pure-text, sparse vision, and HL compilation."""

    def __init__(self, model: str = "gpt-6.3-astra", key_json_path: Optional[str] = None) -> None:
        self.model = model
        self.keys = self._load_keys(key_json_path)
        self._idx = 0
        self._client = openai.OpenAI(api_key=self.keys[0], timeout=300.0)

        self.calls_text = 0
        self.calls_vision = 0
        self.calls_hl_compile = 0
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0
        self.cost_usd = 0.0

    @staticmethod
    def _load_keys(key_json_path: Optional[str]) -> List[str]:
        out: List[str] = []
        env_k = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_k:
            out.append(env_k)
        jp = key_json_path or os.environ.get("WORLDSHELL_KEY_JSON", "")
        if jp and os.path.exists(jp):
            try:
                data = json.load(open(jp, "r", encoding="utf-8"))
                for k in (data.get("keys") or []):
                    if isinstance(k, str) and k.strip() and k.strip() not in out:
                        out.append(k.strip())
            except Exception:
                pass
        if not out:
            raise RuntimeError("Missing OPENAI_API_KEY or WORLDSHELL_KEY_JSON for AstraClientPool")
        return out

    def _record_usage(self, usage: Any) -> None:
        if usage is None:
            return
        pt = int(getattr(usage, "prompt_tokens", 0) or 0)
        ct = int(getattr(usage, "completion_tokens", 0) or 0)
        cached = 0
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached = int(getattr(details, "cached_tokens", 0) or 0)
        uncached = max(0, pt - cached)
        self.prompt_tokens += pt
        self.cached_tokens += cached
        self.completion_tokens += ct
        self.cost_usd += uncached * _PRICE_IN + cached * _PRICE_CACHED + ct * _PRICE_OUT

    def chat(
        self,
        messages: List[Dict[str, Any]],
        image_rgb: Optional[np.ndarray] = None,
        reasoning_effort: str = "low",
        max_completion_tokens: int = 512,
        is_hl_compile: bool = False,
    ) -> Tuple[str, float]:
        msgs = [dict(m) for m in messages]
        if image_rgb is not None:
            buf = io.BytesIO()
            PIL.Image.fromarray(np.asarray(image_rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=88)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            last = msgs[-1]
            msgs[-1] = {
                "role": last["role"],
                "content": [
                    {"type": "text", "text": str(last["content"])},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }

        t0 = time.perf_counter()
        last_err: Optional[Exception] = None
        for retry_i in range(len(self.keys) + 2):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=msgs,
                    reasoning_effort=reasoning_effort,
                    max_completion_tokens=max_completion_tokens,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                self._record_usage(getattr(resp, "usage", None))
                if is_hl_compile:
                    self.calls_hl_compile += 1
                elif image_rgb is not None:
                    self.calls_vision += 1
                else:
                    self.calls_text += 1
                txt = (resp.choices[0].message.content or "").strip()
                return txt, round(ms, 1)
            except Exception as exc:
                last_err = exc
                err_l = str(exc).lower()
                if any(k in err_l for k in ("timeout", "timed out", "connection", "502", "503", "504")) and retry_i < len(self.keys) + 1:
                    time.sleep(2.0)
                    continue
                if any(k in err_l for k in ("401", "429", "quota", "rate_limit", "billing")) and self._idx + 1 < len(self.keys):
                    self._idx += 1
                    self._client = openai.OpenAI(api_key=self.keys[self._idx], timeout=300.0)
                    continue
                raise
        raise RuntimeError(f"AstraClientPool failed: {last_err}")

    def usage_summary(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "calls_text": self.calls_text,
            "calls_vision": self.calls_vision,
            "calls_hl_compile": self.calls_hl_compile,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": round(self.cost_usd, 4),
        }


HL_EVOLUTION_SYSTEM_PROMPT = """You are the `WorldShell-HL` Outer-Loop Heuristic Learning Systems Engineer (`Learning Beyond Gradients`).
Instead of updating neural weights via gradient descent, you evolve a pure-Python 5-function 3D geometric, articulated & continuum dynamics library (`evolved_heuristics.py`) by diagnosing real robot failure traces!

STRICT NON-PRIVILEGED & ANTI-OVERFIT RULES (enforced by static AST linter & 7-gate regression suite):
1. ALLOWED IMPORTS ONLY: `import math`, `import numpy as np`, `from typing import Any, Dict, List, Optional, Tuple` (optional `from scipy.spatial.transform import Rotation`). NEVER import `os`, `sys`, `subprocess`, `mujoco`, `robosuite`, `open`, `eval`, `exec`, `getattr`, or access any dunder `__...__` or simulator `.sim`, `.qpos`, `.body_xpos`.
2. ZERO PER-TASK PROPER-NOUN CHEATING: NEVER branch on object names like `"moka"`, `"soup"`, `"tomato"`, `"cream_cheese"`, `"butter"`, `"pudding"`, `"akita"`, `"ramekin"`. Inspect ONLY generic 3D geometry, 500 Hz wrist F/T arrays, proprioception, and structural roles/classes (`role` in `{"object","container","handle","button","switch","knob"}`, `cli_class` in `{"compact_solid","rimmed_hollow","handled_vessel","deep_receptacle","flat_support","enclosed_cavity"}`).
3. EXACT 5-FUNCTION CONTRACT REQUIRED:
   (1) `def extract_3d_factors(pts_world: np.ndarray, ee_pos: np.ndarray, ee_rot: np.ndarray, role: str) -> Dict[str, Any]:`
       - Mask self-gripper fingers in TCP frame: `fwd_tcp = ee_rot[:, 2]`; points with `norm(p - ee_pos) < 0.13` and `dot(p - ee_pos, fwd_tcp) < 0.024` are the robot's own knuckles!
       - Cluttered tabletop cluster isolation: when hovering overhead (`norm(ee_pos[:2] - median_xy) <= 0.10`), cluster foreground points in anisotropic 3D `(x, y, 1.5*z)` with radius `~0.026m` and pick the substantive component (`>=8` pts) closest in XY to `ee_pos[:2]` (preserving concentric nested floor/wall components of wide hollow bowls!).
       - Distinguish true hollow open-top vessels (`cavity_drop_m = p80(z_outer) - p30(z_core) >= 0.016`, `min_xy > 0.055`, WITHOUT a populated high interior solid lid!) from flat solid boxes (`solid_lid` veto when interior core upper percentile is near `wall_z`).
       - Return dict with at least: `"pos"`, `"extent"`, `"z_bot"`, `"z_top"`, `"cavity_drop_m"`, `"is_hollow"`, `"span_fit"` (`"rim_required"` or `"direct"`), `"rim_point"`, `"rim_radial_xy"`, `"minor_axis_xy"`, `"masked_point_count"`.
   (2) `def solve_grasp_plan(entity: Dict[str, Any], ee_pos: np.ndarray, default_top_rot: np.ndarray) -> Dict[str, Any]:`
       - Wide hollow vessels (`is_hollow` and `max_xy > 0.075` -> exceeds `0.078m` Panda jaw): pinch peripheral `.rim` wall (`pre_jaw_m ~ 0.044`, `bite_depth ~ 0.018`), aligning Panda jaw-opening axis `rot_mat[:2, 1]` radially across the wall!
       - Solid objects: grasp `.center` (`bite_depth ~ 0.022` below `z_top`, clamped `>= z_bot + 0.010`), aligning `rot_mat[:2, 1]` with `minor_axis_xy` via minimal `[-pi/2, +pi/2]` Z-yaw `Rz(dyaw) @ default_top_rot`.
       - Return: `{"site_used": "rim"|"center", "pre_jaw_m": float, "pre_pos": ndarray(3,), "grasp_pos": ndarray(3,), "lift_pos": ndarray(3,), "rot_mat": ndarray(3,3)}`.
   (3) `def solve_place_plan(dest: Dict[str, Any], held_entity: Optional[Dict[str, Any]], ee_pos: np.ndarray, ee_rot: np.ndarray, default_top_rot: np.ndarray, depth_pts: Optional[np.ndarray] = None) -> Dict[str, Any]:`
       - Base clearance: use `held_dz_base = float((held_entity or {}).get("held_dz_base", 0.025))` (`drop_z = z_top + held_dz_base + 0.015` on `flat_support`; `max(z_bot + held_dz_base + 0.025, z_top + 0.015)` on `deep_receptacle`).
       - Multi-item `.free_slot`: when `depth_pts` inside a non-flat receptacle has `>=4` interior points (`r <= 0.045m`), shift `target_xy` gently (`<= 0.028m`) toward the 4-quadrant valley with lowest 75th-percentile Z.
       - Rim-held off-center COM compensation: if `held_entity` has `"held_grasp_dxy"` (`tcp_grasp[:2] - obj_center[:2]`) and `"held_grasp_rot"` (`R_g`), transform `tcp_offset = ((rot_mat @ R_g.T) @ [dxy[0], dxy[1], 0.0])[:2]` and set `drop_xy = target_xy + tcp_offset` so the vessel's center of mass lands dead-center on `target_xy`!
       - Set `"approach": "front"` ONLY for `"enclosed_cavity"` (roofed microwave/shelf), and `"top"` for `"flat_support"` and `"deep_receptacle"` (including open-top pulled-out drawer trays).
       - Return: `{"site_used": str, "approach": "top"|"front", "pre_pos": ndarray(3,), "drop_pos": ndarray(3,), "rot_mat": ndarray(3,3)}`.
   (4) `def solve_articulation_plan(entity: Dict[str, Any], action_dir: np.ndarray, dist_m: float, ee_pos: np.ndarray, default_top_rot: np.ndarray) -> Dict[str, Any]:`
       - Plans gripping and pulling horizontal cabinet/drawer handles!
       - Let horizontal pull unit vector be `d_xy = normalize([action_dir[0], action_dir[1], 0.0])`, so inward direction facing into the cabinet handle is `inward = -d_xy`.
       - Build proper SO(3) `rot_mat` (`det=+1`) whose tool forward axis `z_ax = rot_mat[:, 2]` points along `inward` pitched ~`15 deg` downward (`cos(15deg)*inward - sin(15deg)*[0,0,1]`), AND whose parallel finger-opening axis `y_ax = rot_mat[:, 1]` is **VERTICAL** (`|rot_mat[2, 1]| >= 0.85`, i.e. `y_base = normalize(up - dot(up, z_ax)*z_ax)`, picking sign `±1` closest to `default_top_rot`, `x_ax = cross(y_ax, z_ax)`) so one jaw clamps OVER the horizontal handle bar and one jaw clamps UNDER it (clearing upper handles on recessed middle/bottom drawers)!
       - Use `pre_jaw_m ~ 0.068`, `pre_pos = pos - z_ax * 0.12`, `engage_pos = pos + z_ax * 0.014`, `pull_end_pos = engage_pos + normalize(action_dir) * float(dist_m)`.
       - Return: `{"pre_jaw_m": float, "pre_pos": ndarray(3,), "engage_pos": ndarray(3,), "pull_end_pos": ndarray(3,), "rot_mat": ndarray(3,3)}`.
   (5) `def solve_continuum_transport(fz_trace: np.ndarray, ty_trace: np.ndarray, tare_fz: float, dt_s: float, dist_m: float) -> Dict[str, Any]:`
       - Non-privileged 500 Hz wrist F/T system identification & anti-slosh trajectory synthesis for visually identical opaque liquid cups!
       - Estimate payload mass `mass_kg = abs(mean(fz_trace[len(fz_trace)//3:]) - tare_fz) / 9.81`:
         * `mass_kg >= 0.500` -> `est_fill_pct = 90`, `target_coaster = "coaster_high"` (`9.5 deg` spill margin -> strict `vel_limit ~ 0.34`, `acc_limit ~ 0.68`, `jerk_limit ~ 5.5`, `bank_gain ~ 0.90`).
         * `0.375 <= mass_kg < 0.500` -> `est_fill_pct = 75`, `target_coaster = "coaster_mid"` (`vel_limit ~ 0.38`, `acc_limit ~ 0.85`, `jerk_limit ~ 7.0`, `bank_gain ~ 0.85`).
         * `mass_kg < 0.375` -> `est_fill_pct = 50`, `target_coaster = "coaster_low"` (`vel_limit ~ 0.42`, `acc_limit ~ 1.15`, `jerk_limit ~ 9.0`, `bank_gain ~ 0.70`).
       - Estimate natural slosh resonance frequency `fn_hz` in `[2.05, 3.80]` Hz via zero-padded rFFT (`n=16384`) of Hann-windowed `ty_trace` (or its second derivative `np.gradient(np.gradient(ty_trace, dt_s), dt_s)`), formatting Zero-Vibration shaper `"shaper": f"ZV@{fn_hz:.2f}Hz"`.
       - Return: `{"est_fill_pct": int, "target_coaster": str, "slosh_fn_hz": float, "vel_limit": float, "acc_limit": float, "jerk_limit": float, "shaper": str, "bank_gain": float}`.

CODE STYLE: Keep your Python implementation clean, vectorized, and concise (~240-360 lines total).
OUTPUT FORMAT:
Return brief root-cause engineering notes followed by ONE ```python ... ``` code block containing the COMPLETE 5-function module!
"""


def _extract_python_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return text.strip()


class HLCompiler:
    """Autonomous Heuristic Learning Compiler: evolves 5-pillar pure-Python heuristics from rollout failure traces."""

    def __init__(self, astra: AstraClientPool, gate: Optional[PhysicalRegressionGate] = None) -> None:
        self.astra = astra
        self.gate = gate or PhysicalRegressionGate()

    def auto_unlock_regressions_from_traces(self, traces: List[Dict[str, Any]]) -> List[str]:
        """Dynamically lock physical regression unit tests corresponding to observed rollout failure modes."""
        unlocked: List[str] = []
        blob = json.dumps(traces, ensure_ascii=False).lower()
        if any(k in blob for k in ("trap_grasp_miss", "closed_span=0.00", "bowl", "mug", "wrist")):
            self.gate.unlock_regression_test("self_gripper_finger_mask", make_self_gripper_mask_test())
            self.gate.unlock_regression_test("hollow_rim_vs_solid_center", make_hollow_bowl_vs_solid_box_test())
            unlocked.extend(["self_gripper_finger_mask", "hollow_rim_vs_solid_center"])
        if any(k in blob for k in ("trap_blocked", "carry", "basket", "plate", "drawer", "missed", "outside")):
            self.gate.unlock_regression_test("tall_base_clearance_and_free_slot", make_place_clearance_and_slot_test())
            unlocked.append("tall_base_clearance_and_free_slot")
        if any(
            (not tr.get("success")) and any(w in json.dumps(tr).lower() for w in ("bowl", "mug", "site=rim"))
            for tr in traces
        ):
            self.gate.unlock_regression_test("rim_held_com_centering", make_rim_held_place_centering_test())
            unlocked.append("rim_held_com_centering")
        if any(
            (not tr.get("success")) and tr.get("suite") in ("libero_object", "libero_10")
            for tr in traces
        ):
            self.gate.unlock_regression_test("adjacent_clutter_isolation", make_adjacent_clutter_isolation_test())
            unlocked.append("adjacent_clutter_isolation")
        if any(
            (not tr.get("success")) and ("drawer" in str(tr.get("task", "")).lower() or "pull_vec" in blob)
            for tr in traces
        ):
            self.gate.unlock_regression_test("articulated_vertical_jaw_hook", make_articulated_vertical_jaw_hook_test())
            unlocked.append("articulated_vertical_jaw_hook")
        if any(
            (not tr.get("success")) and tr.get("suite") == "continuum_liquid_slosh"
            for tr in traces
        ):
            self.gate.unlock_regression_test("continuum_90pct_antislosh_fft", make_continuum_90pct_antislosh_fft_test())
            unlocked.append("continuum_90pct_antislosh_fft")
        return unlocked

    def evolve_next_generation(
        self,
        current_code: str,
        episode_traces: List[Dict[str, Any]],
        gen_idx: int,
        max_repair_attempts: int = 4,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        unlocked = self.auto_unlock_regressions_from_traces(episode_traces)

        trace_summaries = []
        for tr in episode_traces:
            trace_summaries.append(
                {
                    "pillar": tr.get("pillar"),
                    "suite": tr.get("suite"),
                    "task": tr.get("task"),
                    "success": tr.get("success"),
                    "total_traps": tr.get("total_traps"),
                    "probed_entities_3d": tr.get("probed_entities_3d", [])[:3],
                    "transcript": tr.get("transcript", [])[:8],
                    "visual_diagnoses": tr.get("visual_diagnoses", [])[:2],
                }
            )

        user_prompt = (
            f"=== CURRENT HEURISTICS MODULE (Generation {gen_idx}) ===\n"
            f"```python\n{current_code}\n```\n\n"
            f"=== 5-PILLAR ROLLOUT TELEMETRY & FAILURE TRACES FROM GENERATION {gen_idx} ===\n"
            f"{json.dumps(trace_summaries, indent=2, ensure_ascii=False)}\n\n"
            f"Active Locked Regression Unit Tests that Generation {gen_idx + 1} MUST pass: "
            f"{[name for name, _ in self.gate.locked_regression_tests]}\n\n"
            f"Diagnose every physical failure across all 5 pillars in Generation {gen_idx} and synthesize the complete, "
            f"upgraded Generation {gen_idx + 1} Python heuristics module implementing all 5 contract functions!"
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": HL_EVOLUTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        best_code = current_code
        passed = False
        attempts_log: List[Dict[str, Any]] = []
        engineering_notes = ""

        for attempt in range(1, max_repair_attempts + 1):
            effort = "medium" if attempt <= 2 else "low"
            reply, ms = self.astra.chat(
                messages=messages,
                reasoning_effort=effort,
                max_completion_tokens=16384,
                is_hl_compile=True,
            )
            cand_code = _extract_python_code(reply)
            notes_part = reply.split("```")[0].strip()
            if notes_part:
                engineering_notes = notes_part[:1000]

            ok_gate, gate_errs, gate_meta = self.gate.verify_candidate(cand_code)
            attempts_log.append(
                {
                    "attempt": attempt,
                    "ok": ok_gate,
                    "latency_ms": ms,
                    "suite_cpu_ms": gate_meta.get("elapsed_ms", 0.0),
                    "errors": gate_errs,
                    "passed_regressions": gate_meta.get("passed_regressions", []),
                }
            )
            if ok_gate:
                best_code = cand_code
                passed = True
                break

            messages.append({"role": "assistant", "content": reply})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your candidate module failed automated AST / physical regression verification:\n"
                        + "\n".join(f"- {e}" for e in gate_errs)
                        + "\n\nFix ALL reported errors and output the complete corrected ```python ... ``` module."
                    ),
                }
            )

        diff_lines = list(
            difflib.unified_diff(
                current_code.splitlines(),
                best_code.splitlines(),
                fromfile=f"gen_{gen_idx}.py",
                tofile=f"gen_{gen_idx + 1}.py",
                lineterm="",
            )
        )
        return {
            "from_gen": gen_idx,
            "to_gen": gen_idx + 1,
            "promoted": passed,
            "code": best_code,
            "diff": "\n".join(diff_lines),
            "diff_line_count": len(diff_lines),
            "unlocked_regressions": unlocked,
            "attempts": attempts_log,
            "engineering_notes": engineering_notes,
            "compile_wall_s": round(time.perf_counter() - t0, 2),
        }
