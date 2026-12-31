#!/usr/bin/env python3
"""hl_compiler.py - WorldShell-HL Outer-Loop Heuristic Evolution Compiler powered by `gpt-6.3-astra`.

Implements the Heuristic Learning (`Learning Beyond Gradients`) outer loop for non-privileged Embodied AI:
  Rollout Failure Traces -> Root-Cause Diagnosis -> Pure-Python Heuristic Synthesis ->
  AST Non-Privileged Linter + Physical Regression Unit-Test Gate -> Promoted `gen_{k+1}.py`!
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
        make_hollow_bowl_vs_solid_box_test,
        make_place_clearance_and_slot_test,
        make_rim_held_place_centering_test,
        make_self_gripper_mask_test,
    )
except ImportError:
    from regression_gate import (
        PhysicalRegressionGate,
        make_adjacent_clutter_isolation_test,
        make_hollow_bowl_vs_solid_box_test,
        make_place_clearance_and_slot_test,
        make_rim_held_place_centering_test,
        make_self_gripper_mask_test,
    )


# Standard OpenAI GPT-6.3 Astra token pricing estimate ($2.50/1M input, $0.25/1M cached, $10.00/1M output)
_PRICE_IN = 2.50 / 1_000_000.0
_PRICE_CACHED = 0.25 / 1_000_000.0
_PRICE_OUT = 10.00 / 1_000_000.0


class AstraClientPool:
    """Multi-key failover OpenAI `gpt-6.3-astra` client supporting both pure-text and sparse vision calls."""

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
Instead of updating neural weights via gradient descent, you evolve a pure-Python 3D geometric & physical control heuristics library (`evolved_heuristics.py`) by diagnosing real robot failure traces!

STRICT NON-PRIVILEGED & ANTI-OVERFIT RULES (enforced by static AST linter & unit-test regression gate):
1. ALLOWED IMPORTS ONLY: `import math`, `import numpy as np`, `from typing import Any, Dict, List, Optional, Tuple` (optional `scipy`). NEVER import `os`, `sys`, `subprocess`, `mujoco`, `robosuite`, `open`, `eval`, `exec`, `getattr`, or access any dunder `__...__` or simulator `.sim`, `.qpos`, `.body_xpos`.
2. ZERO PER-TASK PROPER-NOUN CHEATING: NEVER branch on object names like `"moka"`, `"soup"`, `"tomato"`, `"cream_cheese"`, `"butter"`, `"pudding"`, `"akita"`. You may ONLY inspect generic 3D geometry (`pts_world`, `extent`, `z_bot`, `z_top`, `cavity_drop_m`, `held_dz_base`), robot proprioception (`ee_pos`, `ee_rot`, `default_top_rot`), and generic structural roles/classes (`role` in `{"object","container","handle","button","switch","knob"}`, `cli_class` in `{"compact_solid","rimmed_hollow","handled_vessel","deep_receptacle","flat_support","enclosed_cavity"}`).
3. EXACT 3-FUNCTION CONTRACT REQUIRED:
   - `def extract_3d_factors(pts_world: np.ndarray, ee_pos: np.ndarray, ee_rot: np.ndarray, role: str) -> Dict[str, Any]:`
     Input `pts_world` is `(N, 3)` 3D points from overhead/wrist or global RGB-D.
     Key physical insights to consider when failures show height jumps or wide-vessel misses:
     * In an eye-in-hand wrist camera, `fwd_tcp = ee_rot[:, 2]` points from the wrist through the fingertips toward the scene; the robot's own parallel fingers/knuckles sit at `np.dot(p - ee_pos, fwd_tcp) < 0.024` within `0.13m` of `ee_pos`! Filtering those out prevents mid-air `z_top` pollution!
     * Cluttered tabletop cluster isolation: an overhead wrist crop (`norm(ee_pos[:2] - median_xy) <= 0.10m`) can include part of an adjacent taller carton/can `~6..9cm` away across a `>2.4cm` 3D gap (`sqrt(dx^2 + dy^2 + (1.5*dz)^2) > 0.026m`), inflating `extent > 0.12m`, shifting XY into the empty gap, and creating false `cavity_drop_m`! Clustering points in 3D `(x, y, 1.5*z)` (e.g. single-linkage / BFS components with radius `~0.026m`) and selecting the substantive component (`>=8` pts) closest in XY to `ee_pos[:2]` when hovering overhead (while keeping a continuous `10cm` circular bowl wall+floor intact as one connected 3D component!) cleanly rejects adjacent distractors!
     * Compare outer-annulus elevation (`0.58*r_max <= r <= 0.98*r_max`, e.g. 80th percentile Z) minus inner-core elevation (`r <= 0.38*r_max`, e.g. 30th percentile Z) to measure `cavity_drop_m`! True hollow open-top vessels (`cavity_drop_m >= 0.016` and `min_xy > 0.055`) cannot be spanned across their center when wide (`>0.075m` max Panda jaw span) and require pinching a high-Z outer `.rim` wall point (`rim_point`, `rim_radial_xy`), whereas flat solid boxes/books (`cavity_drop_m < 0.014`) have NO hollow rim wall and must grasp `.center`!
     * Return dict containing at least: `"pos"`, `"extent"`, `"z_bot"`, `"z_top"`, `"cavity_drop_m"`, `"is_hollow"`, `"span_fit"` (`"rim_required"` or `"direct"`), `"rim_point"`, `"rim_radial_xy"`, `"minor_axis_xy"`.
   - `def solve_grasp_plan(entity: Dict[str, Any], ee_pos: np.ndarray, default_top_rot: np.ndarray) -> Dict[str, Any]:`
     * Note on overhead RGB-D Z depth: an overhead depth camera mostly sees the upper surface (`z_top`), so `median(pts[:, 2])` sits right at the top lid! Descending ~`0.018..0.024m` below `z_top` (clamped `>= z_bot + 0.010m`) ensures parallel fingertips bite the object's vertical sidewalls rather than skimming the top surface!
     * Note on Franka Panda gripper frame: in `default_top_rot`, column 1 (`default_top_rot[:, 1]`) is the parallel-jaw finger-opening axis in world coordinates! Rotating around world `+Z` by `dyaw` (`Rz(dyaw) @ default_top_rot`) rotates the finger-opening XY direction by `dyaw`. Wrapping `dyaw = ((theta_desired - theta_0 + pi/2) % pi) - pi/2` aligns the finger-opening axis with `desired_open_xy` (radial direction across the thin rim wall for hollow vessels, or `minor_axis_xy` across narrow width for solid objects!) within `[-90, +90]` deg!
     * Return dict: `{"site_used": "rim"|"center", "pre_jaw_m": float, "pre_pos": np.ndarray(3,), "grasp_pos": np.ndarray(3,), "lift_pos": np.ndarray(3,), "rot_mat": np.ndarray(3,3)}`.
   - `def solve_place_plan(dest: Dict[str, Any], held_entity: Optional[Dict[str, Any]], ee_pos: np.ndarray, ee_rot: np.ndarray, default_top_rot: np.ndarray, depth_pts: Optional[np.ndarray] = None) -> Dict[str, Any]:`
     * Consider `held_dz_base = float((held_entity or {}).get("held_dz_base", 0.025))` (how high TCP is above the held object's physical bottom!): on a `flat_support` (`dest["z_top"]` is the support surface), dropping lower than `dest["z_top"] + held_dz_base + 0.015` slams the held object's base into the surface (`[TRAP_BLOCKED]`), whereas on a `deep_receptacle` (`dest["z_top"]` is already the upper rim `~12cm` above `dest["z_bot"]`), `max(dest["z_bot"] + held_dz_base + 0.025, dest["z_top"] + 0.015)` releases right at the receptacle mouth!
     * Rim-held off-center COM compensation: when an object was grasped by its `.rim`, `held_entity` carries `"held_grasp_dxy"` (`tcp_grasp[:2] - obj_center[:2]`, e.g. `[-0.046, 0.0]`) and `"held_grasp_rot"` (`3x3` `R_grasp`)! Because the object's center of mass hangs at `-d_world[:2]` from TCP (where `d_world = (rot_mat @ R_grasp.T) @ [dxy[0], dxy[1], 0.0]`), commanding `drop_pos[:2] = target_xy + d_world[:2]` places the **object's center of mass** directly onto `target_xy` instead of dropping a rim-held bowl/mug `4.6cm` off-center onto the plate edge!
     * When `depth_pts` `(M, 3)` inside a container is provided, dividing interior points (`<= 0.045m` from `dest["pos"][:2]`) into 4 XY quadrants around `dest["pos"][:2]` and shifting gently (`<= 0.028m` max shift so items never hit the rim wall!) toward the quadrant with the lowest 75th-percentile Z avoids bouncing off an already-placed first item!
     * For `cli_class == "enclosed_cavity"`, set `"approach": "front"` so the arm inserts horizontally instead of hitting the upper cabinet ceiling!
     * Return dict: `{"site_used": str, "approach": "top"|"front", "pre_pos": np.ndarray(3,), "drop_pos": np.ndarray(3,), "rot_mat": np.ndarray(3,3)}`.

CODE STYLE: Keep your Python implementation clean, vectorized, and concise (~180-320 lines total; avoid wrapping simple expressions across 5 lines).
OUTPUT FORMAT:
Return brief 3-bullet root-cause engineering notes followed by ONE ```python ... ``` code block containing the COMPLETE updated module!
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
    """Autonomous Heuristic Learning Compiler: evolves pure-Python heuristics from rollout failure traces."""

    def __init__(self, astra: AstraClientPool, gate: Optional[PhysicalRegressionGate] = None) -> None:
        self.astra = astra
        self.gate = gate or PhysicalRegressionGate()

    def auto_unlock_regressions_from_traces(self, traces: List[Dict[str, Any]]) -> List[str]:
        """Lock physical regression unit tests corresponding to observed rollout failure modes."""
        unlocked: List[str] = []
        blob = json.dumps(traces, ensure_ascii=False).lower()
        if any(k in blob for k in ("trap_grasp_miss", "closed_span=0.00", "bowl", "mug", "wrist")):
            self.gate.unlock_regression_test("self_gripper_finger_mask", make_self_gripper_mask_test())
            self.gate.unlock_regression_test("hollow_rim_vs_solid_center", make_hollow_bowl_vs_solid_box_test())
            unlocked.extend(["self_gripper_finger_mask", "hollow_rim_vs_solid_center"])
        if any(k in blob for k in ("trap_blocked", "carry", "basket", "plate", "stove", "still on", "missed", "outside")):
            self.gate.unlock_regression_test("tall_base_clearance_and_free_slot", make_place_clearance_and_slot_test())
            unlocked.append("tall_base_clearance_and_free_slot")
        if any(
            (not tr.get("success")) and ("site=rim" in " ".join(tr.get("transcript", [])))
            for tr in traces
        ):
            self.gate.unlock_regression_test("rim_held_com_centering", make_rim_held_place_centering_test())
            unlocked.append("rim_held_com_centering")
        if any(
            max(pe.get("extracted_extent", [0.0, 0.0])[0], pe.get("extracted_extent", [0.0, 0.0])[1]) > 0.12
            and pe.get("cli_class") == "compact_solid"
            for tr in traces
            for pe in tr.get("probed_entities_3d", [])
        ):
            self.gate.unlock_regression_test("adjacent_clutter_isolation", make_adjacent_clutter_isolation_test())
            unlocked.append("adjacent_clutter_isolation")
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

        # Summarize failed & passed episodes compactly for the HL Coding Architect
        trace_summaries = []
        for tr in episode_traces:
            trace_summaries.append(
                {
                    "task": tr.get("task"),
                    "success": tr.get("success"),
                    "total_traps": tr.get("total_traps"),
                    "probed_entities_3d": tr.get("probed_entities_3d", [])[:4],
                    "transcript": tr.get("transcript", [])[:10],
                    "visual_diagnoses": tr.get("visual_diagnoses", [])[:3],
                }
            )

        user_prompt = (
            f"=== CURRENT HEURISTICS MODULE (Generation {gen_idx}) ===\n"
            f"```python\n{current_code}\n```\n\n"
            f"=== ROLLOUT TELEMETRY & FAILURE TRACES FROM GENERATION {gen_idx} ===\n"
            f"{json.dumps(trace_summaries, indent=2, ensure_ascii=False)}\n\n"
            f"Active Locked Regression Unit Tests that Generation {gen_idx + 1} MUST pass: "
            f"{[name for name, _ in self.gate.locked_regression_tests]}\n\n"
            f"Diagnose every physical failure in Generation {gen_idx} and synthesize the complete, upgraded "
            f"Generation {gen_idx + 1} Python heuristics module!"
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
                engineering_notes = notes_part[:800]

            ok_gate, gate_errs, gate_meta = self.gate.verify_candidate(cand_code)
            attempts_log.append(
                {
                    "attempt": attempt,
                    "ok": ok_gate,
                    "latency_ms": ms,
                    "errors": gate_errs,
                    "passed_regressions": gate_meta.get("passed_regressions", []),
                }
            )
            if ok_gate:
                best_code = cand_code
                passed = True
                break

            # Feed exact AST linter / regression unit-test failure back to Coding Agent (compile-test-fix loop!)
            messages.append({"role": "assistant", "content": reply})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your candidate module failed automated verification:\n"
                        + "\n".join(f"- {e}" for e in gate_errs)
                        + "\n\nFix ALL reported AST / contract / regression errors and output the complete corrected ```python ... ``` module."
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
