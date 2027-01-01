#!/usr/bin/env python3
"""dex_worldshell.py - True 3-Layer `WorldShell-HL` Dexterous CLI Kernel (`World-DOM` + `Dex-CLI` + `TRAP` Bus).

Restores the complete WorldShell architecture for high-DOF dexterous manipulation:
  1. Layer 1 (`DexWorldDOM` & Hardware `TRAP` Bus): Compiles non-privileged 100-1000 Hz `<touch>` pads,
     6-axis wrist F/T, proprioception, and sparse `Vis2CLI` RGB-D packets into a structured Shell DOM
     with automatic physical event detection (`CONTACT_GAINED`, `AIRBORNE`, `IMPACT_SPIKE`, `JOINT_STALL`).
  2. Layer 2 (Self-Growing Parametric `CLI_VERBS` Library): Modular, event-terminated motion-vector CLI
     operators `verb(obs, dom, args, vstate) -> (ctrl, status)` evolved by `WorldShell-HL`.
  3. Layer 3 (`.wsh` Pure-Text CLI Pipeline & `TRAP` Interrupt Dispatcher): Parses and executes explicit
     multi-step CLI scripts (`verb --k=v --timeout=... --repeat=... --on_trap=...` + built-in `vis2cli`),
     emitting a full UNIX-style `stdout/stderr/TRAP` shell execution transcript for surgical HL credit assignment.
"""
from __future__ import annotations

import ast
import inspect
import math
import re
import shlex
import threading
import time
import types
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import openai

from .dex_hl_compiler import (
    ALLOWED_IMPORTS,
    BANNED_IDENTIFIERS,
    make_filmstrip_png_b64,
    unified_code_diff,
)


def _parse_cli_value(raw: str) -> Any:
    low = raw.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    try:
        if "." in raw or "e" in low:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


def parse_wsh_script(script_text: str) -> List[Dict[str, Any]]:
    """Parse a `.wsh` WorldShell CLI script into an executable command list."""
    cmds: List[Dict[str, Any]] = []
    for raw_line in (script_text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "#" in line:
            line = line.split("#", 1)[0].strip()
        if not line:
            continue
        # Support `cmd1 && cmd2` chaining on a single line
        segments = [seg.strip() for seg in line.split("&&") if seg.strip()]
        for seg in segments:
            if seg.startswith("$"):
                seg = seg[1:].strip()
            tokens = shlex.split(seg)
            if not tokens:
                continue
            verb = tokens[0].strip()
            args: Dict[str, Any] = {}
            i = 1
            while i < len(tokens):
                tok = tokens[i]
                if tok.startswith("--"):
                    body = tok[2:]
                    if "=" in body:
                        k, v = body.split("=", 1)
                        args[k.strip()] = _parse_cli_value(v.strip())
                    elif i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                        args[body.strip()] = _parse_cli_value(tokens[i + 1].strip())
                        i += 1
                    else:
                        args[body.strip()] = True
                i += 1
            repeat = max(1, min(30, int(args.pop("repeat", 1))))
            for rep_i in range(repeat):
                c_args = dict(args)
                if repeat > 1:
                    c_args["rep_idx"] = rep_i
                cmds.append({"verb": verb, "args": c_args, "raw": seg})
    return cmds


class DexWorldShellRuntime:
    """Executes a modular `Dex-CLI` module (`.wsh` pipeline + `CLI_VERBS` + `World-DOM` + `TRAP` interrupts)."""

    def __init__(self, module_obj: Any) -> None:
        self.mod = module_obj
        self.cli_verbs: Dict[str, Callable] = dict(getattr(module_obj, "CLI_VERBS", {}))
        self.static_script: str = str(getattr(module_obj, "WORLD_SHELL_SCRIPT", ""))
        self.build_script_fn: Optional[Callable] = getattr(module_obj, "build_cli_script", None)

    def reset_session(self, obs0: Dict[str, Any]) -> Dict[str, Any]:
        dom = self._build_initial_dom(obs0)
        script_txt = (
            str(self.build_script_fn(dom))
            if callable(self.build_script_fn)
            else self.static_script
        )
        pipeline = parse_wsh_script(script_txt)
        if not pipeline:
            pipeline = [{"verb": "hold", "args": {"duration": 3.0}, "raw": "hold --duration=3.0"}]
        return {
            "dom": dom,
            "pipeline": pipeline,
            "pc": 0,
            "cmd_start_t": float(obs0["t_s"]),
            "vstate": {},
            "transcript": [f"[0.00s] SHELL_INIT cmds={len(pipeline)} vis_slots={obs0['vis2cli']}"],
            "prev_ctrl": np.asarray(obs0["joint_pos"], dtype=np.float64).copy(),
            "prev_total_touch": self._hand_totals(obs0["touch"]),
            "zero_touch_ticks": {"rh": 0, "lh": 0},
            "stall_ticks": 0,
            "finished": False,
        }

    @staticmethod
    def _hand_totals(touch: Dict[str, float]) -> Dict[str, float]:
        rh_tot = sum(v for k, v in touch.items() if k.startswith("rh_"))
        lh_tot = sum(v for k, v in touch.items() if k.startswith("lh_"))
        return {"rh": rh_tot, "lh": lh_tot}

    def _build_initial_dom(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        totals = self._hand_totals(obs["touch"])
        active = sorted([k for k, v in obs["touch"].items() if v > 0.02])
        return {
            "t_s": float(obs["t_s"]),
            "dt": float(obs["dt"]),
            "cmd_idx": 0,
            "cmd_verb": "",
            "cmd_elapsed_s": 0.0,
            "active_contacts": active,
            "hand_touch_n": totals,
            "palmar_touch_n": {
                "rh": float(obs["touch"].get("rh_palm", 0.0)),
                "lh": float(obs["touch"].get("lh_palm", 0.0)),
            },
            "dorsal_touch_n": {
                "rh": sum(float(obs["touch"].get(f"rh_{f}_dorsal", 0.0)) for f in ("ff", "mf", "rf", "lf")),
                "lh": sum(float(obs["touch"].get(f"lh_{f}_dorsal", 0.0)) for f in ("ff", "mf", "rf", "lf")),
            },
            "fingertip_touch_n": {
                "rh": sum(float(obs["touch"].get(f"rh_{f}_tip", 0.0)) for f in ("th", "ff", "mf", "rf", "lf")),
                "lh": sum(float(obs["touch"].get(f"lh_{f}_tip", 0.0)) for f in ("th", "ff", "mf", "rf", "lf")),
            },
            "events": [],
            "last_trap": None,
            "vis_slots": dict(obs["vis2cli"]),
            "mem": {},  # Shared shell environment memory across sequential CLI commands
        }

    def _update_dom(self, obs: Dict[str, Any], sess: Dict[str, Any]) -> None:
        dom = sess["dom"]
        t_s = float(obs["t_s"])
        dom["t_s"] = t_s
        dom["vis_slots"] = dict(obs["vis2cli"])
        touch = obs["touch"]
        totals = self._hand_totals(touch)
        prev_totals = sess["prev_total_touch"]

        events: List[str] = []
        for h_p in ("rh", "lh"):
            if totals[h_p] < 0.012:
                sess["zero_touch_ticks"][h_p] += 1
                if prev_totals[h_p] >= 0.05 or sess["zero_touch_ticks"][h_p] == 2:
                    events.append(f"AIRBORNE:{h_p}")
            else:
                if sess["zero_touch_ticks"][h_p] >= 2 and totals[h_p] >= 0.04:
                    events.append(f"CONTACT_GAINED:{h_p}")
                sess["zero_touch_ticks"][h_p] = 0
            if (totals[h_p] - prev_totals[h_p]) > 0.55:
                events.append(f"IMPACT_SPIKE:{h_p}")

        q_err = float(np.max(np.abs(sess["prev_ctrl"] - obs["joint_pos"])))
        q_spd = float(np.max(np.abs(obs["joint_vel"])))
        if q_err > 0.38 and q_spd < 0.08:
            sess["stall_ticks"] += 1
            if sess["stall_ticks"] >= 10:
                events.append("JOINT_STALL")
        else:
            sess["stall_ticks"] = 0

        sess["prev_total_touch"] = totals
        dom["active_contacts"] = sorted([k for k, v in touch.items() if v > 0.02])
        dom["hand_touch_n"] = totals
        dom["palmar_touch_n"] = {
            "rh": float(touch.get("rh_palm", 0.0)),
            "lh": float(touch.get("lh_palm", 0.0)),
        }
        dom["dorsal_touch_n"] = {
            "rh": sum(float(touch.get(f"rh_{f}_dorsal", 0.0)) for f in ("ff", "mf", "rf", "lf")),
            "lh": sum(float(touch.get(f"lh_{f}_dorsal", 0.0)) for f in ("ff", "mf", "rf", "lf")),
        }
        dom["fingertip_touch_n"] = {
            "rh": sum(float(touch.get(f"rh_{f}_tip", 0.0)) for f in ("th", "ff", "mf", "rf", "lf")),
            "lh": sum(float(touch.get(f"lh_{f}_tip", 0.0)) for f in ("th", "ff", "mf", "rf", "lf")),
        }
        dom["events"] = events

    def step_tick(self, obs: Dict[str, Any], sess: Dict[str, Any]) -> Tuple[np.ndarray, bool]:
        self._update_dom(obs, sess)
        dom = sess["dom"]
        pipeline = sess["pipeline"]
        t_s = float(obs["t_s"])

        # Advance past instant `vis2cli` built-in commands cleanly
        if sess["pc"] >= len(pipeline):
            if not sess["finished"]:
                sess["finished"] = True
                sess["transcript"].append(f"[{t_s:.2f}s] PIPELINE_EOF -> holding last ctrl")
            return sess["prev_ctrl"].copy(), False

        cmd = pipeline[sess["pc"]]
        verb_name = cmd["verb"]
        args = cmd["args"]
        dom["cmd_idx"] = sess["pc"]
        dom["cmd_verb"] = verb_name
        dom["cmd_elapsed_s"] = round(max(0.0, t_s - sess["cmd_start_t"]), 4)

        # Built-in WorldShell `vis2cli` command: triggers 1 sparse camera refresh & advances PC!
        if verb_name == "vis2cli":
            sess["transcript"].append(f"[{t_s:.2f}s] $ {cmd['raw']} -> EXIT_OK (refreshing Vis2CLI World-DOM)")
            sess["pc"] += 1
            sess["cmd_start_t"] = t_s + float(obs["dt"])
            sess["vstate"] = {}
            return sess["prev_ctrl"].copy(), True

        fn = self.cli_verbs.get(verb_name)
        if fn is None:
            sess["transcript"].append(f"[{t_s:.2f}s] $ {cmd['raw']} -> TRAP:UNKNOWN_VERB:{verb_name}")
            sess["pc"] += 1
            sess["cmd_start_t"] = t_s + float(obs["dt"])
            sess["vstate"] = {}
            return sess["prev_ctrl"].copy(), False

        ctrl_raw, status_raw = fn(obs, dom, args, sess["vstate"])
        ctrl = np.asarray(ctrl_raw, dtype=np.float64)
        status = str(status_raw or "RUNNING").strip()
        trigger_vis = False

        # Shell-level `--timeout` safety guard
        timeout_s = args.get("timeout", None)
        if status == "RUNNING" and timeout_s is not None and dom["cmd_elapsed_s"] >= float(timeout_s):
            status = "TRAP:TIMEOUT"

        if status == "REFRESH_VIS":
            trigger_vis = True
            sess["transcript"].append(f"[{t_s:.2f}s]   ({verb_name}) -> REFRESH_VIS")
        elif status == "EXIT_OK" or status.startswith("EXIT_OK"):
            sess["transcript"].append(
                f"[{sess['cmd_start_t']:.2f}s..{t_s:.2f}s] $ {cmd['raw']} -> {status} "
                f"(contacts={dom['active_contacts'][:4]})"
            )
            sess["pc"] += 1
            sess["cmd_start_t"] = t_s + float(obs["dt"])
            sess["vstate"] = {}
            if bool(args.get("vis_on_exit", False)):
                trigger_vis = True
        elif status.startswith("TRAP"):
            dom["last_trap"] = status
            on_trap_verb = args.get("on_trap", None)
            vis_on_trap = bool(args.get("vis_on_trap", True))
            if vis_on_trap:
                trigger_vis = True
            sess["transcript"].append(
                f"[{sess['cmd_start_t']:.2f}s..{t_s:.2f}s] $ {cmd['raw']} -> {status} "
                f"(events={dom['events']}, vis_refresh={trigger_vis})"
            )
            if isinstance(on_trap_verb, str) and on_trap_verb in self.cli_verbs:
                # Dynamic TRAP recovery insertion!
                pipeline.insert(
                    sess["pc"] + 1,
                    {"verb": on_trap_verb, "args": {"from_trap": status}, "raw": f"{on_trap_verb} --from_trap={status}"},
                )
            sess["pc"] += 1
            sess["cmd_start_t"] = t_s + float(obs["dt"])
            sess["vstate"] = {}

        sess["prev_ctrl"] = ctrl.copy()
        return ctrl, trigger_vis


class DexShellASTGuard:
    """Statically enforces non-privileged execution AND genuine modular WorldShell CLI decomposition."""

    @staticmethod
    def verify_and_load(
        code_str: str,
        sample_obs: Dict[str, Any],
        require_modular: bool = True,
    ) -> Tuple[bool, str, Optional[DexWorldShellRuntime]]:
        try:
            tree = ast.parse(code_str)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}", None

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                        return False, f"Disallowed import: {alias.name}", None
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                    return False, f"Disallowed import from: {node.module}", None
            elif isinstance(node, ast.Name) and node.id in BANNED_IDENTIFIERS:
                return False, f"Banned privileged/unsafe identifier: {node.id}", None
            elif isinstance(node, ast.Attribute) and node.attr in BANNED_IDENTIFIERS:
                return False, f"Banned privileged/unsafe attribute: .{node.attr}", None

        mod = types.ModuleType("evolved_dex_worldshell")
        try:
            exec(compile(tree, "<evolved_dex_worldshell>", "exec"), mod.__dict__)
        except Exception as exc:
            return False, f"Module execution failed: {exc}", None

        cli_verbs = getattr(mod, "CLI_VERBS", None)
        if not isinstance(cli_verbs, dict) or not cli_verbs:
            return False, "Missing or empty `CLI_VERBS` dict", None

        has_script = isinstance(getattr(mod, "WORLD_SHELL_SCRIPT", None), str) and bool(getattr(mod, "WORLD_SHELL_SCRIPT").strip())
        has_builder = callable(getattr(mod, "build_cli_script", None))
        if not (has_script or has_builder):
            return False, "Must define `WORLD_SHELL_SCRIPT` string or `build_cli_script(dom)`", None

        runtime = DexWorldShellRuntime(mod)
        sess = runtime.reset_session(sample_obs)
        pipeline = sess["pipeline"]
        distinct_verbs = {c["verb"] for c in pipeline}

        if require_modular:
            custom_verbs_used = {v for v in distinct_verbs if v != "vis2cli"}
            if len(cli_verbs) < 2 or len(pipeline) < 2 or len(custom_verbs_used) < 2:
                return (
                    False,
                    f"Architectural violation: WorldShell requires >= 2 modular CLI verbs in CLI_VERBS and pipeline (got verbs={list(cli_verbs.keys())}, pipeline_len={len(pipeline)})",
                    None,
                )

        for c in pipeline:
            v = c["verb"]
            if v != "vis2cli" and v not in cli_verbs:
                return False, f"Pipeline invokes undefined CLI verb `{v}` not in `CLI_VERBS`", None

        # Full-horizon 280-tick smoke & latency gate
        nu = len(sample_obs["joint_pos"])
        t0 = time.perf_counter()
        try:
            for k in range(280):
                obs_k = dict(sample_obs)
                obs_k["t_s"] = round(k * float(sample_obs["dt"]), 4)
                ctrl, trig = runtime.step_tick(obs_k, sess)
                arr = np.asarray(ctrl, dtype=np.float64)
                if arr.shape != (nu,) or not np.all(np.isfinite(arr)):
                    return False, f"Invalid ctrl shape/NaN at t={obs_k['t_s']}s: {arr.shape}", None
                if not isinstance(bool(trig), bool):
                    return False, "`trigger_vis` must be boolean", None
        except Exception as exc:
            return False, f"Runtime exception during shell smoke test: {type(exc).__name__}: {exc}", None

        mean_ms = ((time.perf_counter() - t0) * 1000.0) / 280.0
        if mean_ms > 1.25:
            return False, f"Shell runtime too slow ({mean_ms:.3f} ms/tick > 1.25 ms)", None
        return True, f"OK ({len(cli_verbs)} verbs, {len(pipeline)} CLI steps, {mean_ms:.3f} ms/tick)", runtime


def evaluate_worldshell_on_arena(
    arena: Any,
    runtime: DexWorldShellRuntime,
    seeds: List[int],
    record_video_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute a `DexWorldShellRuntime` across `seeds`, capturing UNIX CLI transcripts + worst-seed filmstrip."""
    ep_results = []
    per_seed_filmstrips: List[List[np.ndarray]] = []
    per_seed_traces: List[List[str]] = []
    raw_video_frames: List[np.ndarray] = []

    for sd in seeds:
        obs = arena.reset(seed=sd)
        sess = runtime.reset_session(obs)
        n_steps = int(arena.episode_steps)
        key_steps = {0, n_steps // 5, (2 * n_steps) // 5, (3 * n_steps) // 5, (4 * n_steps) // 5, n_steps - 1}
        t0_cpu = time.perf_counter()
        cpu_ticks = 0

        s_frames: List[np.ndarray] = []
        s_sensor_lines: List[str] = []

        for step_i in range(n_steps):
            if step_i in key_steps:
                s_frames.append(arena.render("studio_cam", width=480, height=360))
            if record_video_seed is not None and sd == record_video_seed and (step_i % 3 == 0):
                raw_video_frames.append(arena.render("studio_cam", width=720, height=544))

            try:
                ctrl, trig_vis = runtime.step_tick(obs, sess)
                ctrl_arr = np.asarray(ctrl, dtype=np.float64)
                if ctrl_arr.shape != obs["joint_pos"].shape or not np.all(np.isfinite(ctrl_arr)):
                    raise ValueError(f"Invalid ctrl shape/NaN: {ctrl_arr.shape}")
            except Exception as exc:
                sess["transcript"].append(f"[{obs['t_s']:.2f}s] SHELL_CRASH: {type(exc).__name__}: {exc}")
                break
            cpu_ticks += 1

            allow_vis = bool(trig_vis) and (arena.vis_calls < 6)
            obs = arena.step(ctrl_arr, trigger_vis2cli=allow_vis)
            if allow_vis:
                sess["dom"]["vis_slots"] = dict(obs["vis2cli"])
                sess["transcript"].append(f"[{obs['t_s']:.2f}s]   VIS2CLI_DOM_UPDATED -> {obs['vis2cli']}")

            if step_i % 25 == 0 or step_i == n_steps - 1:
                dom = sess["dom"]
                active_touch = {k: round(obs["touch"][k], 2) for k in dom["active_contacts"][:6]}
                wf = {k: np.round(v, 2).tolist() for k, v in obs["wrist_force"].items()}
                s_sensor_lines.append(
                    f"t={obs['t_s']:.2f}s | cmd=[{dom['cmd_idx']}:{dom['cmd_verb']} +{dom['cmd_elapsed_s']:.2f}s] "
                    f"| touch={active_touch} | wrist_F={wf} | events={dom['events']}"
                )

        total_cpu_ms = ((time.perf_counter() - t0_cpu) * 1000.0) / max(1, cpu_ticks)
        ev = arena.evaluate_state()
        ev["seed"] = int(sd)
        ev["mean_tick_ms"] = round(total_cpu_ms, 4)
        ev["camera_off_pct"] = round(100.0 * (1.0 - min(1.0, float(ev["vis_calls"]) / float(n_steps))), 2)
        ep_results.append(ev)
        per_seed_filmstrips.append(s_frames)

        full_seed_trace = [
            f"--- Worst-Seed WorldShell CLI Execution Transcript (seed={sd}) ---",
            *sess["transcript"][:36],
            f"--- Sampled World-DOM & Tactile Bus (seed={sd}) ---",
            *s_sensor_lines,
        ]
        per_seed_traces.append(full_seed_trace)

    worst_idx = int(np.argmin([(1.0 if r["success"] else 0.0) + float(r["progress_score"]) for r in ep_results]))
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


def extract_cli_ontology_entries(runtime: DexWorldShellRuntime, arena_id: str, gen: int) -> List[Dict[str, Any]]:
    """Catalog self-grown CLI verbs & flags into WorldShell's inspectable ontology JSON."""
    entries = []
    sess_cmds = parse_wsh_script(runtime.static_script) if runtime.static_script else []
    flag_examples: Dict[str, List[str]] = {}
    for c in sess_cmds:
        flag_examples.setdefault(c["verb"], [])
        for k in c["args"].keys():
            if k not in flag_examples[c["verb"]]:
                flag_examples[c["verb"]].append(f"--{k}")
    for vname, fn in runtime.cli_verbs.items():
        doc = (inspect.getdoc(fn) or "").splitlines()[0] if inspect.getdoc(fn) else ""
        entries.append(
            {
                "verb": vname,
                "origin_arena": arena_id,
                "generation": gen,
                "flags": flag_examples.get(vname, []),
                "doc": doc[:140],
            }
        )
    return entries


WORLDSHELL_HL_ZERO_HINT_SYSTEM_PROMPT = """You are `WorldShell-HL`, an autonomous 3-Layer Embodied Shell & Heuristic-Learning compiler (Learning Beyond Gradients).
Instead of writing monolithic black-box policies, you grow reusable, parameterized **Motion-Vector CLI Verbs** (`CLI_VERBS`) and compose them into an explicit **`.wsh` WorldShell CLI Pipeline** (`WORLD_SHELL_SCRIPT` or `build_cli_script(dom)`) with event-driven `EXIT_OK` / `TRAP` transitions and sparse `vis2cli` visual recalibration.

### Required WorldShell Module Structure
Your Python module MUST define:
1. **Two or more modular CLI verb functions** registered in `CLI_VERBS = {"verb_a": verb_a, "verb_b": verb_b, ...}`:
   ```python
   def verb_example(obs: dict, dom: dict, args: dict, vstate: dict) -> tuple[np.ndarray, str]:
   ```
   - `obs` (`100 Hz`, `dt = 0.01 s`): `t_s`, `dt`, `actuator_names`, `ctrl_low`, `ctrl_high`, `joint_pos`, `joint_vel`, `touch` (`dict[str, float]` Newtons), `wrist_force`, `wrist_torque`, `vis2cli`.
   - `dom` (Live `World-DOM` maintained by the Shell Kernel):
     - `dom["cmd_elapsed_s"]`: local seconds elapsed since THIS CLI command started (`0.0` at command entry!).
     - `dom["active_contacts"]`: sorted list of touch pads with `force > 0.02 N`.
     - `dom["hand_touch_n"]`, `dom["palmar_touch_n"]`, `dom["dorsal_touch_n"]`, `dom["fingertip_touch_n"]`: per-hand (`"rh"`, `"lh"`) summed forces in Newtons.
     - `dom["events"]`: hardware edge events detected on this tick (`"AIRBORNE:rh"`, `"CONTACT_GAINED:rh"`, `"IMPACT_SPIKE:rh"`, `"JOINT_STALL"`).
     - `dom["vis_slots"]`: latest calibrated 3D RGB-D features from `t=0` or sparse `vis2cli` refreshes.
     - `dom["mem"]`: persistent `dict` shared across sequential CLI commands within one episode (store actuator index maps, calibrated targets, velocity estimates, or inter-step state here!).
   - `args`: parsed CLI `--key=value` flags from the `.wsh` command line (plus `--timeout=T`, `--repeat=N`, `--on_trap=recovery_verb`, `--vis_on_exit=true` handled automatically by the Shell Kernel!).
   - `vstate`: command-local `dict` (automatically cleared to `{}` each time the shell advances to the next CLI command).
   - Return `(ctrl_ndarray, status_str)` where `status_str` is one of:
     - `"RUNNING"`: keep running this CLI command on the next tick.
     - `"EXIT_OK"`: physical sub-goal achieved; Shell immediately logs stdout and advances to the next CLI command!
     - `"REFRESH_VIS"`: trigger a 1-frame `Vis2CLI` RGB-D update into `dom["vis_slots"]` on this tick while continuing this verb (`max 5` camera refreshes per episode).
     - `"TRAP:<REASON>"` (e.g. `"TRAP:SLIP"`, `"TRAP:STALL"`): abort current command, log trap to stderr (triggering `on_trap` recovery verb + sparse `Vis2CLI` refresh if configured).

2. **An explicit multi-step `.wsh` CLI pipeline** (`WORLD_SHELL_SCRIPT = \"\"\"...\"\"\"`, or `def build_cli_script(dom: dict) -> str:` returning `.wsh` lines):
   - Must invoke `>= 2` distinct modular CLI verbs (plus built-in `vis2cli --tag=...` whenever a stage boundary needs visual calibration).
   - Monolithic single-verb wrappers are rejected by `DexShellASTGuard`! Decompose the physical task into clean, physically meaningful CLI stages or repeatable cyclic CLI operators (`--repeat=N`).

### Strict Non-Privileged Contract
- Allowed imports ONLY: `math`, `numpy` (`as np`), `typing`. Never access simulator internals (`qpos`, `xpos`, `sim`, `mj`, `arena`, etc.).
- Execution budget: `< 0.6 ms` per tick on CPU.

### Autonomous Scientific Method (Zero Task Hints)
- Read the `Phase-0` motor-babbling robot self-probe to ground every actuator's exact index, limits, and `+X/+Y/+Z` physical direction.
- Read the `WorldShell` UNIX CLI Execution Transcript (`[t0..t1] $ cmd -> EXIT_OK / TRAP:...`), the 6-frame visual rollout filmstrip, and the worst-seed sensor trace.
- Identify which specific CLI command or transition caused the physical bottleneck, refine or grow new parametric CLI verbs / `--flags` / `TRAP` handlers, write a concise `### WorldShell CLI Diagnosis & Verb Evolution` summary (5-10 lines), and output the complete Python module inside a single ```python ... ``` block.
"""


class DexWorldShellCompiler:
    """Thread-safe multimodal `gpt-6.3-astra` compiler evolving modular `WorldShell` CLI verbs & `.wsh` scripts."""

    def __init__(self, key_json_path: str, model: str = "gpt-6.3-astra") -> None:
        import json, os
        self.keys: List[str] = []
        env_k = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_k:
            self.keys.append(env_k)
        if key_json_path and os.path.exists(key_json_path):
            cfg = json.load(open(key_json_path, "r", encoding="utf-8"))
            for k in (cfg.get("keys") or []):
                if isinstance(k, str) and k.strip() and k.strip() not in self.keys:
                    self.keys.append(k.strip())
        if not self.keys:
            raise RuntimeError("No API keys found for DexWorldShellCompiler")
        self.model = model
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0
        self._lock = threading.Lock()

    def synthesize_shell_candidate(
        self,
        task_description: str,
        phase0_sheet: str,
        ontology_summary: str,
        parent_code: str,
        parent_eval_summary: str,
        filmstrip_b64: Optional[str],
        failed_notes: List[str],
        exploratory: bool = False,
    ) -> Tuple[Optional[str], str, Dict[str, Any]]:
        history_block = ""
        if failed_notes:
            history_block = "\n### Prior Shell Generation Outcomes\n" + "\n".join(failed_notes[-4:])

        mode_txt = (
            "Surgically refine the bottleneck CLI verb(s), event termination thresholds, and `.wsh` parameters identified in the CLI transcript."
            if not exploratory
            else "Grow or restructure parametric CLI verbs, event-driven `EXIT_OK`/`TRAP` handoffs, or sparse `vis2cli` calibration points to overcome the bottleneck."
        )

        user_text = (
            f"## Physical Task Objective\n{task_description}\n\n"
            f"{phase0_sheet}\n\n"
            f"## Self-Grown WorldShell Dex-CLI Ontology So Far\n{ontology_summary}\n\n"
            f"## Current Best Parent WorldShell Module (`CLI_VERBS` + `.wsh` Script)\n```python\n{parent_code}\n```\n\n"
            f"## Parent WorldShell CLI Execution Transcript & Physical Scorecard\n{parent_eval_summary}\n"
            f"{history_block}\n\n"
            f"Evolution Directive: {mode_txt}\n"
            "First write `### WorldShell CLI Diagnosis & Verb Evolution` (5-10 lines), then output the complete "
            "self-contained Python module defining `CLI_VERBS` and `WORLD_SHELL_SCRIPT` (or `build_cli_script(dom)`) "
            "inside a single ```python ... ``` fenced block."
        )

        content_items: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
        if filmstrip_b64:
            content_items.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{filmstrip_b64}"}}
            )

        messages = [
            {"role": "system", "content": WORLDSHELL_HL_ZERO_HINT_SYSTEM_PROMPT},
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
                        max_completion_tokens=32768,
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
                    return m_code.group(1).strip(), msg_text[: m_code.start()].strip(), {"wall_s": dt_s, "pt": pt, "ct": ct}
                except Exception as exc:
                    last_err = f"Key {key_i + 1} try {retry_j + 1}: {type(exc).__name__}: {exc}"
                    if any(w in str(exc).lower() for w in ("timeout", "timed out", "connection", "502", "503", "504")):
                        time.sleep(2.0)
                        continue
                    break
        return None, last_err, {"wall_s": 0.0, "pt": 0, "ct": 0}
