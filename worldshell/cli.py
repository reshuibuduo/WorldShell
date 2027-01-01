#!/usr/bin/env python3
"""worldshell.cli - Unified one-click reproduction, evaluation & Heuristic Learning (HL) CLI for WorldShell.

Subcommands:
  worldshell setup      Bootstrap isolated Python 3.10 uv environments & lightweight eval assets.
  worldshell serve      Serve local vLLM Qwen4-35B-A3B-FP8 (native Vision Encoder + MTP).
  worldshell doctor     Check GPU/vLLM health and run 1-point non-privileged 3D camera geometry checks.
  worldshell eval       Run frozen WorldShell v5 evaluations on any supported benchmark suite.
  worldshell hl-evolve  Run autonomous WorldShell-HL (Heuristic Learning) code evolution over 3D physics.
  worldshell summarize  Generate a verified reproduction scorecard (Wilson 95% CI, pure-text %, cost) from JSONL logs.
"""
import argparse
import json
import math
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / float(n)
    z = 1.959963984540054
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0


def _probe_vllm(base_url: str, timeout: float = 3.0) -> Tuple[bool, str]:
    url = base_url.rstrip("/") + "/models"
    try:
        req = urllib.request.Request(url, headers={"Authorization": "Bearer EMPTY"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
            return True, ", ".join(models) if models else "ok"
    except Exception as exc:
        return False, str(exc)


def _find_suite_python(suite: str, workspace: pathlib.Path) -> str:
    env_map = {
        "libero-long": ["LIBERO_PYTHON", str(workspace / "libero_venv/bin/python"), "/content/libero_venv/bin/python"],
        "calvin": ["CALVIN_PYTHON", str(workspace / "calvin_venv/bin/python"), "/content/calvin_venv/bin/python"],
        "robocasa365": ["ROBOCASA_PYTHON", str(workspace / "robocasa_venv/bin/python"), "/content/robocasa_venv/bin/python"],
        "dexarena": ["DEXARENA_PYTHON", str(workspace / "dex_venv/bin/python"), "/content/dex_venv/bin/python"],
    }
    for cand in env_map.get(suite, []):
        if cand.isupper():
            ev = os.environ.get(cand, "")
            if ev and os.path.exists(ev):
                return ev
        elif os.path.exists(cand):
            return cand
    return sys.executable


def cmd_setup(args: argparse.Namespace) -> int:
    script = REPO_ROOT / "scripts/bootstrap_envs.sh"
    if not script.exists():
        print(f"ERROR: missing bootstrapper {script}", file=sys.stderr)
        return 1
    env = dict(os.environ)
    env["WORLDSHELL_WORKSPACE"] = str(pathlib.Path(args.workspace).resolve())
    cmd = ["bash", str(script), args.suite]
    print(f"[worldshell setup] running: {' '.join(cmd)} (workspace={env['WORLDSHELL_WORKSPACE']})")
    return subprocess.call(cmd, env=env)


def cmd_serve(args: argparse.Namespace) -> int:
    base_url = f"http://127.0.0.1:{args.port}/v1"
    ok, info = _probe_vllm(base_url, timeout=2.0)
    if ok:
        print(f"[worldshell serve] vLLM already healthy at {base_url} (models: {info})")
        return 0

    script = REPO_ROOT / "scripts/serve_vllm_qwen4.sh"
    env = dict(os.environ)
    env["WORLDSHELL_VLLM_MODEL"] = args.model
    env["CLI_LLM_MODEL"] = args.served_name
    env["VLLM_PORT"] = str(args.port)
    env["VLLM_GPU_UTIL"] = str(args.gpu_util)

    if not args.daemon:
        print(f"[worldshell serve] launching foreground vLLM server on {base_url}...")
        return subprocess.call(["bash", str(script)], env=env)

    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"vllm_port{args.port}.log"
    print(f"[worldshell serve] launching background vLLM server -> {log_path}")
    with open(log_path, "wb") as lf:
        subprocess.Popen(["bash", str(script)], env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)

    if not args.wait_ready:
        return 0

    deadline = time.time() + float(args.wait_timeout)
    while time.time() < deadline:
        ok, info = _probe_vllm(base_url, timeout=2.0)
        if ok:
            print(f"[worldshell serve] READY at {base_url} (models: {info})")
            return 0
        time.sleep(3.0)
    print(f"ERROR: vLLM did not become ready within {args.wait_timeout}s. Check {log_path}", file=sys.stderr)
    return 1


def cmd_doctor(args: argparse.Namespace) -> int:
    print(f"=== WorldShell Doctor (repo={REPO_ROOT}) ===")
    if shutil.which("nvidia-smi"):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True, capture_output=True,
        ).stdout.strip()
        print(f"[GPU]  {out}")
    else:
        print("[GPU]  nvidia-smi not found (CPU-only host)")

    ok, info = _probe_vllm(args.vllm_url, timeout=3.0)
    print(f"[vLLM] {'OK' if ok else 'OFFLINE'} ({args.vllm_url}) -> {info}")

    ws = pathlib.Path(args.workspace).resolve()
    suites = ["libero", "calvin", "robocasa"] if args.suite == "all" else [args.suite]
    rc_all = 0
    for s in suites:
        if s == "none":
            continue
        if s == "calvin":
            py = _find_suite_python("calvin", ws)
            cmd = [py, str(REPO_ROOT / "worldshell/hal/hal_calvin.py")]
            env = {k: v for k, v in os.environ.items() if k != "MUJOCO_GL"}
            env.update({"MPLBACKEND": "Agg", "PYTHONPATH": str(REPO_ROOT)})
        else:
            py = _find_suite_python("libero-long" if s == "libero" else "robocasa365", ws)
            cmd = [py, str(REPO_ROOT / "worldshell/hal/hal_robosuite.py"), "--verify-geom", s]
            default_gl = "cgl" if platform.system() == "Darwin" else "egl"
            env = {**os.environ, "MPLBACKEND": "Agg", "MUJOCO_GL": os.environ.get("MUJOCO_GL", default_gl), "PYTHONPATH": str(REPO_ROOT)}
        print(f"[GEOM:{s}] running {' '.join(cmd)}...")
        p = subprocess.run(cmd, cwd="/tmp", env=env, text=True, capture_output=True)
        passed = p.returncode == 0 and "GEOM_VERIFY_PASSED" in p.stdout
        print(f"[GEOM:{s}] {'PASS' if passed else 'FAIL'} (rc={p.returncode})")
        if not passed:
            print((p.stdout + "\n" + p.stderr)[-600:], file=sys.stderr)
            rc_all = 1
    return rc_all


def cmd_eval(args: argparse.Namespace) -> int:
    if args.auto_serve:
        s_args = argparse.Namespace(
            model=args.vllm_model,
            served_name=args.served_name,
            port=args.vllm_port,
            gpu_util=0.68,
            daemon=True,
            wait_ready=True,
            wait_timeout=300,
        )
        if cmd_serve(s_args) != 0:
            return 1

    ws = pathlib.Path(args.workspace).resolve()
    out_dir = pathlib.Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    vllm_url = f"http://127.0.0.1:{args.vllm_port}/v1"

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT/'worldshell/core'}:{REPO_ROOT/'worldshell/hal'}:{REPO_ROOT/'worldshell/agents'}:{env.get('PYTHONPATH', '')}"
    env["WORLDSHELL_VISION_BACKEND"] = args.vision_backend
    env["WORLDSHELL_CONF_THRESHOLD"] = str(args.conf_threshold)
    env["WORLDSHELL_MAX_SPARSE"] = str(args.max_sparse)
    env["CLI_LLM_BASE_URL"] = vllm_url
    env["CLI_LLM_MODEL"] = args.served_name
    env["MPLBACKEND"] = "Agg"
    env.setdefault("WORLDSHELL_ONTOLOGY_PATH", str(out_dir / "worldshell_grown_ontology.json"))

    suite = args.suite
    if suite == "simpler54":
        env["OUT_DIR"] = str(out_dir / "simpler54_out")
        env["WORLDSHELL_TELEMETRY"] = str(out_dir / "worldshell_v4_simpler54.jsonl")
        env["LANES_PER_GPU"] = str(args.workers)
        if (ws / "ladder").exists():
            env["LADDER_DIR"] = str(ws / "ladder")
        cmd = ["bash", str(REPO_ROOT / "scripts/run_ladder_simpler54.sh")]
    elif suite == "ladder-lite":
        ladder_dir = pathlib.Path(env.get("LADDER_DIR", str(ws / "ladder")))
        env["WORLDSHELL_TELEMETRY"] = str(out_dir / "worldshell_v4_ladder_lite.jsonl")
        env["LANES_PER_GPU"] = str(args.workers)
        cmd = [
            "bash",
            str(ladder_dir / "scripts/eval.sh"),
            "--suite", "simpler",
            "--task", "split3,relay7e",
            "--agent", f"{REPO_ROOT / 'worldshell/agents/worldshell_v4_ladder_agent.py'}:WorldShellV4Agent",
            "--name", "worldshell_v4_lite",
            "--out", str(out_dir / "ladder_lite_out"),
        ]
    elif suite in ("libero-long", "libero-spatial", "libero-object", "libero-goal"):
        suite_map = {
            "libero-long": ("libero_10", "libero10"),
            "libero-spatial": ("libero_spatial", "libero_spatial"),
            "libero-object": ("libero_object", "libero_object"),
            "libero-goal": ("libero_goal", "libero_goal"),
        }
        lib_key, out_tag = suite_map[suite]
        py = _find_suite_python("libero-long", ws)
        cmd = [
            py, str(REPO_ROOT / "scripts/run_ws_v4_libero.py"),
            "--suite", lib_key,
            "--n_eps", str(args.episodes or 20),
            "--workers", str(args.workers),
            "--out_jsonl", str(out_dir / f"worldshell_v5_{out_tag}.jsonl"),
            "--video_dir", str(out_dir / f"worldshell_v5_{out_tag}_videos"),
            "--vllm_url", vllm_url,
        ]
    elif suite == "calvin":
        env.pop("MUJOCO_GL", None)
        py = _find_suite_python("calvin", ws)
        cmd = [
            py, str(REPO_ROOT / "scripts/run_ws_v4_calvin.py"),
            "--num_chains", str(args.episodes or 100),
            "--workers", str(args.workers),
            "--out_jsonl", str(out_dir / "worldshell_v4_calvin100.jsonl"),
            "--video_dir", str(out_dir / "worldshell_v4_calvin100_videos"),
            "--vllm_url", vllm_url,
        ]
    elif suite == "robocasa365":
        py = _find_suite_python("robocasa365", ws)
        cmd = [
            py, str(REPO_ROOT / "scripts/run_ws_v4_robocasa.py"),
            "--n_eps", str(args.episodes or 10),
            "--workers", str(args.workers),
            "--out_jsonl", str(out_dir / "worldshell_v4_robocasa300.jsonl"),
            "--video_dir", str(out_dir / "worldshell_v4_robocasa300_videos"),
            "--vllm_url", vllm_url,
        ]
    elif suite == "dexarena":
        n_dex = int(args.episodes or 50)
        py = _find_suite_python("dexarena", ws)
        cmd = [
            py, str(REPO_ROOT / "worldshell/agents/worldshell_v4_dex_agent.py"),
            "--seeds", f"0-{max(0, n_dex - 1)}",
            "--workers", str(args.workers),
            "--vision_backend", args.vision_backend,
            "--out_jsonl", str(out_dir / "worldshell_v5_dex50.jsonl"),
            "--video_dir", str(out_dir / "worldshell_v5_dex50_videos"),
        ]
    elif suite == "continuum":
        cmd = [sys.executable, str(REPO_ROOT / "worldshell/agents/continuum_cli_lab.py")]
    else:
        print(f"ERROR: unsupported suite '{suite}'", file=sys.stderr)
        return 2

    print(f"[worldshell eval] suite={suite} cmd={' '.join(cmd)}")
    rc = subprocess.call(cmd, env=env)
    if rc == 0:
        cmd_summarize(argparse.Namespace(results=str(out_dir)))
    return rc


def cmd_hl_evolve(args: argparse.Namespace) -> int:
    ws = pathlib.Path(args.workspace).resolve()
    py = _find_suite_python("libero-long", ws)
    out_dir = pathlib.Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    default_gl = "cgl" if platform.system() == "Darwin" else "egl"
    env = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "MUJOCO_GL": os.environ.get("MUJOCO_GL", default_gl),
        "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT/'worldshell/core'}:{REPO_ROOT/'worldshell/hal'}:{REPO_ROOT/'worldshell/hl'}",
    }
    script_rel = "scripts/run_ws_hl_flagship_showcase.py" if args.showcase else "scripts/run_ws_hl_evolution.py"
    cmd = [
        py,
        str(REPO_ROOT / script_rel),
        "--generations", str(args.generations),
        "--model", args.model,
        "--out_dir", str(out_dir),
    ]
    if not args.showcase:
        cmd.extend(["--seeds", str(args.seeds)])
    print(f"[worldshell hl-evolve] running {' '.join(cmd)}")
    return subprocess.call(cmd, env=env)


def cmd_summarize(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.results)
    files = [root] if root.is_file() else sorted(root.rglob("*.jsonl"))
    if not files:
        print(f"[worldshell summarize] no .jsonl files found under {root}")
        return 0

    print(f"=== WorldShell Reproduction Scorecard ({root}) ===")
    for fp in files:
        rows = []
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
        if not rows:
            continue
        n = len(rows)
        errs = sum(1 for r in rows if r.get("error"))
        cost = sum(float(r.get("vlm_cost_usd", 0.0) or 0.0) for r in rows)
        pure = sum(float(r.get("pure_text_step_pct", 0.0) or 0.0) for r in rows) / n
        ttft = sum(float(r.get("mean_ttft_ms", 0.0) or 0.0) for r in rows) / n
        q4 = sum(int(r.get("local_qwen4_vision_calls", r.get("vlm_calls", 0)) or 0) for r in rows) / n
        patches = sum(int(r.get("cli_patches_applied", 0) or 0) for r in rows) / n

        if "completed_len" in rows[0]:
            rates = [100.0 * sum(1 for r in rows if int(r.get("completed_len", 0)) >= k) / n for k in range(1, 6)]
            avg_len = sum(int(r.get("completed_len", 0)) for r in rows) / n
            print(
                f"  {fp.name:36s} | chains={n:4d} errs={errs} | "
                f"1..5=[{', '.join(f'{x:.1f}%' for x in rates)}] AvgLen={avg_len:.3f} | "
                f"pure={pure:.1f}% q4={q4:.2f}/ep cost=${cost:.4f}"
            )
        else:
            k = sum(1 for r in rows if r.get("success") or r.get("native_success"))
            lo, hi = _wilson_ci95(k, n)
            print(
                f"  {fp.name:36s} | eps={n:4d} errs={errs} | "
                f"succ={k}/{n} ({100.0*k/n:5.1f}%, 95%CI [{lo:.1f}%, {hi:.1f}%]) | "
                f"pure={pure:.1f}% ttft={ttft:.0f}ms q4={q4:.2f} patches={patches:.2f} cost=${cost:.4f}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="worldshell",
        description="WorldShell v4 — One-Click Reproduction & Evaluation CLI for Pure-Text Vis2CLI Manipulation",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_set = sub.add_parser("setup", help="Bootstrap isolated Python 3.10 uv envs & lightweight eval assets")
    p_set.add_argument("--suite", default="all", choices=["all", "vllm", "ladder", "libero", "calvin", "robocasa", "dexarena"])
    p_set.add_argument("--workspace", default=str(REPO_ROOT / "third_party"))
    p_set.set_defaults(func=cmd_setup)

    p_srv = sub.add_parser("serve", help="Start local vLLM Qwen4-35B-A3B-FP8 server (native vision + MTP)")
    p_srv.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    p_srv.add_argument("--served-name", default="Qwen/Qwen4-35B-A3B")
    p_srv.add_argument("--port", type=int, default=8001)
    p_srv.add_argument("--gpu-util", type=float, default=0.68)
    p_srv.add_argument("--daemon", action="store_true", help="Launch in background")
    p_srv.add_argument("--wait-ready", action="store_true", help="Block until /v1/models responds")
    p_srv.add_argument("--wait-timeout", type=int, default=300)
    p_srv.set_defaults(func=cmd_serve)

    p_doc = sub.add_parser("doctor", help="Check GPU/vLLM health and run 1-point non-privileged 3D camera geometry checks")
    p_doc.add_argument("--suite", default="none", choices=["none", "all", "libero", "calvin", "robocasa"])
    p_doc.add_argument("--vllm-url", default="http://127.0.0.1:8001/v1")
    p_doc.add_argument("--workspace", default=str(REPO_ROOT / "third_party"))
    p_doc.set_defaults(func=cmd_doctor)

    p_ev = sub.add_parser("eval", help="Run frozen WorldShell v5 evaluation on a benchmark suite")
    p_ev.add_argument(
        "--suite",
        required=True,
        choices=[
            "simpler54",
            "ladder-lite",
            "libero-long",
            "libero-spatial",
            "libero-object",
            "libero-goal",
            "calvin",
            "robocasa365",
            "dexarena",
            "continuum",
        ],
    )
    p_ev.add_argument("--workers", type=int, default=4)
    p_ev.add_argument("--episodes", type=int, default=0, help="Override episodes/chains per task (0 = official default)")
    p_ev.add_argument("--out", default=str(REPO_ROOT / "results"))
    p_ev.add_argument("--workspace", default=str(REPO_ROOT / "third_party"))
    p_ev.add_argument("--auto-serve", action="store_true", help="Automatically boot local vLLM server if offline")
    p_ev.add_argument("--vllm-model", default="Qwen/Qwen4-35B-A3B-FP8")
    p_ev.add_argument("--served-name", default="Qwen/Qwen4-35B-A3B")
    p_ev.add_argument("--vllm-port", type=int, default=8001)
    p_ev.add_argument("--vision-backend", default="qwen4_local", choices=["qwen4_local", "astra_t0_qwen4_sparse", "astra_all"])
    p_ev.add_argument("--conf-threshold", type=float, default=0.72)
    p_ev.add_argument("--max-sparse", type=int, default=5)
    p_ev.set_defaults(func=cmd_eval)

    p_hl = sub.add_parser("hl-evolve", help="Run WorldShell-HL autonomous Heuristic Learning evolution (`Gen 0 -> Gen K`)")
    p_hl.add_argument("--generations", type=int, default=2, help="Number of outer-loop HL evolution steps after Gen 0")
    p_hl.add_argument("--seeds", type=int, default=2, help="Official init_state seeds per task")
    p_hl.add_argument("--showcase", action="store_true", help="Run full 5-Pillar Death-Trap Gauntlet + 25-Ep Zero-Shot Final Test")
    p_hl.add_argument("--model", default="gpt-6.3-astra", help="Frontier Coding/Vis2CLI model (e.g. gpt-6.3-astra)")
    p_hl.add_argument("--out", default=str(REPO_ROOT / "results/hl_evolution"))
    p_hl.add_argument("--workspace", default=str(REPO_ROOT / "third_party"))
    p_hl.set_defaults(func=cmd_hl_evolve)

    p_sum = sub.add_parser("summarize", help="Summarize reproduction results & Wilson 95%% CI from JSONL logs")
    p_sum.add_argument("--results", default=str(REPO_ROOT / "results"))
    p_sum.set_defaults(func=cmd_summarize)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
