#!/usr/bin/env python3
"""run_ws_hl_evolution.py - Controlled Multi-Generation `WorldShell-HL` (`Heuristic Learning`) Experiment.

Starts from `seed_gen0.py` (naive 70-line centroid grasp & drop with zero hand-tuned rim/slot/masking rules),
evaluates on real non-privileged MuJoCo `LIBERO` manipulation tasks (`libero_10` & `libero_spatial`),
and lets `HLCompiler` (`gpt-6.3-astra`) autonomously read failure traces, synthesize pure-Python 3D geometric
heuristics, pass `ASTNonPrivilegedGuard` + `PhysicalRegressionGate`, and evolve `Gen 0 -> Gen 1 -> Gen 2`!
"""
import argparse
import json
import os
import platform
import sys
import time
from typing import Any, Dict, List, Tuple

if platform.system() == "Darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")
else:
    os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLBACKEND", "Agg")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("", "worldshell/core", "worldshell/hal", "worldshell/agents", "worldshell/hl"):
    _p = os.path.join(_REPO_ROOT, _sub) if _sub else _REPO_ROOT
    if _p not in sys.path:
        sys.path.insert(0, _p)

import imageio
import libero.libero.benchmark as bm
from libero.libero.envs import OffScreenRenderEnv

from hal_robosuite import RobosuiteHAL
from hl_agent import WorldShellHLAgent
from hl_compiler import AstraClientPool, HLCompiler
from regression_gate import PhysicalRegressionGate


# 4 Diverse Multi-Stage Physical Benchmark Tasks:
# 1. Dual cylindrical cans into deep basket (multi-item slot avoidance)
# 2. Solid flat box + butter into deep basket (solid minor-axis grasp vs false rim + slot avoidance)
# 3. Dual hollow handled mugs onto left/right flat plates (hollow .rim pinch + flat-plate bottom clearance)
# 4. Wide 10cm hollow black bowl (>7.8cm max Panda jaw span) onto flat plate (wrist finger mask + radial .rim pinch)
HL_BENCHMARK_TASKS: List[Tuple[str, int]] = [
    ("libero_10", 0),
    ("libero_10", 1),
    ("libero_10", 4),
    ("libero_spatial", 0),
]


def evaluate_generation(
    gen_idx: int,
    heuristic_code: str,
    astra: AstraClientPool,
    n_seeds: int,
    out_dir: str,
) -> Tuple[List[Dict[str, Any]], float]:
    gen_dir = os.path.join(out_dir, f"gen_{gen_idx}")
    vid_dir = os.path.join(gen_dir, "videos")
    os.makedirs(vid_dir, exist_ok=True)
    with open(os.path.join(gen_dir, f"heuristics_gen_{gen_idx}.py"), "w", encoding="utf-8") as f:
        f.write(heuristic_code)

    agent = WorldShellHLAgent(
        astra=astra,
        heuristic_code=heuristic_code,
        gen_idx=gen_idx,
        conf_threshold=0.72,
        max_sparse_calls=3,
        max_cli_turns=13,
    )

    episodes: List[Dict[str, Any]] = []
    suites_cache: Dict[str, Any] = {}

    for suite_name, task_id in HL_BENCHMARK_TASKS:
        if suite_name not in suites_cache:
            suites_cache[suite_name] = bm.get_benchmark_dict()[suite_name]()
        suite = suites_cache[suite_name]
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        bddl_path = os.path.join(bm.get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

        env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=512,
            camera_widths=512,
            camera_depths=True,
        )
        for ep in range(min(n_seeds, len(init_states))):
            env.seed(ep)
            env.reset()
            obs = env.set_init_state(init_states[ep])
            for _ in range(8):
                obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

            hal = RobosuiteHAL(
                env,
                suite_name=suite_name,
                camera_name="agentview",
                max_steps=560 if suite_name == "libero_10" else 420,
                flip_vertical=True,
                record_frames=(ep == 0),
                record_stride=5,
            )
            hal.bind_initial_obs(obs)
            telem = agent.run_episode(hal, task.language, early_stop_fn=hal.check_success)
            if not hal.check_success():
                for _ in range(12):
                    obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                    hal._last_obs = obs
                    if hal.check_success():
                        break
            succ = bool(hal.check_success())
            telem.update(
                {
                    "suite": suite_name,
                    "task_id": task_id,
                    "task_name": task.name,
                    "seed": ep,
                    "success": succ,
                }
            )
            if ep == 0 and hal.recorded_rgb:
                vpath = os.path.join(vid_dir, f"gen{gen_idx}_{suite_name}_t{task_id:02d}_s{ep:02d}_{'ok' if succ else 'fail'}.mp4")
                imageio.mimsave(vpath, hal.recorded_rgb, fps=15)
                telem["video_path"] = vpath

            episodes.append(telem)
            with open(os.path.join(gen_dir, "episodes.jsonl"), "a", encoding="utf-8") as jf:
                jf.write(json.dumps(telem, ensure_ascii=False) + "\n")
            print(
                f"[Gen {gen_idx}] {suite_name}:T{task_id:02d} s{ep} | succ={succ} | "
                f"steps={telem['control_steps']} traps={telem['total_traps']} "
                f"tier0={telem['tier0_heuristic_calls']} vis={1 + telem['sparse_vision_calls']} "
                f"wall={telem['wall_s']}s | cost_so_far=${astra.cost_usd:.3f}",
                flush=True,
            )
        env.close()

    sr = 100.0 * sum(1 for r in episodes if r["success"]) / max(1, len(episodes))
    print(f"=== GENERATION {gen_idx} SUMMARY: {sum(r['success'] for r in episodes)}/{len(episodes)} ({sr:.1f}%) ===", flush=True)
    return episodes, sr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=2, help="Number of HL evolution steps after Gen 0 (default 2 -> Gen 0, 1, 2)")
    ap.add_argument("--seeds", type=int, default=2, help="Official init_state seeds per benchmark task")
    ap.add_argument("--model", type=str, default="gpt-6.3-astra")
    ap.add_argument("--key_json", type=str, default=os.environ.get("WORLDSHELL_KEY_JSON", ""))
    ap.add_argument("--out_dir", type=str, default=os.path.join(_REPO_ROOT, "results/hl_evolution"))
    ap.add_argument("--reuse_cached_gen0", action="store_true", help="Reuse existing gen_0/episodes.jsonl if already complete")
    ap.add_argument("--reuse_cached_gen1", action="store_true", help="Reuse existing gen_1/episodes.jsonl & evolution_gen0_to_gen1.json if already complete")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seed_path = os.path.join(_REPO_ROOT, "worldshell/hl/seed_gen0.py")
    current_code = open(seed_path, "r", encoding="utf-8").read()

    astra = AstraClientPool(model=args.model, key_json_path=args.key_json)
    gate = PhysicalRegressionGate()
    compiler = HLCompiler(astra=astra, gate=gate)

    ok0, errs0, meta0 = gate.verify_candidate(current_code)
    assert ok0, f"Gen-0 seed failed base contract: {errs0}"
    print(f"[HL] Gen-0 Seed verified cleanly ({meta0['elapsed_ms']}ms). Starting controlled HL evolution...", flush=True)

    t0_all = time.time()
    summary_history: List[Dict[str, Any]] = []

    expected_eps = len(HL_BENCHMARK_TASKS) * args.seeds
    for gen in range(args.generations + 1):
        cached_ep = os.path.join(args.out_dir, f"gen_{gen}/episodes.jsonl")
        if ((gen == 0 and args.reuse_cached_gen0) or (gen == 1 and args.reuse_cached_gen1)) and os.path.exists(cached_ep):
            eps = [json.loads(ln) for ln in open(cached_ep, "r", encoding="utf-8") if ln.strip()]
            if len(eps) == expected_eps:
                sr = 100.0 * sum(1 for r in eps if r["success"]) / max(1, len(eps))
                print(f"[HL] Reusing cached Gen {gen} ({len(eps)} episodes): {sum(r['success'] for r in eps)}/{len(eps)} ({sr:.1f}%)", flush=True)
            else:
                eps, sr = evaluate_generation(gen, current_code, astra, args.seeds, args.out_dir)
        else:
            if os.path.exists(cached_ep):
                os.remove(cached_ep)
            eps, sr = evaluate_generation(gen, current_code, astra, args.seeds, args.out_dir)
        gen_rec: Dict[str, Any] = {
            "generation": gen,
            "episodes": len(eps),
            "successes": sum(1 for r in eps if r["success"]),
            "success_rate_pct": round(sr, 2),
            "mean_traps": round(sum(r["total_traps"] for r in eps) / max(1, len(eps)), 2),
            "mean_steps": round(sum(r["control_steps"] for r in eps) / max(1, len(eps)), 1),
            "mean_tier0_calls": round(sum(r["tier0_heuristic_calls"] for r in eps) / max(1, len(eps)), 1),
            "locked_regressions": [nm for nm, _ in gate.locked_regression_tests],
            "cumulative_usage": astra.usage_summary(),
        }

        # Stop evolving early if 100% of tasks/seeds already succeeded AND all 3 core physical regressions are locked & green!
        if gen < args.generations:
            if sr >= 100.0 and len(gate.locked_regression_tests) >= 3:
                print(f"[HL] Gen {gen} achieved 100.0% with all regression gates green! Stopping early.", flush=True)
                summary_history.append(gen_rec)
                break
            cached_evo = os.path.join(args.out_dir, f"evolution_gen{gen}_to_gen{gen+1}.json")
            if gen == 0 and args.reuse_cached_gen1 and os.path.exists(cached_evo):
                evo = json.load(open(cached_evo, "r", encoding="utf-8"))
                compiler.auto_unlock_regressions_from_traces(eps)
                print(f"[HL COMPILER] Reusing cached Gen 0->1 evolution (promoted={evo['promoted']}, diff_lines={evo['diff_line_count']})", flush=True)
            else:
                print(f"\n[HL COMPILER] Evolving Generation {gen} -> Generation {gen + 1} from rollout failure traces...", flush=True)
                evo = compiler.evolve_next_generation(current_code, eps, gen_idx=gen)
                with open(cached_evo, "w", encoding="utf-8") as ef:
                    json.dump(evo, ef, indent=2, ensure_ascii=False)
                with open(os.path.join(args.out_dir, f"diff_gen{gen}_to_gen{gen+1}.patch"), "w", encoding="utf-8") as df:
                    df.write(evo["diff"] + "\n")
                print(
                    f"[HL COMPILER] Gen {gen}->{gen+1} promoted={evo['promoted']} "
                    f"attempts={len(evo['attempts'])} diff_lines={evo['diff_line_count']} "
                    f"unlocked={evo['unlocked_regressions']} wall={evo['compile_wall_s']}s",
                    flush=True,
                )
            gen_rec["evolution_to_next"] = {
                "promoted": evo["promoted"],
                "attempts": len(evo["attempts"]),
                "diff_line_count": evo["diff_line_count"],
                "unlocked_regressions": evo["unlocked_regressions"],
                "engineering_notes": evo["engineering_notes"],
            }
            current_code = evo["code"]

        summary_history.append(gen_rec)
        with open(os.path.join(args.out_dir, "hl_summary.json"), "w", encoding="utf-8") as sf:
            json.dump(
                {
                    "experiment": "WorldShell-HL Autonomous Heuristic Learning Evolution",
                    "model": args.model,
                    "wall_min": round((time.time() - t0_all) / 60.0, 2),
                    "generations": summary_history,
                    "final_usage": astra.usage_summary(),
                },
                sf,
                indent=2,
                ensure_ascii=False,
            )

    # Promote final evolved heuristics into worldshell/hl/evolved_heuristics.py
    final_path = os.path.join(_REPO_ROOT, "worldshell/hl/evolved_heuristics.py")
    with open(final_path, "w", encoding="utf-8") as ff:
        ff.write(current_code)
    print(f"\n=== WORLDSHELL-HL EVOLUTION COMPLETE -> saved {final_path} ===", flush=True)
    print(json.dumps(summary_history, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
