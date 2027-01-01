#!/usr/bin/env python3
"""run_ws_hl_dex_virtuoso.py - Autonomous Zero-Hint WorldShell-HL Evolution Across 4 ShadowHand Virtuoso Feats.

Guarantees:
  - 100% genuine MuJoCo 3.2 rigid-body contact & gravity physics (`mj_step`, `<freejoint/>`, ZERO synthetic frames).
  - ZERO task-specific upfront starter code (`Gen 0` is the 15-line blank hold-pose controller `dex_seed_gen0.py`).
  - ZERO inducing prompt recipes (single generic scientific prompt + automated Phase-0 robot motor-babbling self-probe
    + multimodal 6-frame visual playback filmstrip + non-privileged tactile/force traces).
  - Parallel HTTP LLM candidate synthesis (`ThreadPoolExecutor`) + deterministic main-thread `MUJOCO_GL=cgl` evaluation.
  - Final frozen 20-episode evaluation on held-out unseen test seeds (`seeds 100..104`) with uncut raw `.mp4` recordings.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import imageio.v3 as iio
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from worldshell.hl.dex_virtuoso_arenas import ARENA_REGISTRY
from worldshell.hl.dex_phase0_probe import run_phase0_body_probe
from worldshell.hl.dex_hl_compiler import (
    DexASTNonPrivilegedGuard,
    DexHLCompiler,
    evaluate_controller_on_arena,
    make_filmstrip_png_b64,
    unified_code_diff,
)


TRAIN_SEEDS = [0, 1, 2, 3]
UNSEEN_TEST_SEEDS = [100, 101, 102, 103, 104]


def _save_mp4(path: str, frames: List[np.ndarray], fps: int = 30) -> None:
    if not frames:
        return
    iio.imwrite(path, np.stack(frames, axis=0), fps=fps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--candidates_per_gen", type=int, default=2)
    ap.add_argument("--model", type=str, default="gpt-6.3-astra")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--resume_dir", type=str, default="", help="Optional prior run dir to resume best_evolved_controller.py from")
    ap.add_argument("--arenas", type=str, default="all", help="Comma-separated arena IDs or 'all'")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    key_json = os.environ.get(
        "WORLDSHELL_KEY_JSON",
        "/Users/yuhaoxin/.gemini/antigravity/brain/38a8a261-1a67-4dae-ae83-b5c52c3327b9/scratch/.astra_keys.json",
    )
    gen0_code = open(os.path.join(REPO_ROOT, "worldshell/hl/dex_seed_gen0.py"), "r", encoding="utf-8").read()

    if args.arenas == "all":
        arena_ids = list(ARENA_REGISTRY.keys())
    else:
        arena_ids = [x.strip() for x in args.arenas.split(",") if x.strip() in ARENA_REGISTRY]

    t_global = time.time()
    compiler = DexHLCompiler(key_json_path=key_json, model=args.model)

    # Instantiate arenas, run automated task-agnostic Phase-0 self-probe, and evaluate blank Gen-0 seed
    tasks_state: Dict[str, Dict[str, Any]] = {}
    for aid in arena_ids:
        a_dir = os.path.join(args.out_dir, aid)
        os.makedirs(a_dir, exist_ok=True)
        arena_cls = ARENA_REGISTRY[aid]
        print(f"[PHASE-0] Probing robot self-kinematics for `{aid}`...", flush=True)
        phase0_sheet = run_phase0_body_probe(arena_cls)
        open(os.path.join(a_dir, "phase0_body_probe.md"), "w", encoding="utf-8").write(phase0_sheet)

        arena = arena_cls()
        sample_obs = arena.reset(seed=0)
        init_code = gen0_code
        init_label = "Gen 0 (blank hold-pose seed)"
        if args.resume_dir:
            cand_resume = os.path.join(args.resume_dir, aid, "best_evolved_controller.py")
            if os.path.exists(cand_resume):
                init_code = open(cand_resume, "r", encoding="utf-8").read()
                init_label = "Resumed Round-1 Evolved Checkpoint"

        ok, msg, fn0 = DexASTNonPrivilegedGuard.verify_and_load(init_code, sample_obs)
        if not ok or fn0 is None:
            raise RuntimeError(f"Initial controller verification failed on {aid}: {msg}")

        ev0 = evaluate_controller_on_arena(arena, fn0, seeds=TRAIN_SEEDS, record_video_seed=0)
        strip_bytes, strip_b64 = make_filmstrip_png_b64(ev0["filmstrip_frames"])
        open(os.path.join(a_dir, "gen0_filmstrip.png"), "wb").write(strip_bytes)
        open(os.path.join(a_dir, "gen0_controller.py"), "w", encoding="utf-8").write(init_code)
        open(os.path.join(a_dir, "best_evolved_controller.py"), "w", encoding="utf-8").write(init_code)
        _save_mp4(os.path.join(a_dir, "gen0_raw_rollout.mp4"), ev0["raw_video_frames"], fps=30)

        print(
            f"[INIT] {aid:28s} ({init_label}) | succ={ev0['success_rate_pct']:5.1f}% "
            f"prog={ev0['mean_progress_score']:.3f} cam_off={ev0['mean_camera_off_pct']:.1f}%",
            flush=True,
        )
        tasks_state[aid] = {
            "arena": arena,
            "sample_obs": sample_obs,
            "dir": a_dir,
            "phase0_sheet": phase0_sheet,
            "best_gen": 0,
            "best_code": init_code,
            "best_fn": fn0,
            "best_eval": ev0,
            "best_filmstrip_b64": strip_b64,
            "history_notes": [
                f"{init_label}: success_rate={ev0['success_rate_pct']}%, mean_progress={ev0['mean_progress_score']:.3f}"
            ],
            "generations_log": [
                {
                    "generation": 0,
                    "promoted": True,
                    "train_success_rate_pct": ev0["success_rate_pct"],
                    "train_mean_progress": ev0["mean_progress_score"],
                    "train_per_episode": ev0["per_episode"],
                }
            ],
        }

    # Evolutionary Outer Loop: parallel LLM synthesis across all tasks x candidates, main-thread MuJoCo evaluation
    temps = [0.35, 0.65, 0.80]
    for gen in range(1, args.generations + 1):
        active_aids = [aid for aid in arena_ids]
        print(f"\n=== [HL EVOLUTION] Generation {gen}/{args.generations} ({len(active_aids)} arenas x {args.candidates_per_gen} candidates) ===", flush=True)

        jobs: List[Tuple[str, int, float]] = []
        for aid in active_aids:
            for cid in range(args.candidates_per_gen):
                jobs.append((aid, cid, temps[cid % len(temps)]))

        def _compile_job(job: Tuple[str, int, float]):
            aid_j, cid_j, temp_j = job
            st_j = tasks_state[aid_j]
            return (
                aid_j,
                cid_j,
                *compiler.synthesize_candidate(
                    task_description=st_j["arena"].task_description,
                    phase0_sheet=st_j["phase0_sheet"],
                    parent_code=st_j["best_code"],
                    parent_eval_summary=st_j["best_eval"]["trace_text"],
                    filmstrip_b64=st_j["best_filmstrip_b64"],
                    failed_notes=st_j["history_notes"],
                    temperature=temp_j,
                ),
            )

        with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
            compiled_results = list(pool.map(_compile_job, jobs))

        # Group compiled candidates by arena and evaluate in genuine MuJoCo physics on the main OpenGL thread
        by_arena: Dict[str, List[Any]] = {aid: [] for aid in active_aids}
        for res in compiled_results:
            by_arena[res[0]].append(res[1:])

        for aid in active_aids:
            st = tasks_state[aid]
            a_dir = st["dir"]
            parent_key = (st["best_eval"]["success_rate_pct"], st["best_eval"]["mean_progress_score"])
            gen_best_cand = None

            for cid, code_str, notes_or_err, meta in by_arena[aid]:
                if code_str is None:
                    print(f"  [Gen {gen} {aid} c{cid}] LLM compile failed: {notes_or_err}", flush=True)
                    st["history_notes"].append(f"Gen {gen}.c{cid}: compile failed ({notes_or_err[:90]})")
                    continue

                ok, guard_msg, fn_c = DexASTNonPrivilegedGuard.verify_and_load(code_str, st["sample_obs"])
                if not ok or fn_c is None:
                    print(f"  [Gen {gen} {aid} c{cid}] AST/Contract rejected: {guard_msg}", flush=True)
                    st["history_notes"].append(f"Gen {gen}.c{cid}: AST rejected ({guard_msg[:100]})")
                    continue

                ev_c = evaluate_controller_on_arena(st["arena"], fn_c, seeds=TRAIN_SEEDS, record_video_seed=0)
                cand_key = (ev_c["success_rate_pct"], ev_c["mean_progress_score"])
                print(
                    f"  [Gen {gen} {aid:26s} c{cid}] succ={ev_c['success_rate_pct']:5.1f}% "
                    f"prog={ev_c['mean_progress_score']:.3f} cam_off={ev_c['mean_camera_off_pct']:.1f}% "
                    f"guard={guard_msg} llm={meta['wall_s']}s",
                    flush=True,
                )
                first_line = (notes_or_err.splitlines()[0] if notes_or_err else "")[:110]
                st["history_notes"].append(
                    f"Gen {gen}.c{cid}: succ={ev_c['success_rate_pct']}%, prog={ev_c['mean_progress_score']:.3f} | {ev_c['per_episode'][0]} | {first_line}"
                )

                open(os.path.join(a_dir, f"gen{gen}_c{cid}_controller.py"), "w", encoding="utf-8").write(code_str)
                open(os.path.join(a_dir, f"gen{gen}_c{cid}_notes.md"), "w", encoding="utf-8").write(notes_or_err)

                if gen_best_cand is None or cand_key > gen_best_cand["key"]:
                    gen_best_cand = {
                        "cid": cid,
                        "key": cand_key,
                        "code": code_str,
                        "fn": fn_c,
                        "eval": ev_c,
                        "notes": notes_or_err,
                    }

            promoted = False
            if gen_best_cand is not None and gen_best_cand["key"] > parent_key:
                promoted = True
                diff_txt = unified_code_diff(
                    st["best_code"],
                    gen_best_cand["code"],
                    from_label=f"gen{st['best_gen']}.py",
                    to_label=f"gen{gen}_c{gen_best_cand['cid']}.py",
                )
                open(os.path.join(a_dir, f"diff_gen{st['best_gen']}_to_gen{gen}.diff"), "w", encoding="utf-8").write(diff_txt)
                strip_bytes, strip_b64 = make_filmstrip_png_b64(gen_best_cand["eval"]["filmstrip_frames"])
                open(os.path.join(a_dir, f"gen{gen}_best_filmstrip.png"), "wb").write(strip_bytes)
                open(os.path.join(a_dir, "best_evolved_controller.py"), "w", encoding="utf-8").write(gen_best_cand["code"])
                _save_mp4(os.path.join(a_dir, f"gen{gen}_best_raw_rollout.mp4"), gen_best_cand["eval"]["raw_video_frames"], fps=30)

                st["best_gen"] = gen
                st["best_code"] = gen_best_cand["code"]
                st["best_fn"] = gen_best_cand["fn"]
                st["best_eval"] = gen_best_cand["eval"]
                st["best_filmstrip_b64"] = strip_b64
                print(
                    f"  >>> PROMOTED {aid} -> Gen {gen} (c{gen_best_cand['cid']}): "
                    f"succ={st['best_eval']['success_rate_pct']:.1f}%, prog={st['best_eval']['mean_progress_score']:.3f}",
                    flush=True,
                )
            elif gen_best_cand is not None:
                # Save latest filmstrip feedback even when not promoted if parent was Gen 0 so compiler sees active motion if needed
                print(
                    f"  --- RETAINED {aid} @ Gen {st['best_gen']} "
                    f"(bestsucc={st['best_eval']['success_rate_pct']:.1f}%, prog={st['best_eval']['mean_progress_score']:.3f})",
                    flush=True,
                )

            st["generations_log"].append(
                {
                    "generation": gen,
                    "promoted": promoted,
                    "active_best_gen": st["best_gen"],
                    "train_success_rate_pct": st["best_eval"]["success_rate_pct"],
                    "train_mean_progress": st["best_eval"]["mean_progress_score"],
                    "train_per_episode": st["best_eval"]["per_episode"],
                }
            )

    # Final Frozen Held-Out Unseen Evaluation (`seeds 100..104`) — Gen-0 Blank vs Frozen Evolved
    print("\n=== [FINAL HELD-OUT UNSEEN TEST] 4 Arenas x 5 Unseen Seeds = 20 Real-Physics Rollouts ===", flush=True)
    master_summary: Dict[str, Any] = {
        "benchmark": "WorldShell-HL Zero-Hint Autonomous Dexterous ShadowHand Virtuoso Suite",
        "hardware": "Apple M5 (macOS MUJOCO_GL=cgl, 0 GPU, genuine MuJoCo 3.2 rigid-body contact physics)",
        "model": args.model,
        "generations": args.generations,
        "candidates_per_gen": args.candidates_per_gen,
        "train_seeds": TRAIN_SEEDS,
        "unseen_test_seeds": UNSEEN_TEST_SEEDS,
        "llm_usage": {
            "compile_calls": compiler.total_calls,
            "prompt_tokens": compiler.total_prompt_tokens,
            "completion_tokens": compiler.total_completion_tokens,
        },
        "arenas": {},
    }

    total_gen0_succ = 0
    total_evol_succ = 0
    total_eps = 0

    for aid in arena_ids:
        st = tasks_state[aid]
        a_dir = st["dir"]
        arena = st["arena"]
        _, _, fn0 = DexASTNonPrivilegedGuard.verify_and_load(gen0_code, st["sample_obs"])

        ev_test_gen0 = evaluate_controller_on_arena(arena, fn0, seeds=UNSEEN_TEST_SEEDS, record_video_seed=100)
        ev_test_evol = evaluate_controller_on_arena(arena, st["best_fn"], seeds=UNSEEN_TEST_SEEDS, record_video_seed=100)

        _save_mp4(os.path.join(a_dir, "unseen_test_gen0_s100_raw.mp4"), ev_test_gen0["raw_video_frames"], fps=30)
        _save_mp4(os.path.join(a_dir, "unseen_test_evolved_s100_raw.mp4"), ev_test_evol["raw_video_frames"], fps=30)
        strip_bytes, _ = make_filmstrip_png_b64(ev_test_evol["filmstrip_frames"])
        open(os.path.join(a_dir, "unseen_test_evolved_s100_filmstrip.png"), "wb").write(strip_bytes)

        total_gen0_succ += ev_test_gen0["successes"]
        total_evol_succ += ev_test_evol["successes"]
        total_eps += ev_test_evol["episodes"]

        print(
            f"[UNSEEN 5-SEED] {aid:28s} | Gen-0: {ev_test_gen0['successes']}/5 ({ev_test_gen0['success_rate_pct']:5.1f}%, prog={ev_test_gen0['mean_progress_score']:.3f}) "
            f"-> Evolved (Gen {st['best_gen']}): {ev_test_evol['successes']}/5 ({ev_test_evol['success_rate_pct']:5.1f}%, prog={ev_test_evol['mean_progress_score']:.3f}, cam_off={ev_test_evol['mean_camera_off_pct']:.1f}%)",
            flush=True,
        )

        master_summary["arenas"][aid] = {
            "best_promoted_generation": st["best_gen"],
            "generations_log": st["generations_log"],
            "unseen_5seed_gen0": {
                "successes": ev_test_gen0["successes"],
                "episodes": ev_test_gen0["episodes"],
                "success_rate_pct": ev_test_gen0["success_rate_pct"],
                "mean_progress_score": ev_test_gen0["mean_progress_score"],
                "per_episode": ev_test_gen0["per_episode"],
            },
            "unseen_5seed_evolved": {
                "successes": ev_test_evol["successes"],
                "episodes": ev_test_evol["episodes"],
                "success_rate_pct": ev_test_evol["success_rate_pct"],
                "mean_progress_score": ev_test_evol["mean_progress_score"],
                "mean_camera_off_pct": ev_test_evol["mean_camera_off_pct"],
                "per_episode": ev_test_evol["per_episode"],
            },
        }

    master_summary["overall_unseen_20ep"] = {
        "total_episodes": total_eps,
        "gen0_successes": total_gen0_succ,
        "gen0_success_rate_pct": round(100.0 * total_gen0_succ / max(1, total_eps), 2),
        "evolved_successes": total_evol_succ,
        "evolved_success_rate_pct": round(100.0 * total_evol_succ / max(1, total_eps), 2),
        "wall_minutes": round((time.time() - t_global) / 60.0, 2),
    }

    out_json = os.path.join(args.out_dir, "dex_virtuoso_master_results.json")
    open(out_json, "w", encoding="utf-8").write(json.dumps(master_summary, indent=2))
    print(f"\n=== COMPLETE ({master_summary['overall_unseen_20ep']['wall_minutes']} min) -> {out_json} ===", flush=True)
    print(json.dumps(master_summary["overall_unseen_20ep"], indent=2), flush=True)


if __name__ == "__main__":
    main()
