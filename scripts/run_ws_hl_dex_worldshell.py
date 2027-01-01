#!/usr/bin/env python3
"""run_ws_hl_dex_worldshell.py - True 3-Layer `WorldShell-HL` (Self-Growing Dex-CLI Shell + World-DOM + TRAP) Runner.

Runs head-to-head on the exact same 4 Real-Physics MuJoCo 3.2 `ShadowHand` Virtuoso Arenas and identical
train (`[0,1,2,3]`) / unseen test (`[100,101,102,103,104]`) seeds as the Pure-HL monolithic baseline:
  - Starts from the 15-line blank `hold --duration=3.00` Gen-0 CLI seed (ZERO task-specific upfront code).
  - Enforces modular `CLI_VERBS` + `.wsh` multi-step CLI scripts via `DexShellASTGuard` (ZERO monolithic functions).
  - Catalogs all self-grown CLI verbs across tasks into `dex_grown_cli_ontology.json`.
  - Records raw uncut `mj.Renderer` `.mp4` rollouts, CLI execution transcripts, diffs, and comparison JSON.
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
from worldshell.hl.dex_hl_compiler import make_filmstrip_png_b64, unified_code_diff
from worldshell.hl.dex_worldshell import (
    DexShellASTGuard,
    DexWorldShellCompiler,
    evaluate_worldshell_on_arena,
    extract_cli_ontology_entries,
)


TRAIN_SEEDS = [0, 1, 2, 3]
UNSEEN_TEST_SEEDS = [100, 101, 102, 103, 104]


def _save_mp4(path: str, frames: List[np.ndarray], fps: int = 30) -> None:
    if frames:
        iio.imwrite(path, np.stack(frames, axis=0), fps=fps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=6)
    ap.add_argument("--candidates_per_gen", type=int, default=2)
    ap.add_argument("--model", type=str, default="gpt-6.3-astra")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--arenas", type=str, default="all")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    key_json = os.environ.get(
        "WORLDSHELL_KEY_JSON",
        "/Users/yuhaoxin/.gemini/antigravity/brain/38a8a261-1a67-4dae-ae83-b5c52c3327b9/scratch/.astra_keys.json",
    )
    gen0_code = open(os.path.join(REPO_ROOT, "worldshell/hl/dex_worldshell_seed_gen0.py"), "r", encoding="utf-8").read()

    arena_ids = (
        list(ARENA_REGISTRY.keys())
        if args.arenas == "all"
        else [x.strip() for x in args.arenas.split(",") if x.strip() in ARENA_REGISTRY]
    )

    t_global = time.time()
    compiler = DexWorldShellCompiler(key_json_path=key_json, model=args.model)
    shared_ontology: List[Dict[str, Any]] = [
        {"verb": "hold", "origin_arena": "seed_gen0", "generation": 0, "flags": ["--duration"], "doc": "Hold measured posture"},
        {"verb": "vis2cli", "origin_arena": "builtin", "generation": 0, "flags": ["--tag"], "doc": "Sparse 1-frame RGB-D World-DOM refresh"},
    ]

    tasks_state: Dict[str, Dict[str, Any]] = {}
    for aid in arena_ids:
        a_dir = os.path.join(args.out_dir, aid)
        os.makedirs(a_dir, exist_ok=True)
        arena_cls = ARENA_REGISTRY[aid]
        print(f"[WORLDSHELL PHASE-0] Probing robot body kinematics for `{aid}`...", flush=True)
        phase0_sheet = run_phase0_body_probe(arena_cls)
        open(os.path.join(a_dir, "phase0_body_probe.md"), "w", encoding="utf-8").write(phase0_sheet)

        arena = arena_cls()
        sample_obs = arena.reset(seed=0)
        ok, msg, rt0 = DexShellASTGuard.verify_and_load(gen0_code, sample_obs, require_modular=False)
        if not ok or rt0 is None:
            raise RuntimeError(f"Gen-0 WorldShell verification failed on {aid}: {msg}")

        ev0 = evaluate_worldshell_on_arena(arena, rt0, seeds=TRAIN_SEEDS, record_video_seed=0)
        strip_bytes, strip_b64 = make_filmstrip_png_b64(ev0["filmstrip_frames"])
        open(os.path.join(a_dir, "gen0_filmstrip.png"), "wb").write(strip_bytes)
        open(os.path.join(a_dir, "gen0_worldshell.py"), "w", encoding="utf-8").write(gen0_code)
        open(os.path.join(a_dir, "best_worldshell_module.py"), "w", encoding="utf-8").write(gen0_code)
        _save_mp4(os.path.join(a_dir, "gen0_raw_rollout.mp4"), ev0["raw_video_frames"], fps=30)

        print(
            f"[WS-GEN 0] {aid:28s} | succ={ev0['success_rate_pct']:5.1f}% "
            f"prog={ev0['mean_progress_score']:.3f} cam_off={ev0['mean_camera_off_pct']:.1f}%",
            flush=True,
        )
        tasks_state[aid] = {
            "arena": arena,
            "sample_obs": sample_obs,
            "dir": a_dir,
            "phase0_sheet": phase0_sheet,
            "best_gen": 0,
            "best_code": gen0_code,
            "best_rt": rt0,
            "best_eval": ev0,
            "best_filmstrip_b64": strip_b64,
            "history_notes": [
                f"Gen 0 (`hold --duration=3.00`): succ={ev0['success_rate_pct']}%, prog={ev0['mean_progress_score']:.3f}"
            ],
            "generations_log": [
                {
                    "generation": 0,
                    "promoted": True,
                    "grown_verbs": ["hold"],
                    "train_success_rate_pct": ev0["success_rate_pct"],
                    "train_mean_progress": ev0["mean_progress_score"],
                    "train_per_episode": ev0["per_episode"],
                }
            ],
        }

    for gen in range(1, args.generations + 1):
        active_aids = [
            aid for aid in arena_ids
            if tasks_state[aid]["best_eval"]["success_rate_pct"] < 100.0
        ]
        if not active_aids:
            print(f"\n=== [EARLY STOP] All {len(arena_ids)} arenas reached 100.0% training success before Gen {gen}! ===", flush=True)
            break
        skipped_aids = [aid for aid in arena_ids if aid not in active_aids]
        skip_note = f" | frozen@100%: {skipped_aids}" if skipped_aids else ""
        print(
            f"\n=== [WORLDSHELL-HL CLI EVOLUTION] Generation {gen}/{args.generations} "
            f"({len(active_aids)} active arenas x {args.candidates_per_gen} candidates{skip_note}) ===",
            flush=True,
        )
        ont_lines = [
            f"- `{e['verb']} {' '.join(e['flags'])}` ({e['origin_arena']} g{e['generation']}): {e['doc']}"
            for e in shared_ontology[-18:]
        ]
        ont_summary = "\n".join(ont_lines)

        jobs: List[Tuple[str, int, bool]] = []
        for aid in active_aids:
            for cid in range(args.candidates_per_gen):
                jobs.append((aid, cid, cid % 2 == 1))

        def _compile_job(job: Tuple[str, int, bool]):
            aid_j, cid_j, exp_j = job
            st_j = tasks_state[aid_j]
            return (
                aid_j,
                cid_j,
                *compiler.synthesize_shell_candidate(
                    task_description=st_j["arena"].task_description,
                    phase0_sheet=st_j["phase0_sheet"],
                    ontology_summary=ont_summary,
                    parent_code=st_j["best_code"],
                    parent_eval_summary=st_j["best_eval"]["trace_text"],
                    filmstrip_b64=st_j["best_filmstrip_b64"],
                    failed_notes=st_j["history_notes"],
                    exploratory=exp_j,
                ),
            )

        with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
            compiled = list(pool.map(_compile_job, jobs))

        by_arena: Dict[str, List[Any]] = {aid: [] for aid in active_aids}
        for res in compiled:
            by_arena[res[0]].append(res[1:])

        for aid in active_aids:
            st = tasks_state[aid]
            a_dir = st["dir"]
            parent_key = (st["best_eval"]["success_rate_pct"], st["best_eval"]["mean_progress_score"])
            gen_best = None

            for cid, code_str, notes_or_err, meta in by_arena[aid]:
                if code_str is None:
                    print(f"  [WS Gen {gen} {aid} c{cid}] LLM compile failed: {notes_or_err}", flush=True)
                    st["history_notes"].append(f"Gen {gen}.c{cid}: compile failed ({notes_or_err[:90]})")
                    continue

                ok, guard_msg, rt_c = DexShellASTGuard.verify_and_load(code_str, st["sample_obs"], require_modular=True)
                if not ok or rt_c is None:
                    print(f"  [WS Gen {gen} {aid} c{cid}] Shell Guard rejected: {guard_msg}", flush=True)
                    st["history_notes"].append(f"Gen {gen}.c{cid}: Shell Guard rejected ({guard_msg[:110]})")
                    continue

                ev_c = evaluate_worldshell_on_arena(st["arena"], rt_c, seeds=TRAIN_SEEDS, record_video_seed=0)
                cand_key = (ev_c["success_rate_pct"], ev_c["mean_progress_score"])
                verbs_list = list(rt_c.cli_verbs.keys())
                print(
                    f"  [WS Gen {gen} {aid:26s} c{cid}] succ={ev_c['success_rate_pct']:5.1f}% "
                    f"prog={ev_c['mean_progress_score']:.3f} cam_off={ev_c['mean_camera_off_pct']:.1f}% "
                    f"verbs={verbs_list} ({guard_msg}) llm={meta['wall_s']}s",
                    flush=True,
                )
                worst_ep = min(ev_c["per_episode"], key=lambda r: (1.0 if r["success"] else 0.0) + float(r["progress_score"]))
                st["history_notes"].append(
                    f"Gen {gen}.c{cid} (verbs={verbs_list}): succ={ev_c['success_rate_pct']}%, prog={ev_c['mean_progress_score']:.3f} | worst_ep={worst_ep}"
                )

                open(os.path.join(a_dir, f"gen{gen}_c{cid}_worldshell.py"), "w", encoding="utf-8").write(code_str)
                open(os.path.join(a_dir, f"gen{gen}_c{cid}_notes.md"), "w", encoding="utf-8").write(notes_or_err)
                open(os.path.join(a_dir, f"gen{gen}_c{cid}_transcript.log"), "w", encoding="utf-8").write(ev_c["trace_text"])

                if gen_best is None or cand_key > gen_best["key"]:
                    gen_best = {
                        "cid": cid,
                        "key": cand_key,
                        "code": code_str,
                        "rt": rt_c,
                        "eval": ev_c,
                        "verbs": verbs_list,
                    }

            promoted = False
            if gen_best is not None and gen_best["key"] > parent_key:
                promoted = True
                diff_txt = unified_code_diff(
                    st["best_code"],
                    gen_best["code"],
                    from_label=f"ws_gen{st['best_gen']}.py",
                    to_label=f"ws_gen{gen}_c{gen_best['cid']}.py",
                )
                open(os.path.join(a_dir, f"diff_gen{st['best_gen']}_to_gen{gen}.diff"), "w", encoding="utf-8").write(diff_txt)
                strip_bytes, strip_b64 = make_filmstrip_png_b64(gen_best["eval"]["filmstrip_frames"])
                open(os.path.join(a_dir, f"gen{gen}_best_filmstrip.png"), "wb").write(strip_bytes)
                open(os.path.join(a_dir, "best_worldshell_module.py"), "w", encoding="utf-8").write(gen_best["code"])
                open(os.path.join(a_dir, "best_cli_transcript.log"), "w", encoding="utf-8").write(gen_best["eval"]["trace_text"])
                _save_mp4(os.path.join(a_dir, f"gen{gen}_best_raw_rollout.mp4"), gen_best["eval"]["raw_video_frames"], fps=30)

                new_ont = extract_cli_ontology_entries(gen_best["rt"], aid, gen)
                shared_ontology.extend(new_ont)
                open(os.path.join(args.out_dir, "dex_grown_cli_ontology.json"), "w", encoding="utf-8").write(
                    json.dumps(shared_ontology, indent=2)
                )

                st["best_gen"] = gen
                st["best_code"] = gen_best["code"]
                st["best_rt"] = gen_best["rt"]
                st["best_eval"] = gen_best["eval"]
                st["best_filmstrip_b64"] = strip_b64
                print(
                    f"  >>> PROMOTED {aid} -> WS-Gen {gen} (c{gen_best['cid']}): "
                    f"succ={st['best_eval']['success_rate_pct']:.1f}%, prog={st['best_eval']['mean_progress_score']:.3f}, "
                    f"grown_verbs={gen_best['verbs']}",
                    flush=True,
                )
            else:
                print(
                    f"  --- RETAINED {aid} @ WS-Gen {st['best_gen']} "
                    f"(succ={st['best_eval']['success_rate_pct']:.1f}%, prog={st['best_eval']['mean_progress_score']:.3f})",
                    flush=True,
                )

            st["generations_log"].append(
                {
                    "generation": gen,
                    "promoted": promoted,
                    "active_best_gen": st["best_gen"],
                    "grown_verbs": list(st["best_rt"].cli_verbs.keys()),
                    "train_success_rate_pct": st["best_eval"]["success_rate_pct"],
                    "train_mean_progress": st["best_eval"]["mean_progress_score"],
                    "train_per_episode": st["best_eval"]["per_episode"],
                }
            )

    print("\n=== [FINAL HELD-OUT UNSEEN TEST: WORLDSHELL-HL] 4 Arenas x 5 Unseen Seeds = 20 Real-Physics Rollouts ===", flush=True)
    master: Dict[str, Any] = {
        "architecture": "WorldShell-HL 3-Layer Self-Growing Dex-CLI Shell + World-DOM + TRAP Interrupts",
        "hardware": "Apple M5 (macOS MUJOCO_GL=cgl, 0 GPU, genuine MuJoCo 3.2 rigid-body contact physics)",
        "model": args.model,
        "generations": args.generations,
        "candidates_per_gen": args.candidates_per_gen,
        "train_seeds": TRAIN_SEEDS,
        "unseen_test_seeds": UNSEEN_TEST_SEEDS,
        "self_grown_cli_ontology_count": len(shared_ontology),
        "llm_usage": {
            "compile_calls": compiler.total_calls,
            "prompt_tokens": compiler.total_prompt_tokens,
            "completion_tokens": compiler.total_completion_tokens,
        },
        "arenas": {},
    }

    total_gen0_succ = 0
    total_ws_succ = 0
    total_eps = 0

    for aid in arena_ids:
        st = tasks_state[aid]
        a_dir = st["dir"]
        arena = st["arena"]
        _, _, rt0 = DexShellASTGuard.verify_and_load(gen0_code, st["sample_obs"], require_modular=False)

        ev_g0 = evaluate_worldshell_on_arena(arena, rt0, seeds=UNSEEN_TEST_SEEDS, record_video_seed=100)
        ev_ws = evaluate_worldshell_on_arena(arena, st["best_rt"], seeds=UNSEEN_TEST_SEEDS, record_video_seed=100)

        _save_mp4(os.path.join(a_dir, "unseen_test_worldshell_s100_raw.mp4"), ev_ws["raw_video_frames"], fps=30)
        strip_bytes, _ = make_filmstrip_png_b64(ev_ws["filmstrip_frames"])
        open(os.path.join(a_dir, "unseen_test_worldshell_s100_filmstrip.png"), "wb").write(strip_bytes)
        open(os.path.join(a_dir, "unseen_test_worldshell_transcript.log"), "w", encoding="utf-8").write(ev_ws["trace_text"])

        total_gen0_succ += ev_g0["successes"]
        total_ws_succ += ev_ws["successes"]
        total_eps += ev_ws["episodes"]

        verbs_final = list(st["best_rt"].cli_verbs.keys())
        print(
            f"[WS UNSEEN 5-SEED] {aid:28s} | Gen-0: {ev_g0['successes']}/5 ({ev_g0['success_rate_pct']:5.1f}%) "
            f"-> WorldShell-HL (Gen {st['best_gen']}, verbs={verbs_final}): "
            f"{ev_ws['successes']}/5 ({ev_ws['success_rate_pct']:5.1f}%, prog={ev_ws['mean_progress_score']:.3f}, cam_off={ev_ws['mean_camera_off_pct']:.1f}%)",
            flush=True,
        )

        master["arenas"][aid] = {
            "best_promoted_generation": st["best_gen"],
            "grown_cli_verbs": verbs_final,
            "generations_log": st["generations_log"],
            "unseen_5seed_gen0": {
                "successes": ev_g0["successes"],
                "episodes": ev_g0["episodes"],
                "success_rate_pct": ev_g0["success_rate_pct"],
                "mean_progress_score": ev_g0["mean_progress_score"],
            },
            "unseen_5seed_worldshell_hl": {
                "successes": ev_ws["successes"],
                "episodes": ev_ws["episodes"],
                "success_rate_pct": ev_ws["success_rate_pct"],
                "mean_progress_score": ev_ws["mean_progress_score"],
                "mean_camera_off_pct": ev_ws["mean_camera_off_pct"],
                "per_episode": ev_ws["per_episode"],
            },
        }

    master["overall_unseen_20ep"] = {
        "total_episodes": total_eps,
        "gen0_successes": total_gen0_succ,
        "gen0_success_rate_pct": round(100.0 * total_gen0_succ / max(1, total_eps), 2),
        "worldshell_hl_successes": total_ws_succ,
        "worldshell_hl_success_rate_pct": round(100.0 * total_ws_succ / max(1, total_eps), 2),
        "wall_minutes": round((time.time() - t_global) / 60.0, 2),
    }

    out_json = os.path.join(args.out_dir, "dex_worldshell_hl_master_results.json")
    open(out_json, "w", encoding="utf-8").write(json.dumps(master, indent=2))
    print(f"\n=== WORLDSHELL-HL COMPLETE ({master['overall_unseen_20ep']['wall_minutes']} min) -> {out_json} ===", flush=True)
    print(json.dumps(master["overall_unseen_20ep"], indent=2), flush=True)


if __name__ == "__main__":
    main()
