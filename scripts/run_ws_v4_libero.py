#!/usr/bin/env python3
"""run_ws_v4_libero.py - Parallel 4-worker WorldShell v4.1 evaluator for LIBERO-Long (`libero_10`).

Protocol: All 10 official `libero_10` long-horizon tasks x 20 predefined official initial states
(`init_states[0..19]`) = 200 episodes. Strictly non-privileged, 100% local Qwen4-35B-A3B-FP8 ($0.00 cost).
"""
import argparse
import concurrent.futures
import json
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import imageio
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLBACKEND", "Agg")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import worldshell  # noqa: E402,F401



def _eval_one_task(args_tuple: Tuple[str, int, int, str, str, str]) -> List[Dict[str, Any]]:
    suite_key, task_id, n_eps, out_jsonl, video_dir, vllm_url = args_tuple
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("MPLBACKEND", "Agg")

    import libero.libero.benchmark as bm
    from libero.libero.envs import OffScreenRenderEnv
    from hal_robosuite import RobosuiteHAL
    from worldshell_v4_universal_agent import WorldShellV4UniversalAgent

    suite = bm.get_benchmark_dict()[suite_key]()
    task = suite.get_task(task_id)
    init_states = suite.get_task_init_states(task_id)
    bddl_path = os.path.join(bm.get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=512,
        camera_widths=512,
        camera_depths=True,
    )
    agent = WorldShellV4UniversalAgent(
        vllm_base_url=vllm_url,
        conf_threshold=0.72,
        max_sparse_calls=5,
        max_cli_turns=24,
    )

    results = []
    os.makedirs(video_dir, exist_ok=True)
    for ep in range(min(n_eps, len(init_states))):
        try:
            env.seed(ep)
            env.reset()
            obs = env.set_init_state(init_states[ep])
            # Settle 8 no-op steps per standard LIBERO eval protocol
            for _ in range(8):
                obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
            rec = ep < 2
            hal = RobosuiteHAL(
                env,
                suite_name=suite_key,
                camera_name="agentview",
                max_steps=520 if suite_key != "libero_10" else 750,
                flip_vertical=True,
                record_frames=rec,
                record_stride=5,
            )
            hal.bind_initial_obs(obs)
            telem = agent.run_episode(
                hal,
                task_instruction=task.language,
                early_stop_fn=hal.check_success,
            )
            succ = bool(hal.check_success())
            telem.update(
                {
                    "task_id": task_id,
                    "task_name": task.name,
                    "episode_idx": ep,
                    "success": succ,
                    "error": "",
                }
            )
            if rec and hal.recorded_rgb:
                vpath = os.path.join(video_dir, f"{suite_key}_t{task_id:02d}_ep{ep:02d}_{'ok' if succ else 'fail'}.mp4")
                imageio.mimsave(vpath, hal.recorded_rgb, fps=15)
        except Exception as exc:
            telem = {
                "suite": suite_key,
                "task_id": task_id,
                "task_name": task.name,
                "task": task.language,
                "episode_idx": ep,
                "success": False,
                "vlm_cost_usd": 0.0,
                "error": repr(exc),
            }
        with open(out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(telem) + "\n")
        results.append(telem)
        print(
            f"[{suite_key.upper()}] T{task_id:02d} ep{ep:02d}/{n_eps} succ={telem['success']} "
            f"steps={telem.get('control_steps', 0)} q4={telem.get('local_qwen4_vision_calls', 0)} "
            f"patches={telem.get('cli_patches_applied', 0)} err={telem.get('error', '')[:40]}",
            flush=True,
        )
    env.close()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", type=str, default="libero_10", choices=["libero_10", "libero_spatial", "libero_object", "libero_goal"])
    ap.add_argument("--n_eps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out_jsonl", type=str, default="results/worldshell_v4_libero10.jsonl")
    ap.add_argument("--video_dir", type=str, default="results/worldshell_v4_libero10_videos")
    ap.add_argument("--vllm_url", type=str, default="http://127.0.0.1:8001/v1")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)
    if os.path.exists(args.out_jsonl):
        os.remove(args.out_jsonl)

    t0 = time.time()
    jobs = [(args.suite, tid, args.n_eps, args.out_jsonl, args.video_dir, args.vllm_url) for tid in range(10)]
    all_rows = []
    ctx = __import__("multiprocessing").get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for res_list in ex.map(_eval_one_task, jobs):
            all_rows.extend(res_list)

    succ_n = sum(1 for r in all_rows if r.get("success"))
    print(
        f"{args.suite.upper()}_DONE total={len(all_rows)} success={succ_n}/{len(all_rows)} "
        f"({100.0*succ_n/max(1,len(all_rows)):.2f}%) wall_m={(time.time()-t0)/60:.1f} WS_LIBERO_RC=0",
        flush=True,
    )


if __name__ == "__main__":
    main()
