#!/usr/bin/env python3
"""run_ws_v4_calvin.py - Parallel 4-worker WorldShell v4.1 evaluator for CALVIN (`LH-MTLC` 5-subtask chains).

Protocol: 100 official deterministic 5-subtask sequences (`load_calvin_official_sequences(100)`) on `calvin_scene_D`,
up to 500 consecutive language subtasks (360 steps max per subtask, continuous scene state without reset between subtasks).
Reports official CALVIN 1/5, 2/5, 3/5, 4/5, 5/5 success rates & Avg. Len. (0.00-5.00), at $0.00 external API cost!
"""
import argparse
import concurrent.futures
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import imageio
import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import worldshell  # noqa: E402,F401



def _apply_initial_condition(env: Any, init_cond: Dict[str, Any]) -> Dict[str, Any]:
    """Reset CALVIN PlayTableSimEnv bit-identically to official evaluation `get_env_state_for_initial_condition`."""
    import contextlib
    import math
    import pyhash

    @contextlib.contextmanager
    def _temp_seed(seed):
        st = np.random.get_state()
        np.random.seed(seed)
        try:
            yield
        finally:
            np.random.set_state(st)

    robot_obs = np.array(
        [
            0.02586889, -0.2313129, 0.5712808,
            3.09045411, -0.02908596, 1.50013585,
            0.07999963,
            -1.21779124, 1.03987629, 2.11978254, -2.34205014, -0.87015899, 1.64119093, 0.55344928,
            1.0,
        ],
        dtype=np.float64,
    )
    pi = math.pi
    block_rot_z_range = (pi / 2 - pi / 8, pi / 2 + pi / 8)
    block_slider_left = np.array([-2.40851662e-01, 9.24044687e-02, 4.60990009e-01])
    block_slider_right = np.array([7.03416330e-02, 9.24044687e-02, 4.60990009e-01])
    block_table = [
        np.array([5.00000896e-02, -1.20000177e-01, 4.59990009e-01]),
        np.array([2.29995412e-01, -1.19995140e-01, 4.59990010e-01]),
    ]
    seed = pyhash.fnv1_32()(str(init_cond.values()))
    with _temp_seed(seed):
        np.random.shuffle(block_table)
        scene_obs = np.zeros(24, dtype=np.float64)
        if init_cond.get("slider") == "left":
            scene_obs[0] = 0.28
        if init_cond.get("drawer") == "open":
            scene_obs[1] = 0.22
        if init_cond.get("lightbulb") == 1:
            scene_obs[3] = 0.088
        scene_obs[4] = init_cond.get("lightbulb", 0)
        scene_obs[5] = init_cond.get("led", 0)
        if init_cond.get("red_block") == "slider_right":
            scene_obs[6:9] = block_slider_right
        elif init_cond.get("red_block") == "slider_left":
            scene_obs[6:9] = block_slider_left
        else:
            scene_obs[6:9] = block_table[0]
        scene_obs[11] = np.random.uniform(*block_rot_z_range)
        if init_cond.get("blue_block") == "slider_right":
            scene_obs[12:15] = block_slider_right
        elif init_cond.get("blue_block") == "slider_left":
            scene_obs[12:15] = block_slider_left
        elif init_cond.get("red_block") == "table":
            scene_obs[12:15] = block_table[1]
        else:
            scene_obs[12:15] = block_table[0]
        scene_obs[17] = np.random.uniform(*block_rot_z_range)
        if init_cond.get("pink_block") == "slider_right":
            scene_obs[18:21] = block_slider_right
        elif init_cond.get("pink_block") == "slider_left":
            scene_obs[18:21] = block_slider_left
        else:
            scene_obs[18:21] = block_table[1]
        scene_obs[23] = np.random.uniform(*block_rot_z_range)
    return env.reset(robot_obs=robot_obs, scene_obs=scene_obs)


def _eval_chain_shard(args_tuple: Tuple[int, List[int], int, str, str, str]) -> List[Dict[str, Any]]:
    shard_id, chain_indices, total_chains, out_jsonl, video_dir, vllm_url = args_tuple
    os.environ.setdefault("MPLBACKEND", "Agg")

    from hal_calvin import CalvinHAL, load_calvin_official_sequences, make_calvin_env
    from worldshell_v4_universal_agent import WorldShellV4UniversalAgent

    seqs = load_calvin_official_sequences(total_chains)
    env, task_oracle, val_ann = make_calvin_env()
    agent = WorldShellV4UniversalAgent(
        vllm_base_url=vllm_url,
        conf_threshold=0.72,
        max_sparse_calls=4,
        max_cli_turns=16,
    )
    os.makedirs(video_dir, exist_ok=True)
    rows = []

    for cidx in chain_indices:
        init_cond, eval_seq = seqs[cidx]
        rec = cidx < 4
        try:
            obs = _apply_initial_condition(env, init_cond)
            hal = CalvinHAL(env, max_steps=360, record_frames=rec, record_stride=5)
            completed = 0
            subtask_logs = []
            tot_q4 = 0
            tot_patches = 0
            tot_steps = 0
            pure_pcts = []
            ttfts = []

            for sub_i, subtask_name in enumerate(eval_seq):
                lang_list = val_ann.get(subtask_name) or [subtask_name.replace("_", " ")]
                lang_goal = lang_list[0]
                start_info = env.get_info()
                hal.bind_obs(hal._last_obs if sub_i > 0 else obs, reset_step_budget=True)

                def _check_subtask_done() -> bool:
                    cur_info = env.get_info()
                    done_set = task_oracle.get_task_info_for_set(start_info, cur_info, {subtask_name})
                    return len(done_set) > 0

                telem = agent.run_episode(
                    hal,
                    task_instruction=lang_goal,
                    early_stop_fn=_check_subtask_done,
                )
                sub_ok = _check_subtask_done()
                tot_q4 += int(telem.get("local_qwen4_vision_calls", 0))
                tot_patches += int(telem.get("cli_patches_applied", 0))
                tot_steps += int(telem.get("control_steps", 0))
                pure_pcts.append(float(telem.get("pure_text_step_pct", 100.0)))
                ttfts.append(float(telem.get("mean_ttft_ms", 0.0)))
                subtask_logs.append(
                    {
                        "sub_idx": sub_i,
                        "task_key": subtask_name,
                        "instruction": lang_goal,
                        "success": sub_ok,
                        "steps": telem.get("control_steps", 0),
                        "q4_calls": telem.get("local_qwen4_vision_calls", 0),
                    }
                )
                if sub_ok:
                    completed += 1
                else:
                    break

            if rec and hal.recorded_rgb:
                vpath = os.path.join(video_dir, f"calvin_chain{cidx:03d}_len{completed}.mp4")
                imageio.mimsave(vpath, hal.recorded_rgb, fps=15)

            row = {
                "suite": "calvin_lh_mtlc",
                "chain_idx": cidx,
                "eval_sequence": list(eval_seq),
                "completed_len": completed,
                "subtasks": subtask_logs,
                "local_qwen4_vision_calls": tot_q4,
                "cli_patches_applied": tot_patches,
                "control_steps": tot_steps,
                "pure_text_step_pct": round(float(np.mean(pure_pcts)) if pure_pcts else 100.0, 2),
                "mean_ttft_ms": round(float(np.mean(ttfts)) if ttfts else 0.0, 1),
                "vlm_cost_usd": 0.0,
                "error": "",
            }
        except Exception as exc:
            row = {
                "suite": "calvin_lh_mtlc",
                "chain_idx": cidx,
                "eval_sequence": list(eval_seq),
                "completed_len": 0,
                "vlm_cost_usd": 0.0,
                "error": repr(exc),
            }
        with open(out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        rows.append(row)
        print(
            f"[CALVIN shard={shard_id}] chain={cidx:03d} completed={row['completed_len']}/5 "
            f"seq={list(eval_seq)[:2]} err={row.get('error', '')[:40]}",
            flush=True,
        )
    env.close()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_chains", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out_jsonl", type=str, default="results/worldshell_v4_calvin100.jsonl")
    ap.add_argument("--video_dir", type=str, default="results/worldshell_v4_calvin100_videos")
    ap.add_argument("--vllm_url", type=str, default="http://127.0.0.1:8001/v1")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    if os.path.exists(args.out_jsonl):
        os.remove(args.out_jsonl)

    t0 = time.time()
    shards = [list(range(i, args.num_chains, args.workers)) for i in range(args.workers)]
    jobs = [(i, sh, args.num_chains, args.out_jsonl, args.video_dir, args.vllm_url) for i, sh in enumerate(shards) if sh]
    all_rows = []
    ctx = __import__("multiprocessing").get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(jobs), mp_context=ctx) as ex:
        for res_list in ex.map(_eval_chain_shard, jobs):
            all_rows.extend(res_list)

    n = max(1, len(all_rows))
    rates = [100.0 * sum(1 for r in all_rows if r.get("completed_len", 0) >= k) / n for k in range(1, 6)]
    avg_len = sum(r.get("completed_len", 0) for r in all_rows) / n
    print(
        f"CALVIN_DONE chains={len(all_rows)} rates=[1/5:{rates[0]:.1f}%, 2/5:{rates[1]:.1f}%, "
        f"3/5:{rates[2]:.1f}%, 4/5:{rates[3]:.1f}%, 5/5:{rates[4]:.1f}%] "
        f"AvgLen={avg_len:.3f} wall_m={(time.time()-t0)/60:.1f} WS_CALVIN_RC=0",
        flush=True,
    )


if __name__ == "__main__":
    main()
