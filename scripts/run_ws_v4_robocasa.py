#!/usr/bin/env python3
"""run_ws_v4_robocasa.py - Parallel 4-worker WorldShell v4.1 evaluator for RoboCasa365.

Protocol: 30 official RoboCasa365 `target50` tasks (all 18 `atomic_seen` articulated/pick-place kitchen tasks
+ 6 `composite_seen` + 6 `composite_unseen` multi-stage composite kitchen tasks) x 10 unseen kitchen episodes
(seeds 0..9) = 300 episodes. Strictly non-privileged, 100% local Qwen4-35B-A3B-FP8 ($0.00 API cost).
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

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLBACKEND", "Agg")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import worldshell  # noqa: E402,F401



ROBOCASA_30_TASKS = [
    # All 18 official RoboCasa365 `atomic_seen` tasks
    ("atomic_seen", "OpenCabinet"),
    ("atomic_seen", "OpenDrawer"),
    ("atomic_seen", "CloseFridge"),
    ("atomic_seen", "CloseToasterOvenDoor"),
    ("atomic_seen", "CloseBlenderLid"),
    ("atomic_seen", "OpenStandMixerHead"),
    ("atomic_seen", "SlideDishwasherRack"),
    ("atomic_seen", "TurnOnMicrowave"),
    ("atomic_seen", "TurnOffStove"),
    ("atomic_seen", "TurnOnElectricKettle"),
    ("atomic_seen", "TurnOnSinkFaucet"),
    ("atomic_seen", "CoffeeSetupMug"),
    ("atomic_seen", "NavigateKitchen"),
    ("atomic_seen", "PickPlaceCounterToCabinet"),
    ("atomic_seen", "PickPlaceCounterToStove"),
    ("atomic_seen", "PickPlaceDrawerToCounter"),
    ("atomic_seen", "PickPlaceSinkToCounter"),
    ("atomic_seen", "PickPlaceToasterToCounter"),
    # 6 official `composite_seen` multi-stage tasks
    ("composite_seen", "PrepareCoffee"),
    ("composite_seen", "SteamInMicrowave"),
    ("composite_seen", "StoreLeftoversInBowl"),
    ("composite_seen", "RinseSinkBasin"),
    ("composite_seen", "KettleBoiling"),
    ("composite_seen", "StackBowlsCabinet"),
    # 6 official `composite_unseen` zero-shot multi-stage tasks
    ("composite_unseen", "ArrangeBreadBasket"),
    ("composite_unseen", "HeatKebabSandwich"),
    ("composite_unseen", "WaffleReheat"),
    ("composite_unseen", "WashFruitColander"),
    ("composite_unseen", "GatherTableware"),
    ("composite_unseen", "PanTransfer"),
]


def _eval_one_rc_task(args_tuple: Tuple[str, str, int, str, str, str]) -> List[Dict[str, Any]]:
    split_tag, env_name, n_eps, out_jsonl, video_dir, vllm_url = args_tuple
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.chdir("/tmp")  # Avoid /content/robocasa shadowing package namespace

    import robocasa  # noqa: F401
    import robosuite
    from hal_robosuite import RobosuiteHAL
    from worldshell_v4_universal_agent import WorldShellV4UniversalAgent

    agent = WorldShellV4UniversalAgent(
        vllm_base_url=vllm_url,
        conf_threshold=0.72,
        max_sparse_calls=5,
        max_cli_turns=22 if split_tag == "atomic_seen" else 28,
    )
    os.makedirs(video_dir, exist_ok=True)
    rows = []

    for seed in range(n_eps):
        env = None
        try:
            env = robosuite.make(
                env_name=env_name,
                robots="PandaOmron",
                has_renderer=False,
                has_offscreen_renderer=True,
                use_camera_obs=True,
                camera_names=["robot0_agentview_left", "robot0_eye_in_hand"],
                camera_heights=512,
                camera_widths=512,
                camera_depths=True,
                generative_textures=None,
                ignore_done=True,
                seed=seed,
            )
            obs = env.reset()
            ep_meta = env.get_ep_meta() if hasattr(env, "get_ep_meta") else {}
            lang = str(ep_meta.get("lang") or env_name)
            rec = seed < 1
            hal = RobosuiteHAL(
                env,
                suite_name=f"robocasa365_{split_tag}",
                camera_name="robot0_agentview_left",
                max_steps=500 if split_tag == "atomic_seen" else 800,
                flip_vertical=True,
                record_frames=rec,
                record_stride=6,
            )
            hal.bind_initial_obs(obs)
            telem = agent.run_episode(
                hal,
                task_instruction=lang,
                early_stop_fn=hal.check_success,
            )
            succ = bool(hal.check_success())
            telem.update(
                {
                    "split": split_tag,
                    "env_name": env_name,
                    "seed": seed,
                    "success": succ,
                    "error": "",
                }
            )
            if rec and hal.recorded_rgb:
                vpath = os.path.join(video_dir, f"rc_{env_name}_s{seed:02d}_{'ok' if succ else 'fail'}.mp4")
                imageio.mimsave(vpath, hal.recorded_rgb, fps=15)
        except Exception as exc:
            telem = {
                "suite": f"robocasa365_{split_tag}",
                "split": split_tag,
                "env_name": env_name,
                "seed": seed,
                "success": False,
                "vlm_cost_usd": 0.0,
                "error": repr(exc),
            }
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
        with open(out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(telem) + "\n")
        rows.append(telem)
        print(
            f"[ROBOCASA {split_tag}] {env_name} s{seed:02d}/{n_eps} succ={telem['success']} "
            f"steps={telem.get('control_steps', 0)} q4={telem.get('local_qwen4_vision_calls', 0)} "
            f"err={telem.get('error', '')[:40]}",
            flush=True,
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_eps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out_jsonl", type=str, default="results/worldshell_v4_robocasa300.jsonl")
    ap.add_argument("--video_dir", type=str, default="results/worldshell_v4_robocasa300_videos")
    ap.add_argument("--vllm_url", type=str, default="http://127.0.0.1:8001/v1")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    if os.path.exists(args.out_jsonl):
        os.remove(args.out_jsonl)

    t0 = time.time()
    jobs = [(sp, en, args.n_eps, args.out_jsonl, args.video_dir, args.vllm_url) for sp, en in ROBOCASA_30_TASKS]
    all_rows = []
    ctx = __import__("multiprocessing").get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for res_list in ex.map(_eval_one_rc_task, jobs):
            all_rows.extend(res_list)

    succ_n = sum(1 for r in all_rows if r.get("success"))
    print(
        f"ROBOCASA_DONE total={len(all_rows)} success={succ_n}/{len(all_rows)} "
        f"({100.0*succ_n/max(1,len(all_rows)):.2f}%) wall_m={(time.time()-t0)/60:.1f} WS_ROBOCASA_RC=0",
        flush=True,
    )


if __name__ == "__main__":
    main()
