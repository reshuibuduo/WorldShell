# WorldShell

**Compiling Physical Manipulation into a Bidirectional `Vis2CLI` Motion-Vector Shell for Pure-Text LLMs**

`WorldShell` treats a physical robot workspace like a structured terminal instead of a raw frame-by-frame video stream. At episode start (`t=0`), a single local RGB-D vision call compiles visible objects, containers, and articulated mechanisms into a 3D `World-DOM`. During execution, over 95% of physical control steps run in **zero-image pure-text CLI mode** (`~110 ms` TTFT on local `Qwen4-35B-A3B-FP8`), where the language model emits smooth C2 minimum-jerk SE(3) motion vectors alongside a per-step confidence score (`<cmd> | conf=0.xx`).

Whenever the model reports low confidence (`conf < 0.72`) or real physical telemetry flags a tracking block, 3D spill, or premature `done`, the tool layer opens **one** annotated local visual frame. Vision inspects the projected overlay (`#DOM` markers, `X_cmd`, `O_ee`) and emits a structured `cli_patch` that reverse-mutates the active shell—updating target anchor offsets, velocity/clearance guardrails, entity constraints, active verbs, and temporary aliases—then immediately evicts the image from context.

```mermaid
flowchart LR
  A["Pure-Text CLI Turn<br/>cmd | conf=0.xx (0 imgs)"] --> B{"Tool-Side Gate<br/>VisionGatePolicy"}
  B -->|"conf >= 0.72 & healthy (~95%)"| C["SE(3) Min-Jerk Kernel<br/>returns track_err + 3D diff"]
  B -->|"conf < 0.72 / pre-done audit"| D["1-Frame 3D->2D Overlay<br/>#DOM + X_cmd + O_ee"]
  C -->|"normal step"| A
  C -->|"TRAP_BLOCKED / 3D spill / 2-TRAP"| D
  D --> E["Local Qwen4 Vision (~0.9s, \$0)<br/>outputs structured cli_patch"]
  E -->|"rebind anchor / guardrails / aliases<br/>then evict image"| A
```

## Benchmark Highlights

All evaluations run strictly without privileged simulator state (calibrated RGB-D + robot proprioception only) and with zero per-task scripts or hardcoded branches.

| Benchmark | WorldShell Setup | Result | External API Cost |
|---|---|---:|---:|
| **LADDER-Lite** (10 tasks, 112 eps) | `WorldShell v3.1` (`SimplerEnv 56.2%`, `RobotArena 34.4%`, `RoboLab 25.0%`) | `38.5 ± 8.8%` | `\$4.18` (78.7× cheaper than `GW-PSI OS`) |
| **LADDER SimplerEnv-Long** (54 tasks, 1,296 eps) | `WorldShell v4` (100% local `Qwen4-35B-A3B-FP8`, `95.5%` pure-text) | Running (`48/54` done: `40.3%`, `66.8%` progress) | **`\$0.00`** (vs `GPT-Policy \$5,004`) |
| **DexArena NutBoltLong** (58-DoF dual Sharpa hands, 50 eps) | `WorldShell v3.1 / v4` (official 6 RL/VLA baselines all `0/50`) | `16.0%` native (`8/50`) / `4.0%` dual-verified (`2/50`) | `\$0.55` (`v4`, `-69%` vs `v3.1`) |

*Live evaluation logs & videos (results-only):* [2009YU/WorldShell-LADDER-Lite](https://huggingface.co/datasets/2009YU/WorldShell-LADDER-Lite) · [LADDER PR #43](https://github.com/insait-institute/ladder/pull/43).

![WorldShell v4 58-DoF Bimanual Assembly Storyboard](assets/worldshell_dexarena_storyboard.png)

## Quickstart

### 1. Install `worldshell`

```bash
git clone https://github.com/reshuibuduo/WorldShell.git
cd WorldShell
pip install -e .
```

### 2. Serve Local `Qwen4-35B-A3B-FP8` with Native Vision Encoder

Routine CLI turns send zero images and hit prefix KV-cache at ~110 ms TTFT; sparse `Vis2CLI` frames reuse the same local vLLM weights (~0.9 s/frame, zero external API cost).

```bash
bash scripts/serve_vllm_qwen4.sh
```

### 3. Run Evaluators

- **LADDER `SimplerEnv-Long` (54 tasks, 1,296 eps)**: `bash scripts/run_ladder_simpler54.sh`
- **LIBERO-Long (`libero_10`, 10 tasks × 20 init states)**: `python scripts/run_ws_v4_libero.py --n_eps 20 --workers 4`
- **CALVIN (`LH-MTLC` 5-subtask sequential chains)**: `python scripts/run_ws_v4_calvin.py --num_chains 100 --workers 4`
- **RoboCasa365 (`target50` atomic + composite kitchen tasks)**: `python scripts/run_ws_v4_robocasa.py --n_eps 10 --workers 4`
- **58-DoF DexArena (`NutBoltLong-Sharpa-v1`)**: see `worldshell/agents/worldshell_v4_dex_agent.py`

## Repository Map & Documentation

- **[Architecture & Design Rationale (`docs/architecture.md`)](docs/architecture.md)** — Why compile physical control into a pure-text shell, how bidirectional `Vis2CLI` closes the loop, and the OS-level failure modes we hit and fixed.
- **[Protocol & Configuration Reference (`docs/reference/esh_vec_protocol.md`)](docs/reference/esh_vec_protocol.md)** — Full `esh-vec v4.1` verb specification, `cli_patch` JSON schema, and environment variables.
- **`worldshell/core/`** — `vis2cli_engine.py`, `llm_clients.py`, `motion_math.py`.
- **`worldshell/hal/`** — Non-privileged RGB-D + proprioception HALs for MuJoCo/`robosuite` (`LIBERO`, `RoboCasa365`) and PyBullet (`CALVIN`).
- **`worldshell/agents/`** — Unified agents for LADDER, DexArena 58-DoF hands, articulated/mobile benchmarks, and continuum liquid/cloth physics lab.

## License

Released under the [MIT License](LICENSE).
