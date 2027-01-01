<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/worldshell_logo_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/worldshell_logo_light.svg">
    <img src="assets/worldshell_logo_light.svg" alt="WorldShell" width="480">
  </picture>
</h1>

**Compiling Physical Manipulation into a Bidirectional `Vis2CLI` Motion-Vector Shell for Pure-Text LLMs**

`WorldShell` treats a physical robot workspace like a structured terminal instead of a raw frame-by-frame video stream. At episode start (`t=0`), a single local RGB-D vision call compiles visible objects, containers, and articulated mechanisms into a 3D `World-DOM`. During execution, over 95% of physical control steps run in **zero-image pure-text CLI mode** (`~110 ms` TTFT on local `Qwen4-35B-A3B-FP8`), where the language model emits smooth C2 minimum-jerk SE(3) motion vectors alongside a per-step confidence score (`<cmd> | conf=0.xx`).

Whenever the model reports low confidence (`conf < 0.72`) or real physical telemetry flags a tracking block, 3D spill, or premature `done`, the tool layer opens **one** annotated local visual frame. Vision inspects the projected overlay (`#DOM` markers, `X_cmd`, `O_ee`) and emits a structured `cli_patch` that reverse-mutates the active shell—updating target anchor offsets, velocity/clearance guardrails, entity constraints, active verbs, and temporary aliases—then immediately evicts the image from context.

In **`WorldShell v5.1`**, manipulation is preceded by an explicit **Phase-0 Environment & Task Probe**: the robot inspects embodiment limits, performs non-contact `eye_in_hand` wrist RGB-D hover scans (`+14.5 cm`) over wide/hollow vessels or recessed mechanisms to measure 3D physical factors (`span_fit`, `cavity_drop_m`, `.rim` / `.free_slot` / `.cavity` sub-anchors), and synthesizes a task-grounded **Base CLI** out of `;`-composable **Fundamental CLI Atomic Units** (`jaw_unit`, `pose_unit`, `wrist_unit`, `compliance_unit`, `sense_unit`, `base_unit`) plus a self-growing class/verb ontology (`def_class`, `def_cli`).

In **`WorldShell-HL` (`v0.7.0`)**, `WorldShell` fuses with **Heuristic Learning (*Learning Beyond Gradients*)** across both 7-DoF arm/continuum workspaces and 24/54-DoF tactile `ShadowHand` manipulation. Rather than replacing the CLI shell with a monolithic policy function, `WorldShell-HL` preserves the 3-layer shell (`World-DOM` + self-growing parametric `CLI_VERBS` + `.wsh` multi-step CLI pipelines with `EXIT_OK` / `TRAP` event handoffs and sparse `vis2cli` refreshes): starting from a 15-line `hold` stub (`0%`), `gpt-6.3-astra` diagnoses UNIX CLI transcripts, tactile `<touch>` traces, and 6-frame rollout filmstrips to grow reusable `<0.05 ms` CPU CLI primitives—reaching **`68.0%` (`17/25`)** on 25 unseen zero-shot arm/continuum tasks (vs `0.0%` `Gen 0`) and **`45.0%` (`3.0×` monolithic Pure-HL's `15.0%`)** on held-out 24/54-DoF `ShadowHand` dynamic feats (`100.0%` Connor Coin dorsal roll + aerial flip + `180°` catch; `80.0%` `180°` pen spin + `3 mm`-error upright cap insertion; `50.0%` zero-drop 54-DoF 3-ball cascade juggling).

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
| **LADDER SimplerEnv-Long** (54 tasks, 1,296 eps) | `WorldShell v4` (100% local `Qwen4-35B-A3B-FP8`, `95.4%` pure-text, 52/54 unseen) | **`38.3 ± 2.7%`** (`#3` overall, `#1` local; `83.7%` recovery) | **`\$0.00`** (vs `GPT-Policy \$5,004`) |
| **DexArena NutBoltLong** (58-DoF dual Sharpa hands, 50 eps) | `WorldShell v3.1 / v4` (official 6 RL/VLA baselines all `0/50`) | `16.0%` native (`8/50`) / `4.0%` dual-verified (`2/50`) | `\$0.55` (`v4`, `-69%` vs `v3.1`) |
| **CALVIN LH-MTLC** (100 official 5-subtask chains, zero-shot) | `WorldShell v4.1 / v5.6` (`99.0–99.4%` pure-text, verified self-grown ontology) | **`Avg. Len. 0.430`** (`v4.1`) / **`0.400`** (`v5.6`, `1/5: 29.0%`, beats supervised `MCIL 0.31`) | **`\$0.00`** |
| **WorldShell-HL 5-Pillar Zero-Shot Generalization** (`25` unseen `LIBERO` + `90%` liquid episodes, Apple M5 CPU) | Frozen `Gen 3` 5-function CLI kernel (`99.57%` camera-off, `1.16 ms` Tier-0 CPU, `0` task tuning) | **`68.0%` (`17/25`)** vs `0.0%` `Gen 0` (**`100.0%` `15/15`** on unseen bowls & clutter) | **`\$0.30`** (entire 25-ep frozen eval) |
| **WorldShell-HL 24/54-DoF `ShadowHand` Virtuoso Ablation** (4 dynamic MuJoCo 3.2 rigid-body tasks, `20` unseen eps) | 3-Layer Self-Growing `Dex-CLI` Shell (`78` grown verbs, `97.3–98.9%` camera-off) vs 11-Gen Monolithic Pure-HL | **`45.0%`** (`3.0×` Pure-HL `15.0%`: **Coin Catch `100%`**, **PenSpin+Cap `80%`**, **3-Ball Juggle `50%` train**) | **`0` GPU** (Apple M5 `MUJOCO_GL=cgl`) |
| **WorldShell-HL Autonomous Evolution** (`LIBERO` multi-object & hollow-vessel suite, Apple M5 CPU + `gpt-6.3-astra`) | `Gen 0` (`70-LOC` seed) -> `Gen 1` -> `Gen 2` (`5` locked regression gates, `<1 ms` Tier-0 CPU Python) | **`0.0%` -> `12.5%` -> `37.5%`** overall (**`75.0%`** & `0` traps on hollow vessels; `2.8% -> 85.7%` grasp rate) | **`\$1.52`** (entire 3-gen evolution + 24 rollouts) |
| **Continuum Mechanics Lab** (Liquid 50%/75%/90% + Deformable Cloth) | `WorldShell` adaptive jerk/tilt/tension vector CLI | **`100%` spill-free** (`0.0%` spill across 50/75/90% fill; cloth crease `< 2 mm`) | **`\$0.00`** |

*Live evaluation logs & videos (results-only):* [2009YU/WorldShell-v4-SimplerEnv54](https://huggingface.co/datasets/2009YU/WorldShell-v4-SimplerEnv54) · [LADDER PR #44 (Full SimplerEnv-Long)](https://github.com/insait-institute/ladder/pull/44) · [2009YU/WorldShell-LADDER-Lite](https://huggingface.co/datasets/2009YU/WorldShell-LADDER-Lite) · [LADDER PR #43 (LADDER-Lite)](https://github.com/insait-institute/ladder/pull/43).

![WorldShell v4 58-DoF Bimanual Assembly Storyboard](assets/worldshell_dexarena_storyboard.png)

![WorldShell-HL Autonomous Heuristic Learning Evolution](assets/worldshell_hl_evolution_results.png)

![WorldShell-HL vs Monolithic Pure-HL Controlled Ablation](assets/worldshell_hl_vs_pure_hl_ablation.png)

## One-Click Reproduction (`./reproduce.sh` & `worldshell` CLI)

### 1. Install `worldshell`

```bash
git clone https://github.com/reshuibuduo/WorldShell.git
cd WorldShell
pip install -e .
```

### 2. Reproduce Any Benchmark in One Command

`./reproduce.sh` (or `make reproduce-<suite>`) automatically bootstraps the isolated Python 3.10 environment, starts local `vLLM` serving `Qwen/Qwen4-35B-A3B-FP8` with native vision encoder (`\$0.00` external API cost), runs the non-privileged 1-point camera geometry check (`<2 cm`), executes the frozen evaluation, and prints the Wilson 95% CI scorecard:

```bash
# Single benchmark (auto-setup + auto-serve local Qwen4 + geometry check + eval + scorecard)
./reproduce.sh simpler54       # LADDER SimplerEnv-Long (all 54 tasks, 1,296 eps)
./reproduce.sh libero-long     # LIBERO-Long libero_10 (10 tasks x 20 init states = 200 eps)
./reproduce.sh libero-all      # Full 40-task LIBERO suite (Spatial + Object + Goal + Long = 800 eps)
./reproduce.sh calvin          # CALVIN LH-MTLC (100 official 5-subtask chains)
./reproduce.sh robocasa365     # RoboCasa365 target50 (30 kitchen tasks = 300 eps)
./reproduce.sh dexarena        # DexArena 58-DoF NutBoltLong-Sharpa-v1 (50 eps)

# Or run the entire multi-benchmark suite end-to-end
./reproduce.sh all
```

### 3. Modular `worldshell` CLI Interface

```bash
worldshell setup --suite all                    # Install isolated uv envs (LIBERO / CALVIN / RoboCasa / LADDER)
worldshell serve --daemon --wait-ready          # Boot local vLLM Qwen4-35B-A3B-FP8 (:8001, native vision + MTP)
worldshell doctor --suite all                   # Verify GPU, vLLM health, and <2cm 3D camera deprojection checks
worldshell eval --suite libero-long --auto-serve --workers 4
OPENAI_API_KEY=... worldshell hl-evolve --generations 2 --seeds 2 --model gpt-6.3-astra
OPENAI_API_KEY=... python scripts/run_ws_hl_dex_worldshell.py --generations 6 --candidates_per_gen 2 --out_dir results/dex_ws_hl
worldshell summarize --results results/         # Print reproduction scorecard with Wilson 95% CI & cost
```

## Repository Map & Documentation

- **[Architecture & Design Rationale (`docs/architecture.md`)](docs/architecture.md)** — Why compile physical control into a pure-text shell, how bidirectional `Vis2CLI` closes the loop, and the OS-level failure modes we hit and fixed.
- **[Protocol & Configuration Reference (`docs/reference/esh_vec_protocol.md`)](docs/reference/esh_vec_protocol.md)** — Full `esh-vec v5.1` atomic-unit & vector verb specification, `cli_patch` JSON schema, and environment variables.
- **`worldshell/core/`** — `cli_ontology.py` (Phase-0 physical factors, atomic units, self-growing ontology), `vis2cli_engine.py`, `llm_clients.py`, `motion_math.py`.
- **`worldshell/hl/`** — `WorldShell-HL` 3-Speed Heuristic Learning engine (`ast_guard.py`, `regression_gate.py`, `seed_gen0.py`, `hl_compiler.py`, `hl_agent.py`, and autonomously evolved `evolved_heuristics.py`).
- **`worldshell/hal/`** — Non-privileged RGB-D + proprioception HALs for MuJoCo/`robosuite` (`LIBERO`, `RoboCasa365`) and PyBullet (`CALVIN`).
- **`worldshell/agents/`** — Unified agents for LADDER, DexArena 58-DoF hands, articulated/mobile benchmarks, and continuum liquid/cloth physics lab.

## License

Released under the [MIT License](LICENSE).
