---
name: worldshell
description: Operate, evaluate, and extend WorldShell v5 & WorldShell-HL — a 3-Speed Heuristic-Learned (Learning Beyond Gradients), Phase-0 probed, self-growing Vis2CLI 3D Motion-Vector Shell across LADDER SimplerEnv-Long, LIBERO, CALVIN, RoboCasa365, DexArena 58-DoF hands, and continuum physics. Use whenever running `worldshell` CLI benchmarks, evolving pure-Python 3D heuristics (`worldshell hl-evolve`), inspecting self-grown CLI classes/verbs, or adapting a new robot HAL.
---

# WorldShell v5 & WorldShell-HL Skill

`WorldShell` compiles physical robot manipulation workspaces into a structured 3D Motion-Vector Shell (`esh-vec v5`) coupled with **`WorldShell-HL`** (3-Speed Heuristic Learning: `<1 ms` AST-verified pure-Python 3D point-cloud detectors & SE(3) controllers + pure-text CLI orchestration + sparse `Vis2CLI` visual calibration).

## Core 3-Speed Architecture

1. **Tier 0 (`<1 ms` CPU Pure-Python Heuristics — `worldshell/hl/`)**:
   - `extract_3d_factors(pts_world, ee_pos, ee_rot, role)`: Zero-parallax wrist/global point-cloud factor extraction (self-gripper finger masking along `ee_rot[:, 2]`, hollow `cavity_drop_m` vs solid flat top, `.rim` wall localization, PCA `minor_axis_xy`).
   - `solve_grasp_plan(entity, ee_pos, default_top_rot)`: Radial thin-wall `.rim` pinch (`<= 7.8 cm` jaw span) vs narrow-width `.center` grasp with geodesic `[-90°, +90°]` Panda finger-axis alignment.
   - `solve_place_plan(dest, held_entity, ee_pos, ee_rot, default_top_rot, depth_pts)`: Compensates `held_dz_base` bottom clearance on flat supports, shifts `<= 2.8 cm` into lowest-Z unoccupied quadrants (`.free_slot`) in multi-item receptacles, and selects horizontal `front` insertion for enclosed cavities.
   - **Outer-Loop Evolution (`HLCompiler`)**: Diagnoses rollout failure traces from `seed_gen0.py`, synthesizes upgraded pure-Python heuristics via `gpt-6.3-astra`, and gates promotion through `ASTNonPrivilegedGuard` (`0` `.sim`/`.qpos`, `0` proper nouns) and `PhysicalRegressionGate` (`0` catastrophic forgetting).
2. **Tier 1 (`~110–300 ms` Pure-Text CLI Loop, `0` Runtime Images)**:
   - Phase-0 non-contact hover scan -> Base CLI synthesis -> 1-command closed-loop execution (`grasp_vec`, `carry_vec`, `pull_vec`, `push_vec`, `turn_vec` or `;`-chained atomic units `jaw_unit`, `pose_unit`, `wrist_unit`, `compliance_unit`, `sense_unit`, `base_unit`, `def_class`, `def_cli`).
3. **Tier 2 (Tool-Side `VisionGatePolicy` Sparse `Vis2CLI`)**:
   - Opens 1 annotated frame only when `conf < 0.72`, `[TRAP_BLOCKED]`, `2-TRAP`, or `pre_done_audit`, applying `cli_patch` reverse-mutations and immediately evicting the image.

## Standard CLI Commands

Run from a `WorldShell` checkout (`pip install -e .`):

```bash
# 1. Autonomous WorldShell-HL Heuristic Learning evolution (macOS CGL or Linux EGL + gpt-6.3-astra)
OPENAI_API_KEY=... worldshell hl-evolve --generations 2 --seeds 2 --model gpt-6.3-astra

# 2. Health & non-privileged 1-point (<2cm) camera deprojection checks
worldshell doctor --suite all

# 3. Boot local vLLM Qwen4-35B-A3B-FP8 (:8001, native vision + MTP) & evaluate benchmarks
worldshell serve --daemon --wait-ready
worldshell eval --suite simpler54 --workers 4
worldshell eval --suite libero-long --workers 4
worldshell eval --suite calvin --workers 4
worldshell eval --suite dexarena

# 4. Print Wilson 95% CI & pure-text % scorecard
worldshell summarize --results results/
```

## Non-Privileged Scientific Guardrails

- **Zero privileged simulator state**: Never read `sim.data.body_xpos`, ground-truth joint angles, `qpos`, PyBullet object poses, or BDDL predicates inside any HAL, agent, or HL heuristic.
- **Zero per-task scripts or proper-noun cheats**: Evolved heuristics in `worldshell/hl/` and grown verbs in `WORLDSHELL_ONTOLOGY_PATH` must pass `ASTNonPrivilegedGuard` and `PhysicalRegressionGate`.
