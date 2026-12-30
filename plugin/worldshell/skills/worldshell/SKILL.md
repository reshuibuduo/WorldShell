---
name: worldshell
description: Operate, evaluate, and extend WorldShell v5 — a Phase-0 probed, self-growing Vis2CLI 3D Motion-Vector Shell for pure-text LLMs across LADDER SimplerEnv-Long, LIBERO (Long/Spatial/Object/Goal), CALVIN, RoboCasa365, DexArena 58-DoF hands, and continuum physics. Use whenever running `worldshell` CLI benchmarks, inspecting self-grown CLI classes/verbs, or adapting a new robot HAL.
---

# WorldShell v5 Skill

`WorldShell` compiles physical robot manipulation workspaces into a structured 3D Motion-Vector Shell (`esh-vec v5`) driven >95% in zero-image pure-text mode by local `vLLM` (`Qwen/Qwen4-35B-A3B-FP8`, native vision encoder + MTP, \$0.00 external API cost).

## Core Architecture & Lifecycle

1. **Phase 0 (Probe Environment & Task -> Form Base CLI First)**:
   - **0A Embodiment & Global 3D Probe**: Inspects robot capabilities (`max_jaw_span=0.078m`, `has_mobile_base`, `wrist_rgbd`) and RGB-D physical factors (`span_fit`, `cavity_drop_m`, `aspect_xy`, `reach_xy_m`).
   - **0B Non-Contact Wrist Hover Scan**: Hovers `+14.5 cm` above wide/hollow objects (or `13 cm` facing handles, zero contact, self-gripper masked via `dot(p - ee_pos, fwd_tcp) >= 0.024m`) to lock 3D extents, hollow relief, and `.rim` wall coordinates.
   - **0C Task-Grounded Base CLI Synthesis**: 1 pure-text `Qwen4` call synthesizes physical class overrides and task-adapted composite CLI commands before Turn 0 manipulation starts.
2. **Tier-0 Fundamental CLI Atomic Units (`;`-composable)**:
   - `jaw_unit [--state=open|close] [--width=<0.00..0.08>] [--force=gentle|firm|max]`
   - `pose_unit [--anchor=#id[.center|.rim|.handle|.cavity|.free_slot|.side]] [--rel=(dx,dy,dz)] [--offset=(ox,oy,oz)] [--approach=top|front|side] [--yaw=auto|radial|minor_axis|<deg>]`
   - `wrist_unit [--dyaw=<deg>] [--dpitch=<deg>] [--droll=<deg>]`
   - `compliance_unit --dir=(dx,dy,dz) --dist=<m> [--mode=hinge_arc|linear_rail|probe_contact]`
   - `sense_unit --target=#id [--cam=wrist|global]` | `base_unit --to=#id [--standoff=0.65]`
   - `def_class` & `def_cli`: Self-grow multi-factor classes and coordinate-free (`no --pos=`) composite verbs persisted with `flock` to `WORLDSHELL_ONTOLOGY_PATH` only after verified physical transitions.
3. **Tool-Side `VisionGatePolicy`**:
   - Opens 1 sparse annotated local visual frame only when `conf < 0.72`, `[TRAP_BLOCKED]`, `2-TRAP`, or `pre_done_audit`, applying `cli_patch` reverse-mutations and immediately evicting the image.

## Standard CLI Commands

Run from a `WorldShell` checkout (`pip install -e .`):

```bash
# 1. Health & non-privileged 1-point (<2cm) camera deprojection checks
worldshell doctor --suite all

# 2. Boot local vLLM Qwen4-35B-A3B-FP8 (:8001, native vision + MTP)
worldshell serve --daemon --wait-ready

# 3. Evaluate any benchmark suite
worldshell eval --suite simpler54 --workers 4
worldshell eval --suite libero-long --workers 4
worldshell eval --suite libero-spatial --workers 4
worldshell eval --suite libero-object --workers 4
worldshell eval --suite libero-goal --workers 4
worldshell eval --suite calvin --workers 4
worldshell eval --suite robocasa365 --workers 4
worldshell eval --suite dexarena

# 4. Print Wilson 95% CI & pure-text % scorecard
worldshell summarize --results results/
```

## Non-Privileged Scientific Guardrails

- **Zero privileged simulator state**: Never read `sim.data.body_xpos`, ground-truth joint angles of furniture, PyBullet object poses, or BDDL task predicates inside any HAL or agent.
- **Zero per-task scripts or coordinate memorization**: Persisted `def_cli` bodies must never contain literal `--pos=(x,y,z)` coordinates; always optimize general physical mechanisms (`cli_ontology.py`, `hal_*.py`, `vis2cli_engine.py`).
