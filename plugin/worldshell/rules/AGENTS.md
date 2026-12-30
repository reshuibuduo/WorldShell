# WorldShell Non-Privileged Embodied CLI Rules

When working on `WorldShell` agents, HALs, or benchmark runners:
1. Never access privileged simulator ground truth (`sim.data.body_xpos`, object poses, furniture joint angles, or task oracle flags) inside `worldshell/hal/` or `worldshell/agents/`. Only calibrated RGB-D, camera intrinsics/extrinsics, and robot proprioception (`ee_pos`, `ee_rot`, `gripper_open`, `base_pos`) are permitted.
2. Never add per-task hardcoded branches or persist absolute `--pos=(x,y,z)` coordinates in `WORLDSHELL_ONTOLOGY_PATH`; all CLI growth (`def_class`, `def_cli`) must be parameterized over `#entity[.site]` sub-anchors and verified by real physical transitions.
3. Strip `MUJOCO_GL` from the environment before spawning `CALVIN` PyBullet/Hydra workers, and enable `MUJOCO_GL=egl` for headless `robosuite` (`LIBERO`, `RoboCasa365`) workers.
