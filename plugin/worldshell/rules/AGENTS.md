# WorldShell Non-Privileged Embodied CLI & Heuristic Learning Rules

When working on `WorldShell` agents, HALs, `WorldShell-HL` evolved heuristics, or benchmark runners:
1. Never access privileged simulator ground truth (`sim.data.body_xpos`, object poses, furniture joint angles, `qpos`, or task oracle flags) inside `worldshell/hal/`, `worldshell/agents/`, or `worldshell/hl/`. Only calibrated RGB-D, camera intrinsics/extrinsics, and robot proprioception (`ee_pos`, `ee_rot`, `gripper_open`, `base_pos`) are permitted.
2. Never add per-task hardcoded branches, task proper-noun checks (`if "moka" in ...`), or literal `--pos=(x,y,z)` coordinates in `WORLDSHELL_ONTOLOGY_PATH` or `worldshell/hl/`. Every evolved Python heuristic must pass `ASTNonPrivilegedGuard` and `PhysicalRegressionGate` before promotion.
3. Strip `MUJOCO_GL` from the environment before spawning `CALVIN` PyBullet/Hydra workers, and set `MUJOCO_GL=cgl` on macOS (`Darwin`) or `MUJOCO_GL=egl` on headless Linux `robosuite` (`LIBERO`, `RoboCasa365`) workers.
