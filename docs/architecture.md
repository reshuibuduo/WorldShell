# WorldShell Architecture & Design Rationale

This document explains why `WorldShell` separates physical execution from visual perception, how `WorldShell v4` closes the loop via bidirectional `Vis2CLI`, and what system-level invariants keep a pure-text controller stable across long-horizon manipulation. For exact CLI syntax and JSON schemas, see [docs/reference/esh_vec_protocol.md](reference/esh_vec_protocol.md).

## 1. The Constraint: Per-Step VLMs Are Expensive, Blind CLIs Drift

Long-horizon manipulation sits between two costly failure modes. Querying a frontier VLM on every control decision (such as `GPT-Policy` on LADDER `SimplerEnv-Long`) consumes ~30–50 multimodal calls per episode—amounting to over \$5,000 in API fees across 1,296 episodes—while still paying multi-second latency on routine pick-and-place steps.

Compiling the scene once at `t=0` into a static coordinate table eliminates visual overhead, but breaks down under real contact physics. Objects roll off plates, drawers jam halfway, dual arms collide in tight workspaces, and depth centroids shift by a few centimeters after a failed grasp. If vision can only initialize coordinates once and never talk back to the runtime shell, the blind controller repeats the same flawed command until the step budget runs out.

## 2. Why Bidirectional `Vis2CLI` + Tool-Side Confidence Gating

`WorldShell v4` keeps the fast pure-text loop intact (>95% of physical steps receive zero images) while letting the **tool layer**, not a fixed timer, decide when to open a single visual frame.

Every routine turn requires the pure-text model (`Qwen4-35B-A3B-FP8` served locally via vLLM) to emit both a parameterized SE(3) vector command and a scalar self-confidence estimate (`grasp_vec #carrot --vel=0.22 | conf=0.92`). `VisionGatePolicy` evaluates two triggers:

1. **Pre-execution gating**: intercepts any command whose `conf < 0.72` (preventing blind guesses on occluded or ambiguous poses) and intercepts any unverified `done` call to run an in-episode self-audit before episode termination.
2. **Post-execution physical gating**: triggers immediately when the SE(3) controller measures a genuine tracking stall (`track_err > 35–42 mm`, emitted as `[TRAP_BLOCKED]`), when the zero-VLM 3D depth-diff sentinel detects an object landing outside its target container, or after two consecutive unrecovered `TRAP`s.

When the gate opens, `VisualOverlayRenderer` projects the current `World-DOM` entity markers, the last commanded target (`X_cmd`), and the actual end-effector tip (`O_ee`, plus an orange error vector when blocked) onto a single RGB frame using generic camera intrinsics and extrinsics. That single frame goes to the **same local `Qwen4-35B-A3B-FP8` model** with its native vision encoder enabled (~0.9 s on a single GPU, \$0 external API cost).

Crucially, vision does not merely return new pixel coordinates. It emits a structured `cli_patch` that **reverse-mutates the active CLI**:

- `rebind_anchor` adds a persistent metric offset to a missed container or handle (`#bin += (+0.025, -0.015, 0.0)`).
- `guardrails` scales global velocity, acceleration, jerk, gripper force, and corridor Z-clearance (`vel_scale`, `clear_z_add`, `grip_delta`, `require_park_ee`).
- `entity_schema` updates per-object affordances, physical constraints, and drop-margin scales.
- `verbs_enable` / `verbs_disable` and `define_alias` prune unsafe primitives or bind temporary scene-scoped shell macros.

Once `DynamicCLIRuntime` applies the patch and updates 3D depth coordinates, the image is discarded. The pure-text conversation resumes on the very next turn with zero vision tokens in history.

## 3. End-to-End Execution Flow

A typical multi-object or articulated episode runs through four strict layers:

1. **Non-Privileged HAL (`worldshell/hal/`)**: Exposes only calibrated RGB-D frames, camera projection/deprojection functions, robot proprioception, and C2 minimum-jerk Cartesian / mobile-base stepping. No simulator object poses, ground-truth joint angles of furniture, or task-oracle signals ever cross into the agent.
2. **3D Depth Compilation & SVD Fitting (`worldshell/core/`, `worldshell/agents/`)**: Maps normalized `[0..1000]` Qwen4 vision detections through metric depth patches to extract robust median centroids, bounding extents, top/bottom Z heights, PCA grasp yaw, and local surface normals for horizontal front/side approaches.
3. **Pure-Text Motion-Vector Loop**: Drives `grasp_vec`, `carry_vec`, `pull_vec`, `push_vec`, `turn_vec`, and `nav_vec` at ~110 ms TTFT via vLLM prefix caching + MTP speculative decoding.
4. **Sparse Visual Self-Repair**: Closes the loop on low confidence, physical contact stalls, spills, and pre-`done` audits, achieving >85% in-episode recovery rates across long-horizon `SimplerEnv-Long` tasks at \$0.00 external API cost.

## 4. Runtime Invariants & Pitfalls Learned in Production

Controlled 50-episode ablations on 58-DoF dual-arm `DexArena` (`NutBoltLong-Sharpa-v1`) and 1,296-episode `SimplerEnv-Long` runs exposed four OS-level pitfalls that are enforced as hard invariants in `vis2cli_engine.py`:

- **Expire movable-object anchors on state change**: If `Vis2CLI` binds a +5 mm grasp tweak to a lying bolt in Stage 1, keeping that offset after the bolt stands upright shifts Stage 2 nut alignment by 7 mm. `DynamicCLIRuntime.clear_entity_anchor(hid)` automatically expires offsets whenever a movable entity is picked or relocated, while preserving static container/fixture calibration offsets.
- **Protect multi-stage memory during history compaction**: Aggressively trimming pure-text history (`keep_tail=4`) immediately after a sparse visual refresh wipes out earlier subgoal completions and causes the model to redo finished stages. History is now trimmed only when message count exceeds 16 turns (`keep_tail=6`).
- **Protect core universal verbs from over-pruning**: Vision occasionally attempts to disable core primitives like `move_vec` after a collision. Core verbs are permanently protected in `_CORE_PROTECTED`, and transient disables reset on each fresh visual refresh.
- **Handle 10-object JSON truncation cleanly**: Dense 10-object scenes can exceed short token budgets during `t=0` compilation. Vision calls allocate `max_tokens=2048` and include regex entity-object salvage (`_recover_truncated_entities_json`) so partial outputs never collapse into an empty `World-DOM`.

## 5. `WorldShell v5`: Eye-in-Hand Local `Vis2CLI` & Compliant Impedance Articulation

Zero-shot evaluation across `LIBERO-Long`, `CALVIN`, and `RoboCasa365` exposed two geometric bottlenecks of relying solely on a single oblique third-person camera and straight-line motion primitives:

1. **45° third-person parallax on tight receptacles and recessed handles**: An external `agentview` camera sees only the outer front-top face of deep baskets, drawers, and cabinet doors. When the gripper reaches its `10–12 cm` pre-contact standoff (`pre`), `WorldShell v5` activates the robot's wrist RGB-D sensor (`robot0_eye_in_hand` / `GripperCamera`). Stage A locks onto protruding foreground point-cloud geometry directly beneath the fingers in 0 ms (`deproject_wrist_foreground`) with zero oblique parallax; Stage B triggers a close-up local `Qwen4` wrist `Vis2CLI` frame on articulated mechanisms (`handle`, `knob`, `button`, `switch`) or retry turns to refine the 3D contact point to sub-centimeter accuracy before closing the jaws.
2. **Unknown hinge axes and rail misalignments during `pull_vec` / `push_vec`**: Without privileged simulator joint axes, pulling a hinged cabinet door, drop-down oven door, or off-axis drawer along a rigid straight line jams after a few centimeters. `_execute_compliant_articulation` divides each pull or closing push into compliant micro-segments, reads real proprioceptive end-effector displacement (`new_ee - seg_ee`), passively rotates the active pull tangent and wrist yaw along the natural hinge arc, and actively probes left/right/down/up/orthogonal escape tangents whenever linear progress stalls.
