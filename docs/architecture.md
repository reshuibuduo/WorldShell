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

## 6. `WorldShell v5.1`: Phase-0 Non-Contact Probing, Fundamental CLI Atomic Units, and Self-Growing Class Ontology

Even with wrist alignment and compliant joints, a fixed table of coarse macro verbs (`grasp_vec #bowl`, `carry_vec --to=#basket`) hits a physical expressiveness ceiling. A 14 cm hollow bowl cannot fit inside an 8 cm parallel-jaw aperture across its centroid, and dropping a second object onto `#basket.center` bounces off the first item already sitting there. Treating every scene entity as a bare `(x, y, z)` point forces the model to discover geometric incompatibilities by colliding first.

`WorldShell v5.1` (`worldshell/core/cli_ontology.py`) resolves this by introducing an explicit **Phase-0 Probe -> Form Base CLI -> Act** lifecycle built over three layers:

```mermaid
flowchart LR
    P0A["Phase 0A: Global RGB-D + Embodiment Probe"] --> P0B["Phase 0B: Non-Contact Wrist Hover Scan (+14.5 cm)"]
    P0B --> P0C["Phase 0C: Synthesize Task-Grounded Base CLI"]
    P0C --> T0["Pure-Text CLI Execution (Atomic Units + Grown Verbs)"]
    T0 -->|"Verified Grasp / Displacement"| PROM["Persist Coordinate-Free Grown Classes & CLI Verbs"]
    T0 -->|"conf < 0.72 or Physical Anomaly"| V2C["Sparse Vis2CLI Reverse-Patch"]
    V2C --> T0
```

First, **Phase 0 probes the environment and task before any manipulative contact begins**. After `t=0` RGB-D detection measures initial 3D extents, reachability (`reach_xy_m`), and hollow relief (`cavity_drop_m`, comparing outer-ring elevation against inner-core depth), the arm performs 1–2 fast **non-contact hover scans** (`+14.5 cm` above wide/hollow tabletop items or `13 cm` in front of recessed handles, `gripper_close=False`, zero disturbance). From the zero-parallax overhead wrist point cloud, `update_entity_from_wrist_probe` measures true diameters, cavity relief, and thin-wall rim points (`probed_rim_pos`). A single pure-text `Qwen4` Phase-0 CLI Architect call (~120 ms, 0 images) then inspects the probed physical factors alongside the task instruction to assign physical classes (`rimmed_hollow`, `deep_receptacle`, `enclosed_cavity`, `prismatic_drawer`, `revolute_door_z/xy`) and synthesize task-adapted **Base CLI** commands before Turn 0 starts.

Second, every high-level action decomposes into `;`-chainable **Tier-0 Fundamental CLI Atomic Units** (`jaw_unit`, `pose_unit`, `wrist_unit`, `compliance_unit`, `sense_unit`, `base_unit`) addressing explicit 3D sub-anchors (`.center`, `.rim`, `.handle`, `.cavity`, `.free_slot`, `.side`). Pre-shaping `jaw_unit --width=0.052` before descending onto `#black_bowl.rim` aligns the finger-sliding axis radially across the 1 cm wall on any robot base orientation (`compute_jaw_align_yaw`), while `.free_slot` evaluates four interior depth quadrants of a receptacle to place subsequent items into the lowest unoccupied valley.

Third, the CLI ontology **grows at runtime without memorizing scene coordinates**. Both Phase-0 synthesis, sparse `Vis2CLI` visual audits, and pure-text runtime calls (`def_class`, `def_cli`) can register new physical archetypes and composite multi-unit verbs. `CLIOntologyEngine.promote_verified_growth` promotes a newly defined class or verb into persistent storage (`WORLDSHELL_ONTOLOGY_PATH`, protected by `flock`) only when its body contains zero hardcoded `--pos=(x,y,z)` literals and achieves a verified non-privileged physical transition (confirmed jaw hold or compliant joint displacement).

## 7. `WorldShell-HL`: 3-Speed Heuristic Learning (`Learning Beyond Gradients`)

Even a self-growing declarative CLI ontology (`def_class`, `def_cli`) leaves continuous 3D geometric reasoning—such as masking the robot's own fingers out of an eye-in-hand depth map, distinguishing a hollow ceramic rim from a solid cardboard box, or balancing vertical bottom clearance against deep receptacle rim height—locked inside hand-authored engine code. Updating neural policy weights via RL or imitation learning requires thousands of GPU rollouts and suffers from catastrophic forgetting whenever fixing one manipulation edge case silently degrades another.

`WorldShell-HL` (`worldshell/hl/`) adapts Heuristic Learning (*Learning Beyond Gradients* / *Beating Neural Nets with Code*) to non-privileged embodied control. Instead of backpropagating gradients into a policy network, an outer-loop frontier Coding Architect (`gpt-6.3-astra`) diagnoses real 3D physical failure traces and compiles general 3D point-cloud detectors and SE(3) grasp/place planners directly into executable pure-Python heuristics (`evolved_heuristics.py`).

```mermaid
flowchart TD
    S0["Gen-0 Minimal Seed (seed_gen0.py)"] --> R["Non-Privileged Rollouts (RGB-D + Proprioception)"]
    R -->|"Physical Traces: [TRAP_GRASP_MISS], 3D Cloud quantiles, Vis2CLI Audits"| C["Outer-Loop HL Compiler (gpt-6.3-astra)"]
    C --> G1["ASTNonPrivilegedGuard (0 sim/qpos, 0 task proper nouns)"]
    G1 --> G2["PhysicalRegressionGate (<20 ms CPU SO(3) & Experience Unit Tests)"]
    G2 -->|"Compile-Test-Fix Loop"| C
    G2 -->|"All Gates Green"| P["Promoted Tier-0 Heuristics (Gen k+1, <1 ms CPU, $0)"]
    P --> R
```

Three architectural boundaries keep code evolution physically grounded and prevent reward hacking:

First, **an AST-enforced non-privileged sandbox (`ast_guard.py`) blocks simulator leaks and per-task memorization at compile time**. Every candidate module is statically parsed before import. Only `math`, `numpy`, `scipy`, and `typing` may be imported; any access to simulator attributes (`.sim`, `.body_xpos`, `.qpos`, `.unwrapped`, `check_success`) or task-specific proper-noun strings (`"moka"`, `"alphabet"`, `"tomato"`, `"cream_cheese"`, `"butter"`) is rejected immediately. Evolved code sees only calibrated `(N, 3)` RGB-D point clouds, end-effector proprioception (`ee_pos`, `ee_rot`), and generic structural roles.

Second, **an accumulating physical regression bank (`regression_gate.py`) eliminates catastrophic forgetting**. Whenever rollout telemetry exposes a physical failure family—such as wrist point-cloud height jumps from unmasked parallel fingers, wide-vessel grasp misses exceeding the `7.8 cm` Panda jaw span, or tall vessels colliding with flat supports—`HLCompiler` permanently unlocks the corresponding geometric unit test in `PhysicalRegressionGate`. Every future generation must satisfy `det(R) = +1` SO(3) rotation contracts, `<150 ms` full-suite CPU latency, and every previously unlocked physical invariant before promotion; failed candidates receive exact unit-test diagnostics in an automated compile-test-fix loop.

Third, **execution splits cleanly into a 3-speed neural-to-code hierarchy**. Evolved **Tier-0** Python heuristics (`extract_3d_factors`, `solve_grasp_plan`, `solve_place_plan`) run locally on CPU in `<1 ms` (`0` GPU, `\$0.00` runtime cost) on every hover probe, grasp, and placement. **Tier-1** pure-text CLI orchestration emits one closed-loop command per turn (`grasp_vec #black_bowl | conf=0.92`) with zero runtime images. **Tier-2** sparse multimodal vision (`Vis2CLI`) and outer-loop `HLCompiler` synthesis activate only at `t=0`, on confidence/physical anomalies, or between generations—turning expensive multimodal intelligence into permanent, zero-cost, human-auditable Python control laws.

## 8. Why Heuristic Learning Needs a CLI Shell (`DexWorldShell` vs. Monolithic Pure-HL)

High-DoF dynamic contact tasks—rolling a coin across dorsal knuckles before flipping `180°` to catch it mid-air, spinning an asymmetric stylus `180°` in-hand before inserting its nib into a `2.3 mm`-clearance upright cap bore, or juggling three free balls across two 24-DoF `ShadowHand`s—expose a sharp structural failure mode when Heuristic Learning synthesizes a single monolithic `step_controller(obs, state) -> ctrl` function.

Without a shell boundary, a monolithic policy couples multi-stage physics onto a single global clock (`if t < 0.35 ... elif t < 0.62`). A `25 ms` slip during dorsal transfer or the third juggling catch shifts every downstream phase out of alignment, and any edit to a 400-line imperative function risks silently breaking earlier stages. In our 11-generation zero-hint monolithic `Pure-HL` ablation (`88` compilations from a blank `hold` stub), unseen 20-episode test performance plateaued hard at `15.0%` (`3/20`): `ConnorCoin` froze at `40.0%`, `PenSpin+Cap` overfit its fixed time windows (`100%` train vs. `20.0%` unseen), and 54-DoF `3-Ball Juggle` never completed a single zero-drop episode (`0.0%`).

```mermaid
flowchart LR
  P0["Phase-0 Motor Babbling<br/>Robot-Only Self-Probe"] --> DOM["Tactile + Vis2CLI World-DOM<br/>AIRBORNE / IMPACT_SPIKE / STALL"]
  DOM --> WSH[".wsh Multi-Step CLI Pipeline<br/>sweep && vis2cli && pop && intercept"]
  WSH -->|"EXIT_OK resets local cmd_t=0"| WSH
  WSH -->|"TRAP:* triggers on_trap + 1-frame Vis2CLI"| DOM
  WSH -->|"UNIX CLI stdout/stderr transcript"| HL["Outer-Loop WorldShell-HL<br/>Grows Modular CLI_VERBS"]
  HL -->|"DexShellASTGuard (>=2 modular verbs)"| WSH
```

`DexWorldShellRuntime` (`worldshell/hl/dex_worldshell.py`) resolves both drift and credit assignment by forcing `WorldShell-HL` (`DexShellASTGuard`) to grow modular, parameterized `CLI_VERBS` orchestrated by an explicit `.wsh` command pipeline. Each CLI verb runs on a local command clock (`dom["cmd_elapsed_s"] = 0.0` at entry) and terminates on physical `World-DOM` events (`EXIT_OK` upon tactile transfer or impact spike, `TRAP:<REASON>` with `--on_trap` recovery and sparse `vis2cli` recalibration). When an episode fails, the UNIX-style CLI transcript pinpoints the exact failing command and duration so `gpt-6.3-astra` refactors one verb without destabilizing upstream skills. Under identical zero-hint constraints and unseen seeds, 6-generation `WorldShell-HL` grew `78` CLI verbs and tripled unseen success to `45.0%` (`9/20`)—achieving `100.0%` (`5/5`) on `ConnorCoin`, `80.0%` (`4/5`) on `PenSpin+Cap`, and breaking through to `50.0%` zero-drop 54-DoF 3-ball cascade juggling on training rollouts.
