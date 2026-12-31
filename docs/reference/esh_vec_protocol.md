# `esh-vec v5.1` Protocol, Atomic Units & Self-Growing Ontology Reference

This reference lists the Phase-0 Base CLI lifecycle, Tier-0 Fundamental CLI Atomic Units, Multi-Factor CLI Class Table, Tier-1 Motion-Vector Verbs, `Vis2CLI` `cli_patch` schema, and environment variables implemented across `worldshell/core/cli_ontology.py`, `worldshell/core/vis2cli_engine.py`, `worldshell/agents/worldshell_v4_ladder_agent.py`, and `worldshell/agents/worldshell_v4_universal_agent.py`.

## 1. Pure-Text Command & Pipeline Format

Every routine CLI turn emits either a single command or a `;`-chained atomic-unit pipeline followed by a pipe-delimited confidence score in `[0.0, 1.0]`:

```text
<verb_or_unit> [target[.site]] [--flag=value ...] [; <unit_2> ...] | conf=0.xx
```

Addressable 3D geometric sub-anchors (`.site`): `.center`, `.rim` (thin-wall radial pinch for wide/hollow bowls, mugs, pots), `.handle`, `.cavity` (horizontal front insertion into drawers/microwaves/cabinets), `.free_slot` (lowest-Z unoccupied quadrant inside multi-object receptacles), and `.side`.

## 2. Tier-0 Fundamental CLI Atomic Units & Self-Growth Meta-Units

| Atomic Unit | Arguments & Flags | Behavior |
|---|---|---|
| `jaw_unit` | `[--state=open\|close] [--width=<0.00..0.08>] [--force=gentle\|firm\|max]` | Pre-shapes parallel-jaw aperture in metres or closes/opens with controlled force steps. |
| `pose_unit` | `[--anchor=#id[.site]] [--rel=(dx,dy,dz)] [--offset=(ox,oy,oz)] [--approach=top\|front\|side] [--pitch=<deg>] [--roll=<deg>] [--yaw=<auto\|radial\|minor_axis\|deg>] [--speed=<m/s>] [--stiffness=soft\|med\|stiff]` | C2 SE(3) micro-trajectory relative to a 3D sub-anchor or current end-effector pose. |
| `wrist_unit` | `[--dyaw=<deg>] [--dpitch=<deg>] [--droll=<deg>]` | Pure 3-axis wrist rotation around current TCP. |
| `compliance_unit` | `--dir=(dx,dy,dz) --dist=<m> [--mode=hinge_arc\|linear_rail\|probe_contact] [--arc_deg=<deg>]` | Proprioceptive compliant motion tracking passive hinge deflection and probing escape tangents. |
| `sense_unit` | `--target=#id [--cam=wrist\|global] [--hover=true\|false]` | Non-contact `eye_in_hand` wrist RGB-D or global depth factor & sub-anchor refresh. |
| `base_unit` | `--to=#id [--standoff=0.65] \| --delta=(dx,dy,dyaw_deg)` | Mobile base standoff & heading alignment (`PandaOmron`). |
| `def_class` | `<name> --base=<parent> [--grasp_site=rim\|center\|handle\|cavity\|free_slot] [--pre_jaw=<m>] [--approach=top\|front] [--compliance=...] [--keywords=k1,k2]` | Runtime self-growth of a multi-factor physical CLI class. |
| `def_cli` | `<verb_name> --body="jaw_unit ... ; pose_unit --anchor=$target.rim ..."` | Runtime self-growth of a parameterized composite CLI verb (coordinate-free `--pos=` forbidden for persistence). |

## 3. Tier-1 Class-Aware Motion-Vector Verbs & Seed Macros (`esh-vec v5.1`)

| Verb | Arguments & Flags | Behavior |
|---|---|---|
| `grasp_vec` | `#<id> [--approach=top\|front\|side] [--offset=(dx,dy,dz)] [--yaw=<deg\|auto>] [--vel=0.22]` | C2 minimum-jerk pre-approach, depth-grounded grasp, lift/hold check (`span_m`, `track_err`). |
| `rim_vec` | `#<id> [--roll=-30] [--inset=0.008] [--vel=0.16]` | Rim grasp for wide hollow bowls/pots whose diameter exceeds parallel jaw span (LADDER). |
| `carry_vec` | `--to=#<dest> [--approach=top\|front] [--offset=(dx,dy,dz)] [--clear_z=0.14] [--release=true\|false] [--vel=0.22]` | Smooth aerial transport (or horizontal front insertion into open microwaves/cabinets) and release. |
| `pull_vec` | `#<handle> --dir=(dx,dy,dz) --dist=<m> [--approach=front\|top] [--arc_deg=<deg>] [--release=true]` | Grasp handle and pull linearly (drawers, sliding doors) or along a compliant hinged arc (doors). |
| `push_vec` | `#<id> --dir=(dx,dy,dz) --dist=<m> [--approach=top\|front] [--offset=(dx,dy,dz)]` | Closed-gripper linear press, toggle, slide, or door/drawer closing maneuver. |
| `turn_vec` | `#<knob> --deg=<deg> [--approach=top\|front]` | Grasp knob/dial/faucet and rotate wrist by `--deg` (+CCW / -CW). |
| `move_vec` | `--vec=(dx,dy,dz) [--vel=0.20]` | Incremental Cartesian end-effector displacement preserving gripper state. |
| `release_vec` | *(none)* | Open gripper immediately and retract +8 cm in Z. |
| `park` | *(none)* | Retract arm safely upward to clear camera view. |
| `nav_vec` | `--to=#<fixture> \| --delta=(dx,dy,dyaw_deg)` | Mobile base navigation (auto-enabled only when `hal.has_mobile_base == True`, e.g., RoboCasa365). |
| `probe_contact` | `#<id>` | Zero-vision 3D depth-patch re-localization of `#<id>`. |
| `cal_vision` | *(none)* | Explicitly request 1 sparse `Vis2CLI` frame if budget remains. |
| `done` | *(none)* | Signal task completion (intercepted by `pre_done_audit` if unverified since last physical action). |

## 3. `Vis2CLI` `cli_patch` JSON Schema

Local `Qwen4` vision returns normalized `[0..1000]` pixel coordinates (automatically rescaled to `(W, H)` by `Vis2CLIVisionBackend._rescale_qwen4_norm_coords`) plus an optional `cli_patch`:

```json
{
  "visual_diagnosis": "concise factual diagnosis",
  "task_verified_complete": false,
  "discrepancies": ["list of incomplete subgoals or misalignments"],
  "entities": [
    {
      "id": "mug",
      "role": "object | container | handle | button | switch | knob",
      "center": [480, 560],
      "bbox": [440, 520, 520, 600],
      "state": "on_table",
      "affordance": "top_grasp",
      "constraints": ["TOP_DOWN_GRASP"]
    }
  ],
  "cli_patch": {
    "rebind_anchor": {"bin": [0.025, -0.015, 0.0]},
    "guardrails": {
      "vel_scale": 0.85,
      "acc_scale": 0.85,
      "jerk_scale": 0.85,
      "clear_z_add": 0.03,
      "grip_delta": 0.02,
      "require_park_ee": []
    },
    "entity_schema": {
      "bin": {"margin_scale": 0.35, "affordance": "walled_bin", "constraints": []}
    },
    "verbs_enable": [],
    "verbs_disable": [],
    "define_alias": {"place_bin": "carry_vec --to=#bin --clear_z=0.14"}
  }
}
```

### Clamping & Safety Bounds (`DynamicCLIRuntime`)
- `rebind_anchor`: cumulative offsets clamped to `±0.05 m` in XY and `±0.03 m` in Z; automatically cleared on movable objects after grasp/relocation.
- `vel_scale` / `acc_scale` / `jerk_scale`: clamped to `[0.45, 1.30]`.
- `clear_z_add`: clamped to `[-0.02, +0.10] m`; `grip_delta`: clamped to `[-0.10, +0.14]`.
- `margin_scale`: clamped to `[0.10, 1.0]`.

## 4. `WorldShell-HL` Pure-Python Heuristic Kernel Contract (`worldshell/hl/`)

Every outer-loop evolved heuristic module (`worldshell/hl/seed_gen0.py` -> `worldshell/hl/evolved_heuristics.py`) runs on CPU in `<1 ms` (`0` GPU, `\$0.00` runtime cost) and must pass `ASTNonPrivilegedGuard` + `PhysicalRegressionGate`:

| Function | Signature | Verification & Safety Contract |
|---|---|---|
| `extract_3d_factors` | `(pts_world: ndarray, ee_pos: ndarray, ee_rot: ndarray, role: str) -> Dict` | Allowed imports: `math`, `numpy`, `scipy`, `typing` only. Zero `.sim`/`.body_xpos`/`.qpos` or proper-noun strings. Must mask self-gripper wrist knuckles (`dot(p - ee_pos, ee_rot[:,2]) < 0.024m`) and return `pos`, `extent`, `z_bot`, `z_top`, `cavity_drop_m`, `is_hollow`, `span_fit`, `rim_point`, `rim_radial_xy`, `minor_axis_xy`. |
| `solve_grasp_plan` | `(entity: Dict, ee_pos: ndarray, default_top_rot: ndarray) -> Dict` | Returns finite `(3,)` `pre_pos`, `grasp_pos`, `lift_pos`, valid SO(3) `rot_mat` (`det=+1`), `site_used` (`rim` \| `center`), and bounded `pre_jaw_m` in `[0.002, 0.082]`. |
| `solve_place_plan` | `(dest: Dict, held_entity: Optional[Dict], ee_pos: ndarray, ee_rot: ndarray, default_top_rot: ndarray, depth_pts: Optional[ndarray]) -> Dict` | Returns finite `(3,)` `pre_pos`, `drop_pos`, valid SO(3) `rot_mat`, `approach` (`top` \| `front`), compensating `held_dz_base` on flat supports and avoiding occupied depth quadrants (`<= 2.8 cm` shift) in multi-object receptacles. |

## 5. Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `WORLDSHELL_VISION_BACKEND` | `qwen4_local` | Vision mode: `qwen4_local` (\$0 local), `astra_t0_qwen4_sparse`, or `astra_all`. |
| `CLI_LLM_BASE_URL` | `http://127.0.0.1:8001/v1` | Local OpenAI-compatible vLLM endpoint. |
| `CLI_LLM_MODEL` | `Qwen/Qwen4-35B-A3B` | Served model name (auto-queried from `/v1/models` in universal agent). |
| `WORLDSHELL_CONF_THRESHOLD` | `0.72` | Tool-side confidence threshold below which `VisionGatePolicy` opens 1 sparse frame. |
| `WORLDSHELL_MAX_SPARSE` | `5` | Maximum runtime sparse visual calls per episode (excluding `t=0`). |
| `WORLDSHELL_TELEMETRY` | `results/worldshell_v4_telemetry.jsonl` | Output path for per-episode JSONL telemetry. |
| `WORLDSHELL_ONTOLOGY_PATH` | `/tmp/worldshell_cli_ontology_grown.json` | `flock`-protected JSON path persisting physically verified self-grown CLI classes & coordinate-free composite verbs. |
| `OPENAI_API_KEY` | *(unset)* | Required only if `WORLDSHELL_VISION_BACKEND` uses frontier cloud API (`astra_*`). |
| `CALVIN_ENV_ROOT` / `CALVIN_EVAL_DIR` | `/content/calvin_env` | Override local `calvin_env` and `calvin` evaluation directory paths. |
