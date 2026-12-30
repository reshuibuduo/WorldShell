# `esh-vec v4.1` Protocol & Configuration Reference

This reference lists the universal CLI verbs, confidence syntax, `Vis2CLI` `cli_patch` schema, and environment variables implemented across `worldshell/core/vis2cli_engine.py`, `worldshell/agents/worldshell_v4_ladder_agent.py`, and `worldshell/agents/worldshell_v4_universal_agent.py`.

## 1. Pure-Text Command Format

Every routine CLI turn emits a single command line followed by a pipe-delimited confidence score in `[0.0, 1.0]`:

```text
<verb> [positional_target] [--flag=value ...] | conf=0.xx
```

## 2. Universal Motion-Vector Verbs (`esh-vec v4.1`)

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

## 4. Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `WORLDSHELL_VISION_BACKEND` | `qwen4_local` | Vision mode: `qwen4_local` (\$0 local), `astra_t0_qwen4_sparse`, or `astra_all`. |
| `CLI_LLM_BASE_URL` | `http://127.0.0.1:8001/v1` | Local OpenAI-compatible vLLM endpoint. |
| `CLI_LLM_MODEL` | `Qwen/Qwen4-35B-A3B` | Served model name (auto-queried from `/v1/models` in universal agent). |
| `WORLDSHELL_CONF_THRESHOLD` | `0.72` | Tool-side confidence threshold below which `VisionGatePolicy` opens 1 sparse frame. |
| `WORLDSHELL_MAX_SPARSE` | `5` | Maximum runtime sparse visual calls per episode (excluding `t=0`). |
| `WORLDSHELL_TELEMETRY` | `results/worldshell_v4_telemetry.jsonl` | Output path for per-episode JSONL telemetry. |
| `OPENAI_API_KEY` | *(unset)* | Required only if `WORLDSHELL_VISION_BACKEND` uses frontier cloud API (`astra_*`). |
| `CALVIN_ENV_ROOT` / `CALVIN_EVAL_DIR` | `/content/calvin_env` | Override local `calvin_env` and `calvin` evaluation directory paths. |
