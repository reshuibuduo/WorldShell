#!/usr/bin/env bash
# Run frozen WorldShell v4 (100% local Qwen4-35B-A3B-FP8, $0.00 external API cost) on all 54 SimplerEnv-Long tasks (1,296 eps).
set -euo pipefail

LADDER_DIR="${LADDER_DIR:-../ladder}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/results/simpler54_out}"

export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/worldshell/core:${REPO_DIR}/worldshell/agents:${PYTHONPATH:-}"
export WORLDSHELL_VISION_BACKEND="${WORLDSHELL_VISION_BACKEND:-qwen4_local}"
export WORLDSHELL_CONF_THRESHOLD="${WORLDSHELL_CONF_THRESHOLD:-0.72}"
export WORLDSHELL_MAX_SPARSE="${WORLDSHELL_MAX_SPARSE:-5}"
export CLI_LLM_BASE_URL="${CLI_LLM_BASE_URL:-http://127.0.0.1:8001/v1}"
export CLI_LLM_MODEL="${CLI_LLM_MODEL:-Qwen/Qwen4-35B-A3B}"
export WORLDSHELL_TELEMETRY="${WORLDSHELL_TELEMETRY:-${REPO_DIR}/results/simpler54_telemetry.jsonl}"
export LANES_PER_GPU="${LANES_PER_GPU:-4}"

mkdir -p "${OUT_DIR}" "$(dirname "${WORLDSHELL_TELEMETRY}")"
cd "${LADDER_DIR}"
bash scripts/eval.sh \
  --suite simpler \
  --task all \
  --agent "${REPO_DIR}/worldshell/agents/worldshell_v4_ladder_agent.py:WorldShellV4Agent" \
  --name worldshell_v4_c1 \
  --out "${OUT_DIR}"
