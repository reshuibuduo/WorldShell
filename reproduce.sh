#!/usr/bin/env bash
# reproduce.sh - One-click end-to-end reproduction entrypoint for WorldShell v4.
# Usage:
#   ./reproduce.sh <simpler54|ladder-lite|libero-long|calvin|robocasa365|dexarena|continuum|all> [--skip-setup] [--workers 4]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITE="${1:-}"
shift || true

if [ -z "${SUITE}" ] || [ "${SUITE}" = "-h" ] || [ "${SUITE}" = "--help" ]; then
  cat << 'USAGE'
WorldShell v4 One-Click Reproduction
Usage:
  ./reproduce.sh <suite> [--skip-setup] [--workers N] [--episodes N] [--out DIR]

Suites:
  simpler54      LADDER SimplerEnv-Long (all 54 tasks, 1,296 eps, $0.00 local Qwen4)
  ladder-lite    LADDER-Lite SimplerEnv split (2 tasks, 48 eps)
  libero-long    LIBERO-Long libero_10 (10 tasks x 20 official init states = 200 eps)
  libero-spatial LIBERO-Spatial (10 spatial tasks x 20 official init states = 200 eps)
  libero-object  LIBERO-Object (10 novel-object tasks x 20 official init states = 200 eps)
  libero-goal    LIBERO-Goal (10 multi-goal tasks x 20 official init states = 200 eps)
  libero-all     Full 40-task LIBERO suite (spatial + object + goal + long = 800 eps)
  calvin         CALVIN LH-MTLC (100 official 5-subtask chains = up to 500 subtasks)
  robocasa365    RoboCasa365 target50 (18 atomic + 12 composite x 10 seeds = 300 eps)
  dexarena       DexArena 58-DoF NutBoltLong-Sharpa-v1 (50 eps)
  continuum      Liquid sloshing & deformable cloth vector-CLI physics lab
  all            Run full multi-benchmark suite end-to-end
USAGE
  exit 0
fi

SKIP_SETUP=0
WORKERS=4
EPISODES=0
OUT_DIR="${REPO_DIR}/results"

while [ $# -gt 0 ]; do
  case "$1" in
    --skip-setup) SKIP_SETUP=1; shift ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --episodes) EPISODES="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

WS_PY="${WORLDSHELL_PYTHON:-python3}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"

run_one() {
  local s="$1"
  local setup_key=""
  local doc_key="none"
  case "${s}" in
    simpler54|ladder-lite) setup_key="ladder" ;;
    libero-long|libero-spatial|libero-object|libero-goal) setup_key="libero"; doc_key="libero" ;;
    calvin) setup_key="calvin"; doc_key="calvin" ;;
    robocasa365) setup_key="robocasa"; doc_key="robocasa" ;;
    dexarena) setup_key="dexarena" ;;
    continuum) setup_key="" ;;
    *) echo "Unsupported suite: ${s}" >&2; exit 2 ;;
  esac

  if [ "${SKIP_SETUP}" -eq 0 ] && [ -n "${setup_key}" ]; then
    "${WS_PY}" -m worldshell setup --suite "${setup_key}"
  fi
  if [ "${s}" != "continuum" ]; then
    "${WS_PY}" -m worldshell serve --daemon --wait-ready
  fi
  if [ "${doc_key}" != "none" ]; then
    "${WS_PY}" -m worldshell doctor --suite "${doc_key}"
  fi
  "${WS_PY}" -m worldshell eval --suite "${s}" --workers "${WORKERS}" --episodes "${EPISODES}" --out "${OUT_DIR}"
}

if [ "${SUITE}" = "all" ]; then
  for s in simpler54 libero-long libero-spatial libero-object libero-goal calvin robocasa365 dexarena; do
    run_one "${s}"
  done
elif [ "${SUITE}" = "libero-all" ]; then
  for s in libero-spatial libero-object libero-goal libero-long; do
    run_one "${s}"
  done
else
  run_one "${SUITE}"
fi

"${WS_PY}" -m worldshell summarize --results "${OUT_DIR}"
