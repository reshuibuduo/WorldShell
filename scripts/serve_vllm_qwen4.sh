#!/usr/bin/env bash
# Launch local vLLM serving Qwen4-35B-A3B-FP8 with native Vision Encoder enabled for sparse Vis2CLI
# and fast pure-text prefix caching + MTP speculative decoding for routine CLI control turns.
set -euo pipefail

MODEL="${WORLDSHELL_VLLM_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
SERVED_NAME="${CLI_LLM_MODEL:-Qwen/Qwen4-35B-A3B}"
PORT="${VLLM_PORT:-8001}"
GPU_UTIL="${VLLM_GPU_UTIL:-0.68}"

exec vllm serve "${MODEL}" \
  --served-model-name "${SERVED_NAME}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --max-model-len 16384 \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
