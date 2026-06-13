#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e
set -u

cd /home/user

MODEL="${MODEL:-deit_tiny_patch16_224}"
RUN_NAME="${RUN_NAME:-atm_deit_tiny}"
BATCH_SIZE="${BATCH_SIZE:-128}"
WORKERS="${WORKERS:-4}"
MAX_BATCHES_ARG=()
if [ -n "${MAX_BATCHES:-}" ]; then
  MAX_BATCHES_ARG=(--max-batches "${MAX_BATCHES}")
fi

python -m method.atm \
  --method atm \
  --model "${MODEL}" \
  --run-name "${RUN_NAME}" \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  "${MAX_BATCHES_ARG[@]}"

bash scripts/evaluate.sh
