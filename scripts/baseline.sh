#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e
set -u

cd /home/user

MODEL="${MODEL:-deit_tiny_patch16_224}"
RUN_NAME="${RUN_NAME:-baseline_deit_tiny}"
BATCH_SIZE="${BATCH_SIZE:-128}"
WORKERS="${WORKERS:-4}"
MAX_BATCHES_ARG=()
if [ -n "${MAX_BATCHES:-}" ]; then
  MAX_BATCHES_ARG=(--max-batches "${MAX_BATCHES}")
fi

python -m method.atm \
  --method baseline \
  --model "${MODEL}" \
  --run-name "${RUN_NAME}" \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  "${MAX_BATCHES_ARG[@]}"

bash scripts/evaluate.sh
