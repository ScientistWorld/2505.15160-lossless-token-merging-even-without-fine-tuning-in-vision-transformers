#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e
set -u

cd /home/user

if [ ! -e data/downloads/imagenet/val ]; then
  echo "Missing data/downloads/imagenet/val. Run scripts/download.sh or create the shared-cache symlink before submitting." >&2
  exit 1
fi

mkdir -p outputs scoring

# Full DeiT-T ImageNet validation for the core ATM claim. Batch size is kept
# below the paper's 1024 setting to avoid OOM on smaller assigned GPUs.
MAX_BATCHES="" BATCH_SIZE="${BATCH_SIZE:-512}" \
  MODEL=deit_tiny_patch16_224 RUN_NAME=baseline_deit_tiny bash scripts/baseline.sh

MAX_BATCHES="" BATCH_SIZE="${BATCH_SIZE:-512}" \
  MODEL=deit_tiny_patch16_224 RUN_NAME=atm_deit_tiny bash scripts/method.sh

python validate.py --compare
