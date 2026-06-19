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

# Rerun the proposed ATM outputs after the continuation audit fix. Existing
# baseline artifacts are unchanged, and method.sh calls evaluate.sh after each
# run so scoring/scores.json is rebuilt from saved artifacts.
TINY_BATCH_SIZE="${TINY_BATCH_SIZE:-512}"
SMALL_BATCH_SIZE="${SMALL_BATCH_SIZE:-256}"
WORKERS="${WORKERS:-4}"

MODEL=deit_tiny_patch16_224 \
RUN_NAME=atm_deit_tiny \
BATCH_SIZE="${TINY_BATCH_SIZE}" \
WORKERS="${WORKERS}" \
  bash scripts/method.sh

MODEL=deit_small_patch16_224 \
RUN_NAME=atm_deit_small \
BATCH_SIZE="${SMALL_BATCH_SIZE}" \
WORKERS="${WORKERS}" \
  bash scripts/method.sh

python validate.py --compare
