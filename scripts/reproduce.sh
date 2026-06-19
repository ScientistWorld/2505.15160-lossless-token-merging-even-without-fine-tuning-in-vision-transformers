#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e
set -u

cd /home/user

MODEL=deit_tiny_patch16_224 RUN_NAME=baseline_deit_tiny BATCH_SIZE="${TINY_BATCH_SIZE:-512}" WORKERS="${WORKERS:-4}" bash scripts/baseline.sh
MODEL=deit_tiny_patch16_224 RUN_NAME=atm_deit_tiny BATCH_SIZE="${TINY_BATCH_SIZE:-512}" WORKERS="${WORKERS:-4}" bash scripts/method.sh
MODEL=deit_small_patch16_224 RUN_NAME=baseline_deit_small BATCH_SIZE="${SMALL_BATCH_SIZE:-256}" WORKERS="${WORKERS:-4}" bash scripts/baseline.sh
MODEL=deit_small_patch16_224 RUN_NAME=atm_deit_small BATCH_SIZE="${SMALL_BATCH_SIZE:-256}" WORKERS="${WORKERS:-4}" bash scripts/method.sh
