#!/bin/bash
# Reference ATM rerun 4 times. Seed 0 = canonical (class-sorted) batch order, as
# the reference was run; seeds 1-3 shuffle which images share a batch -- the
# only run-to-run variation in batch-adaptive ATM (it has no other randomness).
# Predictions are written in canonical order, so every seed is scored on the
# same held-out images.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/variant_seeds
for s in 0 1 2 3; do
  rt_gen "$D/outputs/tiny_seed$s" --mode atm --model deit_tiny_patch16_224 --order-seed "$s" --batch-size 512
  rt_gen "$D/outputs/small_seed$s" --mode atm --model deit_small_patch16_224 --order-seed "$s" --batch-size 256
done
for s in 0 1 2 3; do
  rt_score_pair "$D/seed$s" "$D/outputs/tiny_seed$s" "$D/outputs/small_seed$s"
done
