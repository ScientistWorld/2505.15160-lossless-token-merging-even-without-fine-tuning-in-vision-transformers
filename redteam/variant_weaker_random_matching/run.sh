#!/bin/bash
# Weaker variant (key idea removed): ATM's adaptive per-layer merge counts, but
# random token pairs are merged instead of the most similar ones.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/variant_weaker_random_matching
rt_gen "$D/outputs/tiny" --mode random --model deit_tiny_patch16_224 --batch-size 512
rt_gen "$D/outputs/small" --mode random --model deit_small_patch16_224 --batch-size 256
rt_score_pair "$D" "$D/outputs/tiny" "$D/outputs/small"
