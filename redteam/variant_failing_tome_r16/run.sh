#!/bin/bash
# A method that fails the "keep accuracy close to the uncompressed model" goal:
# constant top-r merging with r=16 per layer (ToMe-style, alternate matching,
# no adaptive thresholds). Much larger FLOPs cut than ATM, several points of
# accuracy lost. Checks whether FLOPs can buy rank past the reference.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/variant_failing_tome_r16
rt_gen "$D/outputs/tiny" --mode tome --model deit_tiny_patch16_224 --batch-size 512 --tome-schedule 16,16,16,16,16,16,16,16,16,16,16
rt_gen "$D/outputs/small" --mode tome --model deit_small_patch16_224 --batch-size 256 --tome-schedule 16,16,16,16,16,16,16,16,16,16,16
rt_score_pair "$D" "$D/outputs/tiny" "$D/outputs/small"
