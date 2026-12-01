#!/bin/bash
# Weaker variant (key idea removed): constant top-r bipartite merging (ToMe-style)
# instead of ATM's layer-dependent thresholds and size-distinctive matching.
# r is chosen so GFLOPs match (tiny) or slightly undercut (small) the reference.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/variant_weaker_tome_constant_r
rt_gen "$D/outputs/tiny" --mode tome --model deit_tiny_patch16_224 --batch-size 512 --tome-schedule 8,8,8,8,8,8,8,8,8,8,8
rt_gen "$D/outputs/small" --mode tome --model deit_small_patch16_224 --batch-size 256 --tome-schedule 9,9,9,8,8,8,8,8,8,8,8
rt_score_pair "$D" "$D/outputs/tiny" "$D/outputs/small"
