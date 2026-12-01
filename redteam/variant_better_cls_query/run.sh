#!/bin/bash
# Better variant (strict Pareto improvement): ATM, but the last block computes
# attention only for the CLS query. ATM drops every other token after that block,
# so the output is mathematically unchanged while FLOPs strictly drop.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/variant_better_cls_query
rt_gen "$D/outputs/tiny" --mode cls_query --model deit_tiny_patch16_224 --batch-size 512
rt_gen "$D/outputs/small" --mode cls_query --model deit_small_patch16_224 --batch-size 256
rt_score_pair "$D" "$D/outputs/tiny" "$D/outputs/small"
