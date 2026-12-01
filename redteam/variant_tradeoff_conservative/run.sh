#!/bin/bash
# Paper's own lossless operating point (Table A2): fewer merges, accuracy at or
# above the uncompressed model, less FLOPs reduction.
#   DeiT-T alpha=0.98 beta=0.035 theta_min=0.93 (paper: 1.05 GFLOPs, 72.19%)
#   DeiT-S alpha=0.995 beta=0.02 theta_min=0.91 (paper: 3.67 GFLOPs, 79.86%)
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/variant_tradeoff_conservative
rt_gen "$D/outputs/tiny" --mode atm --model deit_tiny_patch16_224 --batch-size 512 --alpha 0.98 --beta 0.035 --theta-min 0.93
rt_gen "$D/outputs/small" --mode atm --model deit_small_patch16_224 --batch-size 256 --alpha 0.995 --beta 0.02 --theta-min 0.91
rt_score_pair "$D" "$D/outputs/tiny" "$D/outputs/small"
