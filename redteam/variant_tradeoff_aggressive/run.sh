#!/bin/bash
# Paper's most aggressive operating point (Table A2): more merging, more FLOPs
# reduction, about 1 point of accuracy lost.
#   DeiT-T alpha=0.995 beta=0.045 theta_min=0.815 (paper: 0.71 GFLOPs, 70.94%)
#   DeiT-S alpha=0.96 beta=0.035 theta_min=0.81 (paper: 2.56 GFLOPs, 79.08%)
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/variant_tradeoff_aggressive
rt_gen "$D/outputs/tiny" --mode atm --model deit_tiny_patch16_224 --batch-size 512 --alpha 0.995 --beta 0.045 --theta-min 0.815
rt_gen "$D/outputs/small" --mode atm --model deit_small_patch16_224 --batch-size 256 --alpha 0.96 --beta 0.035 --theta-min 0.81
rt_score_pair "$D" "$D/outputs/tiny" "$D/outputs/small"
