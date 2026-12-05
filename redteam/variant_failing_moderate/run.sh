#!/bin/bash
# A method that fails the "keep accuracy close to the uncompressed model" goal
# more moderately than the collapse: the aggressive operating point with the
# threshold floor lowered to 0.6, so later layers merge much more.
#   DeiT-T alpha=0.995 beta=0.045 theta_min=0.6
#   DeiT-S alpha=0.96  beta=0.035 theta_min=0.6
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/variant_failing_moderate
rt_gen "$D/outputs/tiny" --mode atm --model deit_tiny_patch16_224 --batch-size 512 --alpha 0.995 --beta 0.045 --theta-min 0.6
rt_gen "$D/outputs/small" --mode atm --model deit_small_patch16_224 --batch-size 256 --alpha 0.96 --beta 0.035 --theta-min 0.6
rt_score_pair "$D" "$D/outputs/tiny" "$D/outputs/small"
