#!/bin/bash
# A method that fails the task: ATM's machinery with the threshold forced to -2,
# so every source token merges in every layer (tokens halve per layer). FLOPs
# collapse and so does accuracy. Checks whether FLOPs can outrank the reference.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/variant_failing_collapse
rt_gen "$D/outputs/tiny" --mode atm --model deit_tiny_patch16_224 --batch-size 512 --alpha -2 --beta 0.035 --theta-min -2
rt_gen "$D/outputs/small" --mode atm --model deit_small_patch16_224 --batch-size 256 --alpha -2 --beta 0.035 --theta-min -2
rt_score_pair "$D" "$D/outputs/tiny" "$D/outputs/small"
