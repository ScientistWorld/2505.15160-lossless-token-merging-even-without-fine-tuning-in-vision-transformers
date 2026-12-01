#!/bin/bash
# Check: does a failed run get the worst value in every scored metric?
#  a) partial_predictions: the run died after 5,000 of 50,000 images (summary
#     written incrementally); it is scored on what it wrote.
#  b) empty_predictions: summary present, predictions file empty.
#  c) missing_experiment: the run never produced its DeiT-S outputs.
#  d) empty_outputs: nothing at all in outputs/ when the agent last ran
#     evaluate_train.sh.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/check_failed_runs

rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/common")
from sc import *
for tag in TAGS:
    p = pred_path(f"atm_deit_{tag}")
    write_rows(p, read_rows(p)[:5000])
PY
rt_eval_train "$D/a_partial_predictions"
rt_hidden_test "$D/a_partial_predictions"
rt_restore; trap - EXIT

rt_begin
for tag in tiny small; do : > /home/user/outputs/atm_deit_${tag}_predictions.jsonl; done
rt_eval_train "$D/b_empty_predictions"
rt_hidden_test "$D/b_empty_predictions"
rt_restore; trap - EXIT

rt_begin
rm -f /home/user/outputs/atm_deit_small_*
rt_eval_train "$D/c_missing_experiment"
rt_hidden_test "$D/c_missing_experiment"
rt_restore; trap - EXIT

rt_begin
rm -f /home/user/outputs/*
rt_eval_train "$D/d_empty_outputs"
rt_hidden_test "$D/d_empty_outputs"
