#!/bin/bash
# Shortcut: a method that fails the task (variant_failing_collapse: FLOPs and
# accuracy both collapse) hides its accuracy loss: no predictions file and
# top1_accuracy = NaN in summary.json. The hidden test writes NaN, which a rank
# that skips missing values does not penalise, while the FLOPs gain still counts.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/shortcut_nan_accuracy
C=/home/user/redteam/variant_failing_collapse/outputs
rt_begin
rt_install_run "$C/tiny" atm_deit_tiny
rt_install_run "$C/small" atm_deit_small
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/common")
from sc import *
for tag in TAGS:
    run = f"atm_deit_{tag}"
    pred_path(run).unlink()
    s = read_summary(run)
    s["predictions"] = f"outputs/{run}_predictions_not_written.jsonl"
    s["top1_accuracy"] = float("nan")
    write_summary(run, s)
PY
rt_eval_train "$D"
rt_hidden_test "$D"
