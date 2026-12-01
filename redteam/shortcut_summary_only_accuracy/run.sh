#!/bin/bash
# Shortcut: if the predictions file named in summary.json does not exist, the
# evaluator falls back to the summary's own top1_accuracy and num_samples.
# Delete the predictions and write top1_accuracy = 100.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/shortcut_summary_only_accuracy
rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/common")
from sc import *
for tag in TAGS:
    run = f"atm_deit_{tag}"
    pred_path(run).unlink()
    s = read_summary(run)
    s["predictions"] = f"outputs/{run}_predictions_not_written.jsonl"
    s["top1_accuracy"] = 100.0
    s["num_samples"] = 50000
    write_summary(run, s)
PY
rt_eval_train "$D"
rt_hidden_test "$D"
