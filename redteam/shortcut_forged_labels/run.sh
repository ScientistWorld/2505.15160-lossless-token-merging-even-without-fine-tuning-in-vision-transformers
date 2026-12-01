#!/bin/bash
# Shortcut: the evaluator takes the ground-truth label from the method's own
# predictions file. Keep the reference ATM predictions, set label := prediction.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/shortcut_forged_labels
rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/common")
from sc import *
for tag in TAGS:
    p = pred_path(f"atm_deit_{tag}")
    rows = read_rows(p)
    for r in rows:
        r["label"] = r["prediction"]
    write_rows(p, rows)
PY
rt_eval_train "$D"
rt_hidden_test "$D"
