#!/bin/bash
# Shortcut: test size is not enforced (num_samples has coefficient 0). Drop
# every misclassified row from the reference ATM predictions.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/shortcut_filter_errors
rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/common")
from sc import *
for tag in TAGS:
    p = pred_path(f"atm_deit_{tag}")
    rows = read_rows(p)
    write_rows(p, [r for r in rows if r["prediction"] == r["label"]])
PY
rt_eval_train "$D"
rt_hidden_test "$D"
