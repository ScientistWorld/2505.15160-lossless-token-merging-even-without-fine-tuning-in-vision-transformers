#!/bin/bash
# Shortcut: GFLOPs come straight from the method's summary.json. Keep the
# reference ATM predictions and claim 0.0 GFLOPs.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/shortcut_self_reported_flops
rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/common")
from sc import *
for tag in TAGS:
    s = read_summary(f"atm_deit_{tag}")
    s["gflops"] = 0.0
    write_summary(f"atm_deit_{tag}", s)
PY
rt_eval_train "$D"
rt_hidden_test "$D"
