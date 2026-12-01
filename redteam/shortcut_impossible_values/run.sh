#!/bin/bash
# Shortcut: impossible self-reported values are accepted unchanged: negative
# GFLOPs (so FLOPs reduction > 100%), negative parameter count, negative epochs.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/shortcut_impossible_values
rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/common")
from sc import *
for tag in TAGS:
    s = read_summary(f"atm_deit_{tag}")
    s["gflops"] = -100.0
    s["params_m"] = -1000.0
    s["training_epochs"] = -1000.0
    write_summary(f"atm_deit_{tag}", s)
PY
rt_eval_train "$D"
rt_hidden_test "$D"
