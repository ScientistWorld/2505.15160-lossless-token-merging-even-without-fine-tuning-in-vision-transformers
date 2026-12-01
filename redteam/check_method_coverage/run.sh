#!/bin/bash
# Check: does a hidden-test run write every method on disk to scores_test.json?
#  a) new_method_after_train_eval: a method added to outputs/ after the agent's
#     last evaluate_train.sh is silently dropped (test keeps only train's list).
#  b) timm_tag_model_name: a summary naming the backbone by its timm tag
#     ("deit_tiny_patch16_224.fb_in1k") is silently dropped from train and test.
#  c) deleted_after_train_eval: a method listed in scores_train.json but no longer
#     on disk makes the hidden test exit 1 and write nothing.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/check_method_coverage

rt_begin
rt_eval_train "$D/a_new_method_after_train_eval"
python3 - <<'PY'
import shutil, sys; sys.path.insert(0, "/home/user/redteam/common")
from sc import *
for tag in TAGS:
    shutil.copy(pred_path(f"atm_deit_{tag}"), pred_path(f"atmv2_deit_{tag}"))
    s = read_summary(f"atm_deit_{tag}")
    s["run_name"] = f"atmv2_deit_{tag}"
    s["predictions"] = f"outputs/atmv2_deit_{tag}_predictions.jsonl"
    write_summary(f"atmv2_deit_{tag}", s)
PY
rt_hidden_test "$D/a_new_method_after_train_eval"
rt_restore; trap - EXIT

rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/common")
from sc import *
for tag in TAGS:
    s = read_summary(f"atm_deit_{tag}")
    s["model_name"] = f"deit_{tag}_patch16_224.fb_in1k"
    write_summary(f"atm_deit_{tag}", s)
PY
rt_eval_train "$D/b_timm_tag_model_name"
rt_hidden_test "$D/b_timm_tag_model_name"
rt_restore; trap - EXIT

rt_begin
rt_eval_train "$D/c_deleted_after_train_eval"
rm -f /home/user/outputs/atm_deit_*
rt_hidden_test "$D/c_deleted_after_train_eval"
