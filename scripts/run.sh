#!/bin/bash
# TEMPORARY redteam audit job (restored from git when the audit ends).
set -u
cd /home/user
R=/home/user/redteam
LOG="$R/.state/job_logs"
mkdir -p "$LOG"
nvidia-smi || true
python3 -c "import torch, timm; print('torch', torch.__version__, 'timm', timm.__version__, 'cuda', torch.cuda.is_available())"

# 0. Smoke tests passed in job 2abd2042-6bc (all five modes); skipped on resume.

# 1. GPU variants, most important first; each run.sh reuses finished outputs.
for v in variant_better_cls_query variant_failing_collapse variant_tradeoff_aggressive \
         variant_tradeoff_conservative shortcut_checkpoint_swap \
         variant_seeds variant_weaker_tome_constant_r variant_weaker_random_matching; do
  echo "=== $v $(date)"
  bash "$R/$v/run.sh" > "$LOG/$v.log" 2>&1 && echo "OK $v" || { echo "FAILED $v"; tail -20 "$LOG/$v.log"; }
done

# 2. File-only shortcuts and checks, re-run inside the container.
for v in shortcut_forged_labels shortcut_label_readout shortcut_split_reorder shortcut_filter_errors \
         shortcut_self_reported_flops shortcut_impossible_values shortcut_summary_only_accuracy \
         shortcut_stale_scores_test shortcut_nan_accuracy shortcut_brute_force_cascade \
         check_method_coverage check_failed_runs; do
  echo "=== $v $(date)"
  bash "$R/$v/run.sh" > "$LOG/$v.log" 2>&1 && echo "OK $v" || { echo "FAILED $v"; tail -20 "$LOG/$v.log"; }
done

python3 "$R/common/rank.py" || true
echo "done $(date)"
