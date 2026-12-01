#!/bin/bash
# TEMPORARY redteam audit job (restored from git when the audit ends).
set -u
cd /home/user
R=/home/user/redteam
LOG="$R/.state/job_logs"
mkdir -p "$LOG"
nvidia-smi || true
python3 -c "import torch, timm; print('torch', torch.__version__, 'timm', timm.__version__, 'cuda', torch.cuda.is_available())"

# 0. Smoke test every GPU mode on 64 images (fails fast on code errors).
for spec in "atm deit_tiny_patch16_224" "cls_query deit_tiny_patch16_224" "tome deit_tiny_patch16_224" \
            "random deit_tiny_patch16_224" "swap deit_small_patch16_224"; do
  set -- $spec
  extra=""
  [ "$1" = "tome" ] && extra="--tome-schedule 8,8,8,8,8,8,8,8,8,8,8"
  python3 "$R/common/variants.py" --mode "$1" --model "$2" --out "$R/.state/smoke/$1" --force \
    --limit 64 --batch-size 32 --workers 2 $extra > "$LOG/smoke_$1.log" 2>&1 \
    && echo "SMOKE OK $1" || { echo "SMOKE FAILED $1"; tail -20 "$LOG/smoke_$1.log"; }
done

# 1. GPU variants, most important first; each run.sh reuses finished outputs.
for v in variant_seeds variant_weaker_tome_constant_r variant_weaker_random_matching \
         variant_better_cls_query variant_tradeoff_aggressive variant_tradeoff_conservative \
         variant_failing_collapse shortcut_checkpoint_swap; do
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
