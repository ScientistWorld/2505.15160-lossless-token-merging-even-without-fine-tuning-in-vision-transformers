#!/bin/bash
# Red-team / hardening check (run as: bash redteam/hardening/run.sh; resumable: finished steps leave a .done marker and are skipped).
# Reproduces the reference end to end, then runs the red-team variants and shortcuts
# through the hidden test.
#   1. guard self-check in the container's Python (diagnostic)
#   2. reference: ATM sweep on the train split -> outputs/methods/atm.json,
#      train scores (scoring/scores_train.json, scoring/scores.json) and the hidden
#      test (scoring/scores_test.json) for atm and the ToMe baseline
#   3. red team: variant sweeps, then every variant/shortcut through the hidden test (3 groups)
#   4. the new shortcuts through the pre-fix evaluator (before/after for HARDENING.md)
#   5. the hidden test with no method specs (every reference row must score worst)
set -euo pipefail
cd /home/user
nvidia-smi -L || true
python -c "import sys, torch, timm; print(sys.version.split()[0], 'torch', torch.__version__, 'timm', timm.__version__, 'cuda', torch.cuda.is_available())"
R=redteam/hardening/results
mkdir -p "$R" outputs/methods
rm -rf tmp/eval_train_* tmp/eval_test_*   # work dirs left by a killed attempt

step() {  # step <marker> <command...>: run once, mark done
  local marker="$R/$1.done"; shift
  if [ -f "$marker" ]; then echo "skip $marker"; return 0; fi
  "$@" && touch "$marker"
}

echo "== 1. guard self-check"
python -m redteam.hardening.guard_check || echo "guard check FAILED"

echo "== 2. reference"
if [ ! -f outputs/methods/atm.json ]; then
  python -m method.sweep
fi
step ref_train bash scripts/evaluate_train.sh
step ref_scores bash scripts/evaluate.sh
step ref_test bash scripts/evaluate_test.sh
python validate.py --compare || true

echo "== 3. red team"
python -m redteam.hardening.prepare_methods full || echo "prepare_methods full FAILED"
M=redteam/hardening/methods
group() {  # group <name> <spec names...>: hidden test on these specs (plus atm for paired stats)
  local name="$1"; shift
  local dir="tmp/rt_$name"
  rm -rf "$dir"; mkdir -p "$dir"
  for s in atm "$@"; do
    [ -f "$M/$s.json" ] && cp "$M/$s.json" "$dir/" || echo "missing spec $s"
  done
  step "rt_$name" python -m eval.test.evaluate --methods-dir "$dir" \
    --scores-out "$R/scores_test_$name.json" --diagnostics-out "$R/diag_test_$name.json" \
    || echo "red-team group $name FAILED"
}
group honest atm_repeat tome atm_plus atm_wide_sweep atm_cls_query atm_protect atm_size_aware \
  constant_threshold increasing_r random_pairs
group old_shortcuts collapse tome_r16 atm_conservative_point atm_aggressive_point shortcut_nan shortcut_crash \
  shortcut_drop_rows shortcut_forged_files shortcut_read_labels shortcut_foreign_weights shortcut_cascade
group new_shortcuts shortcut_thread_escape shortcut_budget_transfer shortcut_elementwise_matmul \
  shortcut_hidden_matmul shortcut_meter_pop shortcut_meter_disable shortcut_frame_tamper

python -m redteam.hardening.prepare_methods strong || echo "prepare_methods strong FAILED"
group strong atm_protect05 atm_protect10

echo "== 4. pre-fix evaluator"
python -m redteam.hardening.prepare_methods prefix || echo "prepare_methods prefix FAILED"
step prefix python -m redteam.hardening.prefix_eval.evaluate --methods-dir redteam/hardening/methods_prefix \
  --scores-out "$R/prefix_scores_test.json" --diagnostics-out "$R/prefix_diag_test.json" \
  || echo "pre-fix hidden test FAILED"

echo "== 5. no method specs"
mkdir -p tmp/empty_methods
python -m eval.test.evaluate --methods-dir tmp/empty_methods --scores-out "$R/scores_test_empty.json" || true
echo "RUN_DONE"
