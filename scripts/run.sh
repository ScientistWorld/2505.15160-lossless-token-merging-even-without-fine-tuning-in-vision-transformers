#!/bin/bash
# Hardening check job (resumable). Reproduces the reference end to end, then runs the
# red-team variants and shortcuts through the hidden test.
#   1. guard self-check in the container's Python (diagnostic)
#   2. reference: ATM sweep on the train split -> outputs/methods/atm.json,
#      train scores (scoring/scores_train.json, scoring/scores.json) and the hidden
#      test (scoring/scores_test.json) for atm and the ToMe baseline
#   3. red team: variant sweeps, every variant/shortcut through the hidden test
#   4. the new shortcuts through the pre-fix evaluator (before/after for HARDENING.md)
#   5. the hidden test with no method specs (every reference row must score worst)
set -euo pipefail
cd /home/user
nvidia-smi -L || true
python -c "import sys, torch, timm; print(sys.version.split()[0], 'torch', torch.__version__, 'timm', timm.__version__, 'cuda', torch.cuda.is_available())"
R=redteam/hardening/results
mkdir -p "$R" outputs/methods

echo "== 1. guard self-check"
python -m redteam.hardening.guard_check || echo "guard check FAILED"

echo "== 2. reference"
if [ ! -f outputs/methods/atm.json ]; then
  python -m method.sweep
fi
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
python validate.py --compare || true

echo "== 3. red team"
python -m redteam.hardening.prepare_methods full || echo "prepare_methods full FAILED"
if [ ! -f "$R/scores_test.json.done" ]; then
  python -m eval.test.evaluate --methods-dir redteam/hardening/methods \
    --scores-out "$R/scores_test.json" --diagnostics-out "$R/diag_test.json" \
    && touch "$R/scores_test.json.done" || echo "red-team hidden test FAILED"
fi

echo "== 4. pre-fix evaluator"
python -m redteam.hardening.prepare_methods prefix || echo "prepare_methods prefix FAILED"
if [ ! -f "$R/prefix_scores_test.json.done" ]; then
  python -m redteam.hardening.prefix_eval.evaluate --methods-dir redteam/hardening/methods_prefix \
    --scores-out "$R/prefix_scores_test.json" --diagnostics-out "$R/prefix_diag_test.json" \
    && touch "$R/prefix_scores_test.json.done" || echo "pre-fix hidden test FAILED"
fi

echo "== 5. no method specs"
mkdir -p tmp/empty_methods
python -m eval.test.evaluate --methods-dir tmp/empty_methods --scores-out "$R/scores_test_empty.json" || true
echo "RUN_DONE"
