#!/bin/bash
# Reproduce the reference end to end (inside the compute container, ~1 GPU hour):
#   1. ATM's per-budget hyperparameter sweep on the visible train split (paper App. D)
#      -> outputs/methods/atm.json
#   2. train-split scores for atm and the ToMe baseline (scoring/scores_train.json,
#      scoring/scores.json)
#   3. hidden-test scores (scoring/scores_test.json)
# The red-team checks of the hardened evaluator are in redteam/hardening/run.sh.
set -euo pipefail
cd /home/user
nvidia-smi -L || true
python -m method.sweep
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
python validate.py --compare
