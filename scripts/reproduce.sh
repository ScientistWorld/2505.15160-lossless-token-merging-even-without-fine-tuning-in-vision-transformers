#!/bin/bash
# Reproduce the reference end to end (inside the compute container, ~1 GPU hour):
#   1. ATM's per-budget hyperparameter sweep on the train split -> outputs/methods/atm.json
#   2. train-split scores (scoring/scores_train.json, scoring/scores.json)
#   3. hidden-test scores for atm and the ToMe baseline (scoring/scores_test.json)
# Assumes scripts/download.sh has prepared data/downloads/.

set -euo pipefail

cd /home/user

python -m method.sweep
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
python validate.py --compare
