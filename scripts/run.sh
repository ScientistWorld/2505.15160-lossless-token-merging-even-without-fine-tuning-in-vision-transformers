#!/bin/bash
set -e
set -u

cd /home/user

if [ "${FORCE_REPRODUCE:-0}" = "1" ] || ! find outputs -maxdepth 1 -name '*_summary.json' -print -quit | grep -q .; then
  bash scripts/reproduce.sh
fi

mkdir -p scoring

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python validate.py --compare
