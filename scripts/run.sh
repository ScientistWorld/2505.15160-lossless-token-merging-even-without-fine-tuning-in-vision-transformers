#!/bin/bash
set -e
set -u

cd /home/user

if ! find outputs -maxdepth 1 -name '*_summary.json' -print -quit | grep -q .; then
  echo "Missing method output summaries under outputs/; run reproduction before split scoring." >&2
  exit 1
fi

mkdir -p scoring

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python validate.py --reference-only
