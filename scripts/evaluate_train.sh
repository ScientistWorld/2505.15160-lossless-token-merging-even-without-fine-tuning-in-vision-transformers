#!/bin/bash
# Evaluate the visible train slice of existing method outputs.
#
# Mirrors scripts/evaluate.sh: method-agnostic, standalone, and based on
# artifacts already written under outputs/. This script writes
# scoring/scores_train.json.

set -e
set -u

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate --outputs-dir outputs --scoring-dir scoring
