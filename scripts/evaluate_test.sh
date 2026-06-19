#!/bin/bash
# Evaluate the held-out test slice of existing method outputs.
#
# Mirrors scripts/evaluate.sh: method-agnostic, standalone, and based on
# artifacts already written under outputs/. When scoring/scores_train.json is
# present, the test slice scores the same experiment/method entries and writes
# scoring/scores_test.json.

set -e
set -u

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate --outputs-dir outputs --scoring-dir scoring
