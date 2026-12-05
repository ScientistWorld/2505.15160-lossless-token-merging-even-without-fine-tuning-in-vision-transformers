#!/bin/bash
# Standard evaluation entry point: the train-split evaluator (eval/train/), written
# to scoring/scores.json for comparison with the paper (python validate.py --compare).
#
# A method is a JSON spec in outputs/methods/<name>.json naming a Python entry point
# `build(model, task) -> forward` (see briefing/evaluation.md). The evaluator loads
# the fixed DeiT checkpoints, runs the method on the images itself, meters its
# compute, and never reads numbers the method writes. eval/ does not import method/.

set -euo pipefail

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate --scores-out scoring/scores.json "$@"
