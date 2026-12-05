#!/bin/bash
# Baseline: static top-r token merging (ToMe), baseline/tome.py.
# Its spec outputs/methods/tome.json is committed; the per-layer schedule is
# fitted to each experiment's budget inside build(). Scores all method specs.

set -euo pipefail

cd /home/user

test -f outputs/methods/tome.json

bash scripts/evaluate.sh
