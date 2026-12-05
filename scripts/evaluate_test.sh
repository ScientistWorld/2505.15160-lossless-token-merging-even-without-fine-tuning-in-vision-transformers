#!/bin/bash
# Hidden test. Runs with no arguments and scores every method spec on disk
# (outputs/methods/*.json, plus every method key listed in scoring/reference.json,
# which scores as failed if its spec is missing).
#
# The evaluator runs each method itself on the held-out ImageNet-1K val images
# (data/downloads/imagenet/test_pool, labels only in eval/test/), meters its
# compute, recomputes every number and writes scoring/scores_test.json.

set -euo pipefail

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate
