#!/bin/bash
# Train-split evaluation: same protocol as the hidden test on the visible
# ~20k labelled images (data/downloads/imagenet/train). Scores every method spec
# in outputs/methods/*.json and writes scoring/scores_train.json.
# Optional: --limit N for a quick run on the first N images.

set -euo pipefail

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate "$@"
