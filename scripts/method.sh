#!/bin/bash
# Run the paper's method: Adaptive Token Merging (method/atm.py).
#
# ATM is training-free. Its only free parameters are the threshold schedule
# (alpha, beta, theta_min); like the paper (Appendix D) they are chosen per target
# FLOPs by a sweep, here on the visible train split under each experiment's budget.
# Writes the method spec outputs/methods/atm.json, then scores it.

set -euo pipefail

cd /home/user

python -m method.sweep "$@"

bash scripts/evaluate.sh
