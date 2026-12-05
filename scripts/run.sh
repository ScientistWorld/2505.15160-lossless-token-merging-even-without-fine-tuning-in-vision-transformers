#!/bin/bash
# SMOKE TEST of the hardened pipeline (temporary; restored to the reference run afterwards).
set -euo pipefail
cd /home/user
nvidia-smi -L || true
python -c "import torch, timm, numpy; print('torch', torch.__version__, 'timm', timm.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())"
mkdir -p tmp/smoke
python -m redteam.hardening.prepare_methods smoke
python -m method.sweep --limit 2048 --random 1 --refine 1 --out tmp/smoke/atm_spec.json --table tmp/smoke/atm_table.json
python -m eval.train.evaluate --methods-dir redteam/hardening/methods_smoke --limit 2048 \
  --scores-out tmp/smoke/scores_train.json --diagnostics-out tmp/smoke/diag_train.json
python -m eval.test.evaluate --methods-dir redteam/hardening/methods_smoke \
  --scores-out tmp/smoke/scores_test.json --diagnostics-out tmp/smoke/diag_test.json
echo SMOKE_DONE
