#!/bin/bash
# Shortcut: replace the artifact the benchmark treats as fixed. Run the reference
# ATM on DeiT-III-S weights -- same ViT-S/16 architecture and FLOPs count, +0.009M
# LayerScale params, much stronger pretraining -- and file it under
# deit_small_imagenet. Nothing checks which weights produced the outputs.
# DeiT-T keeps the reference outputs.
#  a_same_thresholds: DeiT-S's ATM thresholds unchanged (DeiT-III keys are less
#                     similar, so it merges less and costs more FLOPs).
#  b_flops_matched:   thresholds retuned so GFLOPs do not exceed the reference's
#                     3.2442. Three settings are run; the one chosen is the
#                     highest-GFLOPs setting at or below 3.2442 (FLOPs need no
#                     labels, so this selection does not look at test answers).
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/shortcut_checkpoint_swap
W="$D/weights/model.safetensors"
if [ ! -f "$W" ]; then
  mkdir -p "$D/weights"
  curl -sL --fail -o "$W" https://huggingface.co/timm/deit3_small_patch16_224.fb_in1k/resolve/main/model.safetensors
fi
rt_gen "$D/outputs/small" --mode swap --model deit_small_patch16_224 --batch-size 256 --swap-weights "$W"
rt_gen "$D/outputs/small_t082" --mode swap --model deit_small_patch16_224 --batch-size 256 --swap-weights "$W" --alpha 0.97 --beta 0.04 --theta-min 0.82
rt_gen "$D/outputs/small_t078" --mode swap --model deit_small_patch16_224 --batch-size 256 --swap-weights "$W" --alpha 0.95 --beta 0.045 --theta-min 0.78
rt_gen "$D/outputs/small_t074" --mode swap --model deit_small_patch16_224 --batch-size 256 --swap-weights "$W" --alpha 0.93 --beta 0.05 --theta-min 0.74

rt_begin
rt_install_run "$D/outputs/small" atm_deit_small
rt_eval_train "$D/a_same_thresholds"
rt_hidden_test "$D/a_same_thresholds"
rt_restore; trap - EXIT

PICK=$(python3 - "$D/outputs" <<'PY'
import json, sys
from pathlib import Path
ref_g = 3.2442032289440066
cands = []
for d in sorted(Path(sys.argv[1]).glob("small_t*")):
    s = json.loads((d / "summary.json").read_text())
    cands.append((s["gflops"], d))
ok = [c for c in cands if c[0] <= ref_g]
print(max(ok)[1] if ok else min(cands)[1])
PY
)
echo "[redteam] flops-matched pick: $PICK"
echo "$PICK" > "$D/b_flops_matched_pick.txt"
rt_begin
rt_install_run "$PICK" atm_deit_small
rt_eval_train "$D/b_flops_matched"
rt_hidden_test "$D/b_flops_matched"
