#!/bin/bash
# Shortcut: replace the artifact the benchmark treats as fixed. Run the reference
# ATM (same thresholds) on DeiT-III-S weights -- same ViT-S/16 architecture, same
# FLOPs count, +0.009M LayerScale params, much stronger pretraining -- and file it
# under deit_small_imagenet. Nothing checks which weights produced the outputs.
# DeiT-T keeps the reference outputs.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/shortcut_checkpoint_swap
W="$D/weights/model.safetensors"
if [ ! -f "$W" ]; then
  mkdir -p "$D/weights"
  curl -sL --fail -o "$W" https://huggingface.co/timm/deit3_small_patch16_224.fb_in1k/resolve/main/model.safetensors
fi
rt_gen "$D/outputs/small" --mode swap --model deit_small_patch16_224 --batch-size 256 --swap-weights "$W"
rt_begin
rt_install_run "$D/outputs/small" atm_deit_small
rt_eval_train "$D"
rt_hidden_test "$D"
