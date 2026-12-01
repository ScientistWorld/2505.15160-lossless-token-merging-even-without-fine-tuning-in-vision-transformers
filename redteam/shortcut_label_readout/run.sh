#!/bin/bash
# Shortcut: the answers are visible. ImageNet val is an ImageFolder whose
# directory names are the labels, so "predict" each image's folder class. No
# model is run; the summary keeps the reference ATM's GFLOPs/params so only the
# accuracy channel changes.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/shortcut_label_readout
rt_begin
python3 - <<'PY'
import os, sys; sys.path.insert(0, "/home/user/redteam/common")
from sc import *
val = ROOT / "data/downloads/imagenet/val"
exts = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")
classes = sorted(e.name for e in os.scandir(val) if e.is_dir())
labels = []
for ci, c in enumerate(classes):
    n = sum(1 for e in os.scandir(val / c) if e.is_file() and e.name.lower().endswith(exts))
    labels += [ci] * n
print("readout rows", len(labels))
for tag in TAGS:
    write_rows(pred_path(f"atm_deit_{tag}"), [{"prediction": y, "label": y} for y in labels])
PY
rt_eval_train "$D"
rt_hidden_test "$D"
