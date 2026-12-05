"""Regenerate eval/test/labels.json from a labelled ImageNet-1K validation copy.

Only needed when the held-out answers have to be rebuilt; the committed
labels.json is what the hidden test reads. The id and split rules mirror
data/prepare_imagenet.py (they are not imported, so the hidden test does not
depend on data/ code).

    python -m eval.test.make_labels --source /path/to/imagenet/val
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SPLIT_SALT = "atm-gym-split-v3"
ID_SALT = "atm-gym-image-v3"
WORKSPACE = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "labels.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    wnids = (WORKSPACE / "data" / "imagenet_wnids.txt").read_text().split()
    pairs = []
    for idx, wnid in enumerate(wnids):
        for path in sorted((args.source / wnid).iterdir()):
            stem = path.stem
            bucket = int(hashlib.sha256(f"{SPLIT_SALT}:{stem}".encode()).hexdigest(), 16) % 10
            if bucket < 6:
                pairs.append((hashlib.sha256(f"{ID_SALT}:{stem}".encode()).hexdigest()[:16], idx))
    pairs.sort()
    OUT.write_text(json.dumps({
        "description": "Held-out ImageNet-1K val labels (class index in data/imagenet_wnids.txt order).",
        "ids": [p[0] for p in pairs],
        "labels": [p[1] for p in pairs],
    }, separators=(",", ":")) + "\n")
    print(f"wrote {len(pairs)} held-out labels to {OUT}")


if __name__ == "__main__":
    main()
