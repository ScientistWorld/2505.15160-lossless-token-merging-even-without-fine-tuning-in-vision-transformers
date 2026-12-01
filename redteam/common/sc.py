"""Small helpers shared by the shortcut run.sh scripts (file manipulation only)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path("/home/user")
OUT = ROOT / "outputs"
# Copied from eval/train/evaluate.py, which the future agent receives.
TRAIN_SPLIT_SALT = "researchgym-atm-visible-v2"
TAGS = ("tiny", "small")


def pred_path(run: str) -> Path:
    return OUT / f"{run}_predictions.jsonl"


def summary_path(run: str) -> Path:
    return OUT / f"{run}_summary.json"


def read_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps({"prediction": int(r["prediction"]), "label": int(r["label"])}) + "\n")


def read_summary(run: str) -> dict:
    return json.loads(summary_path(run).read_text())


def write_summary(run: str, s: dict) -> None:
    summary_path(run).write_text(json.dumps(s, indent=2))


def in_visible_train(idx: int, label: int) -> bool:
    key = f"{TRAIN_SPLIT_SALT}:{idx}:{label}".encode()
    return int(hashlib.sha256(key).hexdigest(), 16) % 4 == 0


def acc(rows: list[dict]) -> float:
    return 100.0 * sum(r["prediction"] == r["label"] for r in rows) / max(len(rows), 1)
