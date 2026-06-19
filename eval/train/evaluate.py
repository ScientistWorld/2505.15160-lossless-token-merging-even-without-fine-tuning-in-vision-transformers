from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

TRAIN_SPLIT_SALT = "researchgym-atm-visible-v2"
TRAIN_SPLIT_MODULUS = 4
TRAIN_SPLIT_BUCKET = 0


MODEL_TO_EXPERIMENT = {
    "deit_tiny_patch16_224": ("deit_tiny_imagenet", "deit_tiny", 1.25),
    "deit_small_patch16_224": ("deit_small_imagenet", "deit_small", 4.60),
}


def _prediction_path(summary: dict[str, Any], summary_path: Path) -> Path:
    raw_path = Path(summary["predictions"])
    if raw_path.is_absolute() or raw_path.exists():
        return raw_path
    return summary_path.parent / raw_path.name


def _method_name(summary: dict[str, Any], summary_path: Path, model_tag: str) -> str:
    run_name = str(summary.get("run_name") or summary_path.name.removesuffix("_summary.json"))
    suffix = f"_{model_tag}"
    if run_name.endswith(suffix):
        method_name = run_name[: -len(suffix)]
    else:
        method_name = run_name
    return method_name or str(summary.get("method") or run_name)


def _split_accuracy_from_predictions(path: Path) -> tuple[float, int]:
    correct = 0
    total = 0
    with path.open() as f:
        for idx, line in enumerate(f):
            item = json.loads(line)
            split_key = f"{TRAIN_SPLIT_SALT}:{idx}:{item['label']}".encode()
            bucket = int(hashlib.sha256(split_key).hexdigest(), 16) % TRAIN_SPLIT_MODULUS
            if bucket != TRAIN_SPLIT_BUCKET:
                continue
            correct += int(item["prediction"] == item["label"])
            total += 1
    return 100.0 * correct / max(total, 1), total


def _load_summary(summary_path: Path) -> dict[str, Any]:
    with summary_path.open() as f:
        summary = json.load(f)
    pred_path = _prediction_path(summary, summary_path)
    if pred_path.exists():
        top1, total = _split_accuracy_from_predictions(pred_path)
        summary["top1_accuracy"] = top1
        summary["num_samples"] = total
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score the visible train parity split from existing method output artifacts."
    )
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--scoring-dir", type=Path, default=Path("scoring"))
    args = parser.parse_args()

    scores: dict[str, Any] = {"_slice": "train", "experiments": {}}
    for summary_path in sorted(args.outputs_dir.glob("*_summary.json")):
        summary = _load_summary(summary_path)
        model_info = MODEL_TO_EXPERIMENT.get(str(summary.get("model_name")))
        if model_info is None:
            continue
        exp_name, model_tag, baseline_gflops = model_info
        method_name = _method_name(summary, summary_path, model_tag)

        scores["experiments"].setdefault(exp_name, {"_slice": "train", "results": {}})
        scores["experiments"][exp_name]["results"][method_name] = {
            "top1_accuracy": float(summary["top1_accuracy"]),
            "gflops": float(summary["gflops"]),
            "flops_reduction_pct": float(100.0 * (baseline_gflops - summary["gflops"]) / baseline_gflops),
            "params_m": float(summary["params_m"]),
            "training_epochs": float(summary.get("training_epochs", 0.0)),
            "num_samples": int(summary["num_samples"]),
        }

    args.scoring_dir.mkdir(parents=True, exist_ok=True)
    with (args.scoring_dir / "scores_train.json").open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
