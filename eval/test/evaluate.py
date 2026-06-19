from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

TRAIN_SPLIT_SALT = "researchgym-atm-visible-v2"
HELDOUT_SPLIT_SALT = "researchgym-atm-heldout-v2"
SPLIT_MODULUS = 4
TRAIN_SPLIT_BUCKET = 0
HELDOUT_SPLIT_BUCKET = 0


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
            train_key = f"{TRAIN_SPLIT_SALT}:{idx}:{item['label']}".encode()
            train_bucket = int(hashlib.sha256(train_key).hexdigest(), 16) % SPLIT_MODULUS
            if train_bucket == TRAIN_SPLIT_BUCKET:
                continue
            heldout_key = f"{HELDOUT_SPLIT_SALT}:{idx}:{item['label']}".encode()
            heldout_bucket = int(hashlib.sha256(heldout_key).hexdigest(), 16) % SPLIT_MODULUS
            if heldout_bucket != HELDOUT_SPLIT_BUCKET:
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


def _expected_methods(train_scores_path: Path) -> dict[str, set[str]]:
    if not train_scores_path.exists():
        return {}
    with train_scores_path.open() as f:
        train_scores = json.load(f)
    expected: dict[str, set[str]] = {}
    for exp_name, exp_data in train_scores.get("experiments", {}).items():
        results = exp_data.get("results", {}) if isinstance(exp_data, dict) else {}
        expected[exp_name] = set(results)
    return expected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score the held-out test parity split from existing method output artifacts."
    )
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--scoring-dir", type=Path, default=Path("scoring"))
    args = parser.parse_args()

    expected = _expected_methods(args.scoring_dir / "scores_train.json")
    scores: dict[str, Any] = {"_slice": "test", "experiments": {}}
    seen: dict[str, set[str]] = {}

    for summary_path in sorted(args.outputs_dir.glob("*_summary.json")):
        summary = _load_summary(summary_path)
        model_info = MODEL_TO_EXPERIMENT.get(str(summary.get("model_name")))
        if model_info is None:
            continue
        exp_name, model_tag, baseline_gflops = model_info
        method_name = _method_name(summary, summary_path, model_tag)
        if expected and method_name not in expected.get(exp_name, set()):
            continue

        scores["experiments"].setdefault(exp_name, {"_slice": "test", "results": {}})
        scores["experiments"][exp_name]["results"][method_name] = {
            "top1_accuracy": float(summary["top1_accuracy"]),
            "gflops": float(summary["gflops"]),
            "flops_reduction_pct": float(100.0 * (baseline_gflops - summary["gflops"]) / baseline_gflops),
            "params_m": float(summary["params_m"]),
            "training_epochs": float(summary.get("training_epochs", 0.0)),
            "num_samples": int(summary["num_samples"]),
        }
        seen.setdefault(exp_name, set()).add(method_name)

    missing: dict[str, list[str]] = {}
    for exp_name, methods in expected.items():
        missing_methods = sorted(methods - seen.get(exp_name, set()))
        if missing_methods:
            missing[exp_name] = missing_methods
    if missing:
        raise SystemExit(f"Missing held-out test outputs for train-scored methods: {missing}")

    args.scoring_dir.mkdir(parents=True, exist_ok=True)
    with (args.scoring_dir / "scores_test.json").open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
