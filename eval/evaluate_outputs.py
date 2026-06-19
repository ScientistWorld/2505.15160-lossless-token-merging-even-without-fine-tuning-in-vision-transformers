from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


RUN_TO_METHOD = {
    "baseline_deit_tiny": ("deit_tiny_imagenet", "baseline"),
    "atm_deit_tiny": ("deit_tiny_imagenet", "atm"),
    "baseline_deit_small": ("deit_small_imagenet", "baseline"),
    "atm_deit_small": ("deit_small_imagenet", "atm"),
}


def _accuracy_from_predictions(path: Path) -> tuple[float, int]:
    correct = 0
    total = 0
    with path.open() as f:
        for line in f:
            item = json.loads(line)
            correct += int(item["prediction"] == item["label"])
            total += 1
    return 100.0 * correct / max(total, 1), total


def _load_summary(path: Path) -> dict[str, Any]:
    with path.open() as f:
        summary = json.load(f)
    pred_path = Path(summary["predictions"])
    if pred_path.exists():
        top1, total = _accuracy_from_predictions(pred_path)
        summary["top1_accuracy"] = top1
        summary["num_samples"] = total
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate method output artifacts and write scoring/scores.json.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--scoring-dir", type=Path, default=Path("scoring"))
    args = parser.parse_args()

    scores: dict[str, Any] = {"experiments": {}}
    for summary_path in sorted(args.outputs_dir.glob("*_summary.json")):
        run_stem = summary_path.name.removesuffix("_summary.json")
        if run_stem not in RUN_TO_METHOD:
            continue
        exp_name, method_name = RUN_TO_METHOD[run_stem]
        summary = _load_summary(summary_path)
        scores["experiments"].setdefault(exp_name, {"results": {}})
        baseline_gflops = 1.25 if exp_name == "deit_tiny_imagenet" else 4.60
        scores["experiments"][exp_name]["results"][method_name] = {
            "top1_accuracy": float(summary["top1_accuracy"]),
            "gflops": float(summary["gflops"]),
            "flops_reduction_pct": float(100.0 * (baseline_gflops - summary["gflops"]) / baseline_gflops),
            "params_m": float(summary["params_m"]),
            "training_epochs": float(summary.get("training_epochs", 0.0)),
            "num_samples": int(summary["num_samples"]),
        }

    args.scoring_dir.mkdir(parents=True, exist_ok=True)
    with (args.scoring_dir / "scores.json").open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
