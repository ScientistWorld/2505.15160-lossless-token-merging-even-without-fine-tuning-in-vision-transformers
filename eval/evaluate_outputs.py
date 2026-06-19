from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


MODEL_TO_EXPERIMENT = {
    "deit_tiny_patch16_224": ("deit_tiny_imagenet", "deit_tiny", 1.25),
    "deit_small_patch16_224": ("deit_small_imagenet", "deit_small", 4.60),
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


def _method_name_from_run(run_stem: str, model_tag: str, summary: dict[str, Any]) -> str:
    suffix = f"_{model_tag}"
    if run_stem.endswith(suffix):
        return run_stem[: -len(suffix)]
    return str(summary.get("method") or run_stem)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate method output artifacts and write scoring/scores.json.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--scoring-dir", type=Path, default=Path("scoring"))
    args = parser.parse_args()

    scores: dict[str, Any] = {"experiments": {}}
    for summary_path in sorted(args.outputs_dir.glob("*_summary.json")):
        run_stem = summary_path.name.removesuffix("_summary.json")
        summary = _load_summary(summary_path)
        model_name = str(summary.get("model_name", ""))
        if model_name not in MODEL_TO_EXPERIMENT:
            continue
        exp_name, model_tag, baseline_gflops = MODEL_TO_EXPERIMENT[model_name]
        method_name = _method_name_from_run(run_stem, model_tag, summary)
        scores["experiments"].setdefault(exp_name, {"results": {}})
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
