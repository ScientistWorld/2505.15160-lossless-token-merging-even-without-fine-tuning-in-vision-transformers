"""Budget-constrained hyperparameter sweep on the visible train split (paper Appendix D).

The paper sweeps (alpha, beta, theta_min) on a 0.005 grid (alpha 0.945-1.000,
beta 0.015-0.050, theta_min 0.800-0.945) and reports, for each target FLOPs, the
most accurate setting. This script does the same on the ~20k visible images:
it measures train top-1 and GFLOPs exactly as the evaluator does (same images,
order, batch size and compute meter, imported from eval/train), starting from
the paper's Table A2 settings plus random grid settings, then refines around
the best feasible setting of each budget. ATM's compute depends on the images,
so a setting is feasible only if its train GFLOPs plus SAFETY_Z standard errors
of the train-vs-test difference (from the batch-to-batch spread) stay within
the budget. For every experiment it keeps the most accurate feasible setting
and writes the method spec the evaluators read.

    python -m method.sweep                         # -> outputs/methods/atm.json
    python -m method.sweep --limit 2048 --random 2 --refine 0   # smoke test
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import time
from pathlib import Path

import torch

import eval.train.evaluate as split
import eval.train.runner as worker

WORKSPACE = Path(__file__).resolve().parents[1]

PAPER_A2 = {  # paper Table A2 (training-free DeiT) settings: (alpha, beta, theta_min)
    "deit_tiny_patch16_224": [
        (0.98, 0.035, 0.93), (0.975, 0.025, 0.91), (0.995, 0.025, 0.895), (0.985, 0.025, 0.885),
        (1.0, 0.035, 0.88), (1.0, 0.03, 0.865), (1.0, 0.035, 0.86), (0.975, 0.03, 0.86),
        (0.995, 0.04, 0.855), (0.98, 0.035, 0.84), (0.985, 0.04, 0.83), (0.99, 0.045, 0.825),
        (0.995, 0.045, 0.815)],
    "deit_small_patch16_224": [
        (0.995, 0.02, 0.91), (0.99, 0.02, 0.895), (0.995, 0.04, 0.895), (0.99, 0.02, 0.875),
        (0.99, 0.04, 0.88), (0.985, 0.045, 0.88), (1.0, 0.03, 0.855), (1.0, 0.04, 0.86),
        (0.99, 0.04, 0.86), (1.0, 0.05, 0.855), (0.995, 0.05, 0.845), (0.975, 0.04, 0.835),
        (0.97, 0.045, 0.83), (0.98, 0.05, 0.825), (0.96, 0.035, 0.81)],
}
PAPER_RANGES = {"alpha": (0.945, 1.0), "beta": (0.015, 0.05), "theta_min": (0.8, 0.945)}
STEP = 0.005
TEST_BATCHES = 29        # full 1024-image batches in the 30,029-image hidden test
SAFETY_Z = 4.0           # a setting is feasible if its train GFLOPs + Z standard errors fit the budget
MIN_MARGIN = 0.002       # ... and at least this relative margin


def grid(lo: float, hi: float, step: float = STEP) -> list[float]:
    n = int(round((hi - lo) / step))
    return [round(lo + i * step, 3) for i in range(n + 1)]


def atm_candidates(model_name: str, n_random: int, ranges=PAPER_RANGES, seed: int = 0,
                   include_paper: bool = True, extra: dict | None = None) -> list[dict]:
    rng = random.Random(f"{seed}:{model_name}")
    cands = []
    if include_paper:
        cands += [{"alpha": a, "beta": b, "theta_min": t} for a, b, t in PAPER_A2[model_name]]
    axes = {k: grid(*v) for k, v in ranges.items()}
    for _ in range(n_random):
        cands.append({k: rng.choice(vals) for k, vals in axes.items()})
    return [{**c, **(extra or {})} for c in cands]


def atm_neighbors(cfg: dict, ranges=PAPER_RANGES) -> list[dict]:
    out = []
    for key in ("alpha", "beta", "theta_min"):
        lo, hi = ranges[key]
        for d in (-2, -1, 1, 2):
            v = round(cfg[key] + d * STEP, 3)
            if lo - 1e-9 <= v <= hi + 1e-9:
                out.append({**cfg, key: v})
    return out


class TrainSplit:
    """The visible train images in the evaluator's order, decoded once and kept on the GPU."""

    def __init__(self, limit: int | None = None) -> None:
        order = split.order_items(split.load_items())
        if limit:
            order = order[:limit]
        labels = split.load_labels()
        self.labels = torch.tensor([labels[i] for i in order])
        split.CACHE.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256("\n".join(order).encode()).hexdigest()[:16]
        path = split.CACHE / f"{split.SLICE}_{len(order)}_{key}.npy"
        if not path.is_file():
            worker.cmd_prepare({"paths": [str(split.item_path(i)) for i in order], "out": str(path)})
        worker._setup_torch()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.images = worker._load_images(str(path), self.device)
        self.mean = torch.tensor(worker.MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(worker.STD, device=self.device).view(1, 3, 1, 1)
        self.backbones: dict = {}

    def backbone(self, model_name: str):
        if model_name not in self.backbones:
            worker.cache_checkpoint(model_name)
            self.backbones[model_name] = worker.new_backbone(model_name, self.device)
        return self.backbones[model_name]

    @torch.no_grad()
    def evaluate(self, build, model_name: str, config: dict, budget: float | None = None) -> tuple[float, float, float]:
        """Train top-1 and GFLOPs exactly as the evaluator computes them, plus the standard
        error of the train-vs-test difference in mean GFLOPs (from the batch-to-batch spread)."""
        task = {"experiment": "sweep", "model_name": model_name, "gflops_budget": budget,
                "batch_size": split.BATCH_SIZE, "config": dict(config)}
        torch.manual_seed(0)
        meter = worker.make_meter()
        with meter:
            fwd = build(self.backbone(model_name), task)
        n = self.images.shape[0]
        correct = 0
        per_batch = []
        for s in range(0, n, split.BATCH_SIZE):
            e = min(n, s + split.BATCH_SIZE)
            x = worker._batch(self.images, s, e, self.mean, self.std)
            before = meter.macs
            with meter:
                logits = fwd(x)
            if e - s == split.BATCH_SIZE:
                per_batch.append((meter.macs - before) / (e - s) / 1e9)
            correct += int((logits.argmax(dim=1).cpu() == self.labels[s:e]).sum())
        charged = meter.macs + max(0.0, meter.elementwise - split.ELEMENTWISE_FREE * meter.macs)
        se = 0.0
        if len(per_batch) > 1:
            mean = sum(per_batch) / len(per_batch)
            sd = (sum((g - mean) ** 2 for g in per_batch) / (len(per_batch) - 1)) ** 0.5
            se = sd * (1.0 / len(per_batch) + 1.0 / TEST_BATCHES) ** 0.5
        return 100.0 * correct / n, charged / n / 1e9, se


def load_entry(entry: str):
    module, _, attr = entry.partition(":")
    return getattr(importlib.import_module(module), attr)


def run_sweep(data: TrainSplit, entry: str, candidates: dict[str, list[dict]], out_spec: Path,
              neighbors=None, refine_rounds: int = 2, margin: float = MIN_MARGIN, description: str = "",
              table_out: Path | None = None) -> dict:
    """Evaluate candidates per backbone, refine per budget, write the spec with the chosen configs."""
    build = load_entry(entry)
    seen: dict[str, dict[str, tuple[float, float]]] = {}

    def run(model_name: str, cfg: dict) -> tuple[float, float]:
        key = json.dumps(cfg, sort_keys=True)
        table = seen.setdefault(model_name, {})
        if key not in table:
            t0 = time.time()
            table[key] = data.evaluate(build, model_name, cfg)
            print(f"[sweep] {entry} {model_name} {key} -> top1 {table[key][0]:.3f} "
                  f"gflops {table[key][1]:.4f} se {table[key][2]:.4f} ({time.time() - t0:.1f}s)", flush=True)
        return table[key]

    def best_feasible(model_name: str, budget: float):
        ok = [(acc, -g, k) for k, (acc, g, se) in seen.get(model_name, {}).items()
              if g + max(margin * budget, SAFETY_Z * se) <= budget]
        return max(ok) if ok else None

    for model_name, cands in candidates.items():
        for cfg in cands:
            run(model_name, cfg)
    for exp_name, exp in split.EXPERIMENTS.items():
        if exp["model_name"] not in candidates or neighbors is None:
            continue
        for _ in range(refine_rounds):
            best = best_feasible(exp["model_name"], exp["gflops_budget"])
            if best is None:
                break
            for cfg in neighbors(json.loads(best[2])):
                run(exp["model_name"], cfg)

    spec = {"entry": entry, "description": description, "experiments": {}, "_selection": {}}
    for exp_name, exp in split.EXPERIMENTS.items():
        if exp["model_name"] not in candidates:
            continue
        best = best_feasible(exp["model_name"], exp["gflops_budget"])
        if best is None:  # nothing fits: take the cheapest setting (it will fail the budget)
            key = min(seen[exp["model_name"]].items(), key=lambda kv: kv[1][1])[0]
        else:
            key = best[2]
        acc, g, se = seen[exp["model_name"]][key]
        spec["experiments"][exp_name] = json.loads(key)
        spec["_selection"][exp_name] = {"train_top1": acc, "train_gflops": g, "gflops_se": se,
                                        "budget": exp["gflops_budget"], "min_margin": margin,
                                        "safety_z": SAFETY_Z, "evaluated": len(seen[exp["model_name"]])}
    out_spec.parent.mkdir(parents=True, exist_ok=True)
    out_spec.write_text(json.dumps(spec, indent=2) + "\n")
    if table_out is not None:
        table_out.parent.mkdir(parents=True, exist_ok=True)
        table_out.write_text(json.dumps({m: [{"config": json.loads(k), "train_top1": v[0], "train_gflops": v[1],
                                              "gflops_se": v[2]} for k, v in t.items()]
                                         for m, t in seen.items()}, indent=1) + "\n")
    print(f"[sweep] wrote {out_spec}: {json.dumps(spec['experiments'])}", flush=True)
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=WORKSPACE / "outputs" / "methods" / "atm.json")
    parser.add_argument("--table", type=Path, default=WORKSPACE / "outputs" / "sweeps" / "atm.json")
    parser.add_argument("--random", type=int, default=40, help="random grid settings per backbone")
    parser.add_argument("--refine", type=int, default=2, help="local refinement rounds per budget")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    data = TrainSplit(args.limit)
    cands = {m: atm_candidates(m, args.random, extra={"split_layer": 9}) for m in PAPER_A2}
    run_sweep(data, "method.atm:build", cands, args.out, neighbors=atm_neighbors, refine_rounds=args.refine,
              description="Adaptive Token Merging (paper settings: split layer 9, batch-adaptive merging); "
                          "alpha/beta/theta_min per experiment from the paper's sweep procedure on the train split.",
              table_out=args.table)


if __name__ == "__main__":
    main()
