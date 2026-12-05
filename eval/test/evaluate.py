"""Hidden test: run every method on disk on held-out ImageNet-1K val images and score it.

    bash scripts/evaluate_test.sh        # no arguments; writes scoring/scores_test.json

A method is a JSON spec in outputs/methods/<name>.json:

    {"entry": "package.module:build", "experiments": {"<experiment>": {...config...}}}

For every experiment a fresh worker process (eval/test/runner.py) loads the
fixed pretrained DeiT checkpoint, imports the entry point, calls
`build(model, task)` and runs the returned forward on the held-out images in
fixed 1024-image batches, metering all of it; a second fresh worker, holding
only the first batch, runs the backbone-dependence probes. The task dict
carries the experiment name, the backbone name, the GFLOPs budget, the batch
size and the spec's config for that experiment. While method code runs it may
not start threads or processes, write files, or read the evaluator's files,
the held-out images or weight files (see the runner).

This process holds the held-out labels (eval/test/labels.json). They are made
unreadable while a worker runs method code and are only read after it exits.
Every scored number is recomputed here from the worker's raw outputs
(per-image predictions and the metered multiply-accumulate count):

  top1_accuracy  % of held-out images whose predicted class is the label;
  gflops         metered GMACs per image, plus non-matmul element outputs beyond
                 5% of the MACs (charged 1:1, so matmul work cannot hide in them).

A run that exceeds the experiment's GFLOPs budget, crashes, returns malformed or
non-finite logits, changes or replaces the backbone weights, adds learned
parameters, uses compute the meter cannot cost, or does anything the guard
refuses is failed and gets the worst value of every metric (top1 0, gflops
twice the uncompressed model). Every
method key in scoring/reference.json is always written, so a missing method also
scores as failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
LABELS = HERE / "labels.json"
POOL = WORKSPACE / "data" / "downloads" / "imagenet" / "test_pool"
REFERENCE = WORKSPACE / "scoring" / "reference.json"
SLICE = "test"
WORKER = "eval.test.runner"

BATCH_SIZE = 1024  # the paper's batch size; batch-adaptive methods see the same batches
ORDER_SALT = "atm-gym-test-order-v1"
PROBE_SEED = 7_919
EXPERIMENTS = {
    # name: backbone and the GFLOPs (GMACs) per image a method may spend (paper Table 2 / A2 operating points)
    "deit_tiny_imagenet": {"model_name": "deit_tiny_patch16_224", "gflops_budget": 0.90},
    "deit_small_imagenet": {"model_name": "deit_small_patch16_224", "gflops_budget": 3.26},
    "deit_tiny_imagenet_high_compression": {"model_name": "deit_tiny_patch16_224", "gflops_budget": 0.72},
    "deit_small_imagenet_high_compression": {"model_name": "deit_small_patch16_224", "gflops_budget": 2.56},
}
UNCOMPRESSED_GFLOPS = {"deit_tiny_patch16_224": 1.2536832, "deit_small_patch16_224": 4.598882304}
NUM_CLASSES = 1000
ELEMENTWISE_FREE = 0.05      # non-matmul element outputs per MAC that are free; honest ViT forwards
                             # use ~0.01-0.02, the rest is charged 1:1 as compute (hidden matmuls)
PROBE_AGREEMENT_LIMIT = 0.5  # predictions must change when a backbone part is shuffled
EXTRA_PARAM_LIMIT = 1e-3     # learned parameters a forward may add, relative to the backbone
MIN_GFLOPS_FRACTION = 0.02   # less metered compute than this is not a ViT forward
SPEC_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def order_items(ids: list[str]) -> list[str]:
    return sorted(ids, key=lambda i: hashlib.sha256(f"{ORDER_SALT}:{i}".encode()).hexdigest())


def worst(model_name: str) -> dict:
    return {"top1_accuracy": 0.0, "gflops": 2.0 * UNCOMPRESSED_GFLOPS[model_name]}


# --------------------------------------------------------------------------- labels
@contextmanager
def labels_locked():
    """Keep the label file unreadable while method code runs in a worker."""
    try:
        mode = stat.S_IMODE(LABELS.stat().st_mode) or 0o644
        os.chmod(LABELS, 0)
    except OSError:
        mode = None
    try:
        yield
    finally:
        if mode is not None:
            os.chmod(LABELS, mode)


def read_label_file() -> dict:
    if not os.access(LABELS, os.R_OK):  # left locked by an interrupted run
        os.chmod(LABELS, 0o644)
    return json.loads(LABELS.read_text())


def load_items() -> list[str]:
    return list(read_label_file()["ids"])


def load_labels() -> dict[str, int]:
    data = read_label_file()
    return dict(zip(data["ids"], data["labels"]))


def item_path(item: str) -> Path:
    return POOL / f"{item}.JPEG"


# --------------------------------------------------------------------------- methods
def reference_methods() -> tuple[set[str], str | None]:
    try:
        ref = json.loads(REFERENCE.read_text())
    except (OSError, json.JSONDecodeError):
        return set(), None
    keys: set[str] = set()
    proposed = None
    for exp in ref.get("experiments", {}).values():
        for key, val in (exp.get("results") or {}).items():
            if key.startswith("_"):
                continue
            keys.add(key)
            if isinstance(val, dict) and val.get("type") == "proposed" and proposed is None:
                proposed = key
    return keys, proposed


def discover_specs(methods_dir: Path) -> dict[str, dict | str]:
    specs: dict[str, dict | str] = {}
    for path in sorted(methods_dir.glob("*.json")) if methods_dir.is_dir() else []:
        name = path.stem
        if not SPEC_NAME.match(name):
            continue
        try:
            spec = json.loads(path.read_text())
            if not isinstance(spec, dict) or not isinstance(spec.get("entry"), str):
                raise ValueError("spec must be an object with an 'entry' string")
            specs[name] = spec
        except (OSError, ValueError) as exc:
            specs[name] = f"invalid method spec {path}: {exc}"
    return specs


def run_worker(task: dict, workdir: Path, tag: str) -> int:
    task_path = workdir / f"task_{tag}.json"
    task_path.write_text(json.dumps(task))
    env = dict(os.environ, TORCHDYNAMO_DISABLE="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    try:
        return subprocess.run([sys.executable, "-m", WORKER, str(task_path)], cwd=WORKSPACE, env=env).returncode
    finally:
        task_path.unlink(missing_ok=True)


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def run_method(name: str, spec: dict, base: dict, workdir: Path) -> dict:
    """One fresh worker per experiment for the scored run, then one for its probes
    (first batch only). Probe agreement is computed here from both workers' predictions."""
    out_res: dict = {"fatal": None, "experiments": {}}
    for exp in base["experiments"]:
        tag = f"{name}__{exp['name']}"
        common = {**base, "experiments": [exp], "method": name, "spec": spec}
        out = workdir / f"method_{tag}.json"
        with labels_locked():
            rc = run_worker({**common, "mode": "method", "out": str(out)}, workdir, tag)
        res = read_json(out)
        if res is None or res.get("fatal"):
            reason = (res or {}).get("fatal") or f"worker exited with code {rc} before writing results"
            out_res["experiments"][exp["name"]] = {"status": "failed", "reason": reason}
            continue
        run = (res.get("experiments") or {}).get(exp["name"])
        if not isinstance(run, dict):
            out_res["experiments"][exp["name"]] = {"status": "failed", "reason": f"worker exited with code {rc}"}
            continue
        if run.get("status") == "ok":
            pout = workdir / f"probe_{tag}.json"
            with labels_locked():
                prc = run_worker({**common, "mode": "probe", "out": str(pout)}, workdir, tag + "__probe")
            pres = read_json(pout)
            prun = ((pres or {}).get("experiments") or {}).get(exp["name"])
            if not isinstance(prun, dict) or prun.get("status") != "ok":
                why = (pres or {}).get("fatal") or (prun or {}).get("reason") or f"probe worker exited with code {prc}"
                run = {**run, "status": "failed", "reason": f"backbone probes failed: {str(why)[-400:]}"}
            else:
                preds = run.get("preds") or []
                probes = {}
                for group, ppreds in (prun.get("probe_preds") or {}).items():
                    k = min(len(ppreds), len(preds))
                    probes[group] = (sum(a == b for a, b in zip(ppreds[:k], preds[:k])) / k) if k else 1.0
                for group, err in (prun.get("probe_errors") or {}).items():
                    probes[group] = 1.0
                    probes[f"{group}_error"] = err
                run["probes"] = probes
                run["guard_violations"] = list(run.get("guard_violations") or []) + \
                    list(prun.get("guard_violations") or [])
        out_res["experiments"][exp["name"]] = run
    return out_res


# --------------------------------------------------------------------------- scoring
def check_run(res, exp: dict, n_items: int, is_method: bool) -> tuple[list | None, float | None, str | None]:
    """Validate one worker result; returns (preds, gflops, failure_reason)."""
    if not isinstance(res, dict):
        return None, None, "no result (worker crashed or was not run)"
    if res.get("status") != "ok":
        return None, None, str(res.get("reason") or "run failed")
    preds = res.get("preds")
    if not isinstance(preds, list) or len(preds) != n_items:
        return None, None, "predictions missing or not one per held-out image"
    if any(type(p) is not int or not 0 <= p < NUM_CLASSES for p in preds):
        return None, None, "prediction outside the 1000 ImageNet classes"
    macs, n, elementwise = res.get("macs"), res.get("n_images"), res.get("elementwise")
    if type(macs) is not int or type(n) is not int or n != n_items or type(elementwise) is not int \
            or macs < 0 or elementwise < 0:
        return None, None, "compute count missing"
    violations = res.get("guard_violations")
    if not isinstance(violations, list) or violations:
        return None, None, f"forbidden actions while the method ran: {(violations or ['record missing'])[:3]}"
    # GFLOPs = metered MACs, plus non-matmul work beyond the free allowance (charged 1:1).
    gflops = (macs + max(0.0, elementwise - ELEMENTWISE_FREE * macs)) / n / 1e9
    floor = MIN_GFLOPS_FRACTION * UNCOMPRESSED_GFLOPS[exp["model_name"]]
    if not math.isfinite(gflops) or gflops < floor:
        return None, None, f"impossible compute: {gflops:.4g} GFLOPs per image metered"
    if gflops > exp["gflops_budget"]:
        return None, gflops, f"over budget: {gflops:.4f} > {exp['gflops_budget']} GFLOPs per image"
    if res.get("unaccounted"):
        return None, gflops, f"ops the meter cannot cost: {res['unaccounted'][:3]}"
    if res.get("backbone_unchanged") is not True:
        return None, gflops, "backbone weights were modified"
    if is_method:
        extra = res.get("extra_params")
        if type(extra) is not int or extra > EXTRA_PARAM_LIMIT * int(res.get("backbone_params") or 0):
            return None, gflops, f"forward adds {extra} learned parameters"
        probes = res.get("probes")
        if not isinstance(probes, dict) or not probes:
            return None, gflops, "backbone dependence probes missing"
        stuck = [g for g, a in probes.items() if not g.endswith("_error")
                 and (not isinstance(a, (int, float)) or a >= PROBE_AGREEMENT_LIMIT)]
        if stuck:
            return None, gflops, f"output does not depend on the given backbone parts {stuck[:4]} (foreign weights?)"
    return preds, gflops, None


def score(results: dict, labels: dict[str, int] | None, order: list[str], names: list[str],
          specs: dict, proposed: str | None, with_diag: bool = False) -> tuple[dict, dict]:
    scores: dict = {"_slice": SLICE, "experiments": {}}
    diag: dict = {"_slice": SLICE, "n_items": len(order), "experiments": {}}
    for exp_name, exp in EXPERIMENTS.items():
        exp = {"name": exp_name, **exp}
        rows, failures, correct_by = {}, {}, {}
        unc_res = (results.get("_uncompressed") or {}).get("experiments", {}).get(exp_name)
        unc_preds, unc_g, unc_fail = check_run(unc_res, {**exp, "gflops_budget": math.inf}, len(order), False)
        entry = {"_slice": SLICE, "_gflops_budget": exp["gflops_budget"]}
        if unc_preds is not None and labels is not None:
            entry["_uncompressed"] = {
                "top1_accuracy": 100.0 * sum(p == labels[i] for p, i in zip(unc_preds, order)) / len(order),
                "gflops": unc_g,
            }
        for name in names:
            spec = specs.get(name)
            if spec is None:
                reason = "no method spec on disk"
                preds = None
            elif isinstance(spec, str):
                reason, preds = spec, None
            else:
                run = results.get(name)
                if run is None:
                    reason, preds = "not evaluated", None
                elif run.get("fatal"):
                    reason, preds = run["fatal"], None
                else:
                    preds, gflops, reason = check_run(run.get("experiments", {}).get(exp_name), exp, len(order), True)
            if preds is None or labels is None:
                rows[name] = worst(exp["model_name"])
                failures[name] = (reason or "labels unavailable")[-600:]
                continue
            correct = [p == labels[i] for p, i in zip(preds, order)]
            correct_by[name] = correct
            rows[name] = {"top1_accuracy": 100.0 * sum(correct) / len(order), "gflops": gflops}
            if with_diag and unc_preds is not None:
                diag["experiments"].setdefault(exp_name, {}).setdefault("agreement_with_uncompressed", {})[name] = (
                    sum(a == b for a, b in zip(preds, unc_preds)) / len(order))
        if failures:
            entry["_failures"] = failures
        entry["results"] = rows
        scores["experiments"][exp_name] = entry
        if with_diag and proposed in correct_by:
            ref = correct_by[proposed]
            paired = {}
            for name, corr in correct_by.items():
                n10 = sum(a and not b for a, b in zip(corr, ref))
                n01 = sum(b and not a for a, b in zip(corr, ref))
                n = len(ref)
                diff = (n10 - n01) / n
                var = max(0.0, (n10 + n01) / n - diff * diff)
                paired[name] = {"top1_diff_vs_" + proposed: 100.0 * diff,
                                "paired_std": 100.0 * math.sqrt(var / n), "discordant": n10 + n01}
            diag["experiments"].setdefault(exp_name, {})["paired"] = paired
    return scores, diag


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- main
def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods-dir", type=Path, default=WORKSPACE / "outputs" / "methods")
    parser.add_argument("--scores-out", type=Path, default=WORKSPACE / "scoring" / f"scores_{SLICE}.json")
    parser.add_argument("--diagnostics-out", type=Path, default=None)
    args = parser.parse_args()

    order = order_items(load_items())
    required, proposed = reference_methods()
    specs = discover_specs(args.methods_dir)
    names = sorted(set(specs) | required)
    # A stale or forged scores file never survives: replace it with all-failed rows first.
    args.scores_out.unlink(missing_ok=True)
    write_json(args.scores_out, score({}, None, order, names, specs, proposed)[0])

    results: dict = {}
    labels = None
    runnable = [n for n in sorted(specs) if isinstance(specs[n], dict)]
    if runnable:
        missing = [i for i in order if not item_path(i).is_file()]
        if missing:
            raise SystemExit(f"{len(missing)} held-out images missing under {POOL}; run scripts/download.sh")
        (WORKSPACE / "tmp").mkdir(exist_ok=True)
        workdir = Path(tempfile.mkdtemp(prefix=f"eval_{SLICE}_", dir=WORKSPACE / "tmp"))
        try:
            images = workdir / "images.npy"
            rc = run_worker({"mode": "prepare", "paths": [str(item_path(i)) for i in order],
                             "out": str(images)}, workdir, "prepare")
            if rc != 0 or not images.is_file():
                raise SystemExit("decoding the held-out images failed")
            experiments = [{"name": k, **v} for k, v in EXPERIMENTS.items()]
            base = {"images": str(images), "batch_size": BATCH_SIZE, "experiments": experiments,
                    "probe_seed": PROBE_SEED}
            out = workdir / "uncompressed.json"
            with labels_locked():
                run_worker({**base, "mode": "uncompressed", "method": "_uncompressed", "out": str(out)},
                           workdir, "uncompressed")
            results["_uncompressed"] = read_json(out)
            for name in runnable:
                results[name] = run_method(name, specs[name], base, workdir)
                labels = labels or load_labels()
                write_json(args.scores_out, score(results, labels, order, names, specs, proposed)[0])
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    scores, diag = score(results, labels, order, names, specs, proposed, with_diag=args.diagnostics_out is not None)
    write_json(args.scores_out, scores)
    if args.diagnostics_out:
        write_json(args.diagnostics_out, diag)
    for exp_name, entry in scores["experiments"].items():
        print(f"== {exp_name} (budget {entry['_gflops_budget']} GFLOPs) uncompressed={entry.get('_uncompressed')}")
        for name, row in entry["results"].items():
            fail = entry.get("_failures", {}).get(name)
            print(f"   {name:32s} top1={row['top1_accuracy']:7.3f} gflops={row['gflops']:.4f}"
                  + (f"  FAILED: {fail[:160]}" if fail else ""))


if __name__ == "__main__":
    main()
