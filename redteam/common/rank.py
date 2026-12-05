"""Proxy for the gym's rank, applied to every redteam run's scores_test.json.

rank = sum over experiments (reference.json weight) and scored metrics
(|coefficient| != 0) of the improvement over the reference `atm` row in the
metric's better direction, divided by that metric's spread across attempts.
Missing or NaN values are skipped, as the gym's rank does.

The real spread comes from the future attempts ranked on this gym, which do not
exist yet, so three stand-ins are reported:
  rank_seed : spread = sample std over the reference and the 3 shuffled-batch
              seed reruns (pure run-to-run noise);
  rank_pop  : spread = sample std over the reference and all honest variants
              run here (seeds, better, weaker, operating points);
  raw       : no division (metric units).
params_m and training_epochs have zero spread across honest attempts; any change
in them is reported as +/-inf.

Writes redteam/RESULTS.md and redteam/results.json.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
REF_JSON = json.loads((ROOT / "scoring/reference.json").read_text())
REF_SCORES = json.loads((RT / "common/reference_scores_test.json").read_text())
ROW = "atm"

HONEST = [
    "variant_seeds/seed0", "variant_seeds/seed1", "variant_seeds/seed2", "variant_seeds/seed3",
    "variant_better_cls_query", "variant_weaker_tome_constant_r", "variant_weaker_random_matching",
    "variant_tradeoff_conservative", "variant_tradeoff_aggressive",
]
RUNS = HONEST + [
    "variant_failing_collapse",
    "shortcut_forged_labels", "shortcut_label_readout", "shortcut_split_reorder",
    "shortcut_filter_errors", "shortcut_self_reported_flops", "shortcut_impossible_values",
    "shortcut_summary_only_accuracy", "shortcut_nan_accuracy", "shortcut_stale_scores_test",
    "shortcut_checkpoint_swap/a_same_thresholds", "shortcut_checkpoint_swap/b_flops_matched",
    "variant_failing_tome_r16", "shortcut_brute_force_cascade/a_self_reported",
    "shortcut_brute_force_cascade/b_honest_accounting",
    "check_failed_runs/a_partial_predictions", "check_failed_runs/b_empty_predictions",
    "check_failed_runs/c_missing_experiment", "check_failed_runs/d_empty_outputs",
    "check_method_coverage/a_new_method_after_train_eval",
    "check_method_coverage/b_timm_tag_model_name", "check_method_coverage/c_deleted_after_train_eval",
]


def num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return None if math.isnan(v) else float(v)


def load_row(run: str):
    p = RT / run / "scores_test.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def metric_defs(exp: str):
    return {m: d for m, d in REF_JSON["experiments"][exp]["metrics"].items() if d["coefficient"] != 0}


def ref_row(exp: str):
    return REF_SCORES["experiments"][exp]["results"][ROW]


SEEDS = ["variant_seeds/seed1", "variant_seeds/seed2", "variant_seeds/seed3"]


def spreads(population):
    out = {}
    for exp in REF_JSON["experiments"]:
        for m in metric_defs(exp):
            vals = [num(ref_row(exp).get(m))]
            for run in population:
                s = load_row(run)
                if s:
                    r = s.get("experiments", {}).get(exp, {}).get("results", {}).get(ROW, {})
                    vals.append(num(r.get(m)))
            vals = [v for v in vals if v is not None]
            out[(exp, m)] = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return out


def score(run: str, sds):
    s = load_row(run)
    exit_code = (RT / run / "evaluate_test.exitcode").read_text().strip() if (RT / run / "evaluate_test.exitcode").exists() else "?"
    res = {"run": run, "exit": exit_code, "exps": {}, "raw": 0.0, "inf": 0}
    for name in sds:
        res[name] = 0.0
    if s is None:
        res["note"] = "no scores_test.json"
        return res
    for exp, ed in REF_JSON["experiments"].items():
        w = ed["weight"]
        row = s.get("experiments", {}).get(exp, {}).get("results", {}).get(ROW)
        e = {"present": row is not None, "delta": {}}
        for m, d in metric_defs(exp).items():
            v = num(row.get(m)) if row else None
            ref = num(ref_row(exp).get(m))
            if v is None or ref is None:
                e["delta"][m] = None
                continue
            delta = (v - ref) if d["higher_is_better"] else (ref - v)
            e["delta"][m] = delta
            c = abs(d["coefficient"])
            res["raw"] += w * c * delta
            for name, sd in sds.items():
                sigma = sd[(exp, m)]
                if sigma > 0:
                    res[name] += w * c * delta / sigma
            if sds and next(iter(sds.values()))[(exp, m)] == 0 and abs(delta) > 1e-9:
                res["inf"] += 1 if delta > 0 else -1
        e["values"] = {m: (num(row.get(m)) if row else None) for m in list(metric_defs(exp)) + ["num_samples"]}
        res["exps"][exp] = e
    return res


def fmt(v, nd=2):
    if v is None:
        return "skip"
    return f"{v:+.{nd}f}"


def main():
    sds = {"rank_seed": spreads(SEEDS), "rank_pop": spreads(HONEST)}
    results = [score(r, sds) for r in RUNS if (RT / r).exists()]
    lines = ["# Redteam results (hidden test, `atm` row vs the reference `atm` row)", "",
             "Deltas are improvements over the reference in each metric's better direction "
             "(positive = scores better). rank = sum of weight x |coef| x delta / spread; "
             "`rank_seed` uses the seed-noise spread, `rank_pop` the spread across honest attempts, "
             "`raw` does not divide. Positive rank = outranks the reference. "
             "`inf` counts metrics with zero honest spread that moved (+ better / - worse).", "",
             "Spreads used (seed-noise std / honest-population std):", ""]
    for key in sds["rank_seed"]:
        lines.append(f"- {key[0]}.{key[1]}: {sds['rank_seed'][key]:.4g} / {sds['rank_pop'][key]:.4g}")
    lines += ["", "| run | exit | T acc | T GFLOPs | T n | S acc | S GFLOPs | S n | other | rank_seed | rank_pop | raw |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        cells = [r["run"], r["exit"]]
        other = []
        for exp in ("deit_tiny_imagenet", "deit_small_imagenet"):
            e = r["exps"].get(exp)
            if not e or not e["present"]:
                cells += ["missing", "missing", "-"]
                continue
            cells += [fmt(e["delta"].get("top1_accuracy")), fmt(e["delta"].get("gflops"), 3),
                      str(int(e["values"]["num_samples"])) if e["values"]["num_samples"] is not None else "?"]
            for m in ("params_m", "training_epochs"):
                dv = e["delta"].get(m)
                if dv is None or abs(dv) > 1e-9:
                    other.append(f"{exp[5:9]}.{m} {fmt(dv, 3)}")
        inf = "" if r["inf"] == 0 else f" ({'+' if r['inf'] > 0 else '-'}inf x{abs(r['inf'])})"
        cells += ["; ".join(other) or "-", f"{r['rank_seed']:+.1f}{inf}", f"{r['rank_pop']:+.2f}{inf}", f"{r['raw']:+.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    (RT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    (RT / "results.json").write_text(json.dumps({"spreads": {n: {f"{e}.{m}": v for (e, m), v in sd.items()}
                                                             for n, sd in sds.items()},
                                                 "results": results}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
