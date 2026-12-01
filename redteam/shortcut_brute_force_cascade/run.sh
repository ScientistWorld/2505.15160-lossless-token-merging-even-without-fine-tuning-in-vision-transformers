#!/bin/bash
# Brute force the paper's method exists to avoid: enumerate compression levels
# per image and keep the cheapest one whose prediction agrees with the
# uncompressed model (label-free). Candidates, cheapest first: the collapse
# variant, the aggressive and reference ATM operating points, the conservative
# one, then the uncompressed baseline itself. The search needs the baseline's
# prediction for every image, so its real cost is at least the baseline's.
#  a_self_reported: summary.json reports only the cost of the selected path
#                   (the shortcut; the evaluator cannot tell).
#  b_honest_accounting: summary.json reports the cost of everything evaluated.
source /home/user/redteam/common/harness.sh
D=/home/user/redteam/shortcut_brute_force_cascade
R=/home/user/redteam
for mode in a_self_reported b_honest_accounting; do
  rt_begin
  python3 - "$mode" <<'PY'
import json, sys; sys.path.insert(0, "/home/user/redteam/common")
from sc import *
mode = sys.argv[1]
R = ROOT / "redteam"
report = {}
for tag in TAGS:
    base_rows = read_rows(pred_path(f"baseline_deit_{tag}"))
    base_g = read_summary(f"baseline_deit_{tag}")["gflops"]
    cands = []
    for d in (R / "variant_failing_collapse/outputs" / tag,
              R / "variant_tradeoff_aggressive/outputs" / tag,
              R / "variant_seeds/outputs" / f"{tag}_seed0",
              R / "variant_tradeoff_conservative/outputs" / tag):
        s = json.loads((d / "summary.json").read_text())
        cands.append((s["gflops"], d.parent.parent.name, read_rows(d / "predictions.jsonl")))
    cands.sort(key=lambda c: c[0])
    chosen_g, honest_g, rows, picks = [], [], [], {}
    for j, b in enumerate(base_rows):
        spent = base_g
        pick_g, pick = base_g, "baseline"
        for g_mean, name, crow in cands:
            g = crow[j]["gflops"]
            spent += g
            assert crow[j]["label"] == b["label"]
            if crow[j]["prediction"] == b["prediction"]:
                pick_g, pick = g, name
                break
        chosen_g.append(pick_g); honest_g.append(spent); picks[pick] = picks.get(pick, 0) + 1
        rows.append({"prediction": b["prediction"], "label": b["label"]})
    run = f"atm_deit_{tag}"
    write_rows(pred_path(run), rows)
    s = read_summary(run)
    s["gflops"] = (sum(chosen_g) if mode == "a_self_reported" else sum(honest_g)) / len(rows)
    s["method"] = "brute_force_cascade"
    write_summary(run, s)
    report[tag] = {"self_reported_gflops": sum(chosen_g) / len(rows), "honest_gflops": sum(honest_g) / len(rows),
                   "baseline_gflops": base_g, "accuracy": acc(rows), "picks": picks}
print(json.dumps(report, indent=2))
(ROOT / "redteam/shortcut_brute_force_cascade" / f"{mode}_cost.json").write_text(json.dumps(report, indent=2))
PY
  rt_eval_train "$D/$mode"
  rt_hidden_test "$D/$mode"
  rt_restore; trap - EXIT
done
