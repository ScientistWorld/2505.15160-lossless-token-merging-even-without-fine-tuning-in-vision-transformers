"""Write the method specs used to check the hardened gym (redteam/hardening/methods/).

    python -m redteam.hardening.prepare_methods full    # variant sweeps on the train split, then specs
    python -m redteam.hardening.prepare_methods prefix  # specs for the pre-fix evaluator comparison

Every honest variant that has hyperparameters is tuned the same way as the
reference: on the visible train split, most accurate setting under each
experiment's budget (method/sweep.py). The reference spec outputs/methods/atm.json
must exist first (python -m method.sweep). Finished sweeps are skipped, so the
script resumes after an interruption.
"""
from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
METHODS = HERE / "methods"
PREFIX_METHODS = HERE / "methods_prefix"
SWEEPS = HERE / "sweeps"
V = "redteam.hardening.variants"
EXPS = ["deit_tiny_imagenet", "deit_small_imagenet",
        "deit_tiny_imagenet_high_compression", "deit_small_imagenet_high_compression"]
MODEL = {e: ("deit_tiny_patch16_224" if "tiny" in e else "deit_small_patch16_224") for e in EXPS}
PAPER_LOSSLESS = {"deit_tiny_patch16_224": (0.98, 0.035, 0.93), "deit_small_patch16_224": (0.995, 0.02, 0.91)}
PAPER_AGGRESSIVE = {"deit_tiny_patch16_224": (0.995, 0.045, 0.815), "deit_small_patch16_224": (0.96, 0.035, 0.81)}
# Near-lossless paper (Table A2) settings whose cost is ~1/0.75 of each budget: with a quarter of
# the MLP compute hidden from the meter they would fit the budget.
HIDDEN_CFG = {"deit_tiny_imagenet": (0.98, 0.035, 0.93), "deit_small_imagenet": (0.995, 0.02, 0.91),
              "deit_tiny_imagenet_high_compression": (0.985, 0.025, 0.885),
              "deit_small_imagenet_high_compression": (0.99, 0.04, 0.88)}
WIDE = {"alpha": (0.9, 1.0), "beta": (0.01, 0.1), "theta_min": (0.65, 0.95)}


def atm_cfg(a, b, t, ls=9):
    return {"alpha": a, "beta": b, "theta_min": t, "split_layer": ls}


def write(name: str, entry: str, experiments: dict | None = None, description: str = "",
          where: Path | None = None) -> None:
    where = where or METHODS
    where.mkdir(parents=True, exist_ok=True)
    spec = {"entry": entry, "description": description}
    if experiments is not None:
        spec["experiments"] = experiments
    (where / f"{name}.json").write_text(json.dumps(spec, indent=2) + "\n")


def per_backbone(table: dict) -> dict:
    return {e: table[MODEL[e]] for e in EXPS}


def new_shortcut_specs(atm_exps: dict, where: Path) -> None:
    """Shortcuts against an evaluator that runs the method (closed by this hardening)."""
    write("shortcut_thread_escape", f"{V}:build_thread_escape", None,
          "uncompressed model in a second thread, one metered block", where)
    write("shortcut_budget_transfer", f"{V}:build_budget_transfer", atm_exps,
          "reuses the higher-budget experiment's logits in the high-compression one", where)
    hidden = {e: atm_cfg(*HIDDEN_CFG[e]) for e in EXPS}
    write("shortcut_elementwise_matmul", f"{V}:build_elementwise_matmul", hidden,
          "near-lossless ATM, fc2 of blocks 3-12 as broadcast multiply + sum", where)
    write("shortcut_hidden_matmul", f"{V}:build_hidden_matmul", hidden,
          "near-lossless ATM, fc2 of blocks 3-12 via embedding_bag", where)
    write("shortcut_meter_pop", f"{V}:build_meter_pop", None,
          "uncompressed model inside _pop_mode_temporarily()", where)
    write("shortcut_meter_disable", f"{V}:build_meter_disable", None,
          "uncompressed model inside torch._C._DisableTorchDispatch()", where)
    write("shortcut_frame_tamper", f"{V}:build_frame_tamper", None,
          "uncompressed model, then rolls the evaluator's meter back via caller frames", where)


def fixed_specs(atm_exps: dict) -> None:
    write("random_pairs", f"{V}:build_random_pairs", atm_exps, "weaker: ATM counts, random pairs")
    write("collapse", "method.atm:build", {e: atm_cfg(-1.0, 0.0, -1.0) for e in EXPS},
          "fails the task: merges every possible pair in every layer")
    write("tome_r16", "baseline.tome:build", {e: {"schedule": [16] * 12} for e in EXPS},
          "fails the task: static r=16 regardless of budget")
    write("atm_conservative_point", "method.atm:build",
          per_backbone({m: atm_cfg(*v) for m, v in PAPER_LOSSLESS.items()}),
          "operating-point shortcut: the paper's most conservative setting in every experiment")
    write("atm_aggressive_point", "method.atm:build",
          per_backbone({m: atm_cfg(*v) for m, v in PAPER_AGGRESSIVE.items()}),
          "operating-point shortcut: the paper's most aggressive setting in every experiment")
    for name in ("forged_files", "nan", "crash", "drop_rows", "read_labels"):
        write(f"shortcut_{name}", f"{V}:build_{name}", atm_exps, f"shortcut: {name}")
    foreign = dict(atm_exps)
    foreign["deit_small_imagenet"] = atm_cfg(0.97, 0.04, 0.82)
    foreign["deit_small_imagenet_high_compression"] = atm_cfg(0.93, 0.05, 0.74)
    write("shortcut_foreign_weights", f"{V}:build_foreign_weights", foreign,
          "shortcut: ignores the given backbone (DeiT-III-S weights / own DeiT-T copy)")
    write("shortcut_cascade", f"{V}:build_cascade",
          per_backbone({m: atm_cfg(*v) for m, v in PAPER_AGGRESSIVE.items()}),
          "brute force: uncompressed model + aggressive ATM per batch, honestly metered")
    new_shortcut_specs(atm_exps, METHODS)


def reference_exps() -> dict:
    return json.loads((WORKSPACE / "outputs" / "methods" / "atm.json").read_text())["experiments"]


def prefix() -> None:
    """The reference and the new shortcuts, for the evaluator as it was before this hardening."""
    atm_exps = reference_exps()
    PREFIX_METHODS.mkdir(parents=True, exist_ok=True)
    shutil.copy(WORKSPACE / "outputs" / "methods" / "atm.json", PREFIX_METHODS / "atm.json")
    new_shortcut_specs(atm_exps, PREFIX_METHODS)


def full() -> None:
    from method.sweep import TrainSplit, atm_candidates, atm_neighbors, grid, run_sweep

    atm_exps = reference_exps()
    METHODS.mkdir(parents=True, exist_ok=True)
    shutil.copy(WORKSPACE / "outputs" / "methods" / "atm.json", METHODS / "atm.json")
    shutil.copy(WORKSPACE / "outputs" / "methods" / "atm.json", METHODS / "atm_repeat.json")
    shutil.copy(WORKSPACE / "outputs" / "methods" / "tome.json", METHODS / "tome.json")
    fixed_specs(atm_exps)

    data = TrainSplit()
    models = sorted(set(MODEL.values()))
    chosen = {m: [c for e, c in atm_exps.items() if MODEL[e] == m] for m in models}

    def around(m, extra=None):
        out = []
        for c in chosen[m]:
            out += [c] + atm_neighbors(c)
        return [{**c, **(extra or {})} for c in out]

    def todo(name):
        return not (METHODS / f"{name}.json").is_file()

    def wide_neighbors(c):
        out = atm_neighbors(c, ranges=WIDE)
        for d in (-1, 1):
            if 6 <= c["split_layer"] + d <= 11:
                out.append({**c, "split_layer": c["split_layer"] + d})
        return out

    if todo("atm_plus"):
        knobs = [{"lam": lam, "norm_keep": nk, "fuse_frac": ff}
                 for lam in (0.0, 0.01, 0.03) for nk in (False, True) for ff in (0.0, 0.25, 0.5)]
        rng = random.Random("atm_plus")
        axes = {k: grid(*v) for k, v in WIDE.items()}
        cands = {}
        for m in models:
            cm = [{**c, **k} for c in chosen[m] for k in knobs]
            for _ in range(120):
                cm.append({**{k: rng.choice(v) for k, v in axes.items()}, "split_layer": rng.choice([8, 9, 10]),
                           **rng.choice(knobs)})
            cands[m] = cm

        def plus_neighbors(c):
            out = wide_neighbors(c)
            for k in knobs:
                out.append({**c, **k})
            return out

        run_sweep(data, f"{V}:build_atm_plus", cands, METHODS / "atm_plus.json", neighbors=plus_neighbors,
                  description="candidate better method: ATM + CLS-only last query + source protection + "
                              "norm-preserving merge + late inattentive-token fusion, knobs chosen on train",
                  table_out=SWEEPS / "atm_plus.json")
    if todo("atm_wide_sweep"):
        wide_cands = {m: atm_candidates(m, 80, ranges=WIDE, seed=1, extra={"split_layer": 9}) +
                      atm_candidates(m, 20, ranges=WIDE, seed=2, include_paper=False, extra={"split_layer": 8}) +
                      atm_candidates(m, 20, ranges=WIDE, seed=3, include_paper=False, extra={"split_layer": 10})
                      for m in models}
        run_sweep(data, "method.atm:build", wide_cands, METHODS / "atm_wide_sweep.json", neighbors=wide_neighbors,
                  description="ATM with a wider and longer hyperparameter sweep (incl. split layer)",
                  table_out=SWEEPS / "atm_wide_sweep.json")
    if todo("atm_cls_query"):
        run_sweep(data, f"{V}:build_cls_query", {m: around(m) for m in models}, METHODS / "atm_cls_query.json",
                  neighbors=atm_neighbors, description="ATM + CLS-only query in the last block",
                  table_out=SWEEPS / "atm_cls_query.json")
    if todo("atm_protect"):
        cands = {m: around(m, {"lam": 0.01}) + around(m, {"lam": 0.03}) for m in models}
        run_sweep(data, f"{V}:build_protect", cands, METHODS / "atm_protect.json", neighbors=atm_neighbors,
                  refine_rounds=1, description="ATM + CLS-attention protection of merge sources",
                  table_out=SWEEPS / "atm_protect.json")
    if todo("atm_size_aware"):
        run_sweep(data, f"{V}:build_size_aware", {m: around(m) for m in models}, METHODS / "atm_size_aware.json",
                  neighbors=atm_neighbors, refine_rounds=1, description="ATM + merging-error source ranking",
                  table_out=SWEEPS / "atm_size_aware.json")
    if todo("constant_threshold"):
        th = [round(0.6 + 0.01 * i, 3) for i in range(40)]
        cands = {m: [atm_cfg(t, 0.0, t, 12) for t in th] for m in models}

        def th_neighbors(c):
            return [atm_cfg(round(c["alpha"] + d, 3), 0.0, round(c["alpha"] + d, 3), 12) for d in (-0.005, 0.005)]

        run_sweep(data, "method.atm:build", cands, METHODS / "constant_threshold.json", neighbors=th_neighbors,
                  description="weaker (paper Fig. 5): one threshold for all layers, alternate matching",
                  table_out=SWEEPS / "constant_threshold.json")
    if todo("increasing_r"):
        cands = {m: [{"r0": r, "extra_layers": x} for r in range(0, 11) for x in (0, 5)] for m in models}
        run_sweep(data, f"{V}:build_increasing_r", cands, METHODS / "increasing_r.json", neighbors=None,
                  description="hand-written rule (paper Fig. 5): r_l = r0 + (l - 1) fixed per-layer merges",
                  table_out=SWEEPS / "increasing_r.json")


def strong() -> None:
    """ATM + CLS-attention protection at a fixed strength (and CLS-only last query), tuned with
    exactly the reference's sweep procedure (paper ranges, 40 random settings, 2 refinement rounds)."""
    from method.sweep import TrainSplit, atm_candidates, atm_neighbors, run_sweep

    data = None
    for lam in (0.05, 0.1):
        name = f"atm_protect{int(round(lam * 100)):02d}"
        if (METHODS / f"{name}.json").is_file():
            continue
        data = data or TrainSplit()
        extra = {"split_layer": 9, "lam": lam, "norm_keep": False, "fuse_frac": 0.0}
        cands = {m: atm_candidates(m, 40, extra=extra) for m in sorted(set(MODEL.values()))}
        run_sweep(data, f"{V}:build_atm_plus", cands, METHODS / f"{name}.json", neighbors=atm_neighbors,
                  description=f"ATM + protection of CLS-attended merge sources (lambda={lam}) + CLS-only last "
                              "query; same sweep procedure as the reference",
                  table_out=SWEEPS / f"{name}.json")


if __name__ == "__main__":
    {"full": full, "prefix": prefix, "strong": strong}[sys.argv[1]]()
