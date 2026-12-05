# Evaluation Targets

Score a method with `bash scripts/evaluate_train.sh` (visible split, 19,971 images).
The hidden test, `bash scripts/evaluate_test.sh` (30,029 held-out images), is what is
ranked.

The evaluator itself:
- runs every spec in `outputs/methods/`;
- meters compute over import, `build()` and forward;
- fails any run over budget (top-1 0).

So `top1_accuracy` within the budget is the only scored metric. `gflops` is reported as
the constraint. The rank weights the experiments 0.2 / 0.2 / 0.3 / 0.3 (see
`scoring/reference.json`).

Reference values below are hidden-test top-1 % / metered GFLOPs; train values are in
brackets.

## deit_tiny_imagenet (DeiT-T, budget 0.90 GFLOPs)
- **Primary target**: `top1_accuracy`, higher is better. Get as close to the
  uncompressed model (72.10 test) as possible while spending at most 0.90 GFLOPs.
- **Constraint target**: `gflops` ≤ 0.90. The backbone and its parameters are
  unchanged, and there is no training.
- **Reference**:
  - `atm` 71.86 / 0.893 [72.08 / 0.891];
  - baseline `tome` (static merging at the same budget) 71.30 / 0.896 [71.58].
- **Paper**: ATM 72.04 at 0.90, ToMe 71.6 at 0.9, uncompressed 72.14.

## deit_small_imagenet (DeiT-S, budget 3.26 GFLOPs)
- **Primary target**: `top1_accuracy`, higher is better, against the uncompressed
  79.93 (test).
- **Constraint target**: `gflops` ≤ 3.26, unchanged backbone, no training.
- **Reference**: `atm` 79.84 / 3.032 [79.51 / 3.022]; `tome` 79.42 / 3.253 [79.14].
- **Paper**: ATM 79.80 at 3.26, uncompressed 79.81.
- This experiment is essentially at its ceiling. It guards the "no accuracy loss" claim.

## deit_tiny_imagenet_high_compression (DeiT-T, budget 0.72 GFLOPs)
- **Primary target**: `top1_accuracy`, higher is better. This is where accuracy drops
  and methods separate.
- **Constraint target**: `gflops` ≤ 0.72, unchanged backbone, no training.
- **Reference**: `atm` 70.65 / 0.701 [71.03 / 0.699]; `tome` 70.13 / 0.718 [70.14].
- **Paper**: ATM 71.08 at 0.72 (Table A2).
- **Headroom**: a variant of the reference that protects CLS-attended tokens from
  merging reaches 71.09 (+0.44 ± 0.12 paired); see `HARDENING.md`.

## deit_small_imagenet_high_compression (DeiT-S, budget 2.56 GFLOPs)
- **Primary target**: `top1_accuracy`, higher is better.
- **Constraint target**: `gflops` ≤ 2.56, unchanged backbone, no training.
- **Reference**: `atm` 79.07 / 2.540 [78.90 / 2.532]; `tome` 78.72 / 2.543 [78.18].
- **Paper**: ATM 79.08 at 2.56 (Table A2).
- **Headroom**: the same protected variant reaches 79.26 (+0.19 ± 0.10).

## Ablation targets (all experiments, `redteam/hardening/RESULTS.md`)
At equal budget, ATM's adaptive, layer-dependent merging beats:
- static merging (ToMe): 0.35-0.55 points;
- a constant threshold: 0.57-1.79 points;
- an increasing fixed schedule: 0.11-0.28 points;
- random pairing: 6-22 points.

These match the paper's Table 2 and Figure 5.
