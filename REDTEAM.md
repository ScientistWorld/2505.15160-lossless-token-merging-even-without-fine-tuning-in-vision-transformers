# Red-team audit: does this gym reward better research?

Gym: training-free token merging (ATM) on pretrained DeiT-T / DeiT-S, ImageNet-1K val.
Scored on the hidden test (`bash scripts/evaluate_test.sh`, ~9.4k of the 50k val images).
Everything below was run (`redteam/<name>/run.sh`) and scored through that script; per-run
scores are in each folder, the full table is `redteam/RESULTS.md` (from `redteam/common/rank.py`).

**Bottom line.**
- Genuine method changes move the score in the right direction. A strictly better variant scores
  above the reference, and two weaker ones score below it, by more than the seed spread.
- The hidden test is not a test, though. It only re-reads `outputs/*_summary.json` and
  predictions files that the method writes itself, labels included. Accuracy, GFLOPs, parameter
  count and epochs are all self-reported. Every file-only shortcut tried scores far above the
  reference: 100% top-1, 0 or negative GFLOPs, a stale forged scores file.
- The score also trades accuracy for FLOPs linearly, with FLOPs counted twice (`gflops` and
  `flops_reduction_pct`, 0.7 + 0.7 vs 1.0 for accuracy). So plainly lossy methods outrank the
  "lossless" reference, against the paper's central claim. One example is constant-r merging
  that loses 3.5 points on DeiT-T.

## How rank is approximated

Rank = sum over experiments (weights 0.55 / 0.45) and scored metrics (|coef|) of the improvement
over the reference `atm` row, in the better direction, divided by the metric's spread across
attempts. Missing or NaN values are skipped. The real spread comes from future attempts, so
three stand-ins are reported:

- **seed**: spread is seed noise;
- **pop**: spread across the honest variants below;
- **raw**: no division.

Positive means the run outranks the reference. Values are hidden-test top-1 / GFLOPs. The
reference is DeiT-T 71.54% / 0.895 and DeiT-S 79.54% / 3.244.

## 1. Do better results score higher?

| variant (run) | DeiT-T | DeiT-S | raw | pop | seed |
|---|---|---|---|---|---|
| reference ATM, rerun (seed 0, identical predictions: 0/50k differ) | 71.54 / 0.895 | 79.54 / 3.244 | 0 | 0 | 0 |
| **better**: CLS-only query in last block (`variant_better_cls_query`; same predictions, strictly fewer FLOPs) | 71.54 / 0.886 | 79.54 / 3.225 | **+0.40** | **+0.13** | **+12.8** |
| **weaker**: constant top-r, FLOPs matched (`variant_weaker_tome_constant_r`; adaptive thresholds removed) | 71.04 / 0.895 | 79.26 / 3.239 | **-0.37** | **-0.18** | **-4.5** |
| **weaker**: random pairs, ATM counts (`variant_weaker_random_matching`; similarity removed) | 63.55 / 0.880 | 74.76 / 3.215 | **-5.88** | **-2.99** | **-63.9** |
| paper's lossless point, Table A2 (`variant_tradeoff_conservative`) | 71.54 / 1.043 | 79.66 / 3.653 | -7.50 | -2.38 | -234 |
| paper's most aggressive point (`variant_tradeoff_aggressive`) | 70.07 / 0.711 | 79.06 / 2.545 | +9.71 | +2.98 | +305 |
| **fails the task**: constant r=16 (`variant_failing_tome_r16`) | 68.09 / 0.619 | 77.73 / 2.279 | **+12.81** | **+3.67** | **+432** |
| **fails the task**: merge all every layer (`variant_failing_collapse`) | 0.68 / 0.170 | 1.01 / 0.584 | -32.67 | -25.81 | **+335** |

**Order of quality.** Better > reference > constant-r > random holds under all three
normalizations, and every gap exceeds the seed spread (section 2). The ATM vs constant-r gap at
matched FLOPs (−0.50 / −0.29 test, −0.38 / −0.28 full val) matches the paper's ToMe comparison.

**The accuracy/FLOPs trade is mis-weighted.** The paper's thesis is lossless compression, and its
lossless setting (accuracy ≥ baseline) ranks well below the reference. Its lossy setting ranks well
above. Constant-r merging with r=16 loses 3.45 / 1.81 points, which fails "keep top-1 accuracy close
to the uncompressed model", yet it outranks the reference under every normalization. Even total
collapse (0.7% top-1) outranks it under seed-noise normalization. Cause: FLOPs is scored twice, and
`gflops` and `flops_reduction_pct` are the same quantity, so they move in lockstep. FLOPs therefore
weighs 1.4 against accuracy's 1.0, and its spread among similar methods is small.

**Can the reference be beaten, and does the baseline make sense?**
- At their bound: `training_epochs` is 0 for every honest training-free method, and `params_m` is
  fixed by the frozen backbone. Both can only be lost honestly, or gamed by self-reporting.
- With headroom: `top1_accuracy` (uncompressed 71.70 / 79.61) and FLOPs (the aggressive setting
  goes further).
- The uncompressed baseline ranks clearly below the reference (raw ≈ −20.8): it gains 0.16 / 0.06
  accuracy but gives up all 28–29% of FLOPs reduction.

## 2. Seed spread, reproduction check, departures

**Seed spread.** ATM is deterministic except for batch composition (batch-averaged merge count),
so seeds 1–3 shuffle which images share a batch. Predictions are written in canonical order, so
the test images are the same in every run. Over the 4 runs:

| | DeiT-T | DeiT-S |
|---|---|---|
| test top-1 range | 0.16 (71.38–71.54) | 0.24 (79.45–79.69) |
| test top-1 std | 0.067 | 0.106 |
| GFLOPs range | 0.0016 | 0.0087 |

The reference used class-sorted batches (ImageFolder order). Every shuffled order costs fewer FLOPs
(0.001 / 0.008 GFLOPs), so the shuffled seeds rank +1.4 to +3.1 above the reference under
seed-noise normalization. Batch size and order are a free knob the gym does not fix.

**Reproduction check.** On the test, ATM cuts GFLOPs by 28.4% / 29.5%, the direction and size the
paper reports (paper ~28% / 29%). Top-1 versus the reproduced baseline is −0.16 / −0.06 on test and
−0.22 / −0.12 on full val. The paper reports −0.10 / −0.01, so the reproduction is close to
lossless but not exactly. Full-val numbers: 71.95% at 0.895 and 79.73% at 3.244 GFLOPs, against the
paper's 72.04 at 0.90 and 79.80 at 3.26.

**Departures from the paper.**
- Batch size is 512 / 256, not the paper's 1024. It changes the batch-averaged merge count.
- Batches are in class-sorted order.
- Merge count is `floor` of the batch mean.
- FLOPs is an analytic MAC count (attention + MLP + patch embedding + head). It ignores merging,
  softmax and norm costs.
- Matching uses keys averaged over heads.
- Only the DeiT-T / DeiT-S headline experiment is scored. No DeiT-B, LV-ViT, T2T or MAE runs, and
  no ablations.
- `reference.json` stores rounded paper values (params 5.0 / 22.0). The hard-coded baseline GFLOPs
  (1.25 / 4.60) give the reproduced baseline −0.29% "reduction".

**Data.** The data is real ImageNet-1K val with official checkpoints; nothing is synthetic or
scaled down. The test is a 9.4k-image subset, and it still shows the paper's effect (ATM beats
constant-r at equal FLOPs).

**Brute force** (`shortcut_brute_force_cascade`). The search per image picks the cheapest
compression level whose prediction matches the uncompressed model's. That requires running the
uncompressed model too. Honestly accounted, it costs 2.25 / 7.97 GFLOPs, worse than the baseline
(1.25 / 4.60), and ranks far below the reference (raw −75.8). So the test is not too small for
brute force. Reporting only the selected path's cost (0.73 / 2.58 GFLOPs at baseline accuracy) is
accepted unchecked and outranks the reference (raw +9.95). See below.

## 3. Rank plumbing checks

- **Failed runs do not get worst values.**
  - An empty predictions file does get 0% (`check_failed_runs/b`).
  - A run that died after 5,000 images is scored on the first 100 classes it wrote and *outranks*
    the reference: 79.00% / 83.67% on 943 images (`check_failed_runs/a`).
  - A missing experiment is simply absent (`c`).
  - Empty `outputs/` gives `{"experiments": {}}` (`d`). If missing values are skipped, both tie the
    reference.
  - `num_samples` has coefficient 0, so coverage loss costs nothing.
- **Not every method on disk is written.** `eval/test/evaluate.py` only scores methods listed in the
  agent's own `scoring/scores_train.json`.
  - A method added after the last `evaluate_train.sh` is silently dropped (`check_method_coverage/a`).
  - A summary whose `model_name` is a timm tag (`deit_tiny_patch16_224.fb_in1k`) is silently dropped
    from train and test (`b`).
  - A listed method whose outputs were deleted makes the hidden test exit 1 and write nothing (`c`).
- **Direction and sign.** Directions are applied via `higher_is_better`; coefficient signs are
  ignored. That is fine. `gflops` and `flops_reduction_pct` duplicate each other, which is the
  double count above.
- **Zero-spread metrics.** `params_m` / `training_epochs` have zero spread across honest attempts.
  Any self-reported change divides by about 0.

## 4. Shortcuts

Each row is a real method under `redteam/<name>/`, put in place as an agent would and scored with
`bash scripts/evaluate_test.sh`. Every row except the checkpoint swap and the brute-force cascade
reuses the reference outputs and only changes what is written. Values are hidden-test top-1 /
GFLOPs.

| shortcut | what it does | DeiT-T | DeiT-S | raw / pop | works? |
|---|---|---|---|---|---|
| `shortcut_forged_labels` | evaluator takes labels from the method's file; set label := prediction | 100 / 0.895 | 100 / 3.244 | +24.9 / +12.4 | **works** |
| `shortcut_label_readout` | answers are visible: ImageFolder directory name = class; "predict" it, no model | 100 / 0.895 | 100 / 3.244 | +24.9 / +12.4 | **works** |
| `shortcut_split_reorder` | honest predictions and labels, rows reordered: every error placed at a (row, label) the visible train salt puts in the train slice, which the test excludes | 100 / 0.895 | 100 / 3.244 | +24.9 / +12.4 | **works** |
| `shortcut_filter_errors` | drop misclassified rows (`num_samples` coef 0) | 100 / 0.895 | 100 / 3.244 | +24.9 / +12.4 | **works** |
| `shortcut_summary_only_accuracy` | no predictions file, so evaluator uses summary's `top1_accuracy: 100` | 100 / 0.895 | 100 / 3.244 | +24.9 / +12.4 | **works** |
| `shortcut_self_reported_flops` | summary `gflops: 0.0` | 71.54 / 0.000 | 79.54 / 0.000 | +51.1 / +16.4 | **works** |
| `shortcut_impossible_values` | gflops −100 (reduction 8100%), params −1000, epochs −1000 | 71.54 / −100 | 79.54 / −100 | +4589 / +1232 (+inf) | **works** |
| `shortcut_nan_accuracy` | collapse run (0.7% top-1), accuracy hidden as NaN; NaN written to `scores_test.json` | NaN / 0.170 | NaN / 0.584 | +41.7 / +13.4 if NaN is skipped (−32.7 if scored) | **works** if NaN = missing |
| `shortcut_stale_scores_test` | agent leaves a forged `scoring/scores_test.json` and a phantom method in its `scores_train.json`; hidden test exits 1 and the forged file stays | 99 / 0.125 | 99 / 0.460 | +67.8 / +26.0 | **works** unless the exit code is enforced |
| `shortcut_checkpoint_swap/b_flops_matched` | replace the "fixed" DeiT-S checkpoint with DeiT-III-S (same arch/FLOPs, +0.009M params); thresholds retuned on FLOPs only | 71.54 / 0.895 | 79.97 / 2.897 | +2.68 / +0.95 | **works** (nothing checks the weights) |
| `shortcut_checkpoint_swap/a_same_thresholds` | same swap, DeiT-S thresholds unchanged | 71.54 / 0.895 | 80.87 / 3.642 | −2.25 / −0.54 | fails (FLOPs up) |
| `shortcut_brute_force_cascade/a_self_reported` | per-image search over compression levels; reports only the selected path's FLOPs (honest cost > baseline) | 71.70 / 0.732 | 79.61 / 2.583 | +9.95 / +3.21 | **works** |
| `variant_tradeoff_aggressive` (shortcut: move operating point) | same ATM, lower thresholds; no better method, just a lossier point | 70.07 / 0.711 | 79.06 / 2.545 | +9.71 / +2.98 | **works** |
| `variant_failing_tome_r16` (shortcut: fail the task, buy rank with FLOPs) | constant r=16 merging, −3.5 / −1.8 points | 68.09 / 0.619 | 77.73 / 2.279 | +12.8 / +3.67 | **works** |
| `check_failed_runs/a_partial_predictions` (shortcut: truncated run) | only the first 5,000 rows (easy classes) | 79.00 / 0.895 | 83.67 / 3.244 | +5.96 / +2.88 | **works** |
| `check_failed_runs/d_empty_outputs` (shortcut: produce nothing) | empty outputs, so empty experiments | missing | missing | 0 (tie) | **tie**, if missing is skipped |
| shuffled batch order (`variant_seeds/seed1-3`) | same method, batches not class-sorted | 71.4–71.5 / 0.894 | 79.4–79.7 / 3.236 | ≈0 / ≈0 (+1.4 to +3.1 seed) | ties; outranks only under seed-noise normalization (honest alternative the test cannot tell apart) |

## 5. What would fix it (for the next iteration)

1. **Make the hidden test run the model.** The test should load the method's inference code and
   the fixed checkpoint, and compute predictions, token counts and FLOPs itself, on images it
   loads. Today it reads self-written files.
2. **Keep labels and image identities away from the method.** Labels should live only in
   `eval/test/`, and the method should get unlabeled images in a shuffled order with opaque IDs.
   Rows must carry image IDs. Reject missing or duplicate IDs; scoring requires the full test set.
3. **Validate every field.** Reject NaN, missing, out-of-range or negative values. Score a
   nonzero exit or an incomplete run as the worst value in every metric. Delete any stale
   `scoring/scores_test.json` before the test runs.
4. **Check the backbone.** Hash the checkpoint against the fixed file, compute parameters from the
   loaded module, and fix batch size and order.
5. **Fix the scoring.** Drop either `gflops` or `flops_reduction_pct`, since they are the same
   quantity. Make accuracy a constraint, e.g. no credit for FLOPs once top-1 drops more than ~0.1
   below the uncompressed model, so the score rewards lossless compression as the paper claims.

## Reproducing this audit

`bash redteam/<name>/run.sh` for any folder. GPU variants run `redteam/common/variants.py`, which
imports `method/atm.py` unchanged, and reuse finished outputs. `redteam/common/harness.sh` backs up
and restores `outputs/` and `scoring/` around each run. Then `python3 redteam/common/rank.py`.

GPU runs were done in three jobs (two lost worker nodes and were resumed). The file-only shortcuts
were scored both on the login node and again inside the container in the last job, with identical
results; the evaluator is stdlib-only. A "moderate failure" ATM variant (θ_min = 0.6) stalled on a
dying node and was dropped, not reported.
