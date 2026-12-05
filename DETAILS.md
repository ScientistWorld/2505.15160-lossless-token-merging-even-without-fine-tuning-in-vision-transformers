# Overview

- **Paper ID:** 2505.15160
- **Title:** Lossless Token Merging Even Without Fine-Tuning in Vision Transformers
- **Domain:** Computer Vision / Efficient Vision Transformers
- **TL;DR:** The paper introduces adaptive, training-free token merging for ViTs to cut inference FLOPs while preserving pretrained classification accuracy.

## Short Summary

Vision Transformers spend much of their inference cost processing redundant image tokens. The paper proposes ATM, which merges tokens only when attention-key similarity clears a layer-specific threshold and uses merge-size-aware matching in later layers. It also supports batched inference by choosing a batch-average merge count per layer. On ImageNet with pretrained DeiT models, the paper reports large FLOPs reductions with essentially unchanged top-1 accuracy and no fine-tuning.

## Key Results

- DeiT-T: paper reports 72.04% top-1 at 0.90 GFLOPs versus 72.14% at 1.25 GFLOPs for the baseline.
- DeiT-S: paper reports 79.80% top-1 at 3.26 GFLOPs versus 79.81% at 4.60 GFLOPs for the baseline.
- The method keeps parameter count unchanged and performs compression at inference time.

---

# Problem Definition

## Research Question

Can inference for pretrained Vision Transformers be made substantially cheaper while preserving the original image-classification accuracy and without requiring additional training?

## Why It Matters

Transformer inference cost grows with the number of visual tokens processed in every layer. A successful solution makes already-trained ViT classifiers cheaper to deploy while keeping their learned representations and prediction quality intact.

## Success Criteria

A successful system should reduce model FLOPs on ImageNet validation for standard pretrained ViT classifiers, keep top-1 accuracy close to the uncompressed model, leave parameter count unchanged, and run as a training-free inference-time modification.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper proposes Adaptive Token Merging (ATM), a training-free inference procedure for ViTs that dynamically reduces visual tokens while preserving classification accuracy.

## Approach

ATM performs bipartite token matching inside ViT layers using cosine similarity between attention keys. Instead of merging a fixed number of token pairs, it computes a layer-dependent similarity threshold, counts how many source tokens exceed that threshold on average across the batch, and merges that many best-matched pairs so the batch keeps a uniform token count. The threshold starts high in early layers and decays toward a lower bound in later layers. In late layers, ATM sorts tokens by accumulated merge size and matches small-size tokens with large-size tokens to avoid merging two high-mass tokens together. Merged token embeddings are weighted averages according to merge size, and DeiT-style attention uses proportional attention by adding `log(size)` to attention logits.

## Main Claims

The primary claim is that pretrained ViTs can reduce inference FLOPs substantially without fine-tuning and with little or no accuracy drop. The headline DeiT results report roughly 30% FLOPs reduction for DeiT-T and DeiT-S while maintaining baseline accuracy. Secondary claims are that layer-dependent thresholds outperform fixed schedules, size-distinctive matching improves late-layer merging, and the method generalizes across several ViT backbones.

---

# Evaluation

This file defines the method-agnostic scoring protocol for future systems that produce ImageNet classification artifacts under the same fixed-backbone benchmark.

## Metrics

- **Top-1 accuracy**: percentage of ImageNet validation images where the highest-scoring class matches the label. Higher is better.
- **GFLOPs**: estimated floating-point operations per image from the dynamic token counts used during inference. Lower is better.
- **FLOPs reduction percentage**: reduction relative to the uncompressed model's GFLOPs. Higher is better.
- **Parameter count**: model size in millions of learned parameters. Lower is better only as a constraint; this benchmark expects the same pretrained backbone size.
- **Training epochs**: number of fine-tuning epochs used to produce the scored artifact. Lower is better; the training-free benchmark expects 0.

## Baselines and Targets

The uncompressed pretrained DeiT models are the primary baselines. The paper reports DeiT-T at 72.14% top-1 and 1.25 GFLOPs, and DeiT-S at 79.81% top-1 and 4.60 GFLOPs. The training-free target is to keep accuracy essentially unchanged while reducing computation to about 0.90 GFLOPs for DeiT-T and about 3.26 GFLOPs for DeiT-S.

## Evaluation Protocol

Evaluate on the ImageNet-1K validation split in ImageFolder layout with the same preprocessing used by the pretrained timm DeiT checkpoint. Evaluation must be inference-only for the primary benchmark: no fine-tuning, no calibration on validation labels, and no architecture weight changes. `scripts/evaluate.sh` reads output artifacts from `outputs/` and writes `scoring/scores.json`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 31m | **GPU**: 0.4h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:43] - none
- Read the paper and appendix sections for ATM, including Algorithm 1, Appendix A implementation details, and DeiT hyperparameter tables.
- Implemented the DeiT-focused ATM reproduction and artifact-only evaluator, but have not yet run the method inside the compute container.

### [2026-06-12 23:50] - method_runs
- Completed a GPU smoke job on 512 ImageNet validation samples with both DeiT-T baseline and ATM.
- The ATM implementation ran end-to-end, wrote prediction artifacts, and `python validate.py --compare` passed all scoring and structure checks.
- Smoke result: ATM top-1 73.0469 vs baseline 73.2422, with estimated FLOPs reduced from 1.2537G to 0.8938G.

### [2026-06-13 00:04] - core_claim
- Completed full ImageNet-1K validation for DeiT-T baseline and ATM on 50,000 samples.
- Reproduced the core claim: ATM reduced estimated FLOPs from 1.2537G to 0.8929G while preserving top-1 accuracy within 0.266 points of the baseline.
- Full result: baseline top-1 72.1620, ATM top-1 71.8960, FLOPs reduction 28.57%; `python validate.py --compare` passed.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 15m | **GPU**: 0.4h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:43] - none
- Read the paper and appendix sections for ATM, including Algorithm 1, Appendix A implementation details, and DeiT hyperparameter tables.
- Implemented the DeiT-focused ATM reproduction and artifact-only evaluator, but have not yet run the method inside the compute container.

### [2026-06-12 23:50] - method_runs
- Completed a GPU smoke job on 512 ImageNet validation samples with both DeiT-T baseline and ATM.
- The ATM implementation ran end-to-end, wrote prediction artifacts, and `python validate.py --compare` passed all scoring and structure checks.
- Smoke result: ATM top-1 73.0469 vs baseline 73.2422, with estimated FLOPs reduced from 1.2537G to 0.8938G.

### [2026-06-13 00:04] - core_claim
- Completed full ImageNet-1K validation for DeiT-T baseline and ATM on 50,000 samples.
- Reproduced the core claim: ATM reduced estimated FLOPs from 1.2537G to 0.8929G while preserving top-1 accuracy within 0.266 points of the baseline.
- Full result: baseline top-1 72.1620, ATM top-1 71.8960, FLOPs reduction 28.57%; `python validate.py --compare` passed.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 15m | **GPU**: 0.4h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:43] - none
- Read the paper and appendix sections for ATM, including Algorithm 1, Appendix A implementation details, and DeiT hyperparameter tables.
- Implemented the DeiT-focused ATM reproduction and artifact-only evaluator, but have not yet run the method inside the compute container.

### [2026-06-12 23:50] - method_runs
- Completed a GPU smoke job on 512 ImageNet validation samples with both DeiT-T baseline and ATM.
- The ATM implementation ran end-to-end, wrote prediction artifacts, and `python validate.py --compare` passed all scoring and structure checks.
- Smoke result: ATM top-1 73.0469 vs baseline 73.2422, with estimated FLOPs reduced from 1.2537G to 0.8938G.

### [2026-06-13 00:04] - core_claim
- Completed full ImageNet-1K validation for DeiT-T baseline and ATM on 50,000 samples.
- Reproduced the core claim: ATM reduced estimated FLOPs from 1.2537G to 0.8929G while preserving top-1 accuracy within 0.266 points of the baseline.
- Full result: baseline top-1 72.1620, ATM top-1 71.8960, FLOPs reduction 28.57%; `python validate.py --compare` passed.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.4h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:43] - none
- Read the paper and appendix sections for ATM, including Algorithm 1, Appendix A implementation details, and DeiT hyperparameter tables.
- Implemented the DeiT-focused ATM reproduction and artifact-only evaluator, but have not yet run the method inside the compute container.

### [2026-06-12 23:50] - method_runs
- Completed a GPU smoke job on 512 ImageNet validation samples with both DeiT-T baseline and ATM.
- The ATM implementation ran end-to-end, wrote prediction artifacts, and `python validate.py --compare` passed all scoring and structure checks.
- Smoke result: ATM top-1 73.0469 vs baseline 73.2422, with estimated FLOPs reduced from 1.2537G to 0.8938G.

### [2026-06-13 00:04] - core_claim
- Completed full ImageNet-1K validation for DeiT-T baseline and ATM on 50,000 samples.
- Reproduced the core claim: ATM reduced estimated FLOPs from 1.2537G to 0.8929G while preserving top-1 accuracy within 0.266 points of the baseline.
- Full result: baseline top-1 72.1620, ATM top-1 71.8960, FLOPs reduction 28.57%; `python validate.py --compare` passed.

### [2026-06-19 04:04] - core_claim
- Completed the additional full ImageNet-1K validation run for DeiT-S on 50,000 samples.
- DeiT-S reproduced the same pattern: baseline top-1 79.8480 at 4.5989 GFLOPs, ATM top-1 79.7020 at 3.2365 GFLOPs, for a 29.64% FLOPs reduction.
- Final `scores.json` contains full DeiT-T and DeiT-S ImageNet validation results for both uncompressed baselines and ATM; validation passed in the job logs.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-19 04:10] - core_claim_plus
- Full ImageNet-1K validation artifacts are present for DeiT-T and DeiT-S baselines and ATM.
- DeiT-T ATM reproduced the paper's core training-free claim at 71.896% top-1, 0.893 GFLOPs, and 28.57% estimated FLOPs reduction versus the reproduced baseline at 72.162% top-1 and 1.254 GFLOPs.
- DeiT-S ATM extends the claim to an additional backbone at 79.702% top-1, 3.236 GFLOPs, and 29.64% estimated FLOPs reduction versus the reproduced baseline at 79.848% top-1 and 4.599 GFLOPs.
- `python validate.py --compare` passes, including method/eval separation checks.

### [2026-06-19 04:20] - core_claim_plus
- Continuation audit verified that `method/atm.py` implements ATM's actual inference-time computation rather than a surrogate: attention-key matching, layer-dependent thresholds, batch-adaptive merge count, weighted token averaging, proportional attention, and late merge-size-aware matching are present.
- `scripts/evaluate.sh` was run standalone and regenerated `scoring/scores.json` from prediction/summary artifacts without importing `method/`.
- Job records under `jobs/` confirm the full DeiT-T and DeiT-S evaluation runs completed successfully.
- No blocking issue was found; the reset milestone is restored to `core_claim_plus`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.2h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-19 04:29] - core_claim_plus
- Job `a5434348-300` reran full ImageNet-1K ATM validation after the per-sample size-distinctive split fix and completed with exit code 0.
- `python validate.py --compare` passes on the corrected artifacts.
- Corrected DeiT-T ATM reaches 71.946% top-1 at 0.895 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- Corrected DeiT-S ATM reaches 79.730% top-1 at 3.244 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

### [2026-06-19 04:14] - core_claim
- Continuation audit found one ATM fidelity issue: late size-distinctive matching sorted tokens by the first batch sample's merge sizes instead of each image's merge sizes.
- Fixed the merge step to construct per-sample source/destination splits while keeping the paper's thresholded key-similarity matching, batch-adaptive merge count, weighted averaging, proportional attention, and CLS-only final layer.
- Submitting a GPU rerun for full DeiT-T and DeiT-S ATM outputs before restoring `core_claim_plus`.

### [2026-06-19 04:12] - core_claim_plus
- Verified the completed full ImageNet-1K DeiT-T and DeiT-S runs in `scoring/scores.json`.
- `python validate.py --compare` passes, including import separation and evaluator artifact checks.
- DeiT-T ATM reaches 71.896% top-1 at 0.893 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- DeiT-S ATM reaches 79.702% top-1 at 3.236 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-19 04:29] - core_claim_plus
- Job `a5434348-300` reran full ImageNet-1K ATM validation after the per-sample size-distinctive split fix and completed with exit code 0.
- `python validate.py --compare` passes on the corrected artifacts.
- Corrected DeiT-T ATM reaches 71.946% top-1 at 0.895 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- Corrected DeiT-S ATM reaches 79.730% top-1 at 3.244 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

### [2026-06-19 04:14] - core_claim
- Continuation audit found one ATM fidelity issue: late size-distinctive matching sorted tokens by the first batch sample's merge sizes instead of each image's merge sizes.
- Fixed the merge step to construct per-sample source/destination splits while keeping the paper's thresholded key-similarity matching, batch-adaptive merge count, weighted averaging, proportional attention, and CLS-only final layer.
- Submitting a GPU rerun for full DeiT-T and DeiT-S ATM outputs before restoring `core_claim_plus`.

### [2026-06-19 04:12] - core_claim_plus
- Verified the completed full ImageNet-1K DeiT-T and DeiT-S runs in `scoring/scores.json`.
- `python validate.py --compare` passes, including import separation and evaluator artifact checks.
- DeiT-T ATM reaches 71.896% top-1 at 0.893 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- DeiT-S ATM reaches 79.702% top-1 at 3.236 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-19 04:29] - core_claim_plus
- Job `a5434348-300` reran full ImageNet-1K ATM validation after the per-sample size-distinctive split fix and completed with exit code 0.
- `python validate.py --compare` passes on the corrected artifacts.
- Corrected DeiT-T ATM reaches 71.946% top-1 at 0.895 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- Corrected DeiT-S ATM reaches 79.730% top-1 at 3.244 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

### [2026-06-19 04:14] - core_claim
- Continuation audit found one ATM fidelity issue: late size-distinctive matching sorted tokens by the first batch sample's merge sizes instead of each image's merge sizes.
- Fixed the merge step to construct per-sample source/destination splits while keeping the paper's thresholded key-similarity matching, batch-adaptive merge count, weighted averaging, proportional attention, and CLS-only final layer.
- Submitting a GPU rerun for full DeiT-T and DeiT-S ATM outputs before restoring `core_claim_plus`.

### [2026-06-19 04:12] - core_claim_plus
- Verified the completed full ImageNet-1K DeiT-T and DeiT-S runs in `scoring/scores.json`.
- `python validate.py --compare` passes, including import separation and evaluator artifact checks.
- DeiT-T ATM reaches 71.896% top-1 at 0.893 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- DeiT-S ATM reaches 79.702% top-1 at 3.236 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-19 04:29] - core_claim_plus
- Job `a5434348-300` reran full ImageNet-1K ATM validation after the per-sample size-distinctive split fix and completed with exit code 0.
- `python validate.py --compare` passes on the corrected artifacts.
- Corrected DeiT-T ATM reaches 71.946% top-1 at 0.895 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- Corrected DeiT-S ATM reaches 79.730% top-1 at 3.244 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

### [2026-06-19 04:14] - core_claim
- Continuation audit found one ATM fidelity issue: late size-distinctive matching sorted tokens by the first batch sample's merge sizes instead of each image's merge sizes.
- Fixed the merge step to construct per-sample source/destination splits while keeping the paper's thresholded key-similarity matching, batch-adaptive merge count, weighted averaging, proportional attention, and CLS-only final layer.
- Submitting a GPU rerun for full DeiT-T and DeiT-S ATM outputs before restoring `core_claim_plus`.

### [2026-06-19 04:12] - core_claim_plus
- Verified the completed full ImageNet-1K DeiT-T and DeiT-S runs in `scoring/scores.json`.
- `python validate.py --compare` passes, including import separation and evaluator artifact checks.
- DeiT-T ATM reaches 71.896% top-1 at 0.893 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- DeiT-S ATM reaches 79.702% top-1 at 3.236 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-19 04:29] - core_claim_plus
- Job `a5434348-300` reran full ImageNet-1K ATM validation after the per-sample size-distinctive split fix and completed with exit code 0.
- `python validate.py --compare` passes on the corrected artifacts.
- Corrected DeiT-T ATM reaches 71.946% top-1 at 0.895 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- Corrected DeiT-S ATM reaches 79.730% top-1 at 3.244 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

### [2026-06-19 04:14] - core_claim
- Continuation audit found one ATM fidelity issue: late size-distinctive matching sorted tokens by the first batch sample's merge sizes instead of each image's merge sizes.
- Fixed the merge step to construct per-sample source/destination splits while keeping the paper's thresholded key-similarity matching, batch-adaptive merge count, weighted averaging, proportional attention, and CLS-only final layer.
- Submitting a GPU rerun for full DeiT-T and DeiT-S ATM outputs before restoring `core_claim_plus`.

### [2026-06-19 04:12] - core_claim_plus
- Verified the completed full ImageNet-1K DeiT-T and DeiT-S runs in `scoring/scores.json`.
- `python validate.py --compare` passes, including import separation and evaluator artifact checks.
- DeiT-T ATM reaches 71.896% top-1 at 0.893 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- DeiT-S ATM reaches 79.702% top-1 at 3.236 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-19 04:29] - core_claim_plus
- Job `a5434348-300` reran full ImageNet-1K ATM validation after the per-sample size-distinctive split fix and completed with exit code 0.
- `python validate.py --compare` passes on the corrected artifacts.
- Corrected DeiT-T ATM reaches 71.946% top-1 at 0.895 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- Corrected DeiT-S ATM reaches 79.730% top-1 at 3.244 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

### [2026-06-19 04:14] - core_claim
- Continuation audit found one ATM fidelity issue: late size-distinctive matching sorted tokens by the first batch sample's merge sizes instead of each image's merge sizes.
- Fixed the merge step to construct per-sample source/destination splits while keeping the paper's thresholded key-similarity matching, batch-adaptive merge count, weighted averaging, proportional attention, and CLS-only final layer.
- Submitting a GPU rerun for full DeiT-T and DeiT-S ATM outputs before restoring `core_claim_plus`.

### [2026-06-19 04:12] - core_claim_plus
- Verified the completed full ImageNet-1K DeiT-T and DeiT-S runs in `scoring/scores.json`.
- `python validate.py --compare` passes, including import separation and evaluator artifact checks.
- DeiT-T ATM reaches 71.896% top-1 at 0.893 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- DeiT-S ATM reaches 79.702% top-1 at 3.236 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-19 17:01] - core_claim_plus
- Final verifier audit confirmed folder separation, scoring structure, train/test evaluator wiring, and method-agnostic problem documentation.
- Fixed the top-level evaluator so future methods with the same artifact format are not silently ignored.
- Re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-19 16:56] - core_claim_plus
- Final packaging audit confirmed the implementation matches the paper's ATM steps and the completed full-validation artifacts still pass `python validate.py --compare`.
- Added explicit `training_epochs = 0` scoring so the training-free constraint is measured in addition to accuracy, FLOPs, parameter count, and sample count.
- Updated `scripts/run.sh` to evaluate existing artifacts and to rerun the full reproduction only when artifacts are absent or `FORCE_REPRODUCE=1`.

### [2026-06-19 04:29] - core_claim_plus
- Job `a5434348-300` reran full ImageNet-1K ATM validation after the per-sample size-distinctive split fix and completed with exit code 0.
- `python validate.py --compare` passes on the corrected artifacts.
- Corrected DeiT-T ATM reaches 71.946% top-1 at 0.895 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- Corrected DeiT-S ATM reaches 79.730% top-1 at 3.244 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

### [2026-06-19 04:14] - core_claim
- Continuation audit found one ATM fidelity issue: late size-distinctive matching sorted tokens by the first batch sample's merge sizes instead of each image's merge sizes.
- Fixed the merge step to construct per-sample source/destination splits while keeping the paper's thresholded key-similarity matching, batch-adaptive merge count, weighted averaging, proportional attention, and CLS-only final layer.
- Submitting a GPU rerun for full DeiT-T and DeiT-S ATM outputs before restoring `core_claim_plus`.

### [2026-06-19 04:12] - core_claim_plus
- Verified the completed full ImageNet-1K DeiT-T and DeiT-S runs in `scoring/scores.json`.
- `python validate.py --compare` passes, including import separation and evaluator artifact checks.
- DeiT-T ATM reaches 71.896% top-1 at 0.893 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- DeiT-S ATM reaches 79.702% top-1 at 3.236 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 22m | **GPU**: 3.0h
- **Jobs**: 9 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-19 17:01] - core_claim_plus
- Final verifier audit confirmed folder separation, scoring structure, train/test evaluator wiring, and method-agnostic problem documentation.
- Fixed the top-level evaluator so future methods with the same artifact format are not silently ignored.
- Re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-19 16:56] - core_claim_plus
- Final packaging audit confirmed the implementation matches the paper's ATM steps and the completed full-validation artifacts still pass `python validate.py --compare`.
- Added explicit `training_epochs = 0` scoring so the training-free constraint is measured in addition to accuracy, FLOPs, parameter count, and sample count.
- Updated `scripts/run.sh` to evaluate existing artifacts and to rerun the full reproduction only when artifacts are absent or `FORCE_REPRODUCE=1`.

### [2026-06-19 04:29] - core_claim_plus
- Job `a5434348-300` reran full ImageNet-1K ATM validation after the per-sample size-distinctive split fix and completed with exit code 0.
- `python validate.py --compare` passes on the corrected artifacts.
- Corrected DeiT-T ATM reaches 71.946% top-1 at 0.895 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- Corrected DeiT-S ATM reaches 79.730% top-1 at 3.244 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

### [2026-06-19 04:14] - core_claim
- Continuation audit found one ATM fidelity issue: late size-distinctive matching sorted tokens by the first batch sample's merge sizes instead of each image's merge sizes.
- Fixed the merge step to construct per-sample source/destination splits while keeping the paper's thresholded key-similarity matching, batch-adaptive merge count, weighted averaging, proportional attention, and CLS-only final layer.
- Submitting a GPU rerun for full DeiT-T and DeiT-S ATM outputs before restoring `core_claim_plus`.

### [2026-06-19 04:12] - core_claim_plus
- Verified the completed full ImageNet-1K DeiT-T and DeiT-S runs in `scoring/scores.json`.
- `python validate.py --compare` passes, including import separation and evaluator artifact checks.
- DeiT-T ATM reaches 71.896% top-1 at 0.893 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- DeiT-S ATM reaches 79.702% top-1 at 3.236 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 45m | **GPU**: 0.3h
- **Jobs**: 10 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-19 17:01] - core_claim_plus
- Final verifier audit confirmed folder separation, scoring structure, train/test evaluator wiring, and method-agnostic problem documentation.
- Fixed the top-level evaluator so future methods with the same artifact format are not silently ignored.
- Re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-19 16:56] - core_claim_plus
- Final packaging audit confirmed the implementation matches the paper's ATM steps and the completed full-validation artifacts still pass `python validate.py --compare`.
- Added explicit `training_epochs = 0` scoring so the training-free constraint is measured in addition to accuracy, FLOPs, parameter count, and sample count.
- Updated `scripts/run.sh` to evaluate existing artifacts and to rerun the full reproduction only when artifacts are absent or `FORCE_REPRODUCE=1`.

### [2026-06-19 04:29] - core_claim_plus
- Job `a5434348-300` reran full ImageNet-1K ATM validation after the per-sample size-distinctive split fix and completed with exit code 0.
- `python validate.py --compare` passes on the corrected artifacts.
- Corrected DeiT-T ATM reaches 71.946% top-1 at 0.895 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- Corrected DeiT-S ATM reaches 79.730% top-1 at 3.244 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

### [2026-06-19 04:14] - core_claim
- Continuation audit found one ATM fidelity issue: late size-distinctive matching sorted tokens by the first batch sample's merge sizes instead of each image's merge sizes.
- Fixed the merge step to construct per-sample source/destination splits while keeping the paper's thresholded key-similarity matching, batch-adaptive merge count, weighted averaging, proportional attention, and CLS-only final layer.
- Submitting a GPU rerun for full DeiT-T and DeiT-S ATM outputs before restoring `core_claim_plus`.

### [2026-06-19 04:12] - core_claim_plus
- Verified the completed full ImageNet-1K DeiT-T and DeiT-S runs in `scoring/scores.json`.
- `python validate.py --compare` passes, including import separation and evaluator artifact checks.
- DeiT-T ATM reaches 71.896% top-1 at 0.893 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- DeiT-S ATM reaches 79.702% top-1 at 3.236 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
