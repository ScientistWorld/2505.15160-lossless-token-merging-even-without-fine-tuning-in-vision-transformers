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

Given an already-trained Vision Transformer image classifier, how much of its inference
computation can be removed, without any further training, while keeping its ImageNet
top-1 accuracy as close as possible to the uncompressed model?

## Why It Matters

Transformer inference cost grows with the number of visual tokens every layer
processes. Pretrained ViT classifiers are expensive to deploy, and retraining or
fine-tuning them for a cheaper architecture is costly. A procedure that makes the
same frozen classifier cheaper at inference time, with little or no accuracy loss,
can be applied to models that already exist.

## The Task in This Benchmark

- The classifiers are fixed: the official pretrained DeiT-Tiny and DeiT-Small
  ImageNet-1K checkpoints. Their weights may not change, and no weights may be added
  or learned.
- A method changes how the given network processes an image at inference time. It
  receives the frozen network and returns a function that maps a batch of images to
  class logits.
- Each experiment fixes a compute budget in GFLOPs per image (multiply-accumulates of
  the forward pass, the usual convention for ViT FLOPs). The evaluator measures the
  compute itself. A method that spends more than the budget fails the experiment.
- Within the budget, the goal is the highest top-1 accuracy on held-out ImageNet-1K
  validation images.

Two budgets per backbone are scored:

- one at roughly 28-29% below the uncompressed cost, where accuracy should be close to
  the uncompressed model's;
- one at roughly 43-44% below, where some accuracy loss is expected and the
  differences between methods are larger.

## Success Criteria

A better method reaches higher held-out top-1 accuracy at the same budget, on both
backbones and at both budgets. It must keep the frozen classifier unchanged and use no
training, and it must stay within each budget on images it has never seen.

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

The evaluator runs your method itself, on images it loads, with backbone weights it
loads, and recomputes every number. Nothing a method writes is read as a result.

## How a method is submitted

A method is a JSON spec in `outputs/methods/<name>.json`:

```json
{"entry": "package.module:build",
 "experiments": {"deit_tiny_imagenet": {"any": "config"}, "...": {}}}
```

`build(model, task)` is called once per experiment, in a fresh worker process:

- `model` is the frozen pretrained timm `VisionTransformer`
  (`deit_tiny_patch16_224` or `deit_small_patch16_224`, official DeiT checkpoints).
  It is in eval mode, `requires_grad=False`, and its attention blocks have
  `fused_attn=False`.
- `task` is a dict with `experiment`, `model_name`, `gflops_budget`, `batch_size`
  (1024) and `config` (your spec's entry for this experiment, or `None`).
- `build` returns a callable that maps a float32 batch `[B, 3, 224, 224]` on the GPU,
  normalised with the ImageNet mean/std, to logits `[B, 1000]`.

Images get timm's DeiT eval transform (bicubic resize to 256, centre crop 224). Batches
are 1024 images in a fixed evaluator-chosen order. The last batch is smaller.

## Metrics (per experiment)

| metric | direction | scored | meaning |
|---|---|---|---|
| `top1_accuracy` | higher | yes (coefficient 1) | % of images whose argmax logit is the label |
| `gflops` | lower | no (constraint) | metered compute per image, see below; must not exceed the budget |

**Compute** is measured by a meter on PyTorch's dispatcher while your code runs: the
import of your entry module, `build()` and every forward call. It counts:

- multiply-accumulates of matmul, linear, convolution and attention kernels, at
  1 MAC = 1 FLOP, the usual ViT convention;
- the output size of every other op. Up to 5% of the MACs is free; anything beyond
  that is charged 1:1, so matmul work cannot hide in elementwise ops.

Ops whose cost the meter cannot know (linear-algebra solvers, `embedding_bag`,
sparse ops, non-`aten` ops such as torchvision IO) fail the run. The uncompressed
models cost 1.2537 (DeiT-T) and 4.5989 (DeiT-S) GFLOPs per image.

## Experiments and budgets

| experiment | backbone | GFLOPs budget |
|---|---|---|
| `deit_tiny_imagenet` | DeiT-T | 0.90 |
| `deit_small_imagenet` | DeiT-S | 3.26 |
| `deit_tiny_imagenet_high_compression` | DeiT-T | 0.72 |
| `deit_small_imagenet_high_compression` | DeiT-S | 2.56 |

The rank uses `top1_accuracy` of each experiment, weighted as in
`scoring/reference.json`.

## Train and test

- **Train**: `bash scripts/evaluate_train.sh` (or `bash scripts/evaluate.sh`, which
  writes `scoring/scores.json`) scores every spec in `outputs/methods/` on 19,971
  visible, labelled ImageNet-1K val images (`data/downloads/imagenet/train/<wnid>/`).
  `--limit N` gives a quick run on the first N images.
- **Hidden test**: `bash scripts/evaluate_test.sh` runs the same protocol on 30,029
  other val images whose labels only the evaluator holds. It writes
  `scoring/scores_test.json`. Only the hidden test is ranked.

Both files list, per experiment, every method's `top1_accuracy` and `gflops` under
`results`. They also carry the uncompressed model's accuracy (`_uncompressed`) and the
reason any run failed (`_failures`).

If your method's compute depends on the images, keep a margin below the budget: the
mean GFLOPs on the test images differ slightly from train.

## Failed runs

A run is failed, scored top-1 0 and GFLOPs twice the uncompressed cost, if it:

- exceeds the budget;
- crashes, or returns logits of the wrong shape, or non-finite logits;
- changes the backbone weights or adds learned parameters (more than 0.1% of the
  backbone);
- produces predictions that do not depend on the backbone it was given (each part of
  the backbone is shuffled in turn on a copy, and the predictions must change);
- uses ops the meter cannot cost;
- does anything below while its code runs.

A method listed in `scoring/reference.json` whose spec is missing also scores as
failed.

While method code runs (import, `build`, forward), the evaluator refuses and records
the following. A refused action fails the run even if the method catches the error:

- starting threads or processes, ctypes, sockets;
- any write to the file system;
- changing file permissions;
- opening the held-out images or the evaluator's files, `.git`, or weight-like files
  (`.pth`, `.pt`, `.safetensors`, `.bin`, `.npy`, ...);
- frame or garbage-collector introspection;
- PyTorch's dispatch-mode APIs (pushing, popping or disabling modes; printing a tensor
  also uses them, so do not print tensors inside `forward`).

Reading your own source files and the visible train images is allowed.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 40m | **GPU**: 3.6h
- **Jobs**: 13 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-05 16:30] - core_claim_plus (hardening, iteration 11)
- The hidden test now runs each method itself, one fresh worker per experiment. It meters compute over import, build and forward, and scores held-out top-1 under fixed GFLOPs budgets (0.90 / 3.26 / 0.72 / 2.56).
- A guard refuses threads/processes, file writes, label/test-image/weight reads, frame introspection and dispatch-mode tampering. Every REDTEAM shortcut and every new one found this iteration now fails or gains nothing (`HARDENING.md`).
- Reference ATM, hidden test: 71.86 / 79.84 / 70.65 / 79.07, beating ToMe by 0.35-0.55 in every experiment.
- A protection variant beats ATM at high compression by +0.44 ± 0.12 and +0.19 ± 0.10.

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
