# Progress

## What Works

- Paper analysis is complete for the core training-free DeiT claim.
- Implemented a DeiT/timm ATM runner with key-similarity bipartite matching, layer-dependent thresholds, late size-distinctive matching, batch-adaptive merge counts, weighted token averaging, proportional attention, and final-layer CLS-only retention.
- Implemented artifact-only evaluation in `eval/` that reads `outputs/*_summary.json` and prediction JSONL files, then writes `scoring/scores.json`.
- Downloaded verified DeiT-T and DeiT-S checkpoints into `data/downloads/` and symlinked ImageNet validation into `data/downloads/imagenet/val` for this machine.
- Verified the complete baseline -> ATM -> evaluator path inside the compute container on a bounded ImageNet validation subset.
- Completed full ImageNet-1K validation for the DeiT-T baseline and ATM setting.
- Completed full ImageNet-1K validation for the DeiT-S baseline and ATM setting.
- Continuation audit on 2026-06-19 verified evaluator independence, completed job records, and standalone evaluator behavior, then found and fixed one method-fidelity issue in the late size-distinctive split.
- Reran full DeiT-T and DeiT-S ATM validation after the fix; `python validate.py --compare` passes on the corrected artifacts.

## Results

- Smoke run on 512 ImageNet validation samples:
  - DeiT-T baseline: top-1 73.2422, top-5 90.4297, estimated GFLOPs 1.2537, params 5.717M.
  - ATM DeiT-T: top-1 73.0469, top-5 90.4297, estimated GFLOPs 0.8938, params 5.717M.
  - FLOPs reduction: 28.50%, matching the paper's reported DeiT-T reduction scale (about 28%).
- The smoke run reaches `method_runs`; the sample count is intentionally small, so it is not yet claimed as the full core result.
- Full DeiT-T ImageNet validation on 50,000 samples:
  - Paper baseline: top-1 72.14, GFLOPs 1.25; reproduced baseline: top-1 72.1620, GFLOPs 1.2537.
  - Paper ATM: top-1 72.04, GFLOPs 0.90; reproduced ATM: top-1 71.9460, GFLOPs 0.8948.
  - Reproduced ATM reduces estimated FLOPs by 28.41% with a 0.216 top-1 point drop from the reproduced baseline.
- Full DeiT-S ImageNet validation on 50,000 samples:
  - Paper baseline: top-1 79.81, GFLOPs 4.60; reproduced baseline: top-1 79.8480, GFLOPs 4.5989.
  - Paper ATM: top-1 79.80, GFLOPs 3.26; reproduced ATM: top-1 79.7300, GFLOPs 3.2442.
  - Reproduced ATM reduces estimated FLOPs by 29.47% with a 0.118 top-1 point drop from the reproduced baseline.
- The corrected deliverable is reported as `core_claim_plus`: the DeiT-T full-validation run supports the core claim, and the DeiT-S full-validation run adds an additional backbone setting.
- The continuation audit found that late ATM layers used the first batch sample's accumulated merge sizes to define the source/destination split for all samples. The implementation now sorts each sample by its own merge sizes, and the corrected full ATM scores remain close to the paper.

## Remaining

- Higher-coverage reproduction would add more backbones from the paper, such as LV-ViT, T2T-ViT, or ablation tables for the threshold schedule and size-distinctive matching.
- The reusable gym is complete for the scored DeiT-T and DeiT-S ImageNet experiments.
- Reaching `majority` would require adding more of the paper's reported backbone comparisons or ablation studies.

## Issues

- Local login-node Python does not have torch/timm installed, so method execution must be validated through the submitted container job.
- ImageNet-1K is license-gated; the reproduction uses the existing benchmark-node ImageNet validation cache symlinked into `data/downloads/imagenet/val`.
- The scheduler-provided absolute log paths in the completion message were not present in this shell, but mirrored logs were available under `jobs/1b94f4ad-664/`.
- Later job logs were available under `jobs/63800667-bcf/` and `jobs/dbf9f590-7d4/`, and both completed with exit code 0.
- `scripts/evaluate.sh` works standalone on the saved artifacts and rewrites `scoring/scores.json` with the same reproduced metrics.
- The rerun after the continuation fix completed successfully under job `a5434348-300` with exit code 0.
- Final packaging audit on 2026-06-19 added explicit `training_epochs = 0` scoring to measure the paper's training-free constraint, and made `scripts/run.sh` run reproduction only when artifacts are missing or `FORCE_REPRODUCE=1`.

## Deviations from Paper

- The completed first job used a subset smoke test (`MAX_BATCHES=8`, batch size 64) rather than the paper's full ImageNet validation batch size 1024. This verified execution before spending GPU budget; it is not claimed as `core_claim`.
- The completed full DeiT-T job used batch size 512 rather than the paper's 1024 to reduce OOM risk. The procedure and ATM computation are unchanged.
- The completed full DeiT-S job used batch size 256 rather than the paper's 1024 for memory headroom. The procedure and ATM computation are unchanged.
- The implementation uses timm's DeiT module and official DeiT checkpoints rather than the authors' unreleased code. The ATM computational steps from the paper are implemented directly.
- The continuation fix preserves the paper's procedure and corrects the late size-distinctive split to be per image, matching the paper's description that token merge sizes are tracked and used for each sample.
