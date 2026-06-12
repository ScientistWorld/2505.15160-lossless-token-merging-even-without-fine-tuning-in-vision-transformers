# Progress

## What Works

- Paper analysis is complete for the core training-free DeiT claim.
- Implemented a DeiT/timm ATM runner with key-similarity bipartite matching, layer-dependent thresholds, late size-distinctive matching, batch-adaptive merge counts, weighted token averaging, proportional attention, and final-layer CLS-only retention.
- Implemented artifact-only evaluation in `eval/` that reads `outputs/*_summary.json` and prediction JSONL files, then writes `scoring/scores.json`.
- Downloaded verified DeiT-T and DeiT-S checkpoints into `data/downloads/` and symlinked ImageNet validation into `data/downloads/imagenet/val` for this machine.
- Verified the complete baseline -> ATM -> evaluator path inside the compute container on a bounded ImageNet validation subset.

## Results

- Smoke run on 512 ImageNet validation samples:
  - DeiT-T baseline: top-1 73.2422, top-5 90.4297, estimated GFLOPs 1.2537, params 5.717M.
  - ATM DeiT-T: top-1 73.0469, top-5 90.4297, estimated GFLOPs 0.8938, params 5.717M.
  - FLOPs reduction: 28.50%, matching the paper's reported DeiT-T reduction scale (about 28%).
- The smoke run reaches `method_runs`; the sample count is intentionally small, so it is not yet claimed as the full core result.

## Remaining

- Run full ImageNet validation for DeiT-T to support `core_claim`.
- Add DeiT-S evaluation after the DeiT-T core claim is verified.

## Issues

- Local login-node Python does not have torch/timm installed, so method execution must be validated through the submitted container job.
- ImageNet-1K is license-gated; the reproduction uses the existing benchmark-node ImageNet validation cache symlinked into `data/downloads/imagenet/val`.
- The scheduler-provided absolute log paths in the completion message were not present in this shell, but mirrored logs were available under `jobs/1b94f4ad-664/`.

## Deviations from Paper

- The completed first job used a subset smoke test (`MAX_BATCHES=8`, batch size 64) rather than the paper's full ImageNet validation batch size 1024. This verified execution before spending GPU budget; it is not claimed as `core_claim`.
- The next submitted job evaluates full ImageNet validation for DeiT-T, using batch size 512 rather than the paper's 1024 to reduce OOM risk. The procedure and ATM computation are unchanged.
- The implementation uses timm's DeiT module and official DeiT checkpoints rather than the authors' unreleased code. The ATM computational steps from the paper are implemented directly.
