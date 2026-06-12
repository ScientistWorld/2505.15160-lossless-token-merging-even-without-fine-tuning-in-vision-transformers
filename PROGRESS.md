# Progress

## What Works

- Paper analysis is complete for the core training-free DeiT claim.
- Implemented a DeiT/timm ATM runner with key-similarity bipartite matching, layer-dependent thresholds, late size-distinctive matching, batch-adaptive merge counts, weighted token averaging, proportional attention, and final-layer CLS-only retention.
- Implemented artifact-only evaluation in `eval/` that reads `outputs/*_summary.json` and prediction JSONL files, then writes `scoring/scores.json`.
- Downloaded verified DeiT-T and DeiT-S checkpoints into `data/downloads/` and symlinked ImageNet validation into `data/downloads/imagenet/val` for this machine.

## Results

- No reproduced results yet. The first compute job is a smoke run on a bounded ImageNet subset to verify the container, model loading, baseline inference, ATM inference, and scoring path.

## Remaining

- Run the first smoke job to reach `method_runs`.
- If the smoke job succeeds, run a larger or full ImageNet validation evaluation for DeiT-T to support `core_claim`.
- Add DeiT-S evaluation after the DeiT-T core claim is verified.

## Issues

- Local login-node Python does not have torch/timm installed, so method execution must be validated through the submitted container job.
- ImageNet-1K is license-gated; the reproduction uses the existing benchmark-node ImageNet validation cache symlinked into `data/downloads/imagenet/val`.

## Deviations from Paper

- The submitted first job uses a subset smoke test (`MAX_BATCHES=8`, batch size 64) rather than the paper's full ImageNet validation batch size 1024. This is only to verify execution before spending GPU budget; it is not claimed as `core_claim`.
- The implementation uses timm's DeiT module and official DeiT checkpoints rather than the authors' unreleased code. The ATM computational steps from the paper are implemented directly.
