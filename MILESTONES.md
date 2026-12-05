# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
