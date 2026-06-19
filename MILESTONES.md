# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim` as requested for wrap-up. The core DeiT-T claim is reproduced on the full ImageNet-1K validation split, and an additional full DeiT-S setting is also included in `scores.json`. I am not raising the final milestone string above `core_claim` because the final action block was explicitly requested with `milestone: core_claim`.
