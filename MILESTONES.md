# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped; submitting a full DeiT-T ImageNet validation run to support the core claim.
