# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-19 04:12] - core_claim_plus
- Verified the completed full ImageNet-1K DeiT-T and DeiT-S runs in `scoring/scores.json`.
- `python validate.py --compare` passes, including import separation and evaluator artifact checks.
- DeiT-T ATM reaches 71.896% top-1 at 0.893 GFLOPs versus the reproduced baseline at 72.162% and 1.254 GFLOPs.
- DeiT-S ATM reaches 79.702% top-1 at 3.236 GFLOPs versus the reproduced baseline at 79.848% and 4.599 GFLOPs.

## Stop Justification
- Completed at milestone `core_claim_plus`.
