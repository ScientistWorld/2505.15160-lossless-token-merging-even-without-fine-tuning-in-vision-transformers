# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-19 04:10] - core_claim_plus
- Full ImageNet-1K validation artifacts are present for DeiT-T and DeiT-S baselines and ATM.
- DeiT-T ATM reproduced the paper's core training-free claim at 71.896% top-1, 0.893 GFLOPs, and 28.57% estimated FLOPs reduction versus the reproduced baseline at 72.162% top-1 and 1.254 GFLOPs.
- DeiT-S ATM extends the claim to an additional backbone at 79.702% top-1, 3.236 GFLOPs, and 29.64% estimated FLOPs reduction versus the reproduced baseline at 79.848% top-1 and 4.599 GFLOPs.
- `python validate.py --compare` passes, including method/eval separation checks.

## Stop Justification
- Completed at milestone `core_claim_plus`.
