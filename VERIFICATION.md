# Verification Report

## Initial Assessment
The workspace already claimed `core_claim_plus` with full ImageNet-1K DeiT-T and DeiT-S artifacts. The claim is justified: `python validate.py --compare` passes, `scores.json` contains full 50,000-sample results for both reproduced experiments, and the reproduced accuracy/FLOPs values are close to the paper's headline DeiT results.

## Issues Found
- Minor: `scoring/DIRECTION.md` described the paper's specific token-merging mechanism more directly than a method-safe research-direction file should.
- Minor: the ImageNet WebDataset source in `scripts/download.sh` is a real HuggingFace gated dataset URL, but unauthenticated `curl -I -L` returns `401 GatedRepo`. The script supports `HF_TOKEN` or a cached HuggingFace token; this is a license/access limitation rather than a hallucinated URL.

## Fixes Applied
- Reworded `scoring/DIRECTION.md` to describe the allowed research family at a higher level without naming the reproduced method's internal mechanism.
- Re-ran `python validate.py --compare`; all scoring and structure checks passed.
- Verified the DeiT checkpoint URLs and ImageNet class-index URL return HTTP 200. Verified the ImageNet shard URL is real and gated rather than missing.

## Final Judgment
The workspace is ready to serve as a research gym. Problem/evaluation separation is clean, `eval/` reads saved output artifacts without importing `method/`, train/test scoring artifacts are complete and independent, and the scoring rubric measures both benefit metrics and constraints without wall-clock or paper-deviation metrics.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: ImageNet download requires accepted HuggingFace access credentials, though the current workspace has the validation set available through `data/downloads/imagenet/val`.
