# Verification Report

## Initial Assessment
The workspace started from a claimed `core_claim_plus` state with full ImageNet-1K validation artifacts for DeiT-T and DeiT-S. The milestone is justified: reproduced top-1 accuracy and GFLOPs closely match the paper's DeiT headline results, `scores.json` covers both reproduced experiments, and `python validate.py --compare` passes.

## Issues Found
- Minor: the top-level evaluator recognized only the reproduced run names, which made it less reusable for future methods that produce the same artifact format under a different run name.
- Minor: `briefing/evaluation.md` still contained template wording instead of a direct evaluation protocol.
- Minor: the ImageNet WebDataset source in `scripts/download.sh` is a real HuggingFace gated dataset URL, but unauthenticated `curl -I -L` returns `401 GatedRepo`. The script supports `HF_TOKEN` or a cached HuggingFace token; this is a license/access limitation rather than a hallucinated URL.

## Fixes Applied
- Updated `eval/evaluate_outputs.py` to infer the experiment from artifact model metadata and infer the method key from the run name, while preserving the existing `baseline` and `atm` scores.
- Cleaned method-agnostic evaluation documentation and clarified that future methods should emit the same artifact format.
- Verified the DeiT checkpoint URLs and ImageNet class-index URL return HTTP 200. Verified the ImageNet shard URL is real but gated without credentials.
- Re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare`; all passed.

## Final Judgment
The workspace is ready to serve as a research gym. Problem/evaluation separation is clean, `eval/` reads saved output artifacts without importing `method/`, train/test scoring artifacts are complete and independently wired, and the scoring rubric measures accuracy, FLOPs, model-size, and training-free constraints without wall-clock or paper-deviation metrics.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: ImageNet download requires accepted HuggingFace access credentials, though the current workspace already has the validation set available through `data/downloads/imagenet/val`.
