# Evaluation Targets

## Primary: deit_tiny_imagenet
Tests whether inference-time compression preserves pretrained DeiT-T ImageNet classification quality while reducing computation.
- **Primary metric**: `top1_accuracy` (higher is better)
- **Constraint metrics**: `gflops` (lower is better), `flops_reduction_pct` (higher is better), `params_m` (must not increase), `num_samples` (coverage)
- **How to run**: generate `outputs/baseline_deit_tiny_summary.json` and `outputs/atm_deit_tiny_summary.json`, then run `bash scripts/evaluate.sh`.

## Primary: deit_small_imagenet
Tests whether the same inference-time compression claim transfers to the larger DeiT-S backbone.
- **Primary metric**: `top1_accuracy` (higher is better)
- **Constraint metrics**: `gflops` (lower is better), `flops_reduction_pct` (higher is better), `params_m` (must not increase), `num_samples` (coverage)
- **How to run**: generate `outputs/baseline_deit_small_summary.json` and `outputs/atm_deit_small_summary.json`, then run `bash scripts/evaluate.sh`.
