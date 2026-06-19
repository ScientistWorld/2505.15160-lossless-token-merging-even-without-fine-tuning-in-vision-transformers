# Evaluation Targets

Run evaluation with `bash scripts/evaluate.sh`. The evaluator reads existing artifacts in `outputs/*_summary.json` and writes `scoring/scores.json`; it does not rerun a method internally. New methods should write the same summary and prediction artifact format under `outputs/`.

## deit_tiny_imagenet

This experiment tests ImageNet-1K validation classification with the fixed pretrained DeiT-T checkpoint.

### Primary Target
- **Metric**: `top1_accuracy`
- **Direction**: higher is better
- **Scored entries**: `baseline`, `atm`
- **Goal**: preserve the uncompressed classifier's ImageNet top-1 accuracy while applying inference-time compression.

### Constraint Target
- **Metrics**: `gflops` lower is better, `flops_reduction_pct` higher is better, `params_m` and `training_epochs` must not increase, `num_samples` must remain 50000 for full validation.
- **Scored entries**: `baseline`, `atm`
- **Goal**: any improvement must come from reducing token-processing computation without increasing model size or shrinking the evaluation set.

### Ablation Target
- **Metric contrast**: compare `atm` against `baseline` in the same experiment.
- **Direction**: removing compression should lose the compute benefit, visible as the `baseline` row having substantially higher `gflops` and near-zero `flops_reduction_pct`.
- **Goal**: verify that the efficiency gain is caused by the compression procedure rather than by changing the model, data, or evaluator.

## deit_small_imagenet

This experiment tests ImageNet-1K validation classification with the fixed pretrained DeiT-S checkpoint.

### Primary Target
- **Metric**: `top1_accuracy`
- **Direction**: higher is better
- **Scored entries**: `baseline`, `atm`
- **Goal**: preserve the larger uncompressed classifier's ImageNet top-1 accuracy while applying inference-time compression.

### Constraint Target
- **Metrics**: `gflops` lower is better, `flops_reduction_pct` higher is better, `params_m` and `training_epochs` must not increase, `num_samples` must remain 50000 for full validation.
- **Scored entries**: `baseline`, `atm`
- **Goal**: demonstrate a real compute reduction under the same model-size and evaluation-coverage constraints.

### Ablation Target
- **Metric contrast**: compare `atm` against `baseline` in the same experiment.
- **Direction**: removing compression should lose the compute benefit, visible as the `baseline` row having substantially higher `gflops` and near-zero `flops_reduction_pct`.
- **Goal**: verify that the efficiency gain persists beyond the smallest DeiT backbone and is not an artifact of the evaluator.
