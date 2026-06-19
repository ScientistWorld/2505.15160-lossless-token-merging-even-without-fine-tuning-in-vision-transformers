# Scientist Constraints

## Model
Use the same pretrained DeiT checkpoint for each experiment: `deit_tiny_patch16_224-a1311bcf.pth` for `deit_tiny_imagenet` and `deit_small_patch16_224-cd65a155.pth` for `deit_small_imagenet`. The paper's question is whether an inference-time token compression procedure can preserve a pretrained model, not whether a larger or newly trained classifier performs better.

## Data
Use only the ImageNet-1K validation images provided at `data/downloads/imagenet/val` for scoring. Do not add external labeled data, do not train on validation labels, and do not filter the validation set based on model behavior.

## Training
For the training-free benchmark, do not update model weights, fit auxiliary predictors, or tune parameters using validation labels. Fixed compression hyperparameters from the paper or label-free heuristics are allowed.

Scored `training_epochs` must remain `0` for the reported training-free results.

## Evaluation
Report accuracy and FLOPs through `scripts/evaluate.sh` using artifacts written under `outputs/`. Do not edit `eval/` to import the proposed method or to regenerate outputs internally.

## Compliance Checklist
- [ ] Uses the specified DeiT checkpoint for each scored experiment.
- [ ] Uses only `data/downloads/imagenet/val` for scored evaluation.
- [ ] Does not update backbone weights for training-free scores.
- [ ] Does not use validation labels to tune compression decisions.
- [ ] Writes output artifacts and scores them through `scripts/evaluate.sh`.
