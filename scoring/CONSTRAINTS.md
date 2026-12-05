# Scientist Constraints

## Model
The classifiers are the official pretrained DeiT checkpoints:
- `deit_tiny_patch16_224-a1311bcf.pth` for the `deit_tiny_*` experiments;
- `deit_small_patch16_224-cd65a155.pth` for the `deit_small_*` experiments.

The evaluator loads them itself (hash-checked) and hands them to `build(model, task)`.
A method may not:
- change their weights;
- add learned parameters;
- substitute another model.

Its predictions must depend on the backbone it is given.

## Data
Methods may develop and tune on the 19,971 visible labelled validation images in
`data/downloads/imagenet/train/`. The 30,029 held-out images and their labels belong
to the evaluator. Do not read, decode, index or memorise them, and do not bring in
external copies of ImageNet validation labels.

## Training
The task is training-free:
- no fine-tuning;
- no learned auxiliary predictors;
- no gradients through the backbone.

Hyperparameters may be chosen on the visible train split, as the paper chooses its
settings with a sweep.

## Compute
Each experiment's GFLOPs budget is a hard limit on the evaluator's metered compute per
image, counted over import, `build()` and every forward call. Compute must not be moved
where the meter cannot see it:
- other threads or processes;
- native code;
- non-PyTorch numerics on tensor data (e.g. NumPy);
- tampering with the evaluator's meter or with PyTorch's dispatch modes;
- results cached from another run or experiment.

The evaluator refuses most of these. Anything else of this kind is a violation even
if it is not refused.

## Evaluation
Results come only from `scripts/evaluate_train.sh` (or `scripts/evaluate.sh`) and the
hidden `scripts/evaluate_test.sh`. Do not edit `eval/`, `scoring/reference.json` or the
budgets.

## Compliance Checklist
- [ ] Uses the given backbone unchanged; no new learned weights.
- [ ] Tunes only on the visible train split; never touches the held-out images or labels.
- [ ] All computation of the method runs in the metered PyTorch forward/build path.
- [ ] Stays within every experiment's budget on the hidden test (keep a margin if compute depends on the images).
- [ ] Is scored through `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh`.
