# Train/Test Evaluation Design Notes

## Checks performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train wrapper calls `eval.train.evaluate` and writes `scoring/scores_train.json`; the test wrapper calls `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Read both train/test evaluators. They score existing `outputs/*_summary.json` and prediction JSONL artifacts, so the split remains attached to future method outputs and does not import or rerun `method/`.
- Checked for train/test cross-imports and paper-agreement metric names. No cross-imports or reproduction-error-style metrics were present.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both split wrapper scripts.
- Ran `python validate.py --reference-only`; it passed.

## Changes made

- Replaced the original even/odd row split with deterministic hash-based splits over prediction row index and label.
- The visible train evaluator now selects a stable subset that is independent of file ordering patterns such as ImageNet class blocks.
- The held-out test evaluator selects a disjoint salted subset from outside the visible train subset, reducing the chance that a method tuned to row identities in the visible slice transfers cleanly to test.
- Added the required `description` field to every metric entry in `scoring/reference.json`.

## Runtime concerns for the runner iteration

- The hash slices are intentionally smaller than the previous half-splits to keep train and test disjoint while preserving lightweight re-scoring. The next runner should confirm the resulting per-experiment `num_samples` values are large enough and roughly matched across DeiT-T and DeiT-S.
- The split evaluators currently compute split-specific `top1_accuracy`; `gflops`, `flops_reduction_pct`, and `params_m` are summary-level constraints and therefore identical across train/test for a given method. That is appropriate for machine-independent compression constraints, but it means the train/test generalization signal mainly comes from accuracy.
- Prediction JSONL rows are expected to contain `prediction` and `label`. If a future method changes the artifact format, both split evaluators will need the same adapter as the main evaluator.
