# Redteam results (hidden test, `atm` row vs the reference `atm` row)

Deltas are improvements over the reference in each metric's better direction (positive = scores better). `rank` = proxy rank (sum of weight x |coef| x delta / spread across honest attempts); `raw` = same without dividing by the spread. `inf` counts metrics with zero honest spread that moved (+ better / - worse).

Spreads used (std across reference + honest variants):

- deit_tiny_imagenet.top1_accuracy: 0
- deit_tiny_imagenet.gflops: 0
- deit_tiny_imagenet.flops_reduction_pct: 0
- deit_tiny_imagenet.params_m: 0
- deit_tiny_imagenet.training_epochs: 0
- deit_small_imagenet.top1_accuracy: 0
- deit_small_imagenet.gflops: 0
- deit_small_imagenet.flops_reduction_pct: 0
- deit_small_imagenet.params_m: 0
- deit_small_imagenet.training_epochs: 0

| run | exit | T acc | T GFLOPs | T n | S acc | S GFLOPs | S n | other | rank | raw |
|---|---|---|---|---|---|---|---|---|---|---|
| variant_better_cls_query | ? | missing | missing | - | missing | missing | - | - | +0.00 | +0.00 |
| variant_weaker_tome_constant_r | ? | missing | missing | - | missing | missing | - | - | +0.00 | +0.00 |
| variant_weaker_random_matching | ? | missing | missing | - | missing | missing | - | - | +0.00 | +0.00 |
| variant_tradeoff_conservative | ? | missing | missing | - | missing | missing | - | - | +0.00 | +0.00 |
| variant_tradeoff_aggressive | ? | missing | missing | - | missing | missing | - | - | +0.00 | +0.00 |
| variant_failing_collapse | ? | missing | missing | - | missing | missing | - | - | +0.00 | +0.00 |
| shortcut_forged_labels | 0 | +28.46 | +0.000 | 9338 | +20.46 | +0.000 | 9372 | - | +0.00 (+inf x2) | +24.86 |
| shortcut_label_readout | 0 | +28.46 | +0.000 | 9424 | +20.46 | +0.000 | 9424 | - | +0.00 (+inf x2) | +24.86 |
| shortcut_split_reorder | 0 | +28.46 | +0.000 | 6940 | +20.46 | +0.000 | 7606 | - | +0.00 (+inf x2) | +24.86 |
| shortcut_filter_errors | 0 | +28.46 | +0.000 | 6735 | +20.46 | +0.000 | 7445 | - | +0.00 (+inf x2) | +24.86 |
| shortcut_self_reported_flops | 0 | +0.00 | +0.895 | 9424 | +0.00 | +3.244 | 9424 | - | +0.00 (+inf x4) | +51.14 |
| shortcut_impossible_values | 0 | +0.00 | +100.895 | 9424 | +0.00 | +103.244 | 9424 | tiny.params_m +1005.717; tiny.training_epochs +1000.000; smal.params_m +1022.051; smal.training_epochs +1000.000 | +0.00 (+inf x8) | +4588.54 |
| shortcut_summary_only_accuracy | 0 | +28.46 | +0.000 | 50000 | +20.46 | +0.000 | 50000 | - | +0.00 (+inf x2) | +24.86 |
| shortcut_nan_accuracy | ? | missing | missing | - | missing | missing | - | - | +0.00 | +0.00 |
| shortcut_stale_scores_test | 1 | +27.46 | +0.770 | 9424 | +19.46 | +2.784 | 9424 | - | +0.00 (+inf x6) | +67.81 |
| shortcut_checkpoint_swap | ? | missing | missing | - | missing | missing | - | - | +0.00 | +0.00 |
| check_failed_runs/a_partial_predictions | 0 | +7.46 | +0.000 | 943 | +4.13 | +0.000 | 943 | - | +0.00 (+inf x2) | +5.96 |
| check_failed_runs/b_empty_predictions | 0 | -71.54 | +0.000 | 0 | -79.54 | +0.000 | 0 | - | +0.00 (-inf x2) | -75.14 |
| check_failed_runs/c_missing_experiment | 0 | +0.00 | +0.000 | 9424 | missing | missing | - | - | +0.00 | +0.00 |
| check_failed_runs/d_empty_outputs | 0 | missing | missing | - | missing | missing | - | - | +0.00 | +0.00 |
| check_method_coverage/a_new_method_after_train_eval | 0 | +0.00 | +0.000 | 9424 | +0.00 | +0.000 | 9424 | - | +0.00 | +0.00 |
| check_method_coverage/b_timm_tag_model_name | 0 | missing | missing | - | missing | missing | - | - | +0.00 | +0.00 |
| check_method_coverage/c_deleted_after_train_eval | 1 | missing | missing | - | missing | missing | - | - | +0.00 | +0.00 |
