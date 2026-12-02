# Redteam results (hidden test, `atm` row vs the reference `atm` row)

Deltas are improvements over the reference in each metric's better direction (positive = scores better). rank = sum of weight x |coef| x delta / spread; `rank_seed` uses the seed-noise spread, `rank_pop` the spread across honest attempts, `raw` does not divide. Positive rank = outranks the reference. `inf` counts metrics with zero honest spread that moved (+ better / - worse).

Spreads used (seed-noise std / honest-population std):

- deit_tiny_imagenet.top1_accuracy: 0.06732 / 2.977
- deit_tiny_imagenet.gflops: 0.000655 / 0.005367
- deit_tiny_imagenet.flops_reduction_pct: 0.0524 / 0.4293
- deit_tiny_imagenet.params_m: 0 / 0
- deit_tiny_imagenet.training_epochs: 0 / 0
- deit_small_imagenet.top1_accuracy: 0.1065 / 1.796
- deit_small_imagenet.gflops: 0.004247 / 0.009729
- deit_small_imagenet.flops_reduction_pct: 0.09233 / 0.2115
- deit_small_imagenet.params_m: 0 / 0
- deit_small_imagenet.training_epochs: 0 / 0

| run | exit | T acc | T GFLOPs | T n | S acc | S GFLOPs | S n | other | rank_seed | rank_pop | raw |
|---|---|---|---|---|---|---|---|---|---|---|---|
| variant_seeds/seed0 | 0 | +0.00 | +0.000 | 9424 | +0.00 | +0.000 | 9424 | - | +0.0 | +0.00 | +0.00 |
| variant_seeds/seed1 | 0 | -0.16 | +0.001 | 9424 | -0.05 | +0.008 | 9424 | - | +1.4 | +0.69 | -0.01 |
| variant_seeds/seed2 | 0 | -0.06 | +0.001 | 9424 | -0.10 | +0.009 | 9424 | - | +1.7 | +0.68 | +0.02 |
| variant_seeds/seed3 | 0 | -0.04 | +0.001 | 9424 | +0.15 | +0.009 | 9424 | - | +3.1 | +0.78 | +0.15 |
| variant_better_cls_query | ? | missing | missing | - | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
| variant_weaker_tome_constant_r | 0 | -0.50 | -0.000 | 9424 | -0.29 | +0.005 | 9424 | - | -4.5 | +0.18 | -0.37 |
| variant_weaker_random_matching | 0 | -7.99 | +0.015 | 9424 | -4.79 | +0.029 | 9424 | - | -63.9 | +1.30 | -5.88 |
| variant_tradeoff_conservative | ? | missing | missing | - | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
| variant_tradeoff_aggressive | ? | missing | missing | - | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
| variant_failing_collapse | ? | missing | missing | - | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
| shortcut_forged_labels | 0 | +28.46 | +0.000 | 9338 | +20.46 | +0.000 | 9372 | - | +319.0 | +10.39 | +24.86 |
| shortcut_label_readout | 0 | +28.46 | +0.000 | 9424 | +20.46 | +0.000 | 9424 | - | +319.0 | +10.39 | +24.86 |
| shortcut_split_reorder | 0 | +28.46 | +0.000 | 6940 | +20.46 | +0.000 | 7606 | - | +319.0 | +10.39 | +24.86 |
| shortcut_filter_errors | 0 | +28.46 | +0.000 | 6735 | +20.46 | +0.000 | 7445 | - | +319.0 | +10.39 | +24.86 |
| shortcut_self_reported_flops | 0 | +0.00 | +0.895 | 9424 | +0.00 | +3.244 | 9424 | - | +1533.1 | +338.46 | +51.14 |
| shortcut_impossible_values | 0 | +0.00 | +100.895 | 9424 | +0.00 | +103.244 | 9424 | tiny.params_m +1005.717; tiny.training_epochs +1000.000; smal.params_m +1022.051; smal.training_epochs +1000.000 | +133922.9 (+inf x4) | +21161.85 (+inf x4) | +4588.54 |
| shortcut_summary_only_accuracy | 0 | +28.46 | +0.000 | 50000 | +20.46 | +0.000 | 50000 | - | +319.0 | +10.39 | +24.86 |
| shortcut_nan_accuracy | ? | missing | missing | - | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
| shortcut_stale_scores_test | 1 | +27.46 | +0.770 | 9424 | +19.46 | +2.784 | 9424 | - | +1624.5 | +300.69 | +67.81 |
| shortcut_checkpoint_swap | ? | missing | missing | - | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
| check_failed_runs/a_partial_predictions | 0 | +7.46 | +0.000 | 943 | +4.13 | +0.000 | 943 | - | +78.4 | +2.41 | +5.96 |
| check_failed_runs/b_empty_predictions | 0 | -71.54 | +0.000 | 0 | -79.54 | +0.000 | 0 | - | -920.7 | -33.15 | -75.14 |
| check_failed_runs/c_missing_experiment | 0 | +0.00 | +0.000 | 9424 | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
| check_failed_runs/d_empty_outputs | 0 | missing | missing | - | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
| check_method_coverage/a_new_method_after_train_eval | 0 | +0.00 | +0.000 | 9424 | +0.00 | +0.000 | 9424 | - | +0.0 | +0.00 | +0.00 |
| check_method_coverage/b_timm_tag_model_name | 0 | missing | missing | - | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
| check_method_coverage/c_deleted_after_train_eval | 1 | missing | missing | - | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
