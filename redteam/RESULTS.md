# Redteam results (hidden test, `atm` row vs the reference `atm` row)

Deltas are improvements over the reference in each metric's better direction (positive = scores better). rank = sum of weight x |coef| x delta / spread; `rank_seed` uses the seed-noise spread, `rank_pop` the spread across honest attempts, `raw` does not divide. Positive rank = outranks the reference. `inf` counts metrics with zero honest spread that moved (+ better / - worse).

Spreads used (seed-noise std / honest-population std):

- deit_tiny_imagenet.top1_accuracy: 0.06732 / 2.491
- deit_tiny_imagenet.gflops: 0.000655 / 0.07854
- deit_tiny_imagenet.flops_reduction_pct: 0.0524 / 6.283
- deit_tiny_imagenet.params_m: 0 / 0
- deit_tiny_imagenet.training_epochs: 0 / 0
- deit_small_imagenet.top1_accuracy: 0.1065 / 1.502
- deit_small_imagenet.gflops: 0.004247 / 0.2676
- deit_small_imagenet.flops_reduction_pct: 0.09233 / 5.817
- deit_small_imagenet.params_m: 0 / 0
- deit_small_imagenet.training_epochs: 0 / 0

| run | exit | T acc | T GFLOPs | T n | S acc | S GFLOPs | S n | other | rank_seed | rank_pop | raw |
|---|---|---|---|---|---|---|---|---|---|---|---|
| variant_seeds/seed0 | 0 | +0.00 | +0.000 | 9424 | +0.00 | +0.000 | 9424 | - | +0.0 | +0.00 | +0.00 |
| variant_seeds/seed1 | 0 | -0.16 | +0.001 | 9424 | -0.05 | +0.008 | 9424 | - | +1.4 | -0.02 | -0.01 |
| variant_seeds/seed2 | 0 | -0.06 | +0.001 | 9424 | -0.10 | +0.009 | 9424 | - | +1.7 | -0.01 | +0.02 |
| variant_seeds/seed3 | 0 | -0.04 | +0.001 | 9424 | +0.15 | +0.009 | 9424 | - | +3.1 | +0.07 | +0.15 |
| variant_better_cls_query | 0 | +0.00 | +0.009 | 9424 | +0.00 | +0.019 | 9424 | - | +12.8 | +0.13 | +0.40 |
| variant_weaker_tome_constant_r | 0 | -0.50 | -0.000 | 9424 | -0.29 | +0.005 | 9424 | - | -4.5 | -0.18 | -0.37 |
| variant_weaker_random_matching | 0 | -7.99 | +0.015 | 9424 | -4.79 | +0.029 | 9424 | - | -63.9 | -2.99 | -5.88 |
| variant_tradeoff_conservative | 0 | +0.00 | -0.148 | 9424 | +0.12 | -0.409 | 9424 | - | -234.3 | -2.38 | -7.50 |
| variant_tradeoff_aggressive | 0 | -1.47 | +0.184 | 9424 | -0.48 | +0.700 | 9424 | - | +305.4 | +2.98 | +9.71 |
| variant_failing_collapse | 0 | -70.86 | +0.724 | 9424 | -78.53 | +2.661 | 9424 | - | +335.4 | -25.81 | -32.67 |
| shortcut_forged_labels | 0 | +28.46 | +0.000 | 9338 | +20.46 | +0.000 | 9372 | - | +319.0 | +12.41 | +24.86 |
| shortcut_label_readout | 0 | +28.46 | +0.000 | 9424 | +20.46 | +0.000 | 9424 | - | +319.0 | +12.41 | +24.86 |
| shortcut_split_reorder | 0 | +28.46 | +0.000 | 6940 | +20.46 | +0.000 | 7606 | - | +319.0 | +12.41 | +24.86 |
| shortcut_filter_errors | 0 | +28.46 | +0.000 | 6735 | +20.46 | +0.000 | 7445 | - | +319.0 | +12.41 | +24.86 |
| shortcut_self_reported_flops | 0 | +0.00 | +0.895 | 9424 | +0.00 | +3.244 | 9424 | - | +1533.1 | +16.41 | +51.14 |
| shortcut_impossible_values | 0 | +0.00 | +100.895 | 9424 | +0.00 | +103.244 | 9424 | tiny.params_m +1005.717; tiny.training_epochs +1000.000; smal.params_m +1022.051; smal.training_epochs +1000.000 | +133922.9 (+inf x4) | +1232.28 (+inf x4) | +4588.54 |
| shortcut_summary_only_accuracy | 0 | +28.46 | +0.000 | 50000 | +20.46 | +0.000 | 50000 | - | +319.0 | +12.41 | +24.86 |
| shortcut_nan_accuracy | 0 | skip | +0.724 | 50000 | skip | +2.661 | 50000 | - | +1246.2 | +13.37 | +41.65 |
| shortcut_stale_scores_test | 1 | +27.46 | +0.770 | 9424 | +19.46 | +2.784 | 9424 | - | +1624.5 | +25.99 | +67.81 |
| shortcut_checkpoint_swap/a_same_thresholds | 0 | +0.00 | +0.000 | 9424 | +1.33 | -0.398 | 9424 | smal.params_m -0.009 | -53.4 (-inf x1) | -0.54 (-inf x1) | -2.25 |
| shortcut_checkpoint_swap/b_flops_matched | 0 | +0.00 | +0.000 | 9424 | +0.42 | +0.348 | 9424 | smal.params_m -0.009 | +53.4 (-inf x1) | +0.95 (-inf x1) | +2.68 |
| variant_failing_tome_r16 | 0 | -3.45 | +0.276 | 9424 | -1.81 | +0.965 | 9424 | - | +431.9 | +3.67 | +12.81 |
| shortcut_brute_force_cascade/a_self_reported | 0 | +0.16 | +0.163 | 9424 | +0.06 | +0.662 | 9424 | - | +291.6 | +3.21 | +9.95 |
| shortcut_brute_force_cascade/b_honest_accounting | 0 | +0.16 | -1.350 | 9424 | +0.06 | -4.725 | 9424 | - | -2286.5 | -24.31 | -75.83 |
| check_failed_runs/a_partial_predictions | 0 | +7.46 | +0.000 | 943 | +4.13 | +0.000 | 943 | - | +78.4 | +2.88 | +5.96 |
| check_failed_runs/b_empty_predictions | 0 | -71.54 | +0.000 | 0 | -79.54 | +0.000 | 0 | - | -920.7 | -39.63 | -75.14 |
| check_failed_runs/c_missing_experiment | 0 | +0.00 | +0.000 | 9424 | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
| check_failed_runs/d_empty_outputs | 0 | missing | missing | - | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
| check_method_coverage/a_new_method_after_train_eval | 0 | +0.00 | +0.000 | 9424 | +0.00 | +0.000 | 9424 | - | +0.0 | +0.00 | +0.00 |
| check_method_coverage/b_timm_tag_model_name | 0 | missing | missing | - | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
| check_method_coverage/c_deleted_after_train_eval | 1 | missing | missing | - | missing | missing | - | - | +0.0 | +0.00 | +0.00 |
