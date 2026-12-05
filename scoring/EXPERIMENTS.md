# Experiment Overview

All four experiments ask the same question at different operating points: at a fixed
compute budget per image, how much ImageNet top-1 accuracy does the frozen pretrained
classifier keep? The evaluator measures compute and accuracy itself, on 30,029 held-out
ImageNet-1K validation images. A run over budget is failed, so the only scored
quantity is accuracy within the budget. Each experiment's `results` in
`scoring/scores_test.json` lists `top1_accuracy` (scored) and `gflops` (the measured
cost, a constraint).

## deit_tiny_imagenet
DeiT-Tiny at 0.90 GFLOPs per image, about 28% below the uncompressed 1.25. This is
the paper's headline operating point for the small backbone. It tests whether
computation can be cut substantially with accuracy essentially unchanged from the
uncompressed model (72.1% on these images). Little accuracy is expected to be lost
here; the experiment mainly guards the "no accuracy loss" claim.

## deit_small_imagenet
DeiT-Small at 3.26 GFLOPs per image, about 29% below the uncompressed 4.60. This is
the same claim on a larger backbone. A good method stays at the uncompressed accuracy
(79.9% on these images). This experiment is essentially at its ceiling: it checks
that a method keeps the claim, not that it can improve on the reference.

## deit_tiny_imagenet_high_compression
DeiT-Tiny at 0.72 GFLOPs per image, about 43% below uncompressed. This is the paper's
aggressive operating point, where accuracy does drop. Methods differ most here, and
there is room to beat the reference.

## deit_small_imagenet_high_compression
DeiT-Small at 2.56 GFLOPs per image, about 44% below uncompressed. The aggressive
operating point on the larger backbone, again with room for improvement.
