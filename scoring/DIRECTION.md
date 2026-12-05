# Research Direction

## Research Problem
Training-free inference-time compression of pretrained Vision Transformer classifiers:
cutting the computation a frozen DeiT spends per image, mainly by processing fewer or
cheaper visual tokens, while keeping its top-1 accuracy.

## Research Family
Improvements should stay in the family of inference-time token reduction for pretrained
ViTs: deciding which tokens to keep, combine, drop or process less, and when in the
network to do so. Methods are compared at equal compute. The benchmark rewards keeping
more of the frozen classifier's accuracy within the same budget.

## Approach Scope
A scientist may change:
- how tokens are selected, combined, retained or scheduled across layers;
- how the reduction adapts to images and batches;
- how a layer's computation is restricted to the tokens that matter for the output;
- how the method's settings are chosen on the visible train split.

## Out of Bounds
- Changing, fine-tuning or replacing the classifier's weights, or adding learned modules.
- Using the held-out images or labels, or external ImageNet validation labels.
- Moving computation outside the metered PyTorch path, or exploiting the evaluator
  instead of reducing compute.
- Weight pruning, quantisation, distillation or ensembling as the main source of
  improvement.
