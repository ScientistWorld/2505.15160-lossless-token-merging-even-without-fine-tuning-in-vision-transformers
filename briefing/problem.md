# Problem Definition

## Research Question

Given an already-trained Vision Transformer image classifier, how much of its inference
computation can be removed, without any further training, while keeping its ImageNet
top-1 accuracy as close as possible to the uncompressed model?

## Why It Matters

Transformer inference cost grows with the number of visual tokens every layer
processes. Pretrained ViT classifiers are expensive to deploy, and retraining or
fine-tuning them for a cheaper architecture is costly. A procedure that makes the
same frozen classifier cheaper at inference time, with little or no accuracy loss,
can be applied to models that already exist.

## The Task in This Benchmark

- The classifiers are fixed: the official pretrained DeiT-Tiny and DeiT-Small
  ImageNet-1K checkpoints. Their weights may not change, and no weights may be added
  or learned.
- A method changes how the given network processes an image at inference time. It
  receives the frozen network and returns a function that maps a batch of images to
  class logits.
- Each experiment fixes a compute budget in GFLOPs per image (multiply-accumulates of
  the forward pass, the usual convention for ViT FLOPs). The evaluator measures the
  compute itself. A method that spends more than the budget fails the experiment.
- Within the budget, the goal is the highest top-1 accuracy on held-out ImageNet-1K
  validation images.

Two budgets per backbone are scored:

- one at roughly 28-29% below the uncompressed cost, where accuracy should be close to
  the uncompressed model's;
- one at roughly 43-44% below, where some accuracy loss is expected and the
  differences between methods are larger.

## Success Criteria

A better method reaches higher held-out top-1 accuracy at the same budget, on both
backbones and at both budgets. It must keep the frozen classifier unchanged and use no
training, and it must stay within each budget on images it has never seen.
