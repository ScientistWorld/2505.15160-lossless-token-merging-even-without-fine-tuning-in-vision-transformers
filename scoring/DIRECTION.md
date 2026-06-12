# Research Direction

## Research Problem
This benchmark studies training-free token compression for pretrained Vision Transformers. The research question is how to reduce inference computation by processing fewer visual tokens while preserving the classifier behavior learned by the original model.

## Core Contribution
The paper's contribution is an adaptive token-merging strategy that changes how many tokens are merged across layers and batches while accounting for accumulated token merge size. Future improvements should remain in this family: inference-time token reduction or token aggregation for pretrained ViTs.

## Approach Scope
A scientist may modify the matching criterion, threshold schedule, merge-size handling, batching rule, token aggregation formula, or where compression is applied inside the ViT block, as long as the method remains a training-free token compression method for the fixed pretrained backbone.

## Out of Bounds
- Replacing the fixed DeiT classifier with a different architecture or a larger model.
- Fine-tuning or retraining the classifier for the training-free benchmark.
- Using pruning, early exiting, quantization, distillation, or ensembling as the main source of improvement instead of token compression.
- Changing the task from ImageNet classification or scoring on a different dataset for the reported benchmark.
