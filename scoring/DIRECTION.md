# Research Direction

## Research Problem
This benchmark studies training-free token compression for pretrained Vision Transformers. The research question is how to reduce inference computation by processing fewer visual tokens while preserving the classifier behavior learned by the original model.

## Research Family
Future improvements should remain in the family of inference-time token reduction or token aggregation for pretrained ViTs. The benchmark is intended to reward methods that reduce the amount of token processing while preserving the fixed classifier's predictions, not methods that improve accuracy through unrelated changes.

## Approach Scope
A scientist may change how tokens are selected, combined, retained, or scheduled across inference, as long as the method remains a training-free token-compression method for the fixed pretrained backbone.

## Out of Bounds
- Replacing the fixed DeiT classifier with a different architecture or a larger model.
- Fine-tuning or retraining the classifier for the training-free benchmark.
- Using pruning, early exiting, quantization, distillation, or ensembling as the main source of improvement instead of token compression.
- Changing the task from ImageNet classification or scoring on a different dataset for the reported benchmark.
