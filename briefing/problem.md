# Problem Definition

## Research Question

Can inference for pretrained Vision Transformers be made substantially cheaper while preserving the original image-classification accuracy and without requiring additional training?

## Why It Matters

Transformer inference cost grows with the number of visual tokens processed in every layer. A successful solution makes already-trained ViT classifiers cheaper to deploy while keeping their learned representations and prediction quality intact.

## Success Criteria

A successful system should reduce model FLOPs on ImageNet validation for standard pretrained ViT classifiers, keep top-1 and top-5 accuracy close to the uncompressed model, leave parameter count unchanged, and run as a training-free inference-time modification.
