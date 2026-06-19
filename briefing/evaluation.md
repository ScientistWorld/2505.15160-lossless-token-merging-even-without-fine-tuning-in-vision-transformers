# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

- **Top-1 accuracy**: percentage of ImageNet validation images where the highest-scoring class matches the label. Higher is better.
- **GFLOPs**: estimated floating-point operations per image from the dynamic token counts used during inference. Lower is better.
- **FLOPs reduction percentage**: reduction relative to the uncompressed model's GFLOPs. Higher is better.
- **Parameter count**: model size in millions of learned parameters. Lower is better only as a constraint; this benchmark expects the same pretrained backbone size.
- **Training epochs**: number of fine-tuning epochs used to produce the scored artifact. Lower is better; the training-free benchmark expects 0.

## Baselines and Targets

The uncompressed pretrained DeiT models are the primary baselines. The paper reports DeiT-T at 72.14% top-1 and 1.25 GFLOPs, and DeiT-S at 79.81% top-1 and 4.60 GFLOPs. The training-free target is to keep accuracy essentially unchanged while reducing computation to about 0.90 GFLOPs for DeiT-T and about 3.26 GFLOPs for DeiT-S.

## Evaluation Protocol

Evaluate on the ImageNet-1K validation split in ImageFolder layout with the same preprocessing used by the pretrained timm DeiT checkpoint. Evaluation must be inference-only for the primary benchmark: no fine-tuning, no calibration on validation labels, and no architecture weight changes. `scripts/evaluate.sh` reads method output artifacts from `outputs/` and writes `scoring/scores.json`.
