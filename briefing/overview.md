# Overview

- **Paper ID:** 2505.15160
- **Title:** Lossless Token Merging Even Without Fine-Tuning in Vision Transformers
- **Domain:** Computer Vision / Efficient Vision Transformers
- **TL;DR:** The paper introduces adaptive, training-free token merging for ViTs to cut inference FLOPs while preserving pretrained classification accuracy.

## Short Summary

Vision Transformers spend much of their inference cost processing redundant image tokens. The paper proposes ATM, which merges tokens only when attention-key similarity clears a layer-specific threshold and uses merge-size-aware matching in later layers. It also supports batched inference by choosing a batch-average merge count per layer. On ImageNet with pretrained DeiT models, the paper reports large FLOPs reductions with essentially unchanged top-1 accuracy and no fine-tuning.

## Key Results

- DeiT-T: paper reports 72.04% top-1 at 0.90 GFLOPs versus 72.14% at 1.25 GFLOPs for the baseline.
- DeiT-S: paper reports 79.80% top-1 at 3.26 GFLOPs versus 79.81% at 4.60 GFLOPs for the baseline.
- The method keeps parameter count unchanged and performs compression at inference time.
