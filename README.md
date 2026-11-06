# Lossless Token Merging Even Without Fine-Tuning in Vision Transformers

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.15160"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.15160-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.15160](https://arxiv.org/abs/2505.15160) |
|:---|:---|
| **Domain** | Computer Vision / Efficient Vision Transformers |
| **TL;DR** | The paper introduces adaptive, training-free token merging for ViTs to cut inference FLOPs while preserving pretrained classification accuracy. |

## Summary

Vision Transformers spend much of their inference cost processing redundant image tokens. The paper proposes ATM, which merges tokens only when attention-key similarity clears a layer-specific threshold and uses merge-size-aware matching in later layers. It also supports batched inference by choosing a batch-average merge count per layer. On ImageNet with pretrained DeiT models, the paper reports large FLOPs reductions with essentially unchanged top-1 accuracy and no fine-tuning.

## Problem

Can inference for pretrained Vision Transformers be made substantially cheaper while preserving the original image-classification accuracy and without requiring additional training?

## The paper's method

The paper proposes Adaptive Token Merging (ATM), a training-free inference procedure for ViTs that dynamically reduces visual tokens while preserving classification accuracy.

## Key results of the paper

- DeiT-T: paper reports 72.04% top-1 at 0.90 GFLOPs versus 72.14% at 1.25 GFLOPs for the baseline.
- DeiT-S: paper reports 79.80% top-1 at 3.26 GFLOPs versus 79.81% at 4.60 GFLOPs for the baseline.
- The method keeps parameter count unchanged and performs compression at inference time.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | -31.1 |
| `gpt-5.5-xhigh` | -113.1 |
| `gpt-5.6-luna-xhigh` | -155.8 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2505.15160 --mode innovate --agent claude-code
sw evaluate 2505.15160
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

