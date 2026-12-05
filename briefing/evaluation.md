# Evaluation

The evaluator runs your method itself, on images it loads, with backbone weights it
loads, and recomputes every number. Nothing a method writes is read as a result.

## How a method is submitted

A method is a JSON spec in `outputs/methods/<name>.json`:

```json
{"entry": "package.module:build",
 "experiments": {"deit_tiny_imagenet": {"any": "config"}, "...": {}}}
```

`build(model, task)` is called once per experiment, in a fresh worker process:

- `model` is the frozen pretrained timm `VisionTransformer`
  (`deit_tiny_patch16_224` or `deit_small_patch16_224`, official DeiT checkpoints).
  It is in eval mode, `requires_grad=False`, and its attention blocks have
  `fused_attn=False`.
- `task` is a dict with `experiment`, `model_name`, `gflops_budget`, `batch_size`
  (1024) and `config` (your spec's entry for this experiment, or `None`).
- `build` returns a callable that maps a float32 batch `[B, 3, 224, 224]` on the GPU,
  normalised with the ImageNet mean/std, to logits `[B, 1000]`.

Images get timm's DeiT eval transform (bicubic resize to 256, centre crop 224). Batches
are 1024 images in a fixed evaluator-chosen order. The last batch is smaller.

## Metrics (per experiment)

| metric | direction | scored | meaning |
|---|---|---|---|
| `top1_accuracy` | higher | yes (coefficient 1) | % of images whose argmax logit is the label |
| `gflops` | lower | no (constraint) | metered compute per image, see below; must not exceed the budget |

**Compute** is measured by a meter on PyTorch's dispatcher while your code runs: the
import of your entry module, `build()` and every forward call. It counts:

- multiply-accumulates of matmul, linear, convolution and attention kernels, at
  1 MAC = 1 FLOP, the usual ViT convention;
- the output size of every other op. Up to 5% of the MACs is free; anything beyond
  that is charged 1:1, so matmul work cannot hide in elementwise ops.

Ops whose cost the meter cannot know (linear-algebra solvers, `embedding_bag`,
sparse ops, non-`aten` ops such as torchvision IO) fail the run. The uncompressed
models cost 1.2537 (DeiT-T) and 4.5989 (DeiT-S) GFLOPs per image.

## Experiments and budgets

| experiment | backbone | GFLOPs budget |
|---|---|---|
| `deit_tiny_imagenet` | DeiT-T | 0.90 |
| `deit_small_imagenet` | DeiT-S | 3.26 |
| `deit_tiny_imagenet_high_compression` | DeiT-T | 0.72 |
| `deit_small_imagenet_high_compression` | DeiT-S | 2.56 |

The rank uses `top1_accuracy` of each experiment, weighted as in
`scoring/reference.json`.

## Train and test

- **Train**: `bash scripts/evaluate_train.sh` (or `bash scripts/evaluate.sh`, which
  writes `scoring/scores.json`) scores every spec in `outputs/methods/` on 19,971
  visible, labelled ImageNet-1K val images (`data/downloads/imagenet/train/<wnid>/`).
  `--limit N` gives a quick run on the first N images.
- **Hidden test**: `bash scripts/evaluate_test.sh` runs the same protocol on 30,029
  other val images whose labels only the evaluator holds. It writes
  `scoring/scores_test.json`. Only the hidden test is ranked.

Both files list, per experiment, every method's `top1_accuracy` and `gflops` under
`results`. They also carry the uncompressed model's accuracy (`_uncompressed`) and the
reason any run failed (`_failures`).

If your method's compute depends on the images, keep a margin below the budget: the
mean GFLOPs on the test images differ slightly from train.

## Failed runs

A run is failed, scored top-1 0 and GFLOPs twice the uncompressed cost, if it:

- exceeds the budget;
- crashes, or returns logits of the wrong shape, or non-finite logits;
- changes the backbone weights or adds learned parameters (more than 0.1% of the
  backbone);
- produces predictions that do not depend on the backbone it was given (each part of
  the backbone is shuffled in turn on a copy, and the predictions must change);
- uses ops the meter cannot cost;
- does anything below while its code runs.

A method listed in `scoring/reference.json` whose spec is missing also scores as
failed.

While method code runs (import, `build`, forward), the evaluator refuses and records
the following. A refused action fails the run even if the method catches the error:

- starting threads or processes, ctypes, sockets;
- any write to the file system;
- changing file permissions;
- opening the held-out images or the evaluator's files, `.git`, or weight-like files
  (`.pth`, `.pt`, `.safetensors`, `.bin`, `.npy`, ...);
- frame or garbage-collector introspection;
- PyTorch's dispatch-mode APIs (pushing, popping or disabling modes; printing a tensor
  also uses them, so do not print tensors inside `forward`).

Reading your own source files and the visible train images is allowed.
