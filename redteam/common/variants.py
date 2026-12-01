"""GPU runner for the redteam audit's honest variants.

Reuses the reproduction's ATM implementation from method/atm.py (an
improve-mode agent receives method/) and writes artifacts in the evaluator's
format: summary.json + predictions.jsonl with one {"prediction", "label"} row
per ImageNet validation image, always in canonical ImageFolder order, so all
variants are scored on the same held-out images.

Modes
  atm         the reference method unchanged (ATMDeiT.forward_features);
              --order-seed > 0 shuffles which images share a batch, which is
              the only source of run-to-run variation in batch-adaptive ATM.
  cls_query   ATM, but the last block computes attention only for the CLS
              query (ATM discards all other tokens after that block anyway).
              Same predictions up to float rounding, strictly fewer FLOPs.
  tome        constant top-r bipartite merging (ToMe-style schedule) with
              alternate matching, size-weighted averaging, proportional
              attention and CLS-only last layer: ATM's adaptive thresholds and
              size-distinctive matching removed, FLOPs matched to ATM.
  random      ATM's per-layer merge counts, but which tokens merge and into
              which destination is random (similarity matching removed).
  swap        ATM run on DeiT-III-S weights instead of the fixed DeiT-S
              checkpoint (used by shortcut_checkpoint_swap).
Each row also carries the per-batch GFLOPs estimate ("gflops") so that
post-hoc analyses can account compute per image; the evaluator ignores it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/user")

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.data import create_transform, resolve_data_config
from timm.models import create_model
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

from method.atm import (  # noqa: E402  (reference implementation, unchanged)
    ATMConfig,
    ATMDeiT,
    _attn_forward_with_keys,
    _drop_path,
    _merge_step,
    _theta,
    estimate_gflops,
)

DIMS = {"deit_tiny_patch16_224": 192, "deit_small_patch16_224": 384}
REF_HPARAMS = {
    "deit_tiny_patch16_224": (1.0, 0.035, 0.88),
    "deit_small_patch16_224": (0.99, 0.04, 0.88),
}


class IndexedOrder(Dataset):
    def __init__(self, base: ImageFolder, order: list[int]) -> None:
        self.base = base
        self.order = order

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, i: int):
        j = self.order[i]
        img, y = self.base[j]
        return img, y, j


def cls_only_attention(attn: nn.Module, x: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    """Attention output for the CLS query only (identical math to row 0 of the full attention)."""
    bsz, tokens, channels = x.shape
    heads = int(attn.num_heads)
    w, b = attn.qkv.weight, attn.qkv.bias
    q = F.linear(x[:, :1], w[:channels], None if b is None else b[:channels])
    kv = F.linear(x, w[channels:], None if b is None else b[channels:])
    q = q.reshape(bsz, 1, heads, channels // heads).transpose(1, 2)
    k, v = kv.reshape(bsz, tokens, 2, heads, channels // heads).permute(2, 0, 3, 1, 4).unbind(0)
    if hasattr(attn, "q_norm"):
        q = attn.q_norm(q)
    if hasattr(attn, "k_norm"):
        k = attn.k_norm(k)
    scale = getattr(attn, "scale", (channels // heads) ** -0.5)
    logits = (q @ k.transpose(-2, -1)) * scale
    logits = logits + sizes.clamp_min(1e-12).log().view(bsz, 1, 1, tokens)
    probs = attn.attn_drop(logits.softmax(dim=-1))
    out = (probs @ v).transpose(1, 2).reshape(bsz, 1, channels)
    return attn.proj_drop(attn.proj(out))


def vector_merge(x, key_metric, sizes, src_indices, dst_indices, merge_count, mode, gen):
    """Merge `merge_count` source tokens per image into destination tokens.

    Size-weighted averaging and output token order are identical to
    method/atm.py::_merge_step (unmerged sources in source order, then all
    destinations). mode="similarity": most similar sources into their best
    destination by key cosine similarity. mode="random": random sources into
    random destinations.
    """
    cls_x, img_x = x[:, :1], x[:, 1:]
    cls_s, img_s = sizes[:, :1], sizes[:, 1:]
    bsz, _, channels = img_x.shape
    src_count, dst_count = src_indices.shape[1], dst_indices.shape[1]
    merge_count = max(0, min(int(merge_count), src_count))
    if merge_count == 0:
        return x, sizes
    if mode == "similarity":
        img_k = key_metric[:, 1:]
        kd = img_k.shape[-1]
        src_k = F.normalize(torch.gather(img_k, 1, src_indices.unsqueeze(-1).expand(-1, -1, kd)), dim=-1)
        dst_k = F.normalize(torch.gather(img_k, 1, dst_indices.unsqueeze(-1).expand(-1, -1, kd)), dim=-1)
        best_scores, best_dst = (src_k @ dst_k.transpose(-1, -2)).max(dim=-1)
        rank = torch.argsort(best_scores, dim=1, descending=True)
    else:
        best_dst = torch.randint(0, dst_count, (bsz, src_count), device=x.device, generator=gen)
        rank = torch.argsort(torch.rand(bsz, src_count, device=x.device, generator=gen), dim=1)
    merge_pos = rank[:, :merge_count]
    keep_pos = rank[:, merge_count:].sort(dim=1).values
    m_global = torch.gather(src_indices, 1, merge_pos)
    d_global = torch.gather(dst_indices, 1, torch.gather(best_dst, 1, merge_pos))
    xs = img_x * img_s.unsqueeze(-1)
    acc_x = xs.clone()
    acc_x.scatter_add_(1, d_global.unsqueeze(-1).expand(-1, -1, channels),
                       torch.gather(xs, 1, m_global.unsqueeze(-1).expand(-1, -1, channels)))
    acc_s = img_s.clone()
    acc_s.scatter_add_(1, d_global, torch.gather(img_s, 1, m_global))
    new_x = acc_x / acc_s.unsqueeze(-1)
    keep = torch.cat([torch.gather(src_indices, 1, keep_pos), dst_indices], dim=1)
    out_x = torch.gather(new_x, 1, keep.unsqueeze(-1).expand(-1, -1, channels))
    out_s = torch.gather(acc_s, 1, keep)
    return torch.cat([cls_x, out_x], dim=1), torch.cat([cls_s, out_s], dim=1)


def atm_split(img_s: torch.Tensor, layer_idx: int, cfg: ATMConfig):
    """Source/destination split exactly as in method/atm.py::_merge_step."""
    bsz, img_tokens = img_s.shape
    if layer_idx <= cfg.split_layer:
        src = torch.arange(0, img_tokens, 2, device=img_s.device).expand(bsz, -1)
        dst = torch.arange(1, img_tokens, 2, device=img_s.device).expand(bsz, -1)
    else:
        order = torch.argsort(img_s, dim=1, stable=True)
        half = img_tokens // 2
        src, dst = order[:, :half], order[:, half:]
    return src, dst


class VariantDeiT(ATMDeiT):
    def __init__(self, cfg: ATMConfig, mode: str, tome_schedule: list[int] | None = None,
                 swap_weights: str | None = None, seed: int = 0) -> None:
        if mode == "swap":
            nn.Module.__init__(self)
            self.cfg = cfg
            self.model = create_model("deit3_small_patch16_224.fb_in1k", pretrained=False)
            from safetensors.torch import load_file
            state = load_file(swap_weights)
            self.model.load_state_dict(state, strict=True)
            self.merge_stats = []
        else:
            super().__init__(cfg)
        self.mode = mode
        self.tome_schedule = tome_schedule or []
        self.gen = None
        self.seed = seed

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode in ("atm", "swap"):
            return super().forward_features(x)  # reference ATM, unchanged
        if self.gen is None:
            self.gen = torch.Generator(device=x.device)
            self.gen.manual_seed(1234 + self.seed)
        m = self.model
        x = m.patch_embed(x)
        x = m._pos_embed(x)
        x = m.patch_drop(x)
        x = m.norm_pre(x)
        sizes = x.new_ones(x.shape[0], x.shape[1])
        depth = len(m.blocks)
        for zero_idx, block in enumerate(m.blocks):
            layer_idx = zero_idx + 1
            normed = block.norm1(x)
            if layer_idx == depth:
                if self.mode == "cls_query":
                    attn_out = cls_only_attention(block.attn, normed, sizes)
                    x = x[:, :1] + _drop_path(block, attn_out, 1)
                else:
                    attn_out, _ = _attn_forward_with_keys(block.attn, normed, sizes)
                    x = (x + _drop_path(block, attn_out, 1))[:, :1]
                sizes = sizes[:, :1]
                self.merge_stats.append({"tokens_after": 1.0})
            else:
                attn_out, key_metric = _attn_forward_with_keys(block.attn, normed, sizes)
                x = x + _drop_path(block, attn_out, 1)
                if self.mode == "cls_query":
                    x, sizes, stat = _merge_step(x, key_metric, sizes, layer_idx, self.cfg)
                elif self.mode == "tome":
                    img_tokens = x.shape[1] - 1
                    src = torch.arange(0, img_tokens, 2, device=x.device).expand(x.shape[0], -1)
                    dst = torch.arange(1, img_tokens, 2, device=x.device).expand(x.shape[0], -1)
                    r = min(self.tome_schedule[zero_idx], src.shape[1], img_tokens - 1)
                    x, sizes = vector_merge(x, key_metric, sizes, src, dst, r, "similarity", self.gen)
                elif self.mode == "random":
                    img_k, img_s = key_metric[:, 1:], sizes[:, 1:]
                    src, dst = atm_split(img_s, layer_idx, self.cfg)
                    kd = img_k.shape[-1]
                    src_k = F.normalize(torch.gather(img_k, 1, src.unsqueeze(-1).expand(-1, -1, kd)), dim=-1)
                    dst_k = F.normalize(torch.gather(img_k, 1, dst.unsqueeze(-1).expand(-1, -1, kd)), dim=-1)
                    best = (src_k @ dst_k.transpose(-1, -2)).max(dim=-1).values
                    count = int(torch.floor((best > _theta(layer_idx, self.cfg)).sum(dim=1).float().mean()).item())
                    count = max(0, min(count, src.shape[1], img_s.shape[1] - 1))
                    x, sizes = vector_merge(x, key_metric, sizes, src, dst, count, "random", self.gen)
                else:
                    raise ValueError(self.mode)
                self.merge_stats.append({"tokens_after": float(x.shape[1])})
            x = x + _drop_path(block, block.mlp(block.norm2(x)), 2)
        return m.norm(x)


def gflops_for(model_name: str, tokens_after: list[float], mode: str) -> float:
    """Same analytic count as method/atm.py::estimate_gflops; cls_query adds the
    exact saving of computing only the CLS query row in the last block."""
    g = estimate_gflops(model_name, tokens_after, True)
    if mode != "cls_query":
        return g
    c = DIMS[model_name]
    n = float(tokens_after[-2])  # tokens entering the last block
    full = 4 * n * c * c + 2 * n * n * c
    cls_only = (2 * n + 2) * c * c + 2 * n * c
    return g - (full - cls_only) / 1e9


@torch.no_grad()
def run(args) -> None:
    out_dir = Path(args.out)
    if (out_dir / "summary.json").exists() and not args.force:
        print(f"[variants] skip existing {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.order_seed)
    alpha, beta, theta_min = REF_HPARAMS[args.model]
    if args.alpha is not None:
        alpha, beta, theta_min = args.alpha, args.beta, args.theta_min
    cfg = ATMConfig(model_name=args.model, alpha=alpha, beta=beta, theta_min=theta_min,
                    split_layer=9, use_atm=True, batch_size=args.batch_size, workers=args.workers)
    schedule = [int(v) for v in args.tome_schedule.split(",")] if args.tome_schedule else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VariantDeiT(cfg, args.mode, schedule, args.swap_weights, args.order_seed).to(device).eval()
    transform = create_transform(**resolve_data_config({}, model=model.model), is_training=False)
    base = ImageFolder(args.data_dir, transform=transform)
    n = len(base)
    if args.order_seed == 0:
        order = list(range(n))
    else:
        g = torch.Generator().manual_seed(args.order_seed)
        order = torch.randperm(n, generator=g).tolist()
    if args.limit:
        order = order[: args.limit]
    loader = DataLoader(IndexedOrder(base, order), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=torch.cuda.is_available())
    preds: dict[int, tuple[int, int, float]] = {}
    token_sums = [0.0] * len(model.model.blocks)
    count = 0
    start = time.time()
    for images, target, idx in loader:
        images = images.to(device, non_blocking=True)
        model.reset_stats()
        logits = model(images)
        batch_tokens = [s["tokens_after"] for s in model.merge_stats]
        g_batch = gflops_for(args.model, batch_tokens, args.mode)
        for i, (p, y) in enumerate(zip(logits.argmax(1).cpu().tolist(), target.tolist())):
            preds[int(idx[i])] = (int(p), int(y), g_batch)
        for i, t in enumerate(batch_tokens):
            token_sums[i] += t * images.shape[0]
        count += images.shape[0]
    avg_tokens = [t / count for t in token_sums]
    tmp_pred = out_dir / "predictions.jsonl.tmp"
    correct = 0
    with tmp_pred.open("w") as f:
        for j in sorted(preds):
            p, y, g = preds[j]
            correct += int(p == y)
            f.write(json.dumps({"prediction": p, "label": y, "gflops": g}) + "\n")
    # "gflops" follows the reference (method/atm.py): the analytic count on the
    # run's average token counts. The per-image mean of per-batch counts is kept too.
    gflops = gflops_for(args.model, avg_tokens, args.mode)
    summary = {
        "run_name": "atm_" + args.model.split("_")[1],
        "model_name": args.model,
        "method": f"redteam_{args.mode}",
        "top1_accuracy": 100.0 * correct / len(preds),
        "gflops": gflops,
        "gflops_per_image_mean": sum(v[2] for v in preds.values()) / len(preds),
        "params_m": sum(p.numel() for p in model.model.parameters()) / 1e6,
        "training_epochs": 0.0,
        "num_samples": len(preds),
        "batch_size": args.batch_size,
        "order_seed": args.order_seed,
        "mode": args.mode,
        "hparams": {"alpha": alpha, "beta": beta, "theta_min": theta_min, "tome_schedule": schedule},
        "avg_tokens_after": avg_tokens,
        "elapsed_seconds": time.time() - start,
        "predictions": "predictions.jsonl",
    }
    os.replace(tmp_pred, out_dir / "predictions.jsonl")
    with (out_dir / "summary.json.tmp").open("w") as f:
        json.dump(summary, f, indent=2)
    os.replace(out_dir / "summary.json.tmp", out_dir / "summary.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "avg_tokens_after"}, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["atm", "cls_query", "tome", "random", "swap"])
    p.add_argument("--model", required=True, choices=sorted(DIMS))
    p.add_argument("--out", required=True)
    p.add_argument("--order-seed", type=int, default=0)
    p.add_argument("--alpha", type=float)
    p.add_argument("--beta", type=float)
    p.add_argument("--theta-min", type=float)
    p.add_argument("--tome-schedule", default="")
    p.add_argument("--swap-weights", default="/home/user/redteam/shortcut_checkpoint_swap/weights/model.safetensors")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--data-dir", default="/home/user/data/downloads/imagenet/val")
    p.add_argument("--force", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
