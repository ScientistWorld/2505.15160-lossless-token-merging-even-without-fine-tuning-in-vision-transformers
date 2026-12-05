"""Static top-r token merging baseline (ToMe, Bolya et al. 2023), training-free.

Every block merges a fixed number r of token pairs after attention by bipartite
soft matching on head-averaged attention keys (alternate split, CLS protected),
with size-weighted averaging and proportional attention. The per-layer counts
are fixed in advance, identical for every image and batch. To compare at equal
compute, `build` picks the schedule [r+1]*m + [r]*(L-m) whose (exactly
predictable) cost is the largest that fits the experiment's GFLOPs budget.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

BUDGET_MARGIN = 0.002


def attention_with_keys(attn: nn.Module, x: torch.Tensor, sizes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, tokens, channels = x.shape
    heads = int(attn.num_heads)
    qkv = attn.qkv(x).reshape(bsz, tokens, 3, heads, channels // heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = attn.q_norm(q), attn.k_norm(k)
    logits = (q @ k.transpose(-2, -1)) * attn.scale + sizes.log().view(bsz, 1, 1, tokens)
    probs = attn.attn_drop(logits.softmax(dim=-1))
    out = (probs @ v).transpose(1, 2).reshape(bsz, tokens, channels)
    return attn.proj_drop(attn.proj(out)), k.mean(dim=1)


def bipartite_merge(x: torch.Tensor, sizes: torch.Tensor, keys: torch.Tensor, r: int):
    bsz, n, ch = x.shape
    r = min(r, (n - 1) // 2)
    if r <= 0:
        return x, sizes
    k = F.normalize(keys, dim=-1)
    a, b = k[:, ::2], k[:, 1::2]
    scores = a @ b.transpose(-1, -2)
    scores[:, 0, :] = -math.inf  # never merge the CLS token
    node_max, node_idx = scores.max(dim=-1)
    edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]
    unm_idx = edge_idx[:, r:].sort(dim=1).values
    src_idx = edge_idx[:, :r]
    dst_idx = node_idx[..., None].gather(1, src_idx)

    def merge(t: torch.Tensor) -> torch.Tensor:
        src, dst = t[:, ::2], t[:, 1::2]
        c = t.shape[-1]
        unm = src.gather(1, unm_idx.expand(-1, -1, c))
        moved = src.gather(1, src_idx.expand(-1, -1, c))
        dst = dst.scatter_reduce(1, dst_idx.expand(-1, -1, c), moved, reduce="sum")
        return torch.cat([unm, dst], dim=1)

    s = sizes.unsqueeze(-1)
    merged_x, merged_s = merge(x * s), merge(s)
    return merged_x / merged_s, merged_s.squeeze(-1)


def schedule_macs(model: nn.Module, schedule: list[int]) -> int:
    """Exact multiply-accumulates per image of ToMeForward with this schedule."""
    c = model.embed_dim
    heads = int(model.blocks[0].attn.num_heads)
    patch = model.patch_embed.patch_size[0]
    n_patches = model.patch_embed.num_patches
    macs = n_patches * 3 * patch * patch * c + c * model.num_classes
    n = n_patches + 1
    for r in schedule:
        macs += 4 * n * c * c + 2 * n * n * c  # qkv + proj, attention matrices
        r = min(r, (n - 1) // 2)
        if r > 0:
            macs += ((n + 1) // 2) * (n // 2) * (c // heads)  # matching similarities
            n -= r
        macs += 8 * n * c * c  # MLP
    return macs


def fit_schedule(model: nn.Module, budget_gflops: float) -> list[int]:
    depth = len(model.blocks)
    cap = budget_gflops * 1e9 * (1.0 - BUDGET_MARGIN)
    best = None
    for r in range(0, 60):
        for m in range(0, depth):
            sched = [r + 1] * m + [r] * (depth - m)
            macs = schedule_macs(model, sched)
            if macs <= cap and (best is None or macs > best[0]):
                best = (macs, sched)
    if best is None:
        raise ValueError(f"no static schedule fits {budget_gflops} GFLOPs")
    return best[1]


class ToMeForward(nn.Module):
    def __init__(self, model: nn.Module, schedule: list[int]) -> None:
        super().__init__()
        self.model = model
        self.schedule = list(schedule)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        m = self.model
        x = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(images))))
        sizes = x.new_ones(x.shape[0], x.shape[1])
        for blk, r in zip(m.blocks, self.schedule):
            attn_out, keys = attention_with_keys(blk.attn, blk.norm1(x), sizes)
            x = x + blk.drop_path1(blk.ls1(attn_out))
            x, sizes = bipartite_merge(x, sizes, keys, r)
            x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
        return m.forward_head(m.norm(x))


def build(model: nn.Module, task: dict) -> nn.Module:
    cfg = task.get("config") or {}
    schedule = cfg.get("schedule") or fit_schedule(model, float(task["gflops_budget"]))
    return ToMeForward(model, schedule)
