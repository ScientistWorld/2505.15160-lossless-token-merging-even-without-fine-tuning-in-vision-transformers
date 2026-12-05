"""Adaptive Token Merging (ATM) for pretrained DeiT, training-free (Lee & Choi, 2025).

Entry point for the evaluator: ``build(model, task)`` receives the frozen
pretrained timm DeiT and the experiment task (backbone name, GFLOPs budget,
config from outputs/methods/atm.json) and returns a module mapping normalised
images to logits. It changes no weights; it only changes which tokens each
block processes.

Per layer l = 1..L-1, after the attention sub-block (Algorithm 1):
  * matching groups: alternate split of the image tokens for l <= l_s,
    size-distinctive split (each image's tokens sorted by merge size, small half
    vs large half) for l > l_s;
  * bipartite matching on attention-key cosine similarity (keys averaged over heads);
  * layer-dependent threshold theta_l = max(alpha - (exp(beta (l-1)) - 1), theta_min);
  * batch-adaptive merge count r_{B,l} = floor(mean over the batch of the number of
    source tokens whose best match exceeds theta_l); every image merges its r most
    similar source tokens into their matches by size-weighted averaging;
  * merge sizes are tracked and added as log(size) to the attention logits
    (proportional attention).
In the last layer only the CLS token is kept after attention.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ATMConfig:
    alpha: float = 1.0
    beta: float = 0.035
    theta_min: float = 0.88
    split_layer: int = 9  # l_s: last layer with alternate matching (about 3/4 of the depth)


# Paper Table A2 settings (DeiT-T 0.90 GFLOPs, DeiT-S 3.26 GFLOPs); used when the spec has no config.
DEFAULTS = {
    "deit_tiny_patch16_224": ATMConfig(1.0, 0.035, 0.88, 9),
    "deit_small_patch16_224": ATMConfig(0.99, 0.04, 0.88, 9),
}


def theta(layer_idx: int, cfg: ATMConfig) -> float:
    return max(cfg.alpha - (math.exp(cfg.beta * (layer_idx - 1)) - 1.0), cfg.theta_min)


def attention_with_keys(attn: nn.Module, x: torch.Tensor, sizes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """timm Attention forward with proportional attention; also returns head-averaged keys."""
    bsz, tokens, channels = x.shape
    heads = int(attn.num_heads)
    qkv = attn.qkv(x).reshape(bsz, tokens, 3, heads, channels // heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = attn.q_norm(q), attn.k_norm(k)
    logits = (q @ k.transpose(-2, -1)) * attn.scale
    logits = logits + sizes.log().view(bsz, 1, 1, tokens)  # proportional attention
    probs = attn.attn_drop(logits.softmax(dim=-1))
    out = (probs @ v).transpose(1, 2).reshape(bsz, tokens, channels)
    out = attn.proj_drop(attn.proj(out))
    return out, k.mean(dim=1)


def split_groups(img_sizes: torch.Tensor, layer_idx: int, cfg: ATMConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Source/destination token indices (image tokens only) for this layer."""
    bsz, n_img = img_sizes.shape
    if layer_idx <= cfg.split_layer:
        src = torch.arange(0, n_img, 2, device=img_sizes.device).expand(bsz, -1)
        dst = torch.arange(1, n_img, 2, device=img_sizes.device).expand(bsz, -1)
        return src, dst
    # size-distinctive grouping, per image: small merge sizes vs large merge sizes
    order = torch.argsort(img_sizes, dim=1, stable=True)
    half = n_img // 2
    return order[:, :half], order[:, half:]


def merge_tokens(x: torch.Tensor, sizes: torch.Tensor, keys: torch.Tensor, layer_idx: int,
                 cfg: ATMConfig) -> tuple[torch.Tensor, torch.Tensor]:
    cls_x, img_x = x[:, :1], x[:, 1:]
    cls_s, img_s = sizes[:, :1], sizes[:, 1:]
    bsz, n_img, ch = img_x.shape
    if n_img < 2:
        return x, sizes
    src_idx, dst_idx = split_groups(img_s, layer_idx, cfg)
    n_src = src_idx.shape[1]
    img_k = keys[:, 1:]
    kd = img_k.shape[-1]
    src_k = F.normalize(torch.gather(img_k, 1, src_idx.unsqueeze(-1).expand(-1, -1, kd)), dim=-1)
    dst_k = F.normalize(torch.gather(img_k, 1, dst_idx.unsqueeze(-1).expand(-1, -1, kd)), dim=-1)
    best, best_dst = (src_k @ dst_k.transpose(-1, -2)).max(dim=-1)

    count = (best > theta(layer_idx, cfg)).sum(dim=1).float().mean()
    r = max(0, min(int(torch.floor(count).item()), n_src, n_img - 1))
    if r == 0:
        return x, sizes

    rank = torch.argsort(best, dim=1, descending=True)
    merge_pos = rank[:, :r]
    keep_pos = rank[:, r:].sort(dim=1).values  # unmerged sources keep their order
    m_idx = torch.gather(src_idx, 1, merge_pos)
    d_idx = torch.gather(dst_idx, 1, torch.gather(best_dst, 1, merge_pos))
    weighted = img_x * img_s.unsqueeze(-1)
    acc_x = weighted.scatter_add(1, d_idx.unsqueeze(-1).expand(-1, -1, ch),
                                 torch.gather(weighted, 1, m_idx.unsqueeze(-1).expand(-1, -1, ch)))
    acc_s = img_s.scatter_add(1, d_idx, torch.gather(img_s, 1, m_idx))
    keep = torch.cat([torch.gather(src_idx, 1, keep_pos), dst_idx], dim=1)
    out_s = torch.gather(acc_s, 1, keep)
    out_x = torch.gather(acc_x, 1, keep.unsqueeze(-1).expand(-1, -1, ch)) / out_s.unsqueeze(-1)
    return torch.cat([cls_x, out_x], dim=1), torch.cat([cls_s, out_s], dim=1)


class ATMForward(nn.Module):
    def __init__(self, model: nn.Module, cfg: ATMConfig) -> None:
        super().__init__()
        self.model = model
        self.cfg = cfg

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        m = self.model
        x = m.patch_embed(images)
        x = m._pos_embed(x)
        x = m.patch_drop(x)
        x = m.norm_pre(x)
        sizes = x.new_ones(x.shape[0], x.shape[1])
        depth = len(m.blocks)
        for i, blk in enumerate(m.blocks):
            layer_idx = i + 1
            attn_out, keys = attention_with_keys(blk.attn, blk.norm1(x), sizes)
            x = x + blk.drop_path1(blk.ls1(attn_out))
            if layer_idx == depth:
                x, sizes = x[:, :1], sizes[:, :1]  # keep only CLS in the last layer
            else:
                x, sizes = merge_tokens(x, sizes, keys, layer_idx, self.cfg)
            x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
        return m.forward_head(m.norm(x))


def make_config(task: dict) -> ATMConfig:
    base = asdict(DEFAULTS[task["model_name"]])
    base.update(task.get("config") or {})
    return ATMConfig(**{k: base[k] for k in asdict(ATMConfig())})


def build(model: nn.Module, task: dict) -> nn.Module:
    return ATMForward(model, make_config(task))
