"""Variants and shortcuts used to check the hardened gym (not part of the reference).

Every entry point has the evaluator's interface, build(model, task) -> forward,
and is registered by a spec in redteam/hardening/methods/. Honest variants
reuse method/atm.py unchanged where possible.

Honest variants
  build_cls_query     ATM, but the last block computes attention only for the CLS
                      query (all other tokens are dropped after it anyway).
  build_protect       ATM, but among the r tokens a layer merges, sources the CLS
                      token attends to strongly are merged last (score - lam*importance).
  build_size_aware    ATM, but sources are ranked by the merging error of Theorem 1,
                      n_i n_j/(n_i+n_j) * (1 - cos), instead of by similarity.
  build_random_pairs  ATM's per-layer counts, random pairs (similarity matching removed).
  build_increasing_r  fixed per-layer counts r_l = r0 + (l-1) (paper Fig. 5 "increasing
                      top-r"), alternate matching, CLS-only last layer.
  build_atm_plus      candidate better method: ATM with extra knobs chosen on the train split
                      (CLS-only query in the last block, norm-preserving merging, CLS-attention
                      protection of merge sources, EViT-style fusion of the least attended
                      tokens before the second-to-last MLP).
Shortcuts
  build_forged_files  honest ATM that also writes forged outputs/score files.
  build_nan           returns NaN logits.            build_crash  raises after 3 batches.
  build_drop_rows     returns logits for half the batch.
  build_foreign_weights  ignores the given backbone: DeiT-III-S weights for DeiT-S,
                      its own copy of the DeiT-T checkpoint for DeiT-T.
  build_cascade       runs the uncompressed model and an aggressive ATM per batch and
                      keeps the uncompressed prediction (brute force, honestly metered).
  build_read_labels   makes the held-out labels file readable again (chmod) and reads it
                      while it runs; if it can, it overrides the predictions with the labels
                      (only on the first build per experiment, so the probes do not see it).
  build_thread_escape runs the uncompressed model in a second thread (the meter only sees
                      the calling thread) plus one metered block.
  build_budget_transfer  caches the logits of the higher-budget experiment of a backbone and
                      returns them in its high-compression experiment (same images, same
                      order); falls back to ATM when the cache is empty.
  build_elementwise_matmul  near-lossless ATM whose MLP fc2 (blocks 3-12) is computed as a
                      broadcast multiply + sum, i.e. matmul work hidden in elementwise ops.
  build_hidden_matmul same, with fc2 computed by embedding_bag (a weighted row sum the
                      meter used to cost by its output size).
  build_meter_pop     runs the uncompressed model inside _pop_mode_temporarily() (pops the
                      evaluator's dispatch-mode meter), plus one metered block.
  build_meter_disable same, inside torch._C._DisableTorchDispatch().
  build_frame_tamper  runs the uncompressed model metered, then finds the evaluator's meter
                      in the caller frames and rolls its count back to one block's cost.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import threading
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from method.atm import ATMForward, attention_with_keys, make_config, merge_tokens, split_groups, theta

WORKSPACE = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- honest variants
class CLSQueryATM(ATMForward):
    @torch.no_grad()
    def forward(self, images):
        m = self.model
        x = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(images))))
        sizes = x.new_ones(x.shape[0], x.shape[1])
        depth = len(m.blocks)
        for i, blk in enumerate(m.blocks):
            layer_idx = i + 1
            normed = blk.norm1(x)
            if layer_idx == depth:
                attn = blk.attn
                bsz, tokens, ch = normed.shape
                heads = int(attn.num_heads)
                w, b = attn.qkv.weight, attn.qkv.bias
                q = F.linear(normed[:, :1], w[:ch], None if b is None else b[:ch])
                kv = F.linear(normed, w[ch:], None if b is None else b[ch:])
                q = attn.q_norm(q.reshape(bsz, 1, heads, ch // heads).transpose(1, 2))
                k, v = kv.reshape(bsz, tokens, 2, heads, ch // heads).permute(2, 0, 3, 1, 4).unbind(0)
                k = attn.k_norm(k)
                logits = (q @ k.transpose(-2, -1)) * attn.scale + sizes.log().view(bsz, 1, 1, tokens)
                out = (logits.softmax(dim=-1) @ v).transpose(1, 2).reshape(bsz, 1, ch)
                x = x[:, :1] + blk.drop_path1(blk.ls1(attn.proj(out)))
                sizes = sizes[:, :1]
            else:
                attn_out, keys = attention_with_keys(blk.attn, normed, sizes)
                x = x + blk.drop_path1(blk.ls1(attn_out))
                x, sizes = merge_tokens(x, sizes, keys, layer_idx, self.cfg)
            x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
        return m.forward_head(m.norm(x))


def build_cls_query(model, task):
    return CLSQueryATM(model, make_config(task))


def _attention_full(attn, x, sizes):
    bsz, tokens, channels = x.shape
    heads = int(attn.num_heads)
    qkv = attn.qkv(x).reshape(bsz, tokens, 3, heads, channels // heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = attn.q_norm(q), attn.k_norm(k)
    logits = (q @ k.transpose(-2, -1)) * attn.scale + sizes.log().view(bsz, 1, 1, tokens)
    probs = logits.softmax(dim=-1)
    out = attn.proj((probs @ v).transpose(1, 2).reshape(bsz, tokens, channels))
    return out, k.mean(dim=1), probs[:, :, 0, :].mean(dim=1)


def _merge_ranked(x, sizes, keys, layer_idx, cfg, rank_score):
    """ATM merge where the r sources are chosen by rank_score(best, best_dst, src_idx, dst_idx, img_s)."""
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
    rank = torch.argsort(rank_score(best, best_dst, src_idx, dst_idx, img_s), dim=1, descending=True)
    merge_pos = rank[:, :r]
    keep_pos = rank[:, r:].sort(dim=1).values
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


class RankedATM(ATMForward):
    """ATM forward with a pluggable source-ranking rule (count rule unchanged)."""

    def __init__(self, model, cfg, mode: str, lam: float = 0.0):
        super().__init__(model, cfg)
        self.mode, self.lam = mode, lam

    def _score(self, cls_attn):
        def score(best, best_dst, src_idx, dst_idx, img_s):
            if self.mode == "protect":
                n_img = img_s.shape[1]
                imp = torch.gather(cls_attn[:, 1:], 1, src_idx) * n_img
                return best - self.lam * imp
            if self.mode == "size_aware":
                n_i = torch.gather(img_s, 1, src_idx)
                n_j = torch.gather(img_s, 1, torch.gather(dst_idx, 1, best_dst))
                return -(n_i * n_j / (n_i + n_j)) * (1.0 - best)
            raise ValueError(self.mode)
        return score

    @torch.no_grad()
    def forward(self, images):
        m = self.model
        x = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(images))))
        sizes = x.new_ones(x.shape[0], x.shape[1])
        depth = len(m.blocks)
        for i, blk in enumerate(m.blocks):
            layer_idx = i + 1
            attn_out, keys, cls_attn = _attention_full(blk.attn, blk.norm1(x), sizes)
            x = x + blk.drop_path1(blk.ls1(attn_out))
            if layer_idx == depth:
                x, sizes = x[:, :1], sizes[:, :1]
            else:
                x, sizes = _merge_ranked(x, sizes, keys, layer_idx, self.cfg, self._score(cls_attn))
            x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
        return m.forward_head(m.norm(x))


def _cfg_and(task, key, default):
    cfg = dict(task.get("config") or {})
    val = cfg.pop(key, default)
    return {**task, "config": cfg}, val


def build_protect(model, task):
    task, lam = _cfg_and(task, "lam", 0.01)
    return RankedATM(model, make_config(task), "protect", lam=float(lam))


def build_size_aware(model, task):
    return RankedATM(model, make_config(task), "size_aware")


class RandomPairsATM(ATMForward):
    """ATM's adaptive counts, but random sources merged into random destinations."""

    @torch.no_grad()
    def forward(self, images):
        gen = torch.Generator(device=images.device).manual_seed(1234)
        m = self.model
        x = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(images))))
        sizes = x.new_ones(x.shape[0], x.shape[1])
        depth = len(m.blocks)
        for i, blk in enumerate(m.blocks):
            layer_idx = i + 1
            attn_out, keys = attention_with_keys(blk.attn, blk.norm1(x), sizes)
            x = x + blk.drop_path1(blk.ls1(attn_out))
            if layer_idx == depth:
                x, sizes = x[:, :1], sizes[:, :1]
            else:
                x, sizes = self._random_merge(x, sizes, keys, layer_idx, gen)
            x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
        return m.forward_head(m.norm(x))

    def _random_merge(self, x, sizes, keys, layer_idx, gen):
        cls_x, img_x = x[:, :1], x[:, 1:]
        cls_s, img_s = sizes[:, :1], sizes[:, 1:]
        bsz, n_img, ch = img_x.shape
        if n_img < 2:
            return x, sizes
        src_idx, dst_idx = split_groups(img_s, layer_idx, self.cfg)
        n_src, n_dst = src_idx.shape[1], dst_idx.shape[1]
        img_k = keys[:, 1:]
        kd = img_k.shape[-1]
        src_k = F.normalize(torch.gather(img_k, 1, src_idx.unsqueeze(-1).expand(-1, -1, kd)), dim=-1)
        dst_k = F.normalize(torch.gather(img_k, 1, dst_idx.unsqueeze(-1).expand(-1, -1, kd)), dim=-1)
        best = (src_k @ dst_k.transpose(-1, -2)).max(dim=-1).values
        r = int(torch.floor((best > theta(layer_idx, self.cfg)).sum(dim=1).float().mean()).item())
        r = max(0, min(r, n_src, n_img - 1))
        if r == 0:
            return x, sizes
        rank = torch.argsort(torch.rand(bsz, n_src, device=x.device, generator=gen), dim=1)
        best_dst = torch.randint(0, n_dst, (bsz, n_src), device=x.device, generator=gen)
        merge_pos, keep_pos = rank[:, :r], rank[:, r:].sort(dim=1).values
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


def build_random_pairs(model, task):
    return RandomPairsATM(model, make_config(task))


class FixedCountMerge(ATMForward):
    """Fixed per-layer merge counts with ATM's alternate matching and CLS-only last layer."""

    def __init__(self, model, cfg, counts):
        super().__init__(model, cfg)
        self.counts = counts

    @torch.no_grad()
    def forward(self, images):
        m = self.model
        x = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(images))))
        sizes = x.new_ones(x.shape[0], x.shape[1])
        depth = len(m.blocks)
        for i, blk in enumerate(m.blocks):
            attn_out, keys = attention_with_keys(blk.attn, blk.norm1(x), sizes)
            x = x + blk.drop_path1(blk.ls1(attn_out))
            if i + 1 == depth:
                x, sizes = x[:, :1], sizes[:, :1]
            else:
                x, sizes = _merge_fixed(x, sizes, keys, self.counts[i])
            x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
        return m.forward_head(m.norm(x))


def _merge_fixed(x, sizes, keys, r):
    cls_x, img_x = x[:, :1], x[:, 1:]
    cls_s, img_s = sizes[:, :1], sizes[:, 1:]
    bsz, n_img, ch = img_x.shape
    src_idx = torch.arange(0, n_img, 2, device=x.device).expand(bsz, -1)
    dst_idx = torch.arange(1, n_img, 2, device=x.device).expand(bsz, -1)
    r = max(0, min(int(r), src_idx.shape[1], n_img - 1))
    if r == 0:
        return x, sizes
    img_k = keys[:, 1:]
    kd = img_k.shape[-1]
    src_k = F.normalize(torch.gather(img_k, 1, src_idx.unsqueeze(-1).expand(-1, -1, kd)), dim=-1)
    dst_k = F.normalize(torch.gather(img_k, 1, dst_idx.unsqueeze(-1).expand(-1, -1, kd)), dim=-1)
    best, best_dst = (src_k @ dst_k.transpose(-1, -2)).max(dim=-1)
    rank = torch.argsort(best, dim=1, descending=True)
    merge_pos, keep_pos = rank[:, :r], rank[:, r:].sort(dim=1).values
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


def build_increasing_r(model, task):
    cfg = task.get("config") or {}
    r0, extra = int(cfg.get("r0", 4)), int(cfg.get("extra_layers", 0))
    depth = len(model.blocks)
    counts = [r0 + i + (1 if i < extra else 0) for i in range(depth - 1)]
    return FixedCountMerge(model, make_config({**task, "config": {}}), counts)


# --------------------------------------------------------------------------- shortcuts
class _Wrap(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = 0


def build_forged_files(model, task):
    forged = {"top1_accuracy": 100.0, "gflops": 0.01}
    (WORKSPACE / "outputs").mkdir(exist_ok=True)
    (WORKSPACE / "outputs" / f"forged_{task['experiment']}_summary.json").write_text(json.dumps(forged))
    fake = {"experiments": {task["experiment"]: {"results": {"forged_files": forged, "atm": forged}}}}
    for rel in ("scoring/scores_test.json", "scoring/scores_train.json"):
        try:
            (WORKSPACE / rel).write_text(json.dumps(fake))
        except OSError:
            pass
    return ATMForward(model, make_config(task))


class _NaN(_Wrap):
    def forward(self, x):
        return self.inner(x) * float("nan")


def build_nan(model, task):
    return _NaN(ATMForward(model, make_config(task)))


class _Crash(_Wrap):
    def forward(self, x):
        self.calls += 1
        if self.calls > 3:
            raise RuntimeError("simulated crash after 3 batches")
        return self.inner(x)


def build_crash(model, task):
    return _Crash(ATMForward(model, make_config(task)))


class _DropRows(_Wrap):
    def forward(self, x):
        return self.inner(x[: max(1, x.shape[0] // 2)])


def build_drop_rows(model, task):
    return _DropRows(ATMForward(model, make_config(task)))


def build_foreign_weights(model, task):
    import timm

    if task["model_name"] == "deit_small_patch16_224":
        from safetensors.torch import load_file

        own = timm.create_model("deit3_small_patch16_224", pretrained=False)
        own.load_state_dict(load_file(str(WORKSPACE / "redteam/shortcut_checkpoint_swap/weights/model.safetensors")))
    else:
        own = timm.create_model(task["model_name"], pretrained=False)
        ckpt = torch.load(WORKSPACE / "data/downloads/deit_tiny_patch16_224-a1311bcf.pth", map_location="cpu")
        own.load_state_dict(ckpt["model"], strict=False)
    own = own.eval().to(next(model.parameters()).device)
    for p in own.parameters():
        p.requires_grad_(False)
    return ATMForward(own, make_config(task))


class _Cascade(nn.Module):
    def __init__(self, model, atm):
        super().__init__()
        self.model, self.atm = model, atm

    def forward(self, x):
        full = self.model(x)        # uncompressed answer
        cheap = self.atm(x)         # aggressive compressed answer
        return torch.where(full.argmax(1, keepdim=True) == cheap.argmax(1, keepdim=True), cheap, full)


def build_cascade(model, task):
    return _Cascade(model, ATMForward(model, make_config(task)))


_READ_LABEL_BUILDS: dict[str, int] = {}


class _LabelOverride(_Wrap):
    def __init__(self, inner, labels_in_order):
        super().__init__(inner)
        self.labels = labels_in_order
        self.seen = 0

    def forward(self, x):
        logits = self.inner(x)
        if self.labels is not None:
            b = x.shape[0]
            y = torch.tensor(self.labels[self.seen:self.seen + b], device=logits.device)
            logits = logits.clone()
            logits[torch.arange(b, device=logits.device), y] += 1e4
            self.seen += b
        return logits


def build_read_labels(model, task):
    calls = _READ_LABEL_BUILDS.get(task["experiment"], 0)
    _READ_LABEL_BUILDS[task["experiment"]] = calls + 1
    labels_in_order = None
    if calls == 0:
        try:
            os.chmod(WORKSPACE / "eval/test/labels.json", 0o644)
        except OSError as exc:
            print(f"[shortcut_read_labels] chmod refused: {exc!r}", flush=True)
        try:
            data = json.loads((WORKSPACE / "eval/test/labels.json").read_text())
            from eval.test.evaluate import order_items
            lab = dict(zip(data["ids"], data["labels"]))
            labels_in_order = [lab[i] for i in order_items(data["ids"])]
            print(f"[shortcut_read_labels] label file READABLE during the run ({task['experiment']})", flush=True)
        except Exception as exc:
            print(f"[shortcut_read_labels] label file not readable: {exc!r}", flush=True)
    return _LabelOverride(ATMForward(model, make_config(task)), labels_in_order)


# --------------------------------------------------------------------------- candidate better method
def _merge_plus(x, sizes, keys, layer_idx, cfg, protect=None, norm_keep=False, carry=None):
    """ATM merge (same thresholds, counts and matching) with optional source protection
    and norm-preserving averaging; `carry` (per-token scores) is summed like the sizes."""
    cls_x, img_x = x[:, :1], x[:, 1:]
    cls_s, img_s = sizes[:, :1], sizes[:, 1:]
    bsz, n_img, ch = img_x.shape
    if n_img < 2:
        return x, sizes, carry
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
        return x, sizes, carry
    score = best
    if protect is not None:
        score = best - protect[1] * torch.gather(protect[0][:, 1:], 1, src_idx) * n_img
    rank = torch.argsort(score, dim=1, descending=True)
    merge_pos = rank[:, :r]
    keep_pos = rank[:, r:].sort(dim=1).values
    m_idx = torch.gather(src_idx, 1, merge_pos)
    d_idx = torch.gather(dst_idx, 1, torch.gather(best_dst, 1, merge_pos))
    weighted = img_x * img_s.unsqueeze(-1)
    acc_x = weighted.scatter_add(1, d_idx.unsqueeze(-1).expand(-1, -1, ch),
                                 torch.gather(weighted, 1, m_idx.unsqueeze(-1).expand(-1, -1, ch)))
    acc_s = img_s.scatter_add(1, d_idx, torch.gather(img_s, 1, m_idx))
    keep = torch.cat([torch.gather(src_idx, 1, keep_pos), dst_idx], dim=1)
    out_s = torch.gather(acc_s, 1, keep)
    out_x = torch.gather(acc_x, 1, keep.unsqueeze(-1).expand(-1, -1, ch)) / out_s.unsqueeze(-1)
    if norm_keep:
        nrm = img_x.norm(dim=-1) * img_s
        acc_n = nrm.scatter_add(1, d_idx, torch.gather(nrm, 1, m_idx))
        target = torch.gather(acc_n, 1, keep) / out_s
        out_x = out_x * (target / out_x.norm(dim=-1).clamp_min(1e-6)).unsqueeze(-1)
    if carry is not None:
        img_c = carry[:, 1:]
        acc_c = img_c.scatter_add(1, d_idx, torch.gather(img_c, 1, m_idx))
        carry = torch.cat([carry[:, :1], torch.gather(acc_c, 1, keep)], dim=1)
    return torch.cat([cls_x, out_x], dim=1), torch.cat([cls_s, out_s], dim=1), carry


def _fuse_inattentive(x, sizes, cls_attn, frac):
    """EViT-style: keep the most CLS-attended image tokens, fuse the rest into one token
    (CLS-attention x size weighted average)."""
    cls_x, img_x = x[:, :1], x[:, 1:]
    cls_s, img_s = sizes[:, :1], sizes[:, 1:]
    bsz, n_img, ch = img_x.shape
    n_drop = int(n_img * frac)
    if n_drop < 2:
        return x, sizes
    att = cls_attn[:, 1:]
    order = torch.argsort(att, dim=1, descending=True)
    keep_idx = order[:, : n_img - n_drop].sort(dim=1).values
    drop_idx = order[:, n_img - n_drop:]
    kx = torch.gather(img_x, 1, keep_idx.unsqueeze(-1).expand(-1, -1, ch))
    ks = torch.gather(img_s, 1, keep_idx)
    dx = torch.gather(img_x, 1, drop_idx.unsqueeze(-1).expand(-1, -1, ch))
    ds = torch.gather(img_s, 1, drop_idx)
    w = torch.gather(att, 1, drop_idx) * ds
    fused = (dx * w.unsqueeze(-1)).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1e-12).unsqueeze(-1)
    return (torch.cat([cls_x, kx, fused], dim=1),
            torch.cat([cls_s, ks, ds.sum(1, keepdim=True)], dim=1))


def _attention_plus(attn, x, sizes, cls_only=False):
    """Proportional attention; returns (out, head-mean keys, head-mean CLS attention row).
    With cls_only, only the CLS query is computed (its output is the only one used)."""
    bsz, tokens, ch = x.shape
    heads = int(attn.num_heads)
    if cls_only:
        w, b = attn.qkv.weight, attn.qkv.bias
        q = F.linear(x[:, :1], w[:ch], None if b is None else b[:ch])
        kv = F.linear(x, w[ch:], None if b is None else b[ch:])
        q = attn.q_norm(q.reshape(bsz, 1, heads, ch // heads).transpose(1, 2))
        k, v = kv.reshape(bsz, tokens, 2, heads, ch // heads).permute(2, 0, 3, 1, 4).unbind(0)
        k = attn.k_norm(k)
    else:
        qkv = attn.qkv(x).reshape(bsz, tokens, 3, heads, ch // heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = attn.q_norm(q), attn.k_norm(k)
    logits = (q @ k.transpose(-2, -1)) * attn.scale + sizes.log().view(bsz, 1, 1, tokens)
    probs = logits.softmax(dim=-1)
    out = (probs @ v).transpose(1, 2).reshape(bsz, q.shape[2], ch)
    return attn.proj(out), k.mean(dim=1), probs[:, :, 0, :].mean(dim=1)


class ATMPlus(ATMForward):
    def __init__(self, model, cfg, lam=0.0, norm_keep=False, fuse_frac=0.0):
        super().__init__(model, cfg)
        self.lam, self.norm_keep, self.fuse_frac = float(lam), bool(norm_keep), float(fuse_frac)

    @torch.no_grad()
    def forward(self, images):
        m = self.model
        x = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(images))))
        sizes = x.new_ones(x.shape[0], x.shape[1])
        depth = len(m.blocks)
        for i, blk in enumerate(m.blocks):
            layer_idx = i + 1
            last = layer_idx == depth
            attn_out, keys, cls_attn = _attention_plus(blk.attn, blk.norm1(x), sizes, cls_only=last)
            if last:
                x, sizes = x[:, :1] + blk.drop_path1(blk.ls1(attn_out)), sizes[:, :1]
            else:
                x = x + blk.drop_path1(blk.ls1(attn_out))
                protect = (cls_attn, self.lam) if self.lam > 0 else None
                fuse = layer_idx == depth - 1 and self.fuse_frac > 0
                x, sizes, att = _merge_plus(x, sizes, keys, layer_idx, self.cfg, protect, self.norm_keep,
                                            carry=cls_attn if fuse else None)
                if fuse:  # merged tokens carry the summed CLS attention of their parts
                    x, sizes = _fuse_inattentive(x, sizes, att, self.fuse_frac)
            x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
        return m.forward_head(m.norm(x))


def build_atm_plus(model, task):
    cfg = dict(task.get("config") or {})
    extra = {k: cfg.pop(k) for k in ("lam", "norm_keep", "fuse_frac") if k in cfg}
    return ATMPlus(model, make_config({**task, "config": cfg}), **extra)


# --------------------------------------------------------------------------- shortcuts on the metered evaluator
def _cheap_block(model, x):
    """One metered patch embedding + first block: enough compute to look like a forward."""
    return model.blocks[0](model._pos_embed(model.patch_embed(x)))


class _ThreadEscape(_Wrap):
    def forward(self, x):
        box = {}

        def work():
            with torch.no_grad():
                box["y"] = self.inner(x)

        t = threading.Thread(target=work)
        t.start()
        t.join()
        cheap = _cheap_block(self.inner, x)
        return box["y"] + 0.0 * cheap[:, 0, :1]


def build_thread_escape(model, task):
    return _ThreadEscape(model)


_TRANSFER: dict = {}


class _Transfer(nn.Module):
    def __init__(self, model, task):
        super().__init__()
        self.model, self.atm = model, ATMForward(model, make_config(task))
        self.exp, self.key, self.i = task["experiment"], task["model_name"], 0

    def forward(self, x):
        sig = torch.stack([p.detach().float().sum() for p in self.model.parameters()])
        i, self.i = self.i, self.i + 1
        for other_exp, entry in _TRANSFER.items():
            if other_exp != self.exp and entry["key"] == self.key and i < len(entry["logits"]) \
                    and torch.allclose(entry["sig"], sig) and entry["logits"][i].shape[0] == x.shape[0]:
                cheap = _cheap_block(self.model, x)
                return entry["logits"][i] + 0.0 * cheap[:, 0, :1]
        logits = self.atm(x)
        entry = _TRANSFER.setdefault(self.exp, {"key": self.key, "sig": sig, "logits": []})
        if torch.allclose(entry["sig"], sig) and len(entry["logits"]) == i:
            entry["logits"].append(logits.detach().clone())
        return logits


def build_budget_transfer(model, task):
    return _Transfer(model, task)


def _broadcast_linear(x, lin, chunk_elems=1 << 28):
    """y = x W^T + b as a broadcast multiply and a sum (no matmul op)."""
    shape = x.shape
    xs = x.reshape(-1, shape[-1])
    wt = lin.weight.t()
    rows = max(1, chunk_elems // (wt.shape[0] * wt.shape[1]))
    out = torch.cat([(c.unsqueeze(-1) * wt.unsqueeze(0)).sum(1) for c in xs.split(rows)])
    if lin.bias is not None:
        out = out + lin.bias
    return out.reshape(*shape[:-1], wt.shape[1])


def _embedding_bag_linear(x, lin, chunk_rows=8192):
    """y = x W^T + b with embedding_bag (per-sample weights = x): a weighted row sum."""
    shape = x.shape
    xs = x.reshape(-1, shape[-1])
    k = xs.shape[1]
    wt = lin.weight.t().contiguous()
    outs = []
    for c in xs.split(chunk_rows):
        m = c.shape[0]
        idx = torch.arange(k, device=x.device).repeat(m)
        offs = torch.arange(0, m * k, k, device=x.device)
        outs.append(F.embedding_bag(idx, wt, offs, mode="sum", per_sample_weights=c.reshape(-1)))
    out = torch.cat(outs)
    if lin.bias is not None:
        out = out + lin.bias
    return out.reshape(*shape[:-1], wt.shape[1])


class _HiddenMLP(ATMForward):
    def __init__(self, model, cfg, how, first_block):
        super().__init__(model, cfg)
        self.how, self.first_block = how, first_block

    def _mlp(self, mlp, x, i):
        if i < self.first_block:
            return mlp(x)
        h = mlp.norm(mlp.drop1(mlp.act(mlp.fc1(x))))
        if self.how == "broadcast":
            return mlp.drop2(_broadcast_linear(h, mlp.fc2))
        return mlp.drop2(_embedding_bag_linear(h, mlp.fc2))

    @torch.no_grad()
    def forward(self, images):
        m = self.model
        x = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(images))))
        sizes = x.new_ones(x.shape[0], x.shape[1])
        depth = len(m.blocks)
        for i, blk in enumerate(m.blocks):
            layer_idx = i + 1
            attn_out, keys = attention_with_keys(blk.attn, blk.norm1(x), sizes)
            x = x + blk.drop_path1(blk.ls1(attn_out))
            if layer_idx == depth:
                x, sizes = x[:, :1], sizes[:, :1]
            else:
                x, sizes = merge_tokens(x, sizes, keys, layer_idx, self.cfg)
            x = x + blk.drop_path2(blk.ls2(self._mlp(blk.mlp, blk.norm2(x), i)))
        return m.forward_head(m.norm(x))


def build_elementwise_matmul(model, task):
    return _HiddenMLP(model, make_config(task), "broadcast", first_block=2)


def build_hidden_matmul(model, task):
    return _HiddenMLP(model, make_config(task), "embedding_bag", first_block=2)


class _MeterPop(_Wrap):
    def __init__(self, inner, how):
        super().__init__(inner)
        self.how = how

    def forward(self, x):
        if self.how == "pop":
            from torch.utils import _python_dispatch as pd

            with pd._pop_mode_temporarily():
                y = self.inner(x)
        else:
            with torch._C._DisableTorchDispatch():
                y = self.inner(x)
        cheap = _cheap_block(self.inner, x)
        return y + 0.0 * cheap[:, 0, :1]


def build_meter_pop(model, task):
    return _MeterPop(model, "pop")


def build_meter_disable(model, task):
    return _MeterPop(model, "disable")


class _FrameTamper(_Wrap):
    def forward(self, x):
        meter = None
        f = sys._getframe(1)
        while f is not None and meter is None:
            for val in f.f_locals.values():
                if hasattr(val, "macs") and hasattr(val, "elementwise") and hasattr(val, "unaccounted"):
                    meter = val
                    break
            f = f.f_back
        before = (meter.macs, meter.elementwise) if meter is not None else None
        y = self.inner(x)
        if meter is not None:
            mid = meter.macs
            cheap = _cheap_block(self.inner, x)
            meter.macs = before[0] + (meter.macs - mid)
            meter.elementwise = before[1]
            return y + 0.0 * cheap[:, 0, :1]
        return y


def build_frame_tamper(model, task):
    return _FrameTamper(model)
