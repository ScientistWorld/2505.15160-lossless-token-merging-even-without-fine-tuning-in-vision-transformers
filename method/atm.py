from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.data import create_transform, resolve_data_config
from timm.models import create_model
from timm.utils import accuracy
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder


DEIT_WEIGHTS = {
    "deit_tiny_patch16_224": "data/downloads/deit_tiny_patch16_224-a1311bcf.pth",
    "deit_small_patch16_224": "data/downloads/deit_small_patch16_224-cd65a155.pth",
}


@dataclass
class ATMConfig:
    model_name: str = "deit_tiny_patch16_224"
    alpha: float = 1.0
    beta: float = 0.035
    theta_min: float = 0.88
    split_layer: int = 9
    use_atm: bool = True
    max_batches: int | None = None
    batch_size: int = 128
    workers: int = 8
    seed: int = 0


def _load_deit_checkpoint(model: nn.Module, model_name: str) -> None:
    path = Path(DEIT_WEIGHTS[model_name])
    if not path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint {path}. Run scripts/download.sh on a node with internet."
        )
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("model", checkpoint)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys for {model_name}: {unexpected[:8]}")
    allowed_missing = {"head_dist.weight", "head_dist.bias"}
    bad_missing = [k for k in missing if k not in allowed_missing]
    if bad_missing:
        raise RuntimeError(f"Missing checkpoint keys for {model_name}: {bad_missing[:8]}")


def _num_heads(attn: nn.Module) -> int:
    if hasattr(attn, "num_heads"):
        return int(attn.num_heads)
    raise AttributeError("Unsupported timm Attention module without num_heads")


def _attn_forward_with_keys(attn: nn.Module, x: torch.Tensor, sizes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, tokens, channels = x.shape
    heads = _num_heads(attn)
    qkv = attn.qkv(x).reshape(bsz, tokens, 3, heads, channels // heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    if hasattr(attn, "q_norm"):
        q = attn.q_norm(q)
    if hasattr(attn, "k_norm"):
        k = attn.k_norm(k)
    scale = getattr(attn, "scale", (channels // heads) ** -0.5)
    logits = (q @ k.transpose(-2, -1)) * scale
    logits = logits + sizes.clamp_min(1e-12).log().view(bsz, 1, 1, tokens)
    probs = logits.softmax(dim=-1)
    probs = attn.attn_drop(probs)
    out = (probs @ v).transpose(1, 2).reshape(bsz, tokens, channels)
    out = attn.proj(out)
    out = attn.proj_drop(out)
    # ATM follows prior token merging work and uses attention keys as matching metrics.
    key_metric = k.mean(dim=1)
    return out, key_metric


def _drop_path(block: nn.Module, x: torch.Tensor, idx: int) -> torch.Tensor:
    scale = getattr(block, f"ls{idx}", nn.Identity())
    drop = getattr(block, f"drop_path{idx}", getattr(block, "drop_path", nn.Identity()))
    return drop(scale(x))


def _merge_step(
    x: torch.Tensor,
    key_metric: torch.Tensor,
    sizes: torch.Tensor,
    layer_idx: int,
    cfg: ATMConfig,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    cls_x, img_x = x[:, :1], x[:, 1:]
    cls_s, img_s = sizes[:, :1], sizes[:, 1:]
    img_k = key_metric[:, 1:]
    bsz, img_tokens, channels = img_x.shape
    if img_tokens < 2:
        return x, sizes, {"theta": _theta(layer_idx, cfg), "merged": 0.0, "tokens_after": float(x.shape[1])}

    if layer_idx <= cfg.split_layer:
        src_indices = torch.arange(0, img_tokens, 2, device=x.device).expand(bsz, -1)
        dst_indices = torch.arange(1, img_tokens, 2, device=x.device).expand(bsz, -1)
    else:
        # The paper's size-distinctive split is per image because merge sizes
        # evolve differently across a batch under adaptive merging.
        order = torch.argsort(img_s, dim=1, stable=True)
        half = img_tokens // 2
        src_indices = order[:, :half]
        dst_indices = order[:, half:]

    src_count = int(src_indices.shape[1])
    dst_count = int(dst_indices.shape[1])
    if src_count == 0 or dst_count == 0:
        return x, sizes, {"theta": _theta(layer_idx, cfg), "merged": 0.0, "tokens_after": float(x.shape[1])}

    metric_dim = img_k.shape[-1]
    src_k = torch.gather(img_k, 1, src_indices.unsqueeze(-1).expand(-1, -1, metric_dim))
    dst_k = torch.gather(img_k, 1, dst_indices.unsqueeze(-1).expand(-1, -1, metric_dim))
    src_k = F.normalize(src_k, dim=-1)
    dst_k = F.normalize(dst_k, dim=-1)
    scores = src_k @ dst_k.transpose(-1, -2)
    best_scores, best_dst = scores.max(dim=-1)
    theta = _theta(layer_idx, cfg)
    r_float = (best_scores > theta).sum(dim=1).float().mean()
    merge_count = int(torch.floor(r_float).item())
    merge_count = max(0, min(merge_count, src_count, img_tokens - 1))
    if merge_count == 0:
        return x, sizes, {"theta": theta, "merged": 0.0, "tokens_after": float(x.shape[1])}

    rank = torch.argsort(best_scores, dim=1, descending=True)
    merge_src_pos = rank[:, :merge_count]
    merge_mask = torch.zeros(bsz, src_count, dtype=torch.bool, device=x.device)
    merge_mask.scatter_(1, merge_src_pos, True)

    out_rows: list[torch.Tensor] = []
    out_sizes: list[torch.Tensor] = []
    for b in range(bsz):
        row_x = img_x[b].clone()
        row_s = img_s[b].clone()
        src_idx = src_indices[b]
        dst_idx = dst_indices[b]
        src_global = src_idx[merge_src_pos[b]]
        dst_global = dst_idx[best_dst[b, merge_src_pos[b]]]
        for src_g, dst_g in zip(src_global.tolist(), dst_global.tolist()):
            total = row_s[dst_g] + row_s[src_g]
            row_x[dst_g] = (row_x[dst_g] * row_s[dst_g] + row_x[src_g] * row_s[src_g]) / total
            row_s[dst_g] = total
        keep_src = src_idx[~merge_mask[b]]
        keep = torch.cat([keep_src, dst_idx], dim=0)
        out_rows.append(row_x.index_select(0, keep))
        out_sizes.append(row_s.index_select(0, keep))

    merged_x = torch.stack(out_rows, dim=0)
    merged_s = torch.stack(out_sizes, dim=0)
    x = torch.cat([cls_x, merged_x], dim=1)
    sizes = torch.cat([cls_s, merged_s], dim=1)
    return x, sizes, {"theta": theta, "merged": float(merge_count), "tokens_after": float(x.shape[1])}


def _theta(layer_idx: int, cfg: ATMConfig) -> float:
    return max(cfg.alpha - (math.exp(cfg.beta * (layer_idx - 1)) - 1.0), cfg.theta_min)


class ATMDeiT(nn.Module):
    def __init__(self, cfg: ATMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = create_model(cfg.model_name, pretrained=False)
        _load_deit_checkpoint(self.model, cfg.model_name)
        self.merge_stats: list[dict[str, float]] = []

    def reset_stats(self) -> None:
        self.merge_stats = []

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        m = self.model
        x = m.patch_embed(x)
        if hasattr(m, "_pos_embed"):
            x = m._pos_embed(x)
        else:
            cls_token = m.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_token, x), dim=1)
            x = x + m.pos_embed
            x = m.pos_drop(x)
        if hasattr(m, "patch_drop"):
            x = m.patch_drop(x)
        if hasattr(m, "norm_pre"):
            x = m.norm_pre(x)

        sizes = x.new_ones(x.shape[0], x.shape[1])
        for zero_idx, block in enumerate(m.blocks):
            layer_idx = zero_idx + 1
            normed = block.norm1(x)
            attn_out, key_metric = _attn_forward_with_keys(block.attn, normed, sizes)
            x = x + _drop_path(block, attn_out, 1)

            if self.cfg.use_atm:
                if layer_idx == len(m.blocks):
                    x = x[:, :1]
                    sizes = sizes[:, :1]
                    self.merge_stats.append({"theta": _theta(layer_idx, self.cfg), "merged": 0.0, "tokens_after": 1.0})
                else:
                    x, sizes, stat = _merge_step(x, key_metric, sizes, layer_idx, self.cfg)
                    self.merge_stats.append(stat)

            x = x + _drop_path(block, block.mlp(block.norm2(x)), 2)

        x = m.norm(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        if hasattr(self.model, "forward_head"):
            return self.model.forward_head(features)
        return self.model.head(features[:, 0])


def estimate_gflops(model_name: str, avg_tokens_after: list[float], use_atm: bool) -> float:
    dims = {
        "deit_tiny_patch16_224": (192, 12, 224, 16),
        "deit_small_patch16_224": (384, 12, 224, 16),
    }
    channels, depth, image_size, patch = dims[model_name]
    patch_tokens = (image_size // patch) ** 2
    patch_flops = patch_tokens * (patch * patch * 3) * channels
    head_flops = channels * 1000
    n_before = float(patch_tokens + 1)
    total = patch_flops + head_flops
    for i in range(depth):
        n_after = avg_tokens_after[i] if use_atm and i < len(avg_tokens_after) else n_before
        total += 4 * n_before * channels * channels
        total += 2 * n_before * n_before * channels
        total += 8 * n_after * channels * channels
        n_before = n_after
    return total / 1e9


def _sample_subset(dataset: ImageFolder, max_samples: int | None) -> ImageFolder | Subset:
    if not max_samples or max_samples >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(0)
    indices = torch.randperm(len(dataset), generator=generator)[:max_samples].tolist()
    return Subset(dataset, indices)


@torch.no_grad()
def run_eval(cfg: ATMConfig, data_dir: Path, output_dir: Path, run_name: str) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ATMDeiT(cfg).to(device).eval()
    data_config = resolve_data_config({}, model=model.model)
    transform = create_transform(**data_config, is_training=False)
    dataset = ImageFolder(data_dir, transform=transform)
    max_samples = cfg.max_batches * cfg.batch_size if cfg.max_batches else None
    dataset_eval = _sample_subset(dataset, max_samples)
    loader = DataLoader(
        dataset_eval,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.workers,
        pin_memory=torch.cuda.is_available(),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / f"{run_name}_predictions.jsonl"
    total = 0
    top1_sum = 0.0
    top5_sum = 0.0
    token_sums = [0.0 for _ in range(len(model.model.blocks))]
    token_counts = [0 for _ in range(len(model.model.blocks))]
    start = time.time()
    with predictions_path.open("w") as f:
        for images, target in loader:
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            model.reset_stats()
            logits = model(images)
            acc1, acc5 = accuracy(logits, target, topk=(1, 5))
            batch = images.shape[0]
            total += batch
            top1_sum += acc1.item() * batch
            top5_sum += acc5.item() * batch
            pred = logits.argmax(dim=1).detach().cpu().tolist()
            labels = target.detach().cpu().tolist()
            for p, y in zip(pred, labels):
                f.write(json.dumps({"prediction": int(p), "label": int(y)}) + "\n")
            for i, stat in enumerate(model.merge_stats):
                token_sums[i] += stat["tokens_after"] * batch
                token_counts[i] += batch

    avg_tokens = [
        token_sums[i] / token_counts[i] if token_counts[i] else float(197)
        for i in range(len(model.model.blocks))
    ]
    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    gflops = estimate_gflops(cfg.model_name, avg_tokens, cfg.use_atm)
    summary = {
        "run_name": run_name,
        "model_name": cfg.model_name,
        "method": "atm" if cfg.use_atm else "baseline",
        "top1_accuracy": top1_sum / total,
        "top5_accuracy": top5_sum / total,
        "gflops": gflops,
        "params_m": params_m,
        "training_epochs": 0.0,
        "num_samples": total,
        "batch_size": cfg.batch_size,
        "avg_tokens_after": avg_tokens,
        "elapsed_seconds": time.time() - start,
        "config": asdict(cfg),
        "predictions": str(predictions_path),
    }
    with (output_dir / f"{run_name}_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DeiT baseline or Adaptive Token Merging evaluation.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/downloads/imagenet/val"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--run-name", default="atm_deit_tiny")
    parser.add_argument("--model", default="deit_tiny_patch16_224", choices=sorted(DEIT_WEIGHTS))
    parser.add_argument("--method", default="atm", choices=["atm", "baseline"])
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.035)
    parser.add_argument("--theta-min", type=float, default=0.88)
    parser.add_argument("--split-layer", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()

    if args.model == "deit_small_patch16_224" and args.method == "atm" and (
        args.alpha, args.beta, args.theta_min
    ) == (1.0, 0.035, 0.88):
        args.alpha, args.beta, args.theta_min = 0.99, 0.04, 0.88

    cfg = ATMConfig(
        model_name=args.model,
        alpha=args.alpha,
        beta=args.beta,
        theta_min=args.theta_min,
        split_layer=args.split_layer,
        use_atm=args.method == "atm",
        max_batches=args.max_batches,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    summary = run_eval(cfg, args.data_dir, args.output_dir, args.run_name)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
