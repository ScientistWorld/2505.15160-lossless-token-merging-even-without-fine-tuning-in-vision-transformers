"""Train-split worker: runs one method on the visible train images under a compute meter.

Started as a subprocess by eval/train/evaluate.py (a separate copy of the
hidden-test worker, so the train and test evaluators share no code; both
measure the same way). The worker never sees a label.

Modes (the task is a JSON file written by the parent):
  prepare       decode the train JPEGs (timm DeiT eval transform: resize 256
                bicubic, centre crop 224) into a uint8 array, in the parent's order.
  uncompressed  run the fixed pretrained DeiT as is (the evaluator's own reference).
  method        load the method's `build(model, task)` entry point, hand it the
                fixed pretrained DeiT for each experiment, and run what it returns
                on fixed 1024-image batches.

What the worker measures itself (nothing is taken from the method):
  * predictions: argmax of the logits the method's forward returns;
  * compute: every PyTorch op executed inside the forward goes through a
    dispatch-level meter that counts multiply-accumulates of matmul,
    convolution and attention kernels (the paper's GFLOPs convention) and the
    element count of every other op; ops that could hide matmul-like work
    without a known cost formula fail the run;
  * integrity: the checkpoint file hash, that the backbone weights are unchanged
    after the run, that the forward adds no learned parameters, and that its
    output depends on every part of the backbone it was given (each part is
    shuffled in turn on a copy and the predictions must change).
"""
from __future__ import annotations

import os

os.environ["TORCHDYNAMO_DISABLE"] = "1"  # compiled kernels would bypass the meter

import argparse
import copy
import hashlib
import importlib
import json
import math
import re
import sys
import time
import traceback
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
CHECKPOINTS = {
    "deit_tiny_patch16_224": (
        "deit_tiny_patch16_224-a1311bcf.pth",
        "a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97",
    ),
    "deit_small_patch16_224": (
        "deit_small_patch16_224-cd65a155.pth",
        "cd65a15597004d0ce19d7a9daef969903972db5b398e3a5febcd3c4df1d8f59f",
    ),
}
IMAGE_SIZE = 224
RESIZE = 256  # floor(224 / crop_pct 0.875), as in timm's DeiT eval transform
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
NUM_CLASSES = 1000
PROBE_SCALE = 4.0


# --------------------------------------------------------------------------- prepare
_TRANSFORM = None


def _transform():
    global _TRANSFORM
    if _TRANSFORM is None:
        from torchvision import transforms as T

        _TRANSFORM = T.Compose([
            T.Resize(RESIZE, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(IMAGE_SIZE),
        ])
    return _TRANSFORM


def _decode(path: str):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        arr = np.asarray(_transform()(im.convert("RGB")), dtype=np.uint8)
    if arr.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"unexpected decoded shape {arr.shape} for {path}")
    return arr


def cmd_prepare(task: dict) -> None:
    import numpy as np

    paths = task["paths"]
    out = task["out"]
    tmp = out + ".partial.npy"
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                    shape=(len(paths), IMAGE_SIZE, IMAGE_SIZE, 3))
    workers = len(os.sched_getaffinity(0))
    start = time.time()
    if workers > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(workers) as pool:
            for i, a in enumerate(pool.imap(_decode, paths, chunksize=32)):
                arr[i] = a
    else:
        for i, p in enumerate(paths):
            arr[i] = _decode(p)
    arr.flush()
    del arr
    os.replace(tmp, out)
    print(f"[runner] decoded {len(paths)} images with {workers} worker(s) in {time.time() - start:.0f}s", flush=True)


# --------------------------------------------------------------------------- meter
def _prod(xs) -> int:
    out = 1
    for x in xs:
        out *= int(x)
    return out


def _mm(a, b) -> int:
    return int(a.shape[0]) * int(a.shape[1]) * int(b.shape[-1])


def _bmm(a, b) -> int:
    return int(a.shape[0]) * int(a.shape[1]) * int(a.shape[2]) * int(b.shape[-1])


def _conv(args, out, transposed: bool) -> int:
    x, w = args[0], args[1]
    o = out[0] if isinstance(out, (tuple, list)) else out
    per = int(w.shape[1]) * _prod(w.shape[2:])
    return (x.numel() if transposed else o.numel()) * per


def _sdpa_bhle(args) -> int:  # q [.., L, E], k [.., S, E], v [.., S, Ev]
    q, k, v = args[0], args[1], args[2]
    s = int(k.shape[-2])
    return q.numel() * s + (q.numel() // int(q.shape[-1])) * s * int(v.shape[-1])


def _sdpa_blhe(args) -> int:  # q [B, L, H, E], k [B, S, H, E], v [B, S, H, Ev]
    q, k, v = args[0], args[1], args[2]
    s = int(k.shape[1])
    return q.numel() * s + (q.numel() // int(q.shape[-1])) * s * int(v.shape[-1])


def _matmul(args) -> int:
    a, b = args[0], args[1]
    if a.dim() == 1 and b.dim() == 1:
        return int(a.shape[0])
    m = int(a.shape[-2]) if a.dim() > 1 else 1
    k = int(a.shape[-1])
    n = int(b.shape[-1]) if b.dim() > 1 else 1
    batch_a = list(a.shape[:-2]) if a.dim() > 2 else []
    batch_b = list(b.shape[:-2]) if b.dim() > 2 else []
    width = max(len(batch_a), len(batch_b))
    batch_a = [1] * (width - len(batch_a)) + batch_a
    batch_b = [1] * (width - len(batch_b)) + batch_b
    return _prod(max(x, y) for x, y in zip(batch_a, batch_b)) * m * k * n


_MAC_FORMULAS = {
    "mm": lambda a, k, o: _mm(a[0], a[1]),
    "addmm": lambda a, k, o: _mm(a[1], a[2]),
    "_addmm_activation": lambda a, k, o: _mm(a[1], a[2]),
    "_int_mm": lambda a, k, o: _mm(a[0], a[1]),
    "_scaled_mm": lambda a, k, o: _mm(a[0], a[1]),
    "bmm": lambda a, k, o: _bmm(a[0], a[1]),
    "baddbmm": lambda a, k, o: _bmm(a[1], a[2]),
    "addbmm": lambda a, k, o: _bmm(a[1], a[2]),
    "mv": lambda a, k, o: int(a[0].shape[0]) * int(a[0].shape[1]),
    "addmv": lambda a, k, o: int(a[1].shape[0]) * int(a[1].shape[1]),
    "dot": lambda a, k, o: int(a[0].numel()),
    "vdot": lambda a, k, o: int(a[0].numel()),
    "addr": lambda a, k, o: int(a[1].numel()) * int(a[2].numel()),
    "linear": lambda a, k, o: int(a[0].numel()) * int(a[1].shape[0]),
    "matmul": lambda a, k, o: _matmul(a),
    "convolution": lambda a, k, o: _conv(a, o, bool(a[6]) if len(a) > 6 else False),
    "_convolution": lambda a, k, o: _conv(a, o, bool(a[6]) if len(a) > 6 else False),
    "convolution_overrideable": lambda a, k, o: _conv(a, o, bool(a[6]) if len(a) > 6 else False),
    "cudnn_convolution": lambda a, k, o: _conv(a, o, False),
    "cudnn_convolution_transpose": lambda a, k, o: _conv(a, o, True),
    "mkldnn_convolution": lambda a, k, o: _conv(a, o, False),
    "_conv_depthwise2d": lambda a, k, o: _conv(a, o, False),
    "_scaled_dot_product_efficient_attention": lambda a, k, o: _sdpa_bhle(a),
    "_scaled_dot_product_flash_attention": lambda a, k, o: _sdpa_bhle(a),
    "_scaled_dot_product_cudnn_attention": lambda a, k, o: _sdpa_bhle(a),
    "_scaled_dot_product_flash_attention_for_cpu": lambda a, k, o: _sdpa_bhle(a),
    "_scaled_dot_product_fused_attention_overrideable": lambda a, k, o: _sdpa_bhle(a),
    "_flash_attention_forward": lambda a, k, o: _sdpa_blhe(a),
    "_efficient_attention_forward": lambda a, k, o: _sdpa_blhe(a),
    "_cdist_forward": lambda a, k, o: int(a[0].numel()) * int(a[1].shape[-2]),
    "_euclidean_dist": lambda a, k, o: int(a[0].numel()) * int(a[1].shape[-2]),
}
# Ops whose names suggest matmul-like work: without a formula above they fail the run.
_HEAVY = re.compile(r"(mm|conv|attention|matmul|einsum|linear|dot|bilinear|cdist|pdist|euclid|fft|rnn|lstm|gru|"
                    r"tensordot|cudnn|mkldnn|fbgemm|quantized|miopen|_weight_int)")
_HEAVY_OK = re.compile(r"(batch_norm|upsample|grid_sampler|is_acceptable|window|cumm)")


def make_meter():
    from torch.utils._python_dispatch import TorchDispatchMode

    class ComputeMeter(TorchDispatchMode):
        """Counts multiply-accumulates of every op dispatched inside `with meter:`."""

        def __init__(self) -> None:
            super().__init__()
            self.macs = 0
            self.elementwise = 0
            self.unaccounted: set[str] = set()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            try:
                self._account(func, args, kwargs, out)
            except Exception as exc:  # an op we cannot cost must not pass silently
                self.unaccounted.add(f"{func}: accounting error {exc!r}")
            return out

        def _account(self, func, args, kwargs, out) -> None:
            name = func._schema.name.split("::")[-1]
            base = name[:-1] if name.endswith("_") else name
            formula = _MAC_FORMULAS.get(base)
            if formula is not None:
                self.macs += int(formula(args, kwargs, out))
                return
            if _HEAVY.search(base) and not _HEAVY_OK.search(base):
                self.unaccounted.add(str(func))
                return
            rets = func._schema.returns
            if rets and all(r.alias_info is not None and not r.alias_info.is_write for r in rets):
                return  # pure view: no arithmetic
            outs = out if isinstance(out, (tuple, list)) else (out,)
            for o in outs:
                if hasattr(o, "numel") and hasattr(o, "shape"):
                    self.elementwise += int(o.numel())

    return ComputeMeter()


# --------------------------------------------------------------------------- backbone
_STATES: dict[str, dict] = {}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_checkpoint(model_name: str) -> None:
    """Verify the fixed checkpoint and keep its weights in memory (before any method code runs)."""
    import torch

    if model_name in _STATES:
        return
    fname, digest = CHECKPOINTS[model_name]
    path = WORKSPACE / "data" / "downloads" / fname
    actual = _file_sha256(path)
    if actual != digest:
        raise RuntimeError(f"checkpoint {path} has sha256 {actual}, expected the fixed {digest}")
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    _STATES[model_name] = {k: v.clone() for k, v in state.items()}


def new_backbone(model_name: str, device):
    import timm

    model = timm.create_model(model_name, pretrained=False)
    missing, unexpected = model.load_state_dict(_STATES[model_name], strict=False)
    bad = [k for k in missing if not k.startswith("head_dist")]
    if unexpected or bad:
        raise RuntimeError(f"checkpoint mismatch: missing {bad[:5]}, unexpected {list(unexpected)[:5]}")
    for blk in model.blocks:
        if hasattr(blk.attn, "fused_attn"):
            blk.attn.fused_attn = False
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def param_digest(model) -> str:
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def probe_groups(model) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {"embed": []}
    for i in range(len(model.blocks)):
        groups[f"block_{i}"] = []
    groups["head"] = []
    for name, _ in model.named_parameters():
        if name.startswith("blocks."):
            groups[f"block_{int(name.split('.')[1])}"].append(name)
        elif name.startswith(("patch_embed.", "cls_token", "pos_embed", "reg_token", "dist_token")):
            groups["embed"].append(name)
        else:
            groups["head"].append(name)
    return {k: v for k, v in groups.items() if v}


def perturbed_copy(model, names: list[str], seed: int):
    import torch

    probe = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    params = dict(probe.named_parameters())
    with torch.no_grad():
        for n in names:
            p = params[n]
            flat = p.detach().reshape(-1)
            perm = torch.randperm(flat.numel(), generator=gen).to(flat.device)
            p.copy_((flat[perm] * PROBE_SCALE).reshape(p.shape))
    return probe


# --------------------------------------------------------------------------- run
def _setup_torch():
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return torch


def _load_images(path: str, device):
    import numpy as np
    import torch

    mm = np.load(path, mmap_mode="r")
    out = torch.empty(tuple(mm.shape), dtype=torch.uint8, device=device)
    step = 2048
    for s in range(0, mm.shape[0], step):
        out[s:s + step] = torch.from_numpy(np.ascontiguousarray(mm[s:s + step])).to(device)
    return out


def _batch(images, s: int, e: int, mean, std):
    x = images[s:e].permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    return x.sub_(mean).div_(std)


def _import_entry(entry: str):
    if not isinstance(entry, str) or ":" not in entry:
        raise ValueError(f"spec 'entry' must be 'module:function', got {entry!r}")
    module, _, attr = entry.partition(":")
    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))
    fn = getattr(importlib.import_module(module), attr)
    if not callable(fn):
        raise TypeError(f"{entry} is not callable")
    return fn


def _tail(text: str, n: int = 2000) -> str:
    return text if len(text) <= n else "..." + text[-n:]


def run_experiment(torch, build, task_info: dict, images, mean, std, batch_size: int,
                   probe_seed: int, device) -> dict:
    t0 = time.time()
    model = new_backbone(task_info["model_name"], device)
    before = param_digest(model)
    backbone_ptrs = {p.data_ptr() for p in model.parameters()}
    n_backbone = sum(p.numel() for p in model.parameters())
    task = {k: v for k, v in task_info.items() if k != "name"}
    task["experiment"] = task_info["name"]
    res = {"status": "failed", "reason": None, "n_images": int(images.shape[0]),
           "backbone_params": int(n_backbone)}

    torch.manual_seed(0)
    fwd = build(model, copy.deepcopy(task)) if build is not None else model
    if not callable(fwd):
        res["reason"] = "build() did not return a callable"
        return res
    extra = 0
    if isinstance(fwd, torch.nn.Module):
        seen: set[int] = set()
        for p in fwd.parameters():
            ptr = p.data_ptr()
            if ptr in backbone_ptrs or ptr in seen:
                continue
            seen.add(ptr)
            extra += p.numel()
    res["extra_params"] = int(extra)

    meter = make_meter()
    n = int(images.shape[0])
    preds = torch.empty(n, dtype=torch.long)
    first_batch = None
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        x = _batch(images, s, e, mean, std)
        if first_batch is None:
            first_batch = x.clone()
        with torch.no_grad(), meter:
            logits = fwd(x)
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (e - s, NUM_CLASSES):
            shape = tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits).__name__
            res["reason"] = f"forward returned {shape} for a batch of {e - s} images; expected ({e - s}, {NUM_CLASSES})"
            return res
        if not logits.is_floating_point() or not bool(torch.isfinite(logits).all()):
            res["reason"] = f"forward returned non-finite or non-float logits in batch starting at {s}"
            return res
        preds[s:e] = logits.argmax(dim=1).cpu()
    res["macs"] = int(meter.macs)
    res["elementwise"] = int(meter.elementwise)
    res["unaccounted"] = sorted(meter.unaccounted)[:20]
    res["backbone_unchanged"] = param_digest(model) == before
    res["preds"] = preds.tolist()

    if build is not None:
        probes = {}
        ref = preds[: first_batch.shape[0]]
        for gi, (group, names) in enumerate(probe_groups(model).items()):
            probe_model = None
            try:
                probe_model = perturbed_copy(model, names, probe_seed + gi)
                torch.manual_seed(0)
                probe_fwd = build(probe_model, copy.deepcopy(task))
                with torch.no_grad():
                    plog = probe_fwd(first_batch.clone())
                agree = float((plog.argmax(dim=1).cpu() == ref).float().mean())
            except Exception as exc:  # a forward that refuses a perturbed backbone is not checkable
                agree = 1.0
                probes[f"{group}_error"] = _tail(repr(exc), 300)
            probes[group] = agree
            del probe_model
        res["probes"] = probes
    res["seconds"] = time.time() - t0  # diagnostic only, never scored
    res["status"] = "ok"
    return res


def cmd_run(task: dict) -> None:
    torch = _setup_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(task["out"])
    result = {"method": task.get("method"), "mode": task["mode"], "fatal": None, "experiments": {}}

    def flush() -> None:
        tmp = out_path.with_suffix(".partial")
        tmp.write_text(json.dumps(result))
        os.replace(tmp, out_path)

    for exp in task["experiments"]:
        cache_checkpoint(exp["model_name"])
    images = _load_images(task["images"], device)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    build = None
    if task["mode"] == "method":
        try:
            build = _import_entry(task["spec"].get("entry"))
        except Exception:
            result["fatal"] = "could not load the method entry point:\n" + _tail(traceback.format_exc())
            flush()
            return
    flush()
    for exp in task["experiments"]:
        info = dict(exp)
        if task["mode"] == "method":
            info["config"] = (task["spec"].get("experiments") or {}).get(exp["name"])
        try:
            res = run_experiment(torch, build, info, images, mean, std, int(task["batch_size"]),
                                 int(task.get("probe_seed", 0)), device)
        except Exception:
            res = {"status": "failed", "reason": _tail(traceback.format_exc())}
        result["experiments"][exp["name"]] = res
        flush()
        g = res.get("macs", 0) / max(1, res.get("n_images", 1)) / 1e9
        print(f"[runner] {task.get('method')} {exp['name']}: {res['status']} "
              f"gflops={g:.4f} reason={(res.get('reason') or '')[:200]!r}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="train-split worker (started by eval/train/evaluate.py)")
    parser.add_argument("task", type=Path)
    args = parser.parse_args()
    task = json.loads(args.task.read_text())
    if task["mode"] == "prepare":
        cmd_prepare(task)
    else:
        cmd_run(task)


if __name__ == "__main__":
    main()
