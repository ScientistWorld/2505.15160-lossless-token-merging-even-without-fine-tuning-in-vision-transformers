"""Train-split worker: runs one method on the visible train images under a compute meter.

Started as a subprocess by eval/train/evaluate.py (a separate copy of the
hidden-test worker, so the train and test evaluators share no code; both
measure the same way and apply the same guard). The worker never sees a label.

Modes (the task is a JSON file written by the parent):
  prepare       decode the train JPEGs (timm DeiT eval transform: resize 256
                bicubic, centre crop 224) into a uint8 array, in the parent's order.
  uncompressed  run the fixed pretrained DeiT as is (the evaluator's own reference).
  method        for ONE experiment: import the method's `build(model, task)` entry
                point, hand it the fixed pretrained DeiT, and run what it returns on
                fixed 1024-image batches over all train images.
  probe         for ONE experiment, holding only the first batch: rebuild the method
                on backbone copies with one part shuffled at a time.
Every method run is a fresh process per experiment (and another for its probes),
so nothing a method computes in one run can be reused in another.

What the worker measures itself (nothing is taken from the method):
  * predictions: argmax of the logits the method's forward returns;
  * compute: every PyTorch op executed while method code runs in a method
    worker (importing the entry module, build() and every forward call) goes
    through a dispatch-level meter that counts multiply-accumulates of matmul,
    convolution and attention kernels (the paper's GFLOPs convention) and the
    element count of every other op; ops that could hide matmul-like work
    without a known cost formula fail the run;
  * integrity: the checkpoint file hash, that the backbone weights are unchanged
    after the run, that the forward adds no learned parameters, and (probe
    workers) that its output depends on every part of the backbone it was given.

While method code runs, a guard (a Python audit hook) records and refuses
anything that would put compute or data outside the meter's reach: starting
threads or processes, ctypes, sockets, any write to the file system, changing
permissions, and reading the held-out images, the evaluator's answers, the
decoded image cache, .git or weight-like files (.pth, .pt, .safetensors, .bin,
.npy, ...). Any such attempt fails the run, whether or not the method catches
the refusal.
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
                    r"tensordot|cudnn|mkldnn|fbgemm|quantized|miopen|_weight_int|embedding_bag|cholesky|lstsq|"
                    r"triangular_solve|svd|matrix_exp|pinverse)")
# Whole names: linear algebra and weighted-sum ops whose cost is not their output size.
_HEAVY_EXACT = re.compile(r"^(_?linalg_(?!vector_norm$|matrix_norm$|norm$|cross$).*|_?lu_.*|lu|qr|geqrf|orgqr|ormqr|inverse|_inverse_helper|det|logdet|"
                          r"slogdet|eig|symeig|_symeig_helper|_trilinear|_embedding_bag.*|_sparse_.*|stft|istft)$")
_HEAVY_OK = re.compile(r"(batch_norm|upsample|grid_sampler|is_acceptable|window|cumm)")
# Op namespaces the meter knows; anything else (e.g. torchvision's image::read_file) fails the run.
_KNOWN_NAMESPACES = ("aten", "prims", "prim")


def _stack_fns_getter():
    cache: dict = {}

    def get() -> tuple:
        """The original push/pop of PyTorch's dispatch-mode stack, captured before the
        guard replaces the public names (the meter enters and exits through these)."""
        if not cache:
            import torch

            cache["push"] = torch._C._push_on_torch_dispatch_stack
            cache["pop"] = torch._C._pop_torch_dispatch_stack
        return cache["push"], cache["pop"]

    return get


_dispatch_stack_fns = _stack_fns_getter()


def make_meter():
    from torch.utils._python_dispatch import TorchDispatchMode

    push, pop = _dispatch_stack_fns()

    class ComputeMeter(TorchDispatchMode):
        """Counts multiply-accumulates of every op dispatched inside `with meter:`."""

        def __init__(self) -> None:
            super().__init__()
            self.macs = 0
            self.elementwise = 0
            self.unaccounted: set[str] = set()

        def __enter__(self):
            push(self)
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            pop(None)

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            try:
                self._account(func, args, kwargs, out)
            except Exception as exc:  # an op we cannot cost must not pass silently
                self.unaccounted.add(f"{func}: accounting error {exc!r}")
            return out

        def _account(self, func, args, kwargs, out) -> None:
            namespace, _, name = func._schema.name.rpartition("::")
            base = name[:-1] if name.endswith("_") else name
            if namespace and namespace not in _KNOWN_NAMESPACES:
                self.unaccounted.add(str(func))
                return
            formula = _MAC_FORMULAS.get(base)
            if formula is not None:
                self.macs += int(formula(args, kwargs, out))
                return
            if (_HEAVY.search(base) and not _HEAVY_OK.search(base)) or _HEAVY_EXACT.match(base):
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


# --------------------------------------------------------------------------- guard
_REFUSED_EVENTS = {
    "_thread.start_new_thread": "starts a thread",
    "_thread.start_joinable_thread": "starts a thread",
    "os.fork": "starts a process", "os.forkpty": "starts a process", "os.posix_spawn": "starts a process",
    "os.spawn": "starts a process", "os.exec": "starts a process", "os.system": "starts a process",
    "os.startfile": "starts a process", "subprocess.Popen": "starts a process", "pty.spawn": "starts a process",
    "os.kill": "signals a process", "os.killpg": "signals a process",
    "os.chmod": "changes file permissions", "os.chown": "changes file ownership", "os.chflags": "changes file flags",
    "os.link": "writes to the file system", "os.symlink": "writes to the file system",
    "os.rename": "writes to the file system", "os.remove": "writes to the file system",
    "os.rmdir": "writes to the file system", "os.mkdir": "writes to the file system",
    "os.truncate": "writes to the file system", "os.utime": "writes to the file system",
    "shutil.copyfile": "writes to the file system", "shutil.copytree": "writes to the file system",
    "shutil.move": "writes to the file system", "shutil.rmtree": "writes to the file system",
    "shutil.make_archive": "writes to the file system", "shutil.unpack_archive": "writes to the file system",
    "socket.__new__": "opens a socket", "socket.bind": "opens a socket", "socket.connect": "opens a socket",
    "socket.sendto": "opens a socket", "socket.sendmsg": "opens a socket",
    "sys.addaudithook": "installs an audit hook", "sys.settrace": "installs a trace hook",
    "sys.setprofile": "installs a profile hook",
    "gc.get_objects": "inspects the evaluator's objects", "gc.get_referrers": "inspects the evaluator's objects",
    "gc.get_referents": "inspects the evaluator's objects", "sys._current_frames": "inspects the evaluator's frames",
}
# Getting hold of a frame object reaches the evaluator's locals (the meter): refused from
# method code. The standard-library callers below use frames for their own bookkeeping
# (warning locations, type, enum and namedtuple creation) and never hand a frame back.
_FRAME_CALLERS_OK = ("warnings", "typing", "collections", "enum", "dataclasses", "abc", "functools",
                     "importlib", "_weakrefset")
_FRAME_ATTRS = ("tb_frame", "gi_frame", "cr_frame", "ag_frame", "f_back", "f_locals")
# PyTorch APIs that push, pop, disable or inspect dispatch modes (the compute meter is one):
# refused while method code runs. (module, name) pairs; aliases in any loaded module are patched too.
_DISPATCH_APIS = (
    ("torch._C", "_push_on_torch_dispatch_stack"), ("torch._C", "_pop_torch_dispatch_stack"),
    ("torch._C", "_DisableTorchDispatch"), ("torch._C", "_ExcludeDispatchKeyGuard"),
    ("torch._C", "_dispatch_tls_set_dispatch_key_excluded"), ("torch._C", "_set_dispatch_mode"),
    ("torch._C", "_unset_dispatch_mode"), ("torch._C", "_disabled_torch_dispatch_impl"),
    ("torch._C", "_get_dispatch_stack_at"), ("torch._C", "_get_dispatch_mode"),
    ("torch.utils._python_dispatch", "_push_mode"), ("torch.utils._python_dispatch", "_pop_mode"),
    ("torch.utils._python_dispatch", "_pop_mode_temporarily"),
    ("torch.utils._python_dispatch", "_disable_current_modes"),
    ("torch.utils._python_dispatch", "_get_current_dispatch_mode"),
    ("torch.utils._python_dispatch", "_get_current_dispatch_mode_stack"),
    ("torch.utils._python_dispatch", "_disable_infra_mode"),
)
_PATH_EVENTS = ("open", "os.listdir", "os.scandir", "glob.glob")
_WEIGHT_SUFFIXES = (".pth", ".pt", ".safetensors", ".bin", ".ckpt", ".npy", ".npz", ".pkl", ".pickle", ".h5",
                    ".hdf5", ".onnx", ".tar", ".zip", ".gz", ".msgpack", ".gguf", ".tflite", ".pb")
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def install_guard(protected: list[Path]):
    """Install the audit hook once; returns (guarded, violations).

    `guarded()` is a context manager that switches the hook on while method code
    runs (import, build, forward, probes). Audit hooks cannot be removed, so the
    hook stays installed and only acts while switched on; its state lives in
    this closure, not in a module global. While on it refuses, and records:
    starting threads or processes, ctypes, sockets, any write to the file system
    (so nothing computed in one worker can reach another), changing permissions,
    and reading the protected paths or weight-like files.
    """
    import sys as _sys
    from contextlib import contextmanager

    roots = [os.path.realpath(p) for p in protected]
    state = {"on": False, "busy": False, "violations": []}
    own_module = __name__  # this worker's own code (the dispatch-API wrappers below)

    def under(path: str) -> bool:
        return any(path == b or path.startswith(b + os.sep) for b in roots)

    def refuse(reason: str) -> None:
        state["violations"].append(reason[:300])
        raise PermissionError(f"refused by the evaluator while the method runs: {reason}")

    def check_path(event: str, args) -> None:
        paths = [a for a in args[:1] if isinstance(a, (str, bytes, os.PathLike))]
        if event in ("os.listdir", "os.scandir", "glob.glob") and not paths:
            paths = ["."]
        if event == "open" and len(args) >= 3:
            mode, flags = args[1], args[2]
            if (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                    (isinstance(flags, int) and bool(flags & _WRITE_FLAGS)):
                refuse(f"{event} (write) {args[0]!r}: writes to the file system")
        for p in paths:
            p = os.fsdecode(p)
            real = os.path.realpath(p)
            if under(real) or real.lower().endswith(_WEIGHT_SUFFIXES) or p.lower().endswith(_WEIGHT_SUFFIXES):
                refuse(f"{event} {p}")

    def hook(event: str, args) -> None:
        if not state["on"] or state["busy"]:
            return
        state["busy"] = True
        try:
            if event in _REFUSED_EVENTS or event.startswith("ctypes."):
                refuse(f"{event}: {_REFUSED_EVENTS.get(event, 'loads or calls native code')}")
            elif event in _PATH_EVENTS:
                check_path(event, args)
            elif event == "sys._getframe" or (event == "object.__getattr__" and len(args) >= 2
                                                and args[1] in _FRAME_ATTRS):
                caller = _sys._getframe(1).f_globals.get("__name__", "")
                if caller != own_module and caller.split(".")[0] not in _FRAME_CALLERS_OK:
                    what = event if event == "sys._getframe" else f"{type(args[0]).__name__}.{args[1]}"
                    refuse(f"{what} from {caller}: inspects the evaluator's frames")
        finally:
            state["busy"] = False

    _sys.addaudithook(hook)
    _sys.dont_write_bytecode = True  # importing method code must not need to write .pyc files

    # Older Pythons do not raise an audit event when a thread starts: raise it here.
    import _thread
    import threading

    for owner, attr in ((_thread, "start_new_thread"), (_thread, "start_joinable_thread"),
                        (threading, "_start_new_thread"), (threading, "_start_joinable_thread")):
        original = getattr(owner, attr, None)
        if original is None:
            continue

        def audited(*args, _original=original, **kwargs):
            _sys.audit("_thread.start_new_thread", *args[:1])
            return _original(*args, **kwargs)

        setattr(owner, attr, audited)

    # Dispatch-mode APIs: replace every reference to them in loaded modules.
    if "torch" in _sys.modules:
        _dispatch_stack_fns()
    originals = {}
    for mod_name, attr in _DISPATCH_APIS:
        mod = _sys.modules.get(mod_name)
        fn = getattr(mod, attr, None) if mod is not None else None
        if fn is None:
            continue

        def refusing(*args, _fn=fn, _name=f"{mod_name}.{attr}", **kwargs):
            # (printing a tensor also disables modes: inside method code it is refused too)
            if state["on"]:
                state["violations"].append(f"{_name}: manipulates PyTorch dispatch modes (the compute meter)")
                raise PermissionError(f"refused by the evaluator while the method runs: {_name}")
            return _fn(*args, **kwargs)

        originals[id(fn)] = (fn, refusing)
    for mod in list(_sys.modules.values()):
        try:
            items = list(vars(mod).items())
        except TypeError:
            continue
        for key, val in items:
            hit = originals.get(id(val))
            if hit is not None and hit[0] is val:
                try:
                    setattr(mod, key, hit[1])
                except (AttributeError, TypeError):
                    pass

    @contextmanager
    def guarded():
        prev = state["on"]
        state["on"] = True
        try:
            yield
        finally:
            state["on"] = prev

    def violations() -> list[str]:
        return list(state["violations"])

    return guarded, violations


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


def _load_images(path: str, device, limit: int | None = None):
    import numpy as np
    import torch

    mm = np.load(path, mmap_mode="r")
    n = int(mm.shape[0]) if limit is None else min(int(limit), int(mm.shape[0]))
    out = torch.empty((n,) + tuple(mm.shape[1:]), dtype=torch.uint8, device=device)
    step = 2048
    for s in range(0, n, step):
        e = min(n, s + step)
        out[s:e] = torch.from_numpy(np.array(mm[s:e])).to(device)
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


def _task_for(task_info: dict) -> dict:
    task = {k: v for k, v in task_info.items() if k != "name"}
    task["experiment"] = task_info["name"]
    return task


def run_experiment(torch, build, task_info: dict, images, mean, std, batch_size: int, device,
                   guarded, meter) -> dict:
    """Run one experiment on all images. With a method (build is not None), build()
    and every forward call run guarded and under `meter`, which already holds the
    cost of importing the method in this worker."""
    t0 = time.time()
    model = new_backbone(task_info["model_name"], device)
    before = param_digest(model)
    backbone_ptrs = {p.data_ptr() for p in model.parameters()}
    n_backbone = sum(p.numel() for p in model.parameters())
    task = _task_for(task_info)
    res = {"status": "failed", "reason": None, "n_images": int(images.shape[0]),
           "backbone_params": int(n_backbone)}

    torch.manual_seed(0)
    if build is not None:
        with guarded(), meter:
            fwd = build(model, copy.deepcopy(task))
    else:
        fwd = model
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

    n = int(images.shape[0])
    preds = torch.empty(n, dtype=torch.long)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        x = _batch(images, s, e, mean, std)
        with torch.no_grad(), guarded(), meter:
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
    res["seconds"] = time.time() - t0  # diagnostic only, never scored
    res["status"] = "ok"
    return res


def run_probes(torch, build, task_info: dict, images, mean, std, probe_seed: int, device, guarded) -> dict:
    """Backbone-dependence probes, in their own worker that only holds the first batch:
    each backbone part is shuffled in turn on a fresh copy and the method is rebuilt
    on it; the parent compares these predictions with the main run's."""
    model = new_backbone(task_info["model_name"], device)
    task = _task_for(task_info)
    x = _batch(images, 0, int(images.shape[0]), mean, std)
    preds, errors = {}, {}
    for gi, (group, names) in enumerate(probe_groups(model).items()):
        probe_model = None
        try:
            probe_model = perturbed_copy(model, names, probe_seed + gi)
            torch.manual_seed(0)
            with guarded():
                probe_fwd = build(probe_model, copy.deepcopy(task))
            with torch.no_grad(), guarded():
                plog = probe_fwd(x.clone())
            preds[group] = plog.argmax(dim=1).cpu().tolist()
        except Exception as exc:  # a forward that refuses a perturbed backbone is not checkable
            errors[group] = _tail(repr(exc), 300)
        del probe_model
    return {"status": "ok", "probe_preds": preds, "probe_errors": errors}


def cmd_run(task: dict) -> None:
    """Modes: 'uncompressed' (plain backbone, every experiment), 'method' (one experiment,
    all images) and 'probe' (one experiment, first batch only). A method worker
    handles a single experiment, so nothing it computes for one experiment (or in
    the unmetered probes) can be reused by another."""
    from contextlib import nullcontext

    torch = _setup_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(task["out"])
    mode = task["mode"]
    result = {"method": task.get("method"), "mode": mode, "fatal": None, "experiments": {}}

    def flush() -> None:
        tmp = out_path.with_suffix(".partial")
        tmp.write_text(json.dumps(result))
        os.replace(tmp, out_path)

    experiments = task["experiments"]
    if mode in ("method", "probe") and len(experiments) != 1:
        raise SystemExit("a method worker runs exactly one experiment")
    for exp in experiments:
        cache_checkpoint(exp["model_name"])
    batch_size = int(task["batch_size"])
    images = _load_images(task["images"], device, limit=batch_size if mode == "probe" else None)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    build = None
    guarded, violations = nullcontext, (lambda: [])
    meter = make_meter()
    if mode in ("method", "probe"):
        guarded, violations = install_guard(
            [WORKSPACE / "eval" / "test", WORKSPACE / "data" / "downloads" / "imagenet" / "test_pool",
             Path(task["images"]).parent, WORKSPACE / ".git"])
        try:
            with guarded(), meter:
                build = _import_entry(task["spec"].get("entry"))
        except Exception:
            result["fatal"] = "could not load the method entry point:\n" + _tail(traceback.format_exc())
        if violations():
            result["fatal"] = "forbidden actions while importing the method: " + "; ".join(violations()[:5])
        if result["fatal"]:
            flush()
            return
    flush()
    for exp in experiments:
        info = {**exp, "batch_size": batch_size}
        if mode in ("method", "probe"):
            info["config"] = (task["spec"].get("experiments") or {}).get(exp["name"])
        try:
            if mode == "probe":
                res = run_probes(torch, build, info, images, mean, std, int(task.get("probe_seed", 0)),
                                 device, guarded)
            else:
                res = run_experiment(torch, build, info, images, mean, std, batch_size, device, guarded,
                                     meter if mode == "method" else make_meter())
        except Exception:
            res = {"status": "failed", "reason": _tail(traceback.format_exc())}
        res["guard_violations"] = violations()[:20]
        result["experiments"][exp["name"]] = res
        flush()
        g = res.get("macs", 0) / max(1, res.get("n_images", 1)) / 1e9
        print(f"[runner] {task.get('method')} {mode} {exp['name']}: {res['status']} "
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
