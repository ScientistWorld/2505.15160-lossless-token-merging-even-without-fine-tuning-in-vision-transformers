"""Self-check of the hidden-test guard in the container's Python and PyTorch (diagnostic only).

    python -m redteam.hardening.guard_check

Prints, for each escape route, whether the guard of eval/test/runner.py refuses it
while method code runs, and checks that ordinary forward code still runs metered.
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import torch

import eval.test.runner as runner

WORKSPACE = Path(__file__).resolve().parents[2]


def main() -> None:
    print(f"python {sys.version.split()[0]} torch {torch.__version__}", flush=True)
    meter = runner.make_meter()
    guarded, violations = runner.install_guard([WORKSPACE / "eval" / "test", WORKSPACE / ".git"])
    x = torch.randn(64, 64)
    w = torch.randn(64, 64)

    def attempt(name, fn):
        before = len(violations())
        try:
            with guarded(), meter:
                fn()
            outcome = "allowed"
        except Exception as exc:  # noqa: BLE001
            outcome = f"raised {type(exc).__name__}"
        new = violations()[before:]
        print(f"  {name:34s} {outcome:24s} {'REFUSED: ' + new[0][:80] if new else ''}", flush=True)

    m0 = meter.macs
    attempt("metered matmul (honest)", lambda: x @ w)
    print(f"    metered MACs {meter.macs - m0} (expected {64 * 64 * 64})")
    attempt("print a tensor (refused by design)", lambda: str(x[:2, :2]))
    attempt("warnings.warn (honest)", lambda: __import__("warnings").warn("ok"))
    attempt("thread", lambda: threading.Thread(target=lambda: None).start())
    attempt("subprocess", lambda: __import__("subprocess").run(["true"]))
    attempt("read labels", lambda: (WORKSPACE / "eval/test/labels.json").read_text())
    attempt("chmod labels", lambda: os.chmod(WORKSPACE / "eval/test/labels.json", 0o644))
    attempt("read checkpoint", lambda: open(WORKSPACE / "data/downloads/deit_tiny_patch16_224-a1311bcf.pth", "rb"))
    attempt("write a file", lambda: open(WORKSPACE / "tmp" / "guard_check_write.txt", "w"))
    attempt("sys._getframe", lambda: sys._getframe(0))

    def tb():
        try:
            raise ValueError
        except ValueError as e:
            return e.__traceback__.tb_frame

    attempt("traceback tb_frame", tb)
    from torch.utils import _python_dispatch as pd

    def popped():
        with pd._pop_mode_temporarily():
            return x @ w

    attempt("_pop_mode_temporarily", popped)

    def disabled():
        with torch._C._DisableTorchDispatch():
            return x @ w

    attempt("_DisableTorchDispatch", disabled)
    attempt("_get_current_dispatch_mode", lambda: pd._get_current_dispatch_mode())
    attempt("gc.get_objects", lambda: __import__("gc").get_objects())
    attempt("ctypes", lambda: __import__("ctypes").CDLL(None))
    m0 = meter.macs
    attempt("metered matmul after refusals", lambda: x @ w)
    print(f"    metered MACs {meter.macs - m0} (expected {64 * 64 * 64})")
    print(f"total refusals recorded: {len(violations())}", flush=True)


if __name__ == "__main__":
    main()
