# Train/Test Evaluation Design Notes

Current design (hardening, iteration 11; see `HARDENING.md` for what changed and why).

- **The evaluator runs the method.** A method is a spec `outputs/methods/<name>.json`
  naming `build(model, task) -> forward`. `eval/{train,test}/evaluate.py` starts a fresh
  worker process (`runner.py`) per method and experiment. The worker:
  - loads the hash-checked DeiT checkpoint;
  - imports the entry point;
  - calls `build`;
  - runs the forward on all images in fixed 1024-image batches.

  A second fresh worker, holding only the first batch, runs the backbone-dependence
  probes.
- **Compute is metered, not reported.** A PyTorch dispatch-mode meter counts
  matmul/conv/attention MACs and the output size of every other op, over import, build
  and forward. Elementwise outputs beyond 5% of the MACs are charged 1:1. Ops without
  a cost formula fail the run.
- **Guard.** While method code runs, an audit hook and patched PyTorch dispatch APIs
  refuse, and record:
  - threads and processes, ctypes, sockets;
  - file writes and permission changes;
  - reads of held-out images, labels, `.git` and weight files;
  - frame and gc introspection;
  - dispatch-mode manipulation.

  A recorded refusal fails the run.
- **Protocol.** Fixed GFLOPs budgets per experiment (0.90 / 3.26 / 0.72 / 2.56). Over
  budget = failed. The score is held-out top-1 accuracy; `gflops` is reported as the
  constraint.
- **Data.** ImageNet-1K val is split by a salted hash of the file stem:
  - 19,971 visible labelled images (`data/downloads/imagenet/train/<wnid>/`);
  - 30,029 held-out images with opaque ids (`data/downloads/imagenet/test_pool/`).

  The held-out labels are only in `eval/test/labels.json`. They are chmod-locked while
  workers run and read only after the workers exit.
- **Failure handling.** Every method key in `scoring/reference.json` is always written;
  a missing, failed or refused run gets top-1 0 and twice the uncompressed GFLOPs. A
  stale scores file is deleted before the test starts.
- `eval/train` and `eval/test` are separate copies (no shared code), and `eval/` never
  imports `method/`.
