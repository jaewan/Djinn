# Isolated exact-read handoff prototype

This worktree contains the opt-in one-reader layer handoff and the matched
native PyTorch worker. It is based on the qualified contract-repair branch,
but is not part of that branch's production-default runtime. The prototype is
enabled by the flags set in `launch.py` for the `prototype` stage.

The frozen development inputs, feature study, shared GPU ledger, final report,
and both sets of paired timelines are in the sibling worktree:

`../runtime_contract_repair_20261204/experiments/remote_contract_repair_20261204/`

From this worktree's root, rerun the focused CPU controls with:

```sh
CUDA_VISIBLE_DEVICES='' ../.venv-a40-py311/bin/python -m pytest -q \
  tests/test_exact_prefill_handoff.py tests/test_prefill_handoff.py \
  tests/test_completion_safe_launch.py tests/test_offloop_session_close.py
```

The sibling study's README describes the GPU-free scorers and results. Its
report identifies the calibration cases, the real writer-grant check, and the
limits of the CPU-simulated tight-memory and fault controls. The shared ledger
must be used for every stage so startup, failed attempts, and teardown count
against the same ceiling.
