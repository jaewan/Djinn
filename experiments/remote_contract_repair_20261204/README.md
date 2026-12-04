# Remote read and placement qualification

This development-only study uses the pinned FP16 Llama-3-8B snapshot in
`inputs/source-provenance.json`, a 24 GiB primary envelope, a 1 GiB safety
reserve, the CPU client on `na1` (`a401`), and the A40 worker on `a402`. The
frozen development inputs, isolated score oracle, and both offer schedules are
in `inputs/`; their hashes are in `inputs/SHA256SUMS`.

The committed `evidence-development.tar.gz` contains the retained receipts,
traces, source objects, timelines, and shared ledger. In a fresh checkout,
verify `evidence-development.sha256` and extract the archive in this study
directory before running the scorers. The archive deliberately omits the
temporary remote-host staging path.

From the runtime worktree, recompute the existing measurements without a GPU:

```sh
cd experiments/remote_contract_repair_20261204
sha256sum -c evidence-development.sha256
# In a fresh checkout only: tar -xzf evidence-development.tar.gz
sha256sum -c inputs/SHA256SUMS
python score.py --output results/score.json
python select_handoff.py --results results --verify
python score_handoff.py --results results --output results/handoff-score.json
```

The scorer verifies source-object hashes, all terminal GPU ledger entries,
the 43-question score and append qualification, the two placement witnesses,
full-output digests and transfers through drain, and the matched dispatch
receipts. It writes paired per-user open, answer, and close timelines to
`results/paired-timelines.json`. Client and worker monotonic clocks are kept in
separate domains; a causal interval is used for the worker-bottleneck test.
The handoff scorer separately verifies the frozen interval, its source hashes,
the grant and follow-up control, and the baseline/prototype pairs; it writes
`results/handoff-paired-timelines.json`. Both score files use the same ledger.

The runtime regression roster and dispatch controls can be rerun with CUDA
hidden, from the worktree root:

```sh
xargs -a tests/runtime_contract_regression_files.txt env CUDA_VISIBLE_DEVICES='' \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../.venv-a40-py311/bin/python -m pytest -q --disable-warnings
CUDA_VISIBLE_DEVICES='' ../.venv-a40-py311/bin/python -m pytest -q tests/test_remote_contract_dispatch.py
```

`launch.py` retains a single GPU ledger across attempts and enforces the
approved 60-minute total and 25/15/20-minute feature, dispatch, and prototype
sub-budgets. Startup, failed attempts and teardown are included. Existing
`results/` are evidence, not fixtures to overwrite. For a fresh replication,
use a fresh results directory and preserve the hashes and frozen schedules.
Run an initial Djinn qualification, the `witness` arm and the 24 GiB baseline,
then `campaign_features.py` and `campaign_dispatch.py`; those two convenience
scripts use the study's `results/` directory. The remote harness and CPU Python
paths are stated in `launch.py`.

The first witness attempt had an observer logging error and is retained in the
ledger but is not used as the guard. An initial candidate transfer replay also
missed its traffic gate; its trace motivated deferring group parking while the
GPU guard is busy. Both attempts and their time remain in the evidence.

The optional layer-handoff implementation and its native comparison live in
the sibling worktree `runtime_exact_handoff_20261204`, on branch
`work/exact-prefill-handoff-20261204`. They are isolated from the qualified
runtime branch and are enabled only by the study launcher's prototype flags.
The interval is selected from measured shortest and longest suffixes and the
longest resident prefix, not tuned on the replay outcomes. Tight-memory,
cancellation, and failed-completion boundary controls are CPU simulations;
the owner-alone, grant-preservation, exact-read, and writer-append checks also
run on the A40.
