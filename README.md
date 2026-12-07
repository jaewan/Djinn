# Djinn

Djinn is a research prototype for GPU-free Python clients whose admitted tensor
operations and persistent GPU state live on shared workers. The implemented
managed route provides explicit sessions, shared immutable backing, isolated
private mutation, alias-aware storage, and parking/restoration under request and
lease ownership.

This branch holds the implementation, its tests and the evaluation harness only.
Experiment results, plans and design records are kept outside the repository.

## Supported scope

The `managed-tensor-v1` profile uses explicit remote sessions and an admitted
operator subset. GPU execution is serialized; completed response delivery may
overlap later work. The `model-v1` profile is a separate model execution route.
Their guarantees do not automatically compose into an arbitrary PyTorch program.

Managed tensor state supports float32, int64 and bool, explicit handle release,
and bounded retained storage. Autograd, arbitrary Python state, general custom
operators, transparent remote garbage collection and durable worker recovery are
not qualified. A failed completion fence can require worker restart.

```python
import torch
from djinn import RemoteTensorSession

with RemoteTensorSession("127.0.0.1:5556",
                         expected_profile="managed-tensor-v1") as session:
    value = session.tensor(torch.arange(8, dtype=torch.float32))
    result = value + value
    assert torch.equal(result.materialize(), torch.arange(8) * 2)
```

A worker on a GPU host can be started using the documented profile:

```bash
python -m djinn.server --host 127.0.0.1 --port 5556 --profile managed-tensor-v1
```

Use a trusted experiment network or the existing SSH forwarding setup. This
prototype is not a qualified service for arbitrary untrusted Python programs.

For an explicit managed-only client, set `DJINN_IMPORT_MODE=managed` before the
first Djinn import. This preserves native Torch factories and conversion methods.
The default `compatibility` mode retains historical automatic interception;
`djinn.enable_compatibility()` enables it explicitly and idempotently when needed.
Shape-cache warmup is optional and does not run during import.

Managed observations use writable, independently owned response storage. A live
output may retain its complete bounded receive frame; it never aliases worker
state or a later response. Host admission includes logical output, descriptor
metadata, transient copies and applicable terminal parking.

## Repository layout

| Path | Purpose |
| --- | --- |
| `djinn/` | Client, worker, wire, ownership, placement and compatibility code |
| `tests/` | Runtime and protocol regression checks |
| `bench/` | Evaluation harness: trace generator (`workload/`), runners for Djinn and the baselines (`runners/`), scoring (`analysis/`) and its tests |
| `scripts/` | The three scripts CI calls |
| `requirements/` | Qualification environment constraints |

The harness runs from `bench/` (`python -m workload.generate ...`,
`python -m runners.djinn.runner --source <repo root> ...`). Models are read from
`~/.cache/huggingface/hub`. Optional environment: `DJINN_BENCH_TEXT` (prose files
for `--real-text` traces), `CUDA_CHECKPOINT` (the cuda-checkpoint binary for the
swapping baseline), `VENV` (the vLLM + LMCache environment for
`bench/composition/serve_vllm_lmcache.sh`). Write run outputs outside the
repository or under an ignored `runs*/` directory.

## Setting up a new GPU machine

1. Install the worker environment: `pip install -e ".[server,dev]"`
2. Download the models into `~/.cache/huggingface`: Llama-3-8B for the
   benchmarks, and gpt2 for the GPU probe test.
3. Set the environment:
   - `DJINN_BENCH_TEXT`: one or more prose files, separated by `:`. The
     workload generator draws its real-text prompts from these and stops with
     an error if the variable is unset.
   - `CUDA_CHECKPOINT`: the path to the `cuda-checkpoint` binary, if it is not
     on `PATH`.
   - `VENV`: the vLLM + LMCache environment, only if you use
     `bench/composition/serve_vllm_lmcache.sh`.
4. Check the install:
   - `CUDA_VISIBLE_DEVICES="" python -m pytest -q tests` should report 15
     failures, all known (listed below).
   - `cd bench && python -m pytest -q tests` should pass (75 tests).

Known failures in the CPU suite (they also fail on `asplos-resubmission` at
37ae5e9):

- `test_close_reclaim_candidate` (5)
- `test_remote_tensor_output_repairs` (2)
- `test_declared_dependency_contract` (2): the pinned dependency
- `test_capability_policy` (2): these need a GPU
- `test_wire_transport_protocol`, `test_restore_close_shadow`,
  `test_remote_tensor_phase` and `test_exact_identity_wire` (1 each)

`test_owned_phase_ticket_e2e` is sensitive to garbage-collection timing. It can
fail when the whole suite runs, but passes when run alone.

Current qualification lanes and their exact rosters are documented in
[tests/qualification](tests/qualification/README.md). CPU-only client installation,
server CPU tests, public CUDA gates and sanitizers are separate checks. Archived
evidence assertions remain available in their own roster.
