# Djinn

Djinn is a research prototype for GPU-free Python clients whose admitted tensor
operations and persistent GPU state live on shared workers. The implemented
managed route provides explicit sessions, shared immutable backing, isolated
private mutation, alias-aware storage, and parking/restoration under request and
lease ownership.

Research expansion is paused in the latest recorded decisions. This repository
preserves the implementation, tests, and experiment evidence; historical plans
are not an automatic queue of work.

## Read first

- [Current status and evidence](docs/DJINN_CURRENT_STATUS.md)
- [Deployment profiles and public API](docs/CONSOLIDATED_PROFILES_20260922.md)
- [Implementation plan](docs/DJINN_IMPLEMENTATION_PLAN.md)
- [Environment and reproduction](REPRODUCING.md)
- [Repository cleanup and recovery](docs/REPOSITORY_CLEANUP_20261003.md)

## Supported scope

The `managed-tensor-v1` profile uses explicit remote sessions and an admitted
operator subset. GPU execution is serialized; completed response delivery may
overlap later work. The `model-v1` profile is a separate model execution route.
Their guarantees do not automatically compose into an arbitrary PyTorch program.

Managed tensor state supports float32, int64 and bool, explicit handle release,
and bounded retained storage. Autograd, arbitrary Python state, general custom
operators, transparent remote garbage collection and durable worker recovery are
not qualified. A failed completion fence can require worker restart. Consult the
profile document for exact negotiated limits and refused routes.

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
| `tests/` | Runtime, protocol and evidence regression checks |
| `OSDI_Evaluation/`, `experiments/`, `scripts/` | Source-specific experiments and controls |
| `docs/` | Current contracts, design records and classified historical evidence |
| `artifacts/` | Frozen acquisitions, source snapshots and reports; mostly Git-ignored |
| `requirements/` | Qualification environment constraints |

The working tree contains substantial pre-existing uncommitted work. HEAD alone
does not identify the tested implementation. Source manifests identify individual
experiments; old measurements are not automatically measurements of current code.
The raw artifact tree remains intact. A full suite may require historical
artifacts or hardware unavailable in a source-only checkout.

Current qualification lanes and their exact rosters are documented in
[tests/qualification](tests/qualification/README.md). CPU-only client installation,
server CPU tests, public CUDA gates and sanitizers are separate checks. Archived
evidence assertions remain available in their own roster.
