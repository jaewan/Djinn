# StorageGraph M0 correctness results v1.1

**Status:** final bounded M0 result; TCP loopback, not physical-remote or
performance evidence

**Date:** 2026-08-20

**Protocol:** `experiments/asplos_storage_graph_m0_protocol_v1_1.md`

## Decision

**M0 PASS at the registered captured-program and TCP software boundary.** Frozen
P1--P3 pass through TCP on CPU and on the available A40 CUDA worker.  This is a
correctness milestone only.  It is not physical-network evidence and does not
establish application performance, capacity, SLO-goodput or a semantic resource
action.

The pre-hardening v1 development run is superseded.  V1.1 closes its red-team
findings: request execution is a guarded captured ATen graph rather than the
original Python body; logical/physical storage identity is bijective; storage
rebinding refuses; metadata-only writes version and publish; complete view,
backing-extent, device, flag and alias guards bind the specialization; and RNG
refusal is schema/tag based.

## Final frozen run

### Post-commit confirmation

The protocol, implementation, RPC boundary, tests, and this result record were
committed as `16daf18` before the confirmation below.  With HEAD at `d7ff63d`
(which adds only the independent Ray baseline after `16daf18`), the exact locked
command below was rerun on 2026-08-20.  It collected 23 tests and all 23 passed;
the CUDA P1--P3 case ran rather than skipping.  This is the confirmatory M0
correctness run.  It is still loopback TCP on one host, not physical-remote or
performance evidence.

Executed under the repository lock:

```bash
flock -s /tmp/djinn-resource-locks/host-performance.lock \
  flock -x /tmp/djinn-resource-locks/gpu0.lock \
  ../.venv-a40-py311/bin/python -m pytest -q \
  tests/test_storage_graph_m0_remote.py -vv
```

Result: **23 passed**.  The CUDA P1--P3 test ran rather than skipped.  The only
diagnostic was the environment's existing `pynvml` deprecation warning.

The relevant continuation, registered-transition, fencing, state-store, Tensor
Process reference and semantic-effect oracle regression set also passed:
**162 passed** total including the 23 M0 tests.  Module byte-compilation and
whitespace checks passed; `ruff` was unavailable in the pinned environment.

The suite includes:

- exact P1, P2 and P3 values, layouts, alias partitions and logical versions;
- the same P1--P3 oracle across TCP on the A40 worker;
- stale worker/epoch, wrong owner/continuation, stale digest, exact physical and
  logical version typing, and pre-execution refusal counts;
- a seed whose epoch becomes stale during staging refusing before graph publication;
- replay, collision and concurrent same-version exclusion;
- three overlapping views, reverse storage/logical identity forgery, descriptor
  corruption and payload corruption;
- escaped mutation, comprehensive registered RNG classes and native execution
  exception refusal;
- layout, backing-storage extent, alias and scalar guard substitution; and
- `set_` topology-rebinding refusal plus positive metadata-only `transpose_`
  publication with unchanged bytes and an advanced storage version.

## Claim boundary

The original Python callable executes once only during controlled deployment
capture, never for a remote request.  `make_fx` does not prove the callable lacked
external effects during deployment; explicit deployer audit/certification remains
a premise, and arbitrary external effects remain outside exactly-once scope.
Receipts say `external_effects_covered=false`.

Output and committed continuations separately preserve their internal alias
partitions.  Across those separately reconstructed client bundles, the guarantee
is common durable logical identity, not shared Python object identity.

Every reported TCP test used loopback.  A CPU-only client on a physically separate
host remains required before any physical-remote statement.  LazyTensor remains a
frontend candidate and was not patched.  M0 alone supplies no ASPLOS performance
or semantic-resource result.
