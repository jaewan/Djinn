# StorageGraph M0 correctness results v1

**Status:** superseded development result; see v1.1

**Date:** 2026-08-20

**Protocol:** `experiments/asplos_storage_graph_m0_protocol_v1.md`

**Frozen protocol SHA-256:**
`1328122c9046241ad4d283e01ed905c3040a2dc4930d85f9104667107962659d`

## Result

The bounded StorageGraph M0 implementation passes frozen P1--P3 across a real TCP
socket on both a CPU worker and the available A40 CUDA worker.  P2 preserves the
base/transpose/narrow unique-storage partition, values, shapes, strides, storage
offsets and contiguity, and commits the mutation only to base's durable logical
storage.  P3 advances exactly the two independently written weight storages.
P1 advances no logical storage.

This closes the M0 implementation milestone at the registered-program boundary.
It does not repair LazyTensor, admit arbitrary Python, establish a physically
separate client/worker result, or supply an ASPLOS performance endpoint.

## Implemented boundary

- Worker-minted logical storage and graph identities are carried inside the
  committed continuation metadata; bundle-local IDs and process pointers are not
  durable identities.
- Tensor descriptors retain dtype, shape, stride and storage offset, with runtime
  reconstruction checked against the committed descriptor table.
- Content-derived registered program identity and a closed JSON argument tree are
  bound into the complete request digest.
- Native eager ATen execution runs on a private staged reconstruction.  The
  receipt retains exact overload/schema identity and runtime read/write/returned
  alias evidence.
- Schema-written authoritative storage versions advance once.  Runtime mutation
  absent from schema writes, uncarried RNG and unknown dispatch refuse.
- The next graph's manifest and payload publish through the existing guarded
  atomic multi-state CAS.  Physical versions are read from that store rather than
  duplicated in a side ledger; logical versions are authoritative in the same
  committed manifest.
- Output Stack storage is returned as a validated, replay-retained continuation.
  Its own alias partition is exact.  A separate read of committed Data creates a
  separate client allocation and shares durable logical identity, not Python
  object identity, with that output bundle.
- The non-pickle TCP codec is length-bounded and canonical-JSON based.  NaN and
  infinity refuse before transmission.

## Tests and plants

Command:

```bash
../.venv-a40-py311/bin/python -m pytest -q \
  tests/test_storage_graph_m0_remote.py
```

Result: **14 passed**.  Coverage includes:

- P1--P3 on CPU through TCP;
- P1--P3 on CUDA through TCP;
- acknowledgement-loss replay and differing-content request-ID collision;
- stale worker generation and stale session epoch refused before program call;
- stale physical and logical versions and wrong ownership;
- three overlapping views retaining one durable storage identity;
- corrupted alias metadata and payload checksum refusal;
- mutation missing an ATen schema write, RNG and execution-exception refusal; and
- two concurrent same-version writers producing exactly one commit.

Relevant regression command:

```bash
../.venv-a40-py311/bin/python -m pytest -q \
  tests/test_storage_graph_m0_remote.py \
  tests/test_continuation_bundle.py \
  tests/test_registered_transition.py \
  tests/test_registered_transition_fencing.py \
  tests/test_asplos_m0_state_store.py \
  tests/test_tensor_process_reference.py \
  tests/test_semantic_effect_storage_oracle.py
```

Result: **153 passed**.  The only diagnostic was the environment's existing
`pynvml` deprecation warning.  `ruff` was not installed in the pinned venv;
module byte-compilation and `git diff --check` were used in addition to pytest.

## Exact claim boundary and next gate

The registered deployment authority certifies that an admitted module-level
program has no external/Python effects; M0 does not derive that fact from Python
bytecode.  Receipts therefore continue to record
`external_effects_covered=false`.  Unknown/custom behavior must remain refused.

All TCP tests above used loopback.  The next deployment step is to run the same
frozen tests with a CPU-only client on a separate physical host, then integrate
the bounded mechanism with the prospectively frozen trace action and strongest
cache-equivalent baseline.  No physical-network, workload performance, capacity,
SLO-goodput, or semantic-resource claim follows from this M0 result alone.
