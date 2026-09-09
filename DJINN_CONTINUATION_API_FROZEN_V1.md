# Djinn continuation API — FROZEN

Status: **FROZEN**, 2026-08-16, at commit `64748f7`.
Enforcement: `tests/test_continuation_api_frozen.py` (16 tests).

> **AMENDMENT RECORD (2026-08-17).** This document's version table drifted two
> bumps behind the implementation and is corrected below. `CONTINUATION_SCHEMA`
> went `v1 -> v2` at `90fc0c5` (header-only digest) and `v2 -> v3` at `226ec93`
> (DDR-2 producer provenance). **Both commits updated the enforcing test and
> neither updated this record**, contrary to the procedure in §9 of this file.
>
> The defect is documentation, not contract: `tests/test_continuation_api_frozen.py`
> has asserted the live value at every point, so the machine-checked freeze was
> never wrong. But a reader of this file alone could not tell which contract was
> frozen, and that is exactly the failure the freeze exists to prevent. Recorded
> here rather than silently corrected, because a freeze record that can be
> quietly rewritten is not a freeze record.
>
> Found by external review, not by us. The gap is that no test compares this
> **document** against the implementation; only the test does. See §9.
Design record: `DJINN_CONTINUATION_CONTRACT_DDR_V1.md` (which remains *proposed*
as a design argument; this file freezes the interface it produced).

Frozen means an incompatible change requires a **version bump plus
re-verification in the same commit**, not that the surface is finished or that
the mechanisms it exposes are production-ready. It is the same discipline
`RUNTIME_INTERFACE.md` applies to the wire, applied to the continuation ABI.

This freeze exists to satisfy the entry condition for Phase B of
`DJINN_INFRASTRUCTURE_INTEGRATION_DECISION_20260816.md` §19, which admits Ray
baseline work only once "the declared local continuation contract is frozen, its
adversarial suite passes, and no known silent divergence remains."

## 1. Versions

| Identifier | Value | Bumping it means |
|---|---|---|
| `CONTINUATION_SCHEMA` | `djinn.continuation/v4` | bundle shape, manifest fields, or metadata vocabulary changed |
| `TRANSITION_SCHEMA_VERSION` | `2` | transition identity inputs or the schema type language changed |
| `ReferenceModel.MODEL_VERSION` | `1` | a state-machine rule was added, removed, or altered |

A recorded history, a sealed artifact, and a stored bundle each mean what they
mean *relative to these numbers*. That is the whole reason they are pinned.

## 2. What is frozen

**Bundle** (`djinn.core.continuation_bundle`)
- `CONTINUATION_SCHEMA`; `ContinuationBundle`; `TensorRef`.
- Manifest field sets: storage entries are exactly
  `{storage_id, nbytes, device_class, offset, sha256}`; tensor entries are
  exactly `{name, storage_id, dtype, shape, stride, storage_offset}`; the wire
  form is exactly `{schema, session_id, continuation_id, version, storages,
  tensors, metadata, generators_consumed, unknown, payload, digest}`.
- The closed metadata vocabulary: `null, bool, int, float, str, bytes, list,
  record, tensor_ref`. Nothing else is representable, and nothing is pickled.
- Resource limits, as *values*: storages 4096, tensors 8192, payload 4 GiB,
  metadata depth 32, nodes 1e6, collection items 2^20, string 1 MiB, bytes
  64 MiB, manifest 64 MiB, manifest depth 64. Raising **or lowering** a limit
  changes which bundles validate, so either direction is a version bump.
- Semantics: storage identity and the alias partition survive a round trip;
  bytes are copied out of caller memory at build; non-finite metadata is
  refused; every bound is enforced at decode as well as at build; a mixed-device
  bundle is not silently flattened.
- `build_continuation`, `validate_continuation`, `restore_continuation`,
  `encode_continuation`, `decode_continuation`, and the exception hierarchy.

**Transition identity** (`djinn.core.transition_registry`)
- Identity is derived from exactly `{name, schema_version, input_schema,
  output_schema, code_sha256, module, dependencies, binds}`.
- `TransitionRegistry.register` accepts exactly `{name, implementation,
  input_schema, output_schema, schema_version, dependencies, binds,
  generators_consumed, expected_digest}`. **`source=` is permanently absent** —
  it was the channel through which a caller could assert content and collide two
  implementations onto one digest, and a test pins its absence.
- The closed schema type language: `tensor, int, float, bool, str, bytes`, plus
  `list` and `record`.
- `canonical_request_digest` covers exactly `{session_id, continuation_id,
  transition_id, transition_digest, schema_version, continuation_states,
  expected_versions, inputs, generators_consumed}`, with tensors folded in by
  their exact bytes.
- Closures, locally defined functions, lambdas and builtins are refused.
- A non-empty `generators_consumed` is refused: RNG is declared and not carried.

**Registered-transition request** (`djinn.server.registered_transition`)
- Required keys, each load-bearing and each individually tested to be refused
  when absent: `session_id, continuation_id, transition_id, transition_digest,
  schema_version, continuation_states, expected_versions, inputs`.
- The stored bundle's declared session and continuation must match the request.

**Reference model** (`djinn.core.history`)
- `MODEL_VERSION`, the nineteen rule names, and the requirement that `COVERAGE`
  and `LIMITS` both remain declared.
- Recording is an observer and is **off by default**.

**Dependency direction**
- `djinn.core.*` must not import `djinn.server`, Ray, vLLM or SGLang. Enforced by
  a subprocess test, because the integration decision names this as *the* design
  requirement for substrate neutrality.

## 3. What is explicitly NOT frozen

- **The two-state storage binding** (`__manifest__`, `__payload__`). It is
  observable, so it is pinned by a test, but it is a *server binding*, not the
  portable ABI. It already changed once — a per-storage representation was
  refuted by measurement — and a future substrate may bind differently without a
  schema bump. Treat `CONTINUATION_STATE_KEYS` as DRAFT.
- **`djinn.server.registered_transition` helpers** (`split_continuation`,
  `join_continuation`, `read_continuation`, `seed_continuation`,
  `continuation_state_values`, `check_manifest_bounds`) — server-side
  conveniences, not the ABI.
- **Anything reachable over the wire.** Nothing here is: the registered-transition
  path is library-level and `djinn/server/server.py` does not import it. Exposing
  it requires a negotiated wire successor per `RUNTIME_INTERFACE.md`, and that is
  a separate decision.
- **Performance.** No latency, throughput, or byte-movement property is frozen or
  claimed. The measured transport round trip (~56 ms for a 5 MiB, 144-storage
  continuation) is a profile, not a contract.

## 4. Known limits of the frozen surface

Stated so the freeze is not mistaken for completeness:

1. **Undeclared mutable module globals** are outside transition identity. A
   transition whose behaviour depends on one is not fully captured; declaring it
   through `binds` is the caller's obligation and the registry cannot detect the
   omission.
2. **RNG is not carried.** Declared-and-refused, which is honest but means no
   sampling transition can be admitted.

   *Consequence for H-TC1, recorded 2026-08-17.* This limit is categorical, not a
   matter of degree: **any workload that samples is outside the frozen contract
   a priori.** F13's DQN samples both actions and replay batches, so its
   "executable with RNG restored out of band" result (`B1`) was **never eligible
   to count toward H-TC1's application total**, and `B2`'s divergence at boundary
   0 is the contract behaving exactly as this limit says it will. The defensible
   count is therefore **two admitted applications, not three with one
   conditional** — see `DJINN_F13_DQN_RTT_EXECUTION_RESULTS.md` and
   `DJINN_THESIS_EVALUATION_20260817.md` §0a.2. Recorded here because the limit
   and its consequence for the hypothesis were stated in different documents, and
   the gap let an ineligible result be counted.
3. **Refinement is evidenced, not proved.** The model accepts every history it
   has been shown, including a concurrent two-writer race, but exhaustive
   schedule exploration has not been done.
4. **The CUDA rule checks ordering, not necessity** — that a recorded barrier
   precedes what it guards, not that a barrier was required.
5. **Cross-worker behaviour is unobserved.** Nothing here watches a second
   process, so durability across worker loss is a non-claim rather than a
   result.

## 5. Change procedure

1. Bump the affected version identifier.
2. Update `tests/test_continuation_api_frozen.py` in the **same commit**.
3. Re-run both suites and `scripts/djinn_section9_blocker_probe.py`.
4. Record the change and its reason; do not rewrite this file's history — append
   a dated successor section or a v2 document.

A change that cannot be expressed as a version bump is a signal that the
interface, not the implementation, is wrong.
