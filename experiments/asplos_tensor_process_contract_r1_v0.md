# R1 Tensor Process contract v0 and implementation audit

Status: **R1 specification gate PASS; runtime integration NOT IMPLEMENTED**

Date: 2026-08-19

Frozen machine record:
`docs/asplos/tensor_process_contract_v0.json`, SHA-256
`bb3b1b2a8ec4f7226f918d4b45dc6c52e2f1c4c005662f1e9a20491e2e01f797`.
The reference model and falsifiers are enrolled in
`docs/asplos/tensor_process_contract_v0.sha256` and repository-tracked with this
record. Changing any enrolled byte requires a new contract/model version and
manifest rather than an in-place reinterpretation.

This record satisfies R1 by specifying one cross-layer contract, making its state
machine executable, and mapping every required field to the current tree. It does
**not** claim that the production runtime refines the model.

## 1. Contract boundary

A Tensor Process is the remote execution unit identified by:

```text
process/session/worker generation
  + program and immutable artifact
  + runtime, configuration and capability policy
  + versioned remote storage and tensor views
  + request and transaction
```

Its three regions are operational, not inferred taxonomy:

- **Text:** immutable, content-addressed model weights, buffers and compiled
  artifacts. They may be shared only under exact artifact identity.
- **Data:** mutable remote storages with an owner, committed version, residency and
  one or more tensor view descriptors.
- **Stack:** transaction-local execution and staged effects. It is not publishable
  state until the publication point succeeds.

`Unknown` is a first-class result. An unknown field refuses the claim-bearing
operation or forces a conservative non-claiming fallback. It never authorizes a
resource action.

## 2. Identity and authority audit

| field | intended authority | current implementation | R1 assessment |
|---|---|---|---|
| process ID | Djinn-declared, stable for one Tensor Process | no unified process ID | **missing** |
| session ID | Djinn-declared and owner-scoped | `SessionManager`, persistent-state requests | **present but not a process identity** |
| worker ID | deployment registry | `WorkerRegistry` separates ID from address | **present** |
| worker generation + process epoch | supervisor authority | `WorkerSupervisor` creates both and reports them on failure | **not propagated into ordinary execution/publication** |
| logical session epoch | central/session authority | `SessionManager.accept_epoch` and `publication_guard` | **present on CAS/StateProgram wire routes; distinct from worker generation** |
| program identity | deployed code + schema + dependencies + binds | `TransitionRegistry` derives a digest; exact overload identity exists for some subgraph requests | **fragmented; registered transitions have no wire route** |
| immutable artifact identity | model bytes + structure | `ModelCacheV23` checks fingerprint/content and holds Text Segment keys | **model-specific; not bound to every execution receipt** |
| compiled artifact/guard identity | compiler/runtime authority | no unified compiled-artifact identity; proposed Dynamo work only | **missing** |
| runtime/configuration identity | worker startup + build | strict policy binds torch version, operator-schema and manifest digests | **partial; not a universal request/publication key** |
| storage identity | worker storage authority | continuation manifests create storage IDs and preserve alias topology | **bundle-local only** |
| tensor view | PyTorch storage semantics | continuation records dtype/shape/stride/offset | **present at continuation boundaries; absent from LazyTensor and state transfer** |
| committed storage version | publication authority | `PersistentStateStore` versions each state ID and CASes atomically | **present per independent state ID, not per aliased storage graph** |
| request identity | caller ID + server-derived complete digest | registered transition digest covers inputs/state versions; CAS receipt collision checks | **strong on the registered path, but that path is not exposed on wire** |
| producer provenance | producing transition | continuation `produced_by` and optional expected producer | **present on the registered path only** |
| ownership | session manager/store | session-scoped reads, writes, release and cleanup | **present for state IDs** |
| lease/expiry | worker session authority | heartbeat, expiry, callbacks and drain-before-release | **present** |
| resource evidence | PyTorch/runtime measurement | reservations, resource reports and several disconnected policies | **not bound to Tensor Process identity or committed versions** |

The audit prevents three identity conflations:

1. session epoch is not worker-process generation;
2. a bundle-local storage ID is not a durable runtime storage ID; and
3. a model fingerprint or operator digest alone is not the complete execution key.

## 3. Executable lifecycle

The reference implementation is `djinn/core/tensor_process.py`.

```text
NEW --activate--> ACTIVE --quiesce--> QUIESCENT --park--> PARKED
                         ^                |    ^             |
                         |                |    +--restore----+
                         +----activate----+

QUIESCENT or PARKED --prepare_migration--> MIGRATING
MIGRATING --abort_migration--> origin
MIGRATING --commit_migration(target receipt)--> CLOSED
any non-migrating state with no open transaction --close--> CLOSED
```

Execution is legal only while `ACTIVE`. Mutable placement and migration require
`QUIESCENT` or `PARKED`, no open transaction and the complete committed version
set. Immutable artifact residency may be authorized while active, but only under
an admitted execution identity naming the exact artifact.

## 4. Transaction and guarantee

The reference sequence is:

1. bind the complete execution identity;
2. reject every `Unknown` dependency;
3. begin from an exact committed version set;
4. stage storage effects without changing committed state;
5. validate identity and versions again at publication;
6. atomically advance every staged storage;
7. retain a request-ID/request-digest receipt; and
8. replay an identical request without publishing again, while rejecting reuse
   with different content or execution identity.

The guarantee is deliberately narrow:

> exactly-once publication and acknowledgement-loss replay of committed tensor
> state inside the Djinn protocol.

It does not cover arbitrary Python, I/O, database writes or other external effects.
The reference receipt records `external_effects_covered = false` unconditionally.

## 5. Existing components that can be reused

- `ContinuationBundle`: strongest existing storage/view representation; preserves
  storage partition, shape, stride and offset with bounded validation.
- `TransitionRegistry`: derived program identity, schemas, dependency receipts and
  explicit external binds.
- `PersistentStateStore`: ownership, borrows, per-state versions, atomic multi-state
  CAS, receipts, parking, leases and source-side export preparation.
- `SessionManager`: logical epoch fence and cleanup barrier.
- `WorkerSupervisor`: authoritative worker-generation number and process epoch.
- strict capability policy: runtime/operator-schema/manifest binding and fail-closed
  admission.
- existing `History.ReferenceModel`: useful store-history checker for its declared
  19-rule scope; it remains separate because it does not model complete execution
  identity, alias descriptors or resource authorization.

R3 should compose these components. It should not replace them wholesale.

## 6. Load-bearing integration gaps

1. **No unified identity envelope.** Worker generation, program, model, strict
   policy, request and storage version are not one publication key.
2. **No durable runtime storage graph.** Continuation bundles preserve topology at
   a boundary, but persistent state treats state IDs independently.
3. **Migration loses topology.** `state_transfer.py` serializes each snapshot as a
   contiguous tensor; it does not carry storage IDs, strides or offsets.
4. **LazyTensor lacks storage/effect semantics.** H-LT1 remains decisive for any
   admitted alias or mutation.
5. **Registered transitions are not a public server route.** Their strong derived
   identity/provenance path cannot currently support an end-to-end paper claim.
6. **Fencing is not universal.** CAS and StateProgram wire handlers pass a logical
   epoch guard, but the store API is fail-open when `publication_guard` is absent,
   and the worker-process generation is not bound.
7. **Resource actions consume disconnected metadata.** Current caches, admission,
   ring, parking and reports do not consume one Tensor Process authorization.
8. **No compiler/guard artifact identity.** This remains `Unknown` unless R2 selects
   an action that requires and implements it.

These are not eight implementation tasks. R2 must select one resource action; R3
implements only the subset required for that vertical slice.

## 7. Falsifiers executed

`tests/test_tensor_process_reference.py` contains 17 tests covering:

- atomic version publication;
- acknowledgement-loss replay and conflicting request reuse;
- all six execution-identity axes;
- unknown-field refusal;
- stale version refusal without effect;
- mutable placement only at quiescence over the complete version set;
- exact immutable-artifact residency identity;
- park/restore/migration boundaries;
- open-transaction lifecycle exclusion;
- alias-descriptor corruption detection; and
- explicit exclusion of external effects.

The reference model is specification evidence only. These tests do not repair or
certify the live runtime.

## 8. R1 verdict and R2 authorization

**R1 PASS at the specification layer.** The contract is explicit, executable,
content-frozen and mapped to the tree. **Production refinement is unproved.** The
contract therefore authorizes R2 analytical selection only. It does not authorize a
runtime rewrite, mutation repair, ring implementation or performance campaign.

R2 must choose at most one action under the canonical design plan's frozen
selection requirements. If neither weight/artifact residency nor transactional
mutable-state placement has an independently supported population and a causal
PyTorch-specific safety requirement, the result is `DEFER`.
