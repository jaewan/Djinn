# Tensor Process production vertical-slice protocol v1

Date frozen: 2026-08-21. Status: **PROSPECTIVE IMPLEMENTATION GATE. NO RESULT.**

This protocol is the production realization of:

- `DJINN_DESIGN_AND_RESEARCH_PLAN.md` § “Tensor Process implementation consolidation, 2026-08-21 — authoritative”
- `ASPLOS_PAPER_SKELETON.md` § “Tensor Process implementation thesis, 2026-08-21 — authoritative”
- paired compiler v2.3 plus the v2.4 safety amendment
- Tensor Process contract R1 (`experiments/asplos_tensor_process_contract_r1_v0.md`)

It does not supersede v2.3, v2.4, StorageGraph M0, storage-native publication, or R1. Those remain auditable. This document only freezes the missing production composition.

No confirmatory campaign, application, baseline, or performance run is authorized until this protocol, the implementation, and every plant below are independently reviewed and committed.

## 0. Non-goals

Do not create another server, coordinator, framing family, or storage authority.

Do not revive automatic SRG lifecycle, ring streaming, semantic batching, multi-GPU placement, or general scheduler claims.

Do not treat `LazyTensor`, `GuardedSemanticCapsule`, `GuardedCompiledCapsule`, `state_program_executor`, or StorageGraph `make_fx` write derivation as Tensor Process execution or effect authority.

Do not claim arbitrary PyTorch coverage.

Do not alter protected hashes to make a test pass.

Do not revert or rewrite unrelated dirty worktree files.

## 1. Exact supported PyTorch / export boundary

Claim-bearing programs in this slice are closed:

1. An `nn.Module` whose parameters and buffers are plain `torch.Tensor` / `torch.nn.Parameter`, strided, non-quantized, non-subclassed, non-parametrized, initialized, and neither conjugate nor negative.
2. Capture is `torch.export.export(module, example_inputs, strict=True)` on worker-owned state. The effect graph is exactly `raw.run_decompositions({})` of that export. An independently exported, substituted, re-exported, or differently decomposed graph is a lineage mismatch and refuses.
3. User inputs and the registered target are plain `torch.Tensor` leaves. Nested Python, tensor subclasses, and client-supplied callables are refused.
4. Loss is exactly `FunctionalCrossEntropy`. Optimizer is exactly `FunctionalSGD`. Their types, value identities, and `__call__` / `apply` code digests are bound. Arbitrary Python loss or optimizer callbacks are refused.
5. Writable set `D` is exactly the alias-group closure of decomposed `BUFFER_MUTATION` targets plus trainable parameters named by the registered optimizer. Every other authoritative group is shared Text `R`. Runtime observation, raw-export mutation metadata, StorageGraph `make_fx` write derivation, schemas, and handwritten names cannot add `D`.
6. An alias group that spans a direct writable name and an apparently read-only name is wholly `D`. Multiple independently declared updates to one storage refuse.
7. Graph nodes must be `call_function` ATen (or `operator.getitem`). Custom kernels, seeded targets, and mutating targets in the decomposed graph refuse. Schema-visible writes to `R` refuse before the operator runs.
8. Trusted premises `certified_no_external_effects=True` and `certified_worker_owned_inputs=True` are required. External Python effects and unsupported custom kernels remain outside the guarantee; receipts record that fact.
9. Registration oracle (v2.3 §4, v2.4 §1): disposable private destination; raw unbound graph versus owned native module shadow from the same initial state, example/target, and restored RNG; loss and user outputs at `rtol=1e-7, atol=1e-8`; post-forward buffers and post-optimizer parameters at the same tolerances; keys, dtype, shape, stride, offset, backing extent, and alias topology exact; integer state exact; every alias-group classified `R` byte-equal to the source slot after registration. Failure is `STOP_PAIRED_EXECUTOR_ORACLE`. The decomposed graph is never selected for numerical closeness.
10. Development programs only: CPU plants on `TinyFrozenBackbone`; CUDA registration oracle on pinned torchvision ResNet-18. These are mechanism programs, not workload selection.

Anything outside this boundary fails closed. It is not silently lowered to LazyTensor, Dynamo, make_fx, or a resident `nn.Module`.

## 2. Components to reuse, and the one missing composition

Reuse these existing objects. Do not replace them.

| Responsibility | Existing component | File |
|---|---|---|
| Numerical execution and paired lineage | `CompilerSelectiveCapsule` raw `ExportedProgram`, certificate, `_ReadOnlyStorageBarrier`, registration oracle | `djinn/server/compiler_selective_capsule.py` |
| Effect authorization | decomposed signature `BUFFER_MUTATION` plus registered optimizer targets | same; v2.3 §1–2 |
| Storage identity, aliases, views, versions | StorageGraph storage-native live unique-storage graph | `djinn/server/storage_graph_m0.py` `_Graph` in `publication_mode="storage_native"` |
| View/alias serialization | `ContinuationBundle` `djinn.continuation/v4` | `djinn/core/continuation_bundle.py` |
| Staging receipts and atomic publication | `PersistentStateStore.compare_and_swap_many` / `replay_transition_receipt` | `djinn/server/persistent_state_store.py` |
| Session epoch, lease, cleanup barrier | production `SessionManager` | `djinn/server/session_manager.py` |
| Worker generation / process epoch | `WorkerSupervisor` | `djinn/server/worker_supervisor.py` |
| Production binary RPC | `MessageType` + `SecureSerializer` + `DjinnServer` | `djinn/wire/transport/protocol.py`, `djinn/server/server.py` |
| GPU-free client | `DjinnCoordinator` (no `djinn.server` import on the client path) | `djinn/core/coordinator.py` |
| Execution admission | existing `gpu_execution_guard` | `djinn/server/gpu_serialization.py` |
| Close / fence | `CLOSE_SESSION=0x1B`, `FENCE=0x17` | production worker |

Research-only parallel runtimes that must remain untouched and unused as this slice’s authority:

- `StorageGraphM0Server` / `StorageGraphM0Client` JSON TCP
- `guarded_capsule_rpc` and `guarded_capsule_binary_rpc` (`DJINNBIN`)
- `GuardedSemanticCapsule`, `GuardedCompiledCapsule`
- StorageGraph canonical continuation republish (`publication_mode="canonical"`)
- `state_program_executor` / `EXECUTE_STATE_PROGRAM=0x1D`
- `djinn/core/tensor_process.py` (specification model only)

The missing production connection is composition, not a new runtime:

```text
production DjinnServer
  owns WorkerSupervisor generation, SessionManager, PersistentStateStore
  holds one StorageGraphM0Worker constructed with those same objects
  holds worker-deployed CompilerSelectiveCapsule certificates
  dispatches new Tensor Process ops on the existing SecureSerializer path
```

`StorageGraphM0Worker` currently constructs a private `SessionManager` and two private `PersistentStateStore`s. The slice must inject the production instances. `CompilerSelectiveCapsule` currently owns `_full_slots` / `_r_state` / `_d_slots`. The slice must make those slots StorageGraph-owned Text/Data, leaving the capsule as capture, lineage, unbound raw execution, barrier, and oracle only.

## 3. Wire and identity fields

Framing stays the production contract: one `[MessageType][8-byte length][SecureSerializer payload]` request per connection family already used by persist/CAS/state-program. Do not adopt StorageGraph JSON frames or `DJINNBIN`.

This is a negotiated successor of the current tree (`WIRE_PROTOCOL_VERSION = 5`), not a silent mutation of frozen `RUNTIME_INTERFACE.md` v1/v2:

- `WIRE_PROTOCOL_VERSION = 6`
- `WIRE_PROTOCOL_MIN_VERSION` remains `5` so existing clients still negotiate
- new operations are admitted only when the negotiated version is `>= 6`
- unknown ops fail closed

New bytes, previously unused:

| byte | name | role |
|---|---|---|
| `0x1E` | `TENSOR_PROCESS_ADOPT` | bind a session to a worker-deployed certificate; install or adopt shared Text; create private two-version Data |
| `0x1F` | `TENSOR_PROCESS_EXECUTE` | one transactional request |

Callable code is never accepted from the client. Programs are deployed on the worker, as StorageGraph M0 already requires.

Every claim-bearing request carries this identity envelope. Any `Unknown` field refuses:

```text
worker_id
worker_generation            # WorkerSupervisor generation, not a local M0 integer
worker_process_epoch         # WorkerSupervisor epoch string
session_id
session_epoch                # SessionManager fence; distinct from worker_generation
certificate_identity_digest  # SelectiveCertificate.identity_digest
text_artifact_digest         # content digest of shared R unique storages
graph_id
continuation_id
request_id                   # caller-supplied nonempty exact str
request_digest               # server-recomputed; mismatch refuses
expected_logical_data_versions
expected_text_generation     # Text is immutable; mismatch refuses
output_mode                  # resident | materialize
```

`request_digest` covers: the envelope above, certificate digest, input/target content digest, and output mode. Session epoch is not worker generation. Bundle-local storage ids are not durable runtime storage ids. A model fingerprint is not the complete execution key.

Reuse existing `FENCE` and `CLOSE_SESSION`. Do not invent a second lease or close path. Heartbeat continues to use the existing `RELEASE_STATE` lease-renew tunnel.

## 4. Text / Data / Stack ownership

Operational regions, not inferred taxonomy:

- **Text `R`:** unique storages for certificate `r_groups`. Content-addressed by `text_artifact_digest`. Immutable after adoption. Shared physically across sessions on one worker generation when the digest matches. Equal-valued distinct storages do not count as sharing.
- **Data `D`:** unique storages for certificate `d_groups`. Session-private. Two versions (active and inactive). StorageGraph storage-native live tensors. Never reconstructed from a contiguous continuation on the hot path.
- **Stack `W`:** request inputs, ephemeral workspace, autograd scratch, and outputs. Not authoritative. Discarded after publication except for the receipt’s retained output snapshot and, in `resident` mode, typed views/handles. Returned materialize payloads are CPU copies.

Ownership:

- StorageGraph assigns durable logical storage ids and view descriptors `(dtype, shape, stride, storage_offset, storage_id)`.
- The capsule may not allocate a second authoritative R or D copy after compaction/adoption.
- Transactions stage only `D` (plus Stack). Text is mapped read-only into the unbound raw graph.
- `LazyTensor` is optional frontend syntax for a certified functional closure. It is not used in this slice and is not storage, mutation, lifecycle, or execution authority.

First `TENSOR_PROCESS_ADOPT` for a `text_artifact_digest` on a worker generation installs Text. A later session with the same digest and certificate adopts the same storage tokens. A digest mismatch, unknown certificate, or request to write Text refuses. Data is always freshly created per session from the certificate’s D image, never adopted.

## 5. Transaction linearization point

One request is one transaction. Execution is legal only while the session is alive and the epoch is authoritative.

Sequence:

1. Bind the complete identity envelope; reject every Unknown.
2. Replay lookup on `(session_id, request_id, request_digest)` via `PersistentStateStore.replay_transition_receipt`. Identical digest returns the retained receipt and output without execution. Different digest is a collision and refuses.
3. Fence `SessionManager.publication_guard(session_id, session_epoch)`.
4. Refuse stale worker generation, stale Text generation, or stale Data versions. Committed state is unchanged.
5. Stage only declared `D` unique storages onto the inactive slot. Map Text by existing tokens. Copy Stack inputs.
6. Revalidate live paired lineage, policy code digests, guards, and topology.
7. Run the unbound raw graph under `_ReadOnlyStorageBarrier` over Text tokens. Apply registered loss and functional optimizer into explicit `D'` tensors.
8. Validate: mutation-target completeness; D/R disjointness; view descriptors; destination `(device, storage token)` equals the inactive slot recorded before execution (v2.4 §5); Text bytes unchanged.
9. CUDA: `current_stream.synchronize()` after forward/backward/optimizer/output snapshot and before any version increment (v2.4 §4). Host enqueue is not publication.
10. Check replay quota.
11. **Linearization / publication:** one `compare_and_swap_many` of the Data authority record plus logical Data version increment, active-root flip, and receipt insert, still under the epoch guard. This is the only point at which committed Data changes.
12. Release Stack. Return receipt and either resident handles or a bounded CPU result.

Failure anywhere before step 11 restores the inactive Data slot, restores RNG, and leaves committed Text, Data, versions, and certificate unchanged. There is no post-execution authorization of writes.

## 6. Multi-session sharing model

For `N` live sessions of one certificate on one worker generation:

- one physical Text region `R`
- two Data versions per session, `2ND`
- bounded Stack `W`

Sessions are isolated: one session cannot read or write another’s Data, receipts, or Stack. Epoch fencing is per session. Adoption never copies Text; it aliases the installed unique storages. Closing or expiring a session reclaims that session’s Data, receipts, and Stack through the existing `SessionManager` cleanup callback already used by storage-native graphs. Text is reclaimed only when its last adopting session on that worker generation has been cleaned.

Lease expiry uses monotonic time and the production lease path. A dead owner is indistinguishable from a network pause longer than the timeout; that existing cooperative-lease limit is unchanged and must be labeled in any claim.

## 7. Failure and retry semantics

| event | effect |
|---|---|
| acknowledgement loss, identical retry | replay receipt; no second publication |
| request_id reused with different digest | refuse; no effect |
| stale session epoch | typed stale-epoch refusal; no effect |
| stale worker generation | refuse; process-local state is gone after restart |
| stale Data version | refuse; no effect |
| schema-visible write to Text | refuse before mutation |
| omitted decomposed mutation target | certification/registration refuses; Text unchanged |
| lineage / graph / signature / policy-code drift | refuse before raw execution |
| destination `set_` rebind | refuse before publication; rebuild inactive slot |
| replay quota exceeded | refuse before publication |
| worker crash / generation failure | public endpoint returns `WORKER_GENERATION_FAILED`; registrations, Text, Data, receipts do not survive; caller re-adopts on the new generation |
| close / lease expiry | idempotent reclaim of session Data/Stack; Text retained while other sessions hold it |

Exactly-once covers Djinn-owned tensor publication and acknowledgement-loss replay. External Python, I/O, and custom kernels are outside the guarantee.

## 8. Physical memory accounting

Authoritative steady-state unique storage on the worker device must be near `R + 2ND + W`.

Required report fields, never substituted for each other:

- `R_bytes`, unique Text tokens
- `D_bytes` per session, unique Data tokens times two versions
- `W_bytes` high-water of Stack/workspace for the request
- `physical_state_bytes` by `(device, storage token)`
- construction peaks
- allocator slack (`torch.cuda.memory_reserved - memory_allocated`, and NVML if present)
- unexplained device bytes

Equal-valued distinct storages are charged separately. A second R clone after adoption is a test failure, not slack. Canonical continuation republish is out of the slice and must not be the default.

## 9. Mandatory adversarial plants

All must pass on the production MessageType path (CPU for 1–15; CUDA ResNet-18 for 16). Existing in-process capsule plants and StorageGraph JSON-TCP plants are necessary but not sufficient.

1. Raw/native numerical and state equivalence for two steps at the frozen oracle tolerances.
2. Decomposed mutation-target completeness; deleting `bn.running_mean` from the extractor refuses at registration; Text BatchNorm bytes unchanged (v2.4 §1).
3. Replace or edit live raw graph, decomposed graph, either signature, or output spec; refuse before an operator runs.
4. Pair a raw graph with another export’s decomposition; lineage refuses.
5. Schema-visible `add_` / `copy_` to Text; barrier refuses before mutation and publication.
6. Every raw lifted buffer implicated by the decomposed mutation set is private Data; deleting or renaming that binding refuses.
7. Alias/view/stride/offset/backing-extent fidelity across adoption, execution, and read.
8. Write to shared Text refused; Text storage tokens identical across two sessions.
9. Stale generation refusal and stale Data-version refusal, both effect-free.
10. Conflicting request reuse versus acknowledgement-loss replay.
11. Crash cuts: before staging; after staging and before publication; after publication and before ack. The first two leave committed state unchanged; after publication the retry replays.
12. Session isolation: session B cannot read/write session A Data.
13. Adoption policy: matching Text digest aliases; mismatch refuses; unknown certificate refuses.
14. Lease expiry and `CLOSE_SESSION` reclaim Data/Stack; remaining session keeps Text.
15. No unmanaged duplicate GPU/CPU allocations: unique-token inventory equals `R + 2ND` plus reported Stack, with slack and construction peaks reported separately.
16. Pinned ResNet-18 CUDA registration oracle, including BatchNorm buffers and classifier update. Development mechanism check, not a benchmark.
17. Two concurrent sessions share one physical Text region by storage token, not by value equality.
18. Steady-state accounting against `R + 2ND + W` after compaction/adoption.

v2.2/v2.3 plants for output/state aliasing, registered policy types, input ownership, external-effect attestation, topology, and physical identity remain in force on the capsule unit tests.

## 10. Stop conditions

Record the named STOP and do not implement around it, measure, or weaken the invariant:

- `STOP_PAIRED_EXECUTOR_ORACLE` — raw/native registration misses frozen tolerance, or disposable-registration Text bytes differ.
- `STOP_LINEAGE_UNBINDABLE` — paired raw/decomposed lineage cannot be bound or live-recomputed.
- `STOP_EXPORT_UNBOUND` — strict raw export cannot execute unbound with explicit paired state.
- `STOP_MUTATION_INCOMPLETE` — decomposed signature does not enumerate every mutable buffer.
- `STOP_TEXT_NOT_PHYSICAL` — two sessions of one artifact do not share one Text storage token.
- `STOP_DUPLICATE_AUTHORITY` — integration would require a second server, a second storage version ledger, post-execution write authorization, or silent widening of `D`.
- `STOP_INVARIANT_WEAKENED` — any plant can pass only by relaxing identity, alias, replay, or fail-closed rules.

Unknown identity, lineage, guard, alias, or effect information fails closed. There is no non-claiming fallback that still publishes Data.

## 11. Evidence that is not a paper result

Passing this protocol is component correctness plus production-path integration. It is not:

- an application result
- a capacity or SLO result
- an equal-information Ray/PyTorch comparison
- a physical two-host result
- evidence of arbitrary PyTorch, custom kernels, or external-effect exactly-once semantics

Those remain later gates in the 2026-08-21 authoritative order.

## 12. Implementation order after this freeze

Do not begin until this document is reviewed. Then, in this order, and only these edits:

1. Inject production `SessionManager`, `PersistentStateStore`, and `WorkerSupervisor` generation into `StorageGraphM0Worker` without changing M0 JSON-TCP tests’ ability to construct a private worker.
2. Stop `CompilerSelectiveCapsule` from owning production Text/Data; execute against StorageGraph-staged tensors.
3. Add `0x1E`/`0x1F` to the production `MessageType` enum and `DjinnServer` dispatch. Update `RUNTIME_INTERFACE.md` as a negotiated v6 successor note. Do not mutate v1 bytes.
4. Add a GPU-free coordinator client that does not import `djinn.server`.
5. Pass §9 plants on that path before any timing measurement.

Preserve every frozen protocol, historical artifact, and unrelated dirty file.
