# Critical audit of Djinn beyond the qualified H100 continuation path

**Verdict: the repository is not uniformly correct or efficient.** Small tests
reproduce wrong values, a broken public execution API, unsafe cancellation and
session interleavings, incompatible transport framing, and inaccurate resource
accounting. These need repair before treating Djinn as a general PyTorch runtime
or a bounded concurrent service.

The existing actual-13B H100 qualification remains evidence for its exact
registered-model/native-HF continuation path: pinned immutable model, fresh
state IDs, serialized requests, no KV decoding or old whole-model switching,
and complete owning FP32 CPU-client logits. This audit found no demonstrated
failure of those saved numerical checks. It also cannot extend their scope.

Reviewed runtime commit: **`858cc991ba03cc4298b9a27fe93af31cc2aa67d3`**, initially
on `h100-response-optimization`. This report is on the separate local branch
**`h100-critical-runtime-audit`**. Runtime source is unchanged. The work consisted
of three parallel specialist agent reviews—PyTorch/frontend, GPU/runtime, and
state/lifecycle—plus an integrating systems review, adversarial reachability
checks, independent repetitions and real loopback probes. These are analytical
review roles, not claims of consultation with outside human researchers.

Evidence root:
`/mnt/djinn-replay/reviews/critical_code_audit_20260910`.
The linked detailed reviews contain exact source locations, reproduction seams,
counterexamples, proposed repairs and regression requirements:

- [Frontend and PyTorch review](/mnt/djinn-replay/reviews/critical_code_audit_20260910/frontend_pytorch/REVIEW.md),
  [reachability supplement](/mnt/djinn-replay/reviews/critical_code_audit_20260910/frontend_pytorch/SCOPE_CHECK.md),
  and [public-API correction](/mnt/djinn-replay/reviews/critical_code_audit_20260910/frontend_pytorch/PUBLIC_API_SCOPE_CHECK.md).
- [GPU/runtime review](/mnt/djinn-replay/reviews/critical_code_audit_20260910/gpu_runtime/REVIEW.md)
  and [scope corrections](/mnt/djinn-replay/reviews/critical_code_audit_20260910/gpu_runtime/SCOPE_CHECK.md).
- [State and lifecycle review](/mnt/djinn-replay/reviews/critical_code_audit_20260910/state_lifecycle/REPORT.md).
- [Transport and systems review](/mnt/djinn-replay/reviews/critical_code_audit_20260910/systems/REVIEW.md).

The supplements deliberately preserve and narrow earlier review wording; the
scope in this synthesis takes precedence. Source paths and line numbers below
refer to the reviewed commit. P1 means a high-priority correctness/availability
repair for the stated path, not that every default workload hits it. P2 means a
more conditional failure or a resource/contract defect requiring repair before
that capability is relied upon.

## High-priority findings and exact exposure

| ID | Finding and observed consequence | Source and scope |
|---|---|---|
| F8 / P1 | **Public `djinn.execute_model()` fails before execution.** Tiny ordinary modules raise `ModuleNotFoundError: No module named 'djinn.server.block_compiler'`, including `use_cache=False` and `use_blocks=False`. | [`djinn/__init__.py:479–480`](../../djinn/__init__.py). Actual public API calls, no network/CUDA setup. This earlier failure prevents claiming that its default cold execution reached the graph-cache bugs below. |
| S1 / P1 | **Ordinary models can receive the same identity while producing different results.** Two independent eval BatchNorm models differing only in running mean get the same default private fingerprint. The actual registration handler reports `already_registered` and retains the first model: approximately **+1 instead of −4**. | [`fingerprint_policy.py:508–521`](../../djinn/core/fingerprint_policy.py), [`enhanced_model_manager.py:141–146`](../../djinn/core/enhanced_model_manager.py), [`server.py:1767–1781`](../../djinn/server/server.py). Full direct ModelCacheV23 conflict checking correctly rejects the second model; the earlier cache hit bypasses it. No forged fingerprint is needed. Pinned-HF identity is a separate path. |
| F1 / P1 | **SubgraphCache returns a plan still bound to old inputs.** A fresh `add([10],[20])` receives the cached graph for `add([1],[2])`; dispatching its operation returns **3 instead of 30**. Shape and kwargs changes also collide. | [`frontend/graph/subgraph_cache.py:58–93,132–168`](../../djinn/frontend/graph/subgraph_cache.py), [`lazy_tensor.py:2486–2640`](../../djinn/frontend/core/lazy_tensor.py). Unconditional in configured legacy remote materialization; local materialization bypasses it. CPU component result plus traced production input assembly, not an end-to-end RPC. BROAD legacy scope; STRICT may refuse the probe's missing captured identities. |
| F2 / P1 | **SimpleExecutor changes native dtype semantics.** FP32 `[1]` plus FP64 `[16777217]` returns FP64 **16777216 instead of 16777218**. Mixed-dtype matrix multiplication succeeds where native PyTorch rejects it. | [`executor.py:723–772`](../../djinn/server/executor.py). Actual `execute_subgraph` entry with tiny CPU tensors. Blanket conversion to the first operand dtype loses information; casting the result back does not restore it. Not the native-HF continuation executor. |
| F3/F4 / P1 | **Legacy LazyTensor loses in-place writes and lies about layout.** Discarding `x.add_(2)` leaves `x` unchanged. A transpose reports contiguous strides `(2,1)` instead of native `(1,3)`. | [`lazy_tensor.py:1732–1741,3555–3587`](../../djinn/frontend/core/lazy_tensor.py), [`automatic_dispatch.py:209–217,272–309`](../../djinn/frontend/core/automatic_dispatch.py). Actual public LazyTensor operations. These affect values and client control flow before a worker can enforce an operator policy. RemoteTensorV2 has a separate positive loopback control. |
| F5/F6 / P1 | **Graph concurrency is unsound.** Sibling async tasks inherit one mutable GraphBuilder and overwrite each other's root. Separately, RWLock's last reader notifies a different Condition from the one a writer awaits, leaving that writer blocked. | [`graph_builder.py:130–131,186–196`](../../djinn/frontend/core/graph_builder.py), [`graph_cache.py:62–93`](../../djinn/server/graph_cache.py). Deterministic real object/thread/task probes. The lock finding is a component defect; the broken `execute_model` import above means no default public execution deadlock was established. |
| M1 / P1 | **Client cancellation has no bounded completion under backpressure.** An actual RPC wrapped in a 50 ms timeout is still unfinished after 300.87 ms, with close started and 8,214,336 unsent bytes. | [`coordinator.py:1553–1561,1622–1628`](../../djinn/core/coordinator.py). Real nonreading loopback peer and real RPC helper. The unbounded `wait_closed()` finalizer prevents timeout completion. The normal model path uses this helper; the external experiment process guard remains a separate bound. |
| M2 / P1 | **The exposed tensor TCP sender and active server disagree on framing.** A two-element CPU send returns `True` while the actual server responds `Invalid protocol: 0x00 is not supported`. | [`tcp_transport.py:82–96,179–212`](../../djinn/wire/transport/tcp_transport.py), [`server.py:987–1012`](../../djinn/server/server.py). Real loopback sender/dispatcher. The sender emits transfer-ID length first; the receiver expects message type first. This older tensor/operation route is separate from the working model RPC. |
| G1 / P1 | **Cancelling the actual KV transition releases GPU exclusion while its copy thread continues.** After that thread completes, the manager still says swapped but has neither installed KV state nor a host-pool mapping. | [`kv_session_manager.py:652–687`](../../djinn/server/multi_tenant/kv_session_manager.py), [`host_swap_pool_v2.py:537–548`](../../djinn/server/host_swap_pool_v2.py). Real manager/pool/guard; only CUDA allocation replaced by a blocking CPU allocation. This proves lost authoritative mapping and premature guard release, not a CUDA hardware race. Default QoS decouples ordinary request-waiter cancellation; an actual transition cancellation or the QoS-disabled route is required. No default disconnect trigger was established. |
| S3 / P1 | **State import can commit after its lease is cleaned.** A barrier between reference registration and final publication lets cleanup complete first; import then reports success and leaves an orphan entry. A second cleanup removes nothing. | [`persistent_state_store.py:1110–1135`](../../djinn/server/persistent_state_store.py), [`session_manager.py:447–542`](../../djinn/server/session_manager.py). Real session/store with a deterministic thread interleaving. This state-transfer path is outside the actual-13B episode. |
| G2 / P1, optional legacy | **Ring relocation corrupts live bound module views.** After a model moves and another model reuses its old bytes, its real CPU forward returns **3 instead of 2**, even though the canonical ring view still contains 2. | [`weight_hooks.py:221–287`](../../djinn/backend/runtime/weight_hooks.py), [`ring_buffer.py:1602–1618,1801–1813`](../../djinn/backend/runtime/ring_buffer.py). Real restore and defrag API counterexamples. No default end-to-end old ring-switching trigger was established; default old-ring configuration is off, its wrapper has additional integration gaps, and primary guarded retirement detaches/rebinds correctly for this particular hazard. |

The important distinction in G1 is *authoritative ownership*: transient physical
copies may still exist in a thread/Future or allocator, but the supported manager
interfaces cannot recover them. Under terminal close, destroying that session is
intentional; prematurely releasing exclusion over unfinished work still is not.

## Additional confirmed defects and capacity limitations

| ID | Evidence | Required direction |
|---|---|---|
| S2 / P2 | Repeating `persist` for the same owner/ID replaces the StateEntry while a borrower still pins the old entry. Release and inventory observe only the new entry; a normal `write` control correctly waits. `persistent_state_store.py:218–234,296–326,813–843`. | Preserve entry/generation ownership across replacement and drain every displaced borrow/event. This is a reproduced quiescence/accounting violation, not demonstrated CUDA use-after-free. |
| S4 / P2 | Export then close leaves the session freeze and full payload bundle retained. Reusing the same session ID with a newer epoch still refuses persist. `persistent_state_store.py:851–865,952–1044,1156–1162`. | Own freezes by incarnation; abort/reclaim terminal transfer state while retaining bounded retry receipts. Internal retained bundles are different from immutable external research artifacts. |
| S5 / P2 | Session creation publishes ACTIVE before arena reservation. A second creator and ref registration succeed, then reservation failure removes that acknowledged session. `session_manager.py:242–289`. | Use an INITIALIZING state and atomically publish a committed incarnation; roll back that exact admission. |
| S6 / P2 | Cancelling one waiter on a shared model-switch Future cancels a surviving peer even though the owner restores successfully. `model_switch_coordinator.py:193–208`. | Shield each waiter from cancelling shared completion; keep owner setup and cleanup in one lifetime scope. Optional older switching component. |
| S7 / P2 | Default private BF16 model fingerprinting raises `Got unsupported ScalarType BFloat16`. `fingerprint_policy.py:500,521`. | Hash canonical contiguous byte views with names, dtype, shape and complete persistent state; avoid NumPy's unsupported numerical conversion. |
| G3 / P2 | Primary Text registration of FP32 scalar weight plus int64 buffer fails on byte offset 4 and consumes 12 bump bytes despite rejecting the model. `unified_vmu.py:243–244,270–272,406–421`. | Validate and align each distinct tensor and model start before reserving; account padding/aliases and safely abort failures. Actual pinned Llama geometry avoided the problem. |
| G4 / P2 | A 16-byte old model-swap pool retains 32 bytes of per-model backing after repeated restore/evict; `clear()` reports zero but keeps both buffers. `model_weight_swap_pool.py:308–340,404–435,844–920`. | Charge actual owned and pending backing, then implement bounded reuse or completion-safe release. CPU fixture substitutes pageable allocation; actual pinned-RAM high water was not measured. |
| M3 / P2 | Cache-presence hints remain positive after simulated eviction and even after a forced query reports absence. `cache_query.py:111–147`. | Scope hints to worker incarnation, replace refreshed truth and require receiver miss recovery. No full network eviction/wrong-output case was claimed. |
| M4 / P2 | After explicit older ModelRegistry registration, a fresh int64 `[7]` input receives the FP32 `[2]` `Linear.bias` identity through Python-ID reuse of a temporary `.data` wrapper. `model_registry.py:129–132,173–178`. | Validate weak-reference referents and storage/model generations; no raw Python-ID-only identity. No automatic production registration caller for this older registry was found. |
| F7 / P2 | Local MaterializationOptimizer raises `No module named 'djinn.server.frontend'` and falls back. Its sequential loop also has an incorrectly dedented execution body. `materialization_optimizer.py:144,167–226`. | Refuse/disable the incomplete optimizer until a complete multi-node route works; correcting its imports alone is insufficient. |

S1 also has two separately reproduced nondefault variants: sampled digest mode
accepts changed bytes outside the sample, and the ring-selected registration
branch returns on fingerprint before the full resident content check. Validate
identity before choosing placement. Samples can find candidate matches; they
cannot authorize sharing newly offered unchecked contents.

Smaller findings are retained in the detailed reports: a dictionary shadows
`WeightNameRegistry.param_to_modules`, bias registration is skipped, the old
queued streamer's advertised chunking sends the whole weight then breaks, and
the tensor TCP CUDA branch calls unsupported `Tensor.cpu(non_blocking=True)`.
Do not promote these exposed helpers into evidence of functioning optimizations.
The absence of callers or default activation lowers their immediate priority.

## Efficiency: measured costs versus source-level concerns

There were **no new GPU performance measurements** in this audit. The
[sealed response optimization](RESULTS_H100_RESPONSE_OPT_20260910.md) remains the
latest before/after evidence: **45.3–48.0% lower episode latency**, two clean
observations per build/cut, with all full outputs and unchanged tolerances.
That comparison was original versus optimized Djinn. Baselines were not
reacquired, and it does not establish an optimized win over them.

The separate optimized cut-39 identity diagnostic gives this nonoverlapping
critical-path partition, in milliseconds:

| Interval | Measured time |
|---|---:|
| Executor through complete CPU output | 18.365 |
| Response serialization | 282.324 |
| Serialization end to first write | 0.125 |
| First write to complete client body | 301.803 |
| Owning CPU decode | 216.162 |
| Remaining dispatch/return gaps | 7.434 |
| **Complete client return** | **826.214** |

Serialization plus decoding account for about **60%** of this observation;
delivery/assembly accounts for about **37%**. The latter is not pure network
bandwidth. The [prior CUDA profile](RESULTS_H100_PROFILE_20260910.md) found the
same suffix kernel multiset and about 6 ms kernel activity for Djinn and the
capable retained baseline in the selected request. These measurements support
working next on byte movement and representation, not speculative kernel
rewrites. No extrapolated speedup is assigned to any audit recommendation.

Additional source-level costs need separate measurements in their own paths:

- Tensor Process snapshots **all distinct shared R storage** before each
  execution and compares it afterward (`tensor_process_runtime.py:696–705,728–746`;
  `compiler_selective_capsule.py:455–479`). This makes small updates pay work and
  temporary capacity proportional to shared state size. The snapshot precedes
  the `allocated_before`/peak reset, so `W_bytes` excludes that allocation.
  Account this guard storage separately in admission and resource reporting;
  do not read `W_bytes` as total transient memory. Removing the immutability
  check without an equivalent effect/certification guarantee is not a fix.
- The persistent store retains transition receipts until session cleanup, and
  receipts can contain full CPU result tensors. It has no receipt-byte/entry
  quota comparable to Tensor Process's explicit replay limits. Prepared export
  payloads add another retained-memory source. Define replay windows or
  acknowledgements before reclaiming correctness evidence.
- Generic request handling accepts bodies up to 100 GiB, accumulates the whole
  bytearray and copies to bytes before later flow admission
  (`server.py:1105,1145–1179,1404`). Chunk size does not bound aggregate request
  memory. Output queue limits likewise do not bound serialized bodies, owning
  decoders or simultaneous requests. No overload/OOM test was run.
- `OptimizationExecutor` marks `fusion_applied` when it identifies semantic
  groups but leaves `optimized_request` unchanged; comments explicitly defer
  real fusion (`optimization_executor.py:191–217`). Its registry integration
  does not install remote handles (`351–374`). These flags are not evidence
  of fewer kernels or eliminated transfers.
- Global GPU serialization, conservative arena synchronization and retained
  immutable state copies impose real costs. Some are current safety contracts.
  Repeated parameter/config scans may be cacheable, but no measured dominant
  latency was attributed to them. Successful Text unload intentionally does
  not reclaim bump regions while views may survive; model churn therefore has
  a capacity cost distinct from the failed-registration leak above.

## Design and thesis assessment

Explicit retained state, version/owner checks, controlled intervention and
observable physical lifecycle are useful system mechanisms. The qualified
continuation path demonstrates that bounded combination. A capable retained
baseline can also avoid prefix computation; reuse alone does not establish
Djinn's comparative advantage. A future claim must identify the additional
state/lifecycle operation Djinn makes cheaper or more capable under matched
endpoints, then measure that advantage. The present audit supplies no new
application result or campaign justification.

The recurring engineering problem is disagreement between layers. A structural
cache stores concrete invocations; a fingerprint omits inference state; a
coroutine stops owning a copy before the copy ends; a relocation updates an
offset without updating its users; and one sender implements a different
protocol from the active listener. Several partially integrated execution,
transport and identity paths coexist. Passing tests of one layer or route do
not establish agreement at those boundaries.

There is also substantial defensive code worth preserving. The inspected
HybridExecutor waits for input placement and output completion before stack
reuse, including failure cleanup. Current block streaming has source/slot
validation and RAW/WAR events. The GPU mutex handles cancellation during lock
acquisition; its callers must still join their own work. Primary guarded ring
retirement detaches owners. Persistent writes, versioned CAS, stable lock
ordering and many epoch publication guards are sound in the tested cases.
Continuation validation enforces owner/model/adapter/role/version binding and
reusable originals. The findings identify gaps, not a reason to remove those
protections in pursuit of latency.

## Repair sequence and acceptance criteria

1. **Define and enforce supported routes.** Make public execution flags behave
   as documented; refuse or retire incomplete older transports/optimizers.
   Disable bound-input graph reuse until it caches immutable plans with fresh
   arguments. Publish one capability table per execution route, rather than
   treating BROAD, STRICT, RemoteTensorV2 and native-HF as interchangeable.
2. **Repair identity and PyTorch semantics.** Include complete persistent model
   state; validate identity before cache/placement shortcuts. Preserve native
   dtype promotion/errors, layout, mutation and alias/version semantics, or
   explicitly refuse unsupported operations. Do not replace these guarantees
   with per-request bulk hashing.
3. **Make lifecycle transitions atomic and owned through completion.** Join
   copy workers/events before guard release; publish imports under a live epoch
   guard; preserve borrower generations; finish admission before ACTIVE; scope
   transfer freezes and replay metadata to incarnations. Fix shared Future
   cancellation and use one correctly synchronized cache lock. Keep old ring
   relocation unsupported until owners can be quiesced and rebound.
4. **Bound actual resources and transport outcomes.** Align/prevalidate Text
   layouts, charge retained/pending host storage and guard copies, and admit
   large messages before buffering. Use one framing implementation with an
   acknowledged result, one request deadline and bounded cleanup. Preserve
   replay semantics when an interrupted operation may already have committed.
5. **Then optimize the measured response path.** Reduce owning serialization,
   receive assembly and decode copies only with explicit buffer lifetimes and
   malformed/partial-frame tests. Keep complete `[1,2048,32000]` FP32 owning
   CPU-client logits, all identity/intervention/lifecycle checks and existing
   tolerances. Compare every affected arm at the same endpoint in a newly
   specified bounded qualification/pilot; do not reuse historical baseline
   timings as a new optimized comparison.

Each repair needs a regression at the boundary that failed: fresh requests
through cached plans, production sender joined to receiver, live modules after
storage reuse, real borrowers during replacement, or cancellation during a
blocked copy. Happy-path counters and canonical pointer-map checks are
insufficient. No runtime repair or new campaign was launched by this audit.

## Validation, custody and limits

The existing isolated interpreter was reused: Python **3.11.16**, torch
**2.8.0+cu128**, torchvision **0.23.0+cu128**, Transformers **4.44.2**, NumPy
**2.4.6**, 65 resolved distributions. Full selected environment and hardware
commands/output are in [provenance.json](/mnt/djinn-replay/reviews/critical_code_audit_20260910/provenance.json).
No packages or drivers were changed. Probes used hidden CUDA and one CPU math
thread. The idle host has an H100 80GB HBM3, UUID
`GPU-5bc75ea5-1684-b170-75cc-24e62f75f293`, driver **580.178.04**, MIG disabled,
81,559 MiB total/81,079 MiB free and no listed GPU compute processes. Host RAM
is 247,000,240,128 bytes, no swap; the artifact mount had about 191 GB free.

Focused regression outcome: **143 passed; 2 failed with CUDA deliberately
hidden; 1 GPU test deselected**. The two failures are CUDA-dependent receipt
tests in `test_capability_policy`, before their receipt assertions; they remain
failed captures and are not claimed as qualified. The passing counts are
12 GPU-guard/reservation/bridge tests, 71 state/Text/Tensor-Process/flow tests,
and 60 frontend/dispatch/semantics tests. Exact module lists, commands and
logs are in the detailed reviews. The full suite was not run.

The integrating reviewer repeated all four specialist probe scripts in fresh
directories. The first copied `probe_extra.py` lacked its sibling `probe.py`
fixture; that import failure is preserved. Repeating with the unchanged sibling
dependency succeeded. All completed repetitions assert the reported defects,
not repaired correctness. Earlier ring fixture failures and exploratory
frontend attempts are also preserved. See
[independent recheck records](/mnt/djinn-replay/reviews/critical_code_audit_20260910/independent_recheck/results.json)
and [corrected dependency run](/mnt/djinn-replay/reviews/critical_code_audit_20260910/independent_recheck/state_lifecycle_probe_extra_with_dependency/run.json).

Commands for the bounded probes are recorded verbatim in their reviews. A
repeat should use a fresh artifact directory; several scripts intentionally
refuse to overwrite results. The top-level `record_provenance.py` records only
selected nonsecret metadata, never environment credentials. The runtime source
manifest hashes all **288 tracked `djinn/` Python files, 103,965 lines**, for
custody; this is not a claim that every line was audited.

Reviewed areas were the selected launch/execution path, generic frontend and
dispatch, model identity/cache, wire framing, GPU/VMU/storage ownership,
KV/persistent state, session/transfer/replay lifecycle, and selected scheduling
and optimization integration. No full checkpoint was loaded during the audit.
No new CUDA concurrency/event stress, allocator pressure, multi-GPU, production
load/fairness, training/autograd or exhaustive operator qualification was run.
Potential cross-stream publication concerns remain unverified. Historical
design comments and speedup labels are not treated as current measurements.
