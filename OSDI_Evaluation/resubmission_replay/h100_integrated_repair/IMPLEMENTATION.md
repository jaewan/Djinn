# Integrated repair: scope and compatibility

The measured response path motivated this change. Runtime repairs also enforce
the same ownership rule at model registration, state publication, memory
transitions and result delivery. The prospective acquisition contract is in
`WORK_PLAN.md`; this document describes implementation, not measured speedup.

## Complete output delivery

`ModelExecutionSerializer.serialize_execute_response_segments` emits existing
wire-v2 metadata and readonly tensor byte views while retaining their backing.
It validates aggregate size, device, dtype and geometry before any layout copy.
The existing bounded writer sends these parts without a complete joined body.
The coordinator's model RPC receives into fresh final Torch CPU storage with
`sock_recv_into`, then publishes only a complete validated result. TCP_NODELAY
matches the previous asyncio transport. Existing bytes codecs remain available
for compatibility and the measured A control.

This removes the four explicit complete-payload conversions/copies in the
selected contiguous FP32 result path. It does not remove kernel/socket copies,
page faults, metadata allocations or the required five independent 250 MiB
client outputs. Noncontiguous server results may require one bounded layout
copy; CPU-origin executor results take an independent snapshot. CUDA-origin
results retain fresh D2H backing and the existing completion fence. No result
pool, output memoization or borrowed client storage is introduced.

The result body limit is 1 GiB, metadata 1 MiB, tensor count 256, rank 32,
dictionary key 64 KiB and encoded shape 4 KiB. Supported structures are one
tensor, a flat string-to-tensor dictionary, a tensor sequence (legacy wire tuple
semantics) or None. Other structures fail before framing. Model sockets have
one 300-second request deadline and synchronous close on every exit. Server
body writes retain the existing 60-second deadline, 1 MiB chunks and bounded
queue; close is bounded at five seconds. A failed partial transmission aborts
without appending another frame or retrying execution.

Both comparison workers retain their algorithms and now allocate fresh pinned
FP32 CPU outputs, copy on the producer stream and join a recorded event before
sending. Their receiver fills final Torch-owned storage directly. Actual
pinning and costs are recorded in fresh H100 diagnostics; old baseline timings
are not the comparative result for this change.

## Correctness and resource repairs

- Graphs have invocation-specific bindings. Bound subgraph caches are disabled;
  capture state is task-local, and GraphCache uses consistent locking. Native
  dtype promotion/errors are preserved. Legacy mutation, out= and grad-dependent
  paths refuse before effects; admitted view metadata comes from actual layout.
- Concrete identity includes complete persistent parameters and buffers, dtype,
  geometry and architecture. Weak-owner/version caches avoid repeated full
  hashing for ordinary unchanged models. Public names cannot replace content
  identity. Explicit ghosts never materialize client weights, and registration
  binds them to a verified immutable load. Placement/cache hits validate identity.
- State publication binds the actual lease/incarnation as well as epoch.
  Replacement preserves borrowers; concurrent initialization coalesces before
  admission; export freeze/cleanup and transition replay publication are atomic.
  Replay/export backing has explicit quotas and collision refusals.
- KV transitions own their blocking worker and completion fence through
  cancellation and publication. Updates retire superseded parked versions.
  Ring bindings require the same resident registration generation; unsafe
  relocation of known live bound views refuses. Text layout is aligned and
  prevalidated before publication. Swap admission counts retained and pending
  backing. Tensor Process guard snapshots have separate bounded accounting.
- Cache-presence hints are refreshed from the service, and registry identities
  use weak references and tensor/storage versions. Shared switch waiters cannot
  cancel the shared completion Future.
- Framed ingress reserves memory before body receipt and retains admission
  through dispatch/cleanup. Defaults: 1 GiB maximum body, 8 GiB aggregate buffer
  budget, conservative four-body allowance plus 2 MiB scratch per request.
  `DJINN_REQUEST_MAX_BYTES` and `DJINN_REQUEST_BUFFER_BYTES` permit explicit host
  budgets for larger concrete registrations. These are ingress limits, not a
  whole-process memory guarantee; model/result/state budgets remain separate.

## Explicit compatibility limits

The historical raw TCP tensor-transfer sender has no compatible server protocol
and now refuses before sending. Registered model, subgraph and versioned-state
RPCs remain the admitted routes. Broken materialization compiler/stream routes
refuse instead of returning a misleading result. `djinn.execute_model` defaults
to one ordinary forward (`use_cache=False`, `use_blocks=False`); unsupported
compiler/cache flags refuse explicitly, and the configured remote wrapper route
is preserved. Plain models cannot silently execute locally when remote execution
is configured. Metrics distinguish grouping from actual fusion and report absent
comparison populations as unavailable.

Concrete Transformers binary reconstruction refuses rather than discarding the
offered weights and loading an unrelated pretrained model. Use the pinned ghost
checkpoint route for the selected replay. This does not establish support for
arbitrary modified private Transformers architectures.

Framed `_async_mode` requests and the detached/chunked registration protocol now
refuse before scheduling work; their old lifetime accounting was incomplete.
Synchronous model RPCs and queued complete binary registration retain ownership
through completion. Generic concrete models reconstruct and validate privately
before V23 cache publication. Worker shutdown resolves active/queued request
owners, and cancelled CAS calls join their worker before releasing admission.

These focused repairs do not certify every Djinn route. Remaining limits include
simultaneous forwards on one logical KV session, raw external ring aliases,
broader optional legacy model-switch ownership, arbitrary tensor layouts,
training/autograd, and catastrophic CUDA fence failure recovery. Unsafe `.data`
mutation bypasses Torch version counters and is outside immutable registration.
Pool quotas do not include allocator-private cached pinned pages; process RSS
and GPU resource observations remain required. Focused CPU controls are not
evidence that skipped CUDA cases or these broader capabilities work.

## Validation and evidence

The component control is documented in `CPU_PROBE.md`. It uses one warmup per
variant, then A/B/B/A observations in separate sender/client processes. Every
episode keeps five complete independent outputs through close; saving,
exhaustive validation and hashing occur after timing. New H100 diagnostics and
the existing actual/timing qualification packages preserve independent native
references, exact tolerances, intervention/restore, physical lifecycle and
complete endpoint reduction. Only accepted prerequisites admit the single
exploratory three-arm pilot.

Implementation review receipts and all attempted focused-test logs are retained
under `/mnt/djinn-replay/runs/h100_integrated_repair_v1/`. Historical audit and
performance captures remain unchanged. Final result records must identify the
exact tested commit and distinguish measured observations from projections.
