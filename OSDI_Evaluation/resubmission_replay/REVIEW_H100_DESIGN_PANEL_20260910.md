# Djinn design review after the first H100 performance profile

Date: 2026-09-10. Reviewed source: `d83fae430dbd9cbaaa5597c1a6e2881af1d0b761`.
This is an advisory review and proposed implementation sequence, not a new
performance result or authorization to launch a campaign.

Three independent review agents took systems-research, networking-architecture
and performance/correctness perspectives. A second round challenged their
proposals on baseline fairness, ownership, compatibility and experimental scope.
The main agent checked their source references and ran small CPU characterizations.
These are analytical review roles, not a claim of consultation with external people.

## Recommendation

Keep the qualified continuation/lifetime semantics. Repair complete-output
delivery in the ordinary EXECUTE_MODEL path, starting with two small changes:
avoid disabled receipt work and eliminate outer-frame reconstruction. Then
reduce the remaining representation copies through explicit storage ownership.
Qualify efficient output materialization for both baselines before presenting
an improved Djinn-versus-baseline ratio as a comparison of efficient systems.

The missing architectural boundary is an **owned, bounded result transfer**.
Djinn currently manages persistent GPU state explicitly but repeatedly acquires
ownership of its exported values by copying them into new Python byte objects.
Generality does not require those copies. A response should retain its semantic
metadata separately from tensor storage and carry an explicit readiness and
buffer-lifetime contract through delivery.

The panel agrees on the direction; it rejects a promise that Djinn will beat an
equally optimized retained worker. The goal is an efficiently implemented,
measurably scoped lifetime abstraction. The retained thesis does not require
winning every specialist comparison.

## What the measurements establish

The [profile report](RESULTS_H100_PROFILE_20260910.md) is the numerical authority.
At cut 39, the light identity request takes 1811.18 ms for Djinn and 329.10 ms for
retained. Completed executor work takes 18.34 versus 158.37 ms; afterward Djinn
takes 1791.99 ms versus 170.59 ms. The post-executor difference dominates.

| Finding | Evidence | Design implication |
|---|---|---|
| Serialization 311 ms; decode 233 ms | Directly traced inclusive spans | Avoid redundant transitions between tensor storage and owning bytes |
| Pre-write gap 301 ms | Measured interval; two outer copies visible in code | Remove outer reconstruction; do not label the whole gap measured memcpy time |
| Write start through complete receipt 759 ms | Aligned worker/client clocks | Address buffered delivery; do not call this pure network time |
| Client digest 181 ms with disabled receipts | Direct span plus sink/call-site inspection | Guard receipt argument construction before hashing |
| Same 54-kernel name/count multiset, about 6.02 ms | Separate heavy CUDA traces | Suffix kernel optimization has little support as the first intervention |
| Extra state copies about 0.015 ms | Separate heavy D2D events | Preserve working-copy isolation |
| D2H about 9.17 ms pinned versus 149.29 ms pageable | CUPTI destination labels and durations | Current executor advantage includes unequal materialization quality |

These are bounded observations. Removed spans cannot simply be summed into a
predicted speedup; allocations, buffer reuse, overlap and backpressure interact.
Whole-run worker RSS includes loading and setup, so its difference cannot be
assigned entirely to response buffers.

## Research thesis: retain it, identify what actually implements it

The authority is [master plan §14.41](../../DJINN_RESUBMISSION_MASTER_PLAN.md),
especially lines 6366–6378 and 6394–6395. It retains separation of shared-model,
private-state and execution lifetimes from client-process residency. Named
adapters, specialized backing and disclosed losses against specialists are
allowed. Older strategy documents do not reopen application discovery or impose
a new contribution prerequisite on this replay.

A maintained map should accompany current claims:

| Property on the selected path | Producer/consumer or physical implementation | What remains outside this evidence |
|---|---|---|
| Model residency independent of the client | Registration and worker model cache; HybridExecutor placement | General optimal placement, arbitrary multi-tenant scheduling |
| Reusable owner-bound private state | Continuation handles, versioned store borrowing, park/restore/close | Unique capability unavailable to a competent actor |
| Immutable reusable originals during intervention | Working copies in ContinuationExecutor; identity-after checks | A reason to remove copies for this measured bottleneck |
| Completed CPU output | Materialization plus completion-event wait | Merely issuing an asynchronous copy is insufficient |
| Independent client values | Owning decoder and five outputs retained through close | Scratch-buffer reuse or lazy handles as substitute endpoints |
| Text/Data/Stack distinctions | Bounded residency and state managers; native HF activation allocation | Proof of one unified physical manager for all state/activations |

Sources: [continuation executor](../../djinn/server/continuation_executor.py),
[hybrid executor](../../djinn/server/hybrid_executor.py),
[baseline policy](whitebox_13b_actual/native.py), and the accepted qualification
and physical-lifecycle receipts linked from the profile report.

This experiment can demonstrate correct reuse versus recomputation and quantify
the cost of Djinn versus a capable retained implementation. Both retained arms
already perform the same suffix work. Response repair does not establish unique
prefix reuse, arbitrary PyTorch transparency or a scheduler advantage. A result
near a specialized worker, with explicit services and overhead, can still be
useful evidence for the retained architecture. The repair itself is engineering
support for that evaluation, not a replacement research thesis.

Do not invent an acceptable-overhead percentage after seeing the repair. If the
scenario has a prospective responsiveness/resource requirement, evaluate it.
Otherwise report absolute milliseconds, ratios, CPU and memory costs and their
variation. “Competitive” remains an interpretation to justify, not an automatic
PASS label.

## First implementation milestone

Keep separate commits and CPU controls for the two changes. They do not require
two separate GPU campaigns.

**1. Gate receipt construction when recording is disabled.**
In [coordinator.py](../../djinn/core/coordinator.py), lines 1562–1574 and
1596–1608, guard both request and response receipt argument construction with
the existing enabled predicate. The sink's early return in
[traffic_accounting.py](../../djinn/wire/traffic_accounting.py):90 happens after
Python evaluates the digest. The server already checks enabled recording before
its corresponding response call.

Require zero digest calls and no receipt writes when disabled, and equivalent
content identity, categories, byte counts and error behavior when enabled.
Dynamic timestamps naturally differ; canonical payload identity must not.
This removes an identified operation, not a wire-integrity check. It leaves most
of the measured deficit.

**2. Remove outer-frame reconstruction, retaining immutable serialized bytes.**
At [server.py](../../djinn/server/server.py):1642–1657, replace the large
`bytearray` construction and its conversion to `bytes` with the nine-byte outer
header followed by bounded views into the existing serialized body. Keep the
one-request connection policy, serializer API and public owning decoder.

Use an explicit configured write chunk and transport high-water limit. One
reasonable initial engineering configuration is a 1 MiB chunk and 1 MiB high-water
limit, with a checked queue bound of the watermark plus one chunk and framing
slack. This is a proposed bound, not an experimentally optimal chunk size. Freeze
the selected values before measurement; do not sweep until a favorable ratio
appears. Bounded StreamWriter writes may still copy; do not advertise kernel
zero-copy or assume fewer writes mean fewer syscalls.

Retain the immutable response owner until transport buffer consumption is
complete, or the connection has aborted and transport work is quiescent.
`drain()` is backpressure progress, not client receipt or a universal ownership
release fence. Bounded connection-close completion is a conservative lifetime
choice for this initial one-request implementation.

There is no need to introduce borrowed tensor payloads, a pinned pool, a new
network protocol or a concurrency architecture for this first milestone.
Preserve the existing exclusive serialized experiment and host-resource limits.
Continue based on remaining cost and implementation risk, not merely whether
Djinn crosses the old pageable baseline.

## Next representation changes, separately reviewable

**A smaller decoder step before a new receiver.** Replace only the intermediate
tensor-payload bytes slice with a contiguous byte memoryview, retaining the
existing NumPy `.copy()` in the dtype codec. This removes one full-payload copy
while preserving final independently mutable outputs and the public decoder's
owning semantics. It leaves the complete StreamReader body and the final owning
copy in place. Use a bytes-only fast path or a copying fallback for mutable
inputs; a concurrent mutation of a borrowed bytearray would otherwise change
snapshot behavior. Do not convert the whole parser input to memoryview, because
the metadata parser still calls `.decode()` on its slices.

The engineering reviewer tested an in-memory variant over 21 small valid cases
and five malformed-frame cases without editing production code or initializing
CUDA. Eighteen tensor cases check exact values/metadata and applicable ownership
independence; three container/custom cases check successful decoding and metadata
only. This supports feasibility, not full qualification or a measured saving.
The 156.68 ms difference between the traced decoder and its nested tensor codec
includes the slice and other work; it is not a guaranteed improvement. A bounded
CPU A/B should decide whether to take this small change before the larger
receiver redesign. The new observer must count contiguous byte views with
`nbytes` rather than forcing them back into bytes or dropping their byte count.

The target internal interface is conceptually:

```python
EncodedResponse(
    total_bytes=...,
    segments=(small_header, small_metadata, tensor_byte_view, ...),
    owners=(completed_cpu_tensor, ...),
)
```

The segments must concatenate to the existing wire bytes. The object carries
strong backing references and the declared storage-stability obligation. It is
not just a tuple of memoryviews with unspecified lifetime.

```mermaid
flowchart LR
    E[Native suffix] --> C[CPU materialization and completion fence]
    C --> O[Owned response: metadata and tensor segments]
    O --> S[Bounded sender]
    S --> P[Bounded incremental frame parser]
    P --> B[Fresh final CPU storage]
    B --> V[Complete validation]
    V --> A[Publish independent application tensor]
```

**Segmented sender.** Centralize tensor-view formation with the existing dtype
registry. Preserve BF16 bit representation, exact tensor shape and slice, scalar
and empty behavior, and supported integer/bool cases. Contiguity does not imply
zero storage offset. Never send the entire underlying storage when the logical
tensor is only a view of it. Noncontiguous values or callers that cannot promise
stable storage need an explicit normalization/snapshot path and its accounted
cost. Keep `serialize_execute_response(...) -> bytes` as a compatibility API;
changing it silently into a borrowed view would change snapshot semantics.

**Owning receiver.** Allocate the final fresh mutable CPU backing once and fill
it directly. Validate frame limits, metadata bounds, dtype, dimensions, product,
byte count and aggregate resource limits before allocation. Publish only after
the complete frame is received and validated. Each response must remain
independent while the client holds all five outputs; that required storage is
1250 MiB per episode even with efficient transport.

Keep the public `deserialize_execute_response(bytes)` ownership contract.
[test_response_single_tensor_join.py](../../tests/test_response_single_tensor_join.py):139–152
requires independently mutable results from repeated decoding. Returning
`torch.frombuffer` over immutable bytes or reusing one scratch buffer is invalid.
A new internal ownership-transfer API can instead hand a fresh receive backing
to exactly one result.

The new receiver must own its socket from connection creation. Mixing raw
`recv_into` with an existing StreamReader is unsafe because the reader may have
already prefetched payload bytes. Similarly, do not let a raw sender and an
asyncio transport independently write the same descriptor. Use one transport
owner and one framing implementation, not a special Llama/13B side protocol.

**Output memory admission.** Before claiming bounded behavior with concurrent
responses, slow readers or reusable output pools, add separate per-request,
per-client and global output-byte reservations. Existing execution credits are
released at [server.py](../../djinn/server/server.py):1547–1551 before response
delivery. They do not bound outstanding output storage. Charge result storage,
metadata, necessary staging and queued transport bytes; pinned pools must charge
cached/reserved pages as well as active allocations. A slow reader should hold
an output reservation, not the global GPU execution mutex.

## Traps the review found

**The existing scatter/gather helper is unsafe to adopt unchanged.**
[HybridTransport](../../djinn/core/transport.py):111–125 retries all original
buffers after a partial `sendmsg`. Short writes are legal. Its fallback also
retries `sendall` after ambiguous partial progress. Correct code needs a byte
cursor, bounded deadline and an abort policy when progress is unknowable; it
must never resend an already accepted prefix on the same framed stream.

The main review reproduced both defects with fake sockets and no GPU/network:
for an intended 2609-byte frame, the helper reported 2609 while the modeled wire
contained 2616 bytes after a seven-byte partial `sendmsg`; the fallback emitted
2612 after three bytes of progress followed by an injected error. The engineering
review independently reproduced the sendmsg case. This is a helper defect and
an adoption blocker, not evidence that the profiled EXECUTE_MODEL path used it.

The separate [TCPTransport](../../djinn/wire/transport/tcp_transport.py):112 has a
different transfer-ID/metadata/tensor protocol and a `.tobytes()` fallback. Its
comments do not establish a ready-made low-copy EXECUTE_MODEL replacement.
Extract qualified principles and reusable code only after verifying the actual
protocol, offset and completion behavior.

**Segmentation can change receipt identity without changing wire bytes.**
`frame_payload_sha256` prefixes the length of every argument. Passing header
and body as separate arguments gives a different digest from the old one-body
call. Preserve the logical body's single length prefix, then update its hash
incrementally with segments. The CPU characterization confirms that this equals
the legacy single-frame digest; arbitrary transport chunking must not affect it.

**Streaming changes failure handling.** Before response transmission begins, a
typed error frame is possible. After it begins, abort on failure; do not append
another error frame to a partial response. The generic error path at
[server.py](../../djinn/server/server.py):1685 needs an explicit response-started
state if used by a streaming implementation. Cancel/join pending transmission
before releasing borrowed storage, wait for CUDA writes before reusing D2H
destinations, discard partial client tensors, and release reservations exactly
once. Reply loss must not introduce automatic re-execution of state mutations.

## Baseline improvement and the comparison contract

In a separate change, qualify correctly synchronized bounded pinned output
materialization for both retained and recompute. Account for allocation,
pinning, pre-touching, caching and reuse under the same prospectively stated
timing and resource rules. Do not preallocate one arm's output outside timing
while charging another inside. Confirm actual pinning and completion; merely
setting `non_blocking=True` proves neither universally.

The first milestone's old/new Djinn comparison can isolate a transport repair.
A later old/new baseline comparison can isolate materialization. Only the final
comparison of qualified improved implementations addresses their relative
efficiency. A win over the current pageable baseline must not be presented as
the optimized frontier. Conversely, a tie with a specialist does not invalidate
the retained architectural thesis by itself.

## Qualification and bounded causal evaluation

CPU gates should exercise exact legacy bytes, supported dtype bit patterns,
offset/noncontiguous tensors, repeated-decode independence, mutable producer
lifetime, fragmented/short reads and writes, EOF, disconnect, cancellation,
malformed geometry, allocation refusal, enabled/disabled accounting and slow
readers. Include the full 250 MiB loopback body; tiny mocks do not expose these
allocation and backpressure costs. Preserve existing accepted inputs and tests.

For the first milestone, CPU-qualify original, digest-only and digest-plus-framing
variants. After freezing the combined candidate, obtain fresh five-cut H100
qualification, then one explicitly bounded original/combined comparison with
the existing warmup and full endpoint, and prospectively counterbalanced order
such as AB/BA. Heavy profiling stays separate. Freeze repetitions, time limits,
abort conditions and write configuration before launch; no automatic six-arm
ablation campaign or repeated retries to obtain favorable timing is proposed.

The observer/reader requires a **new explicit version**. Current
[service_reduce.py](response_attribution/service_reduce.py):169–176 requires one
full-response digest and one combined write, and current qualification admission
requires exact qualified source equality. Bind the new observer to each variant:
original has its old digest/write sequence; digest-only has no disabled digest;
bounded framing has the exact header and ordered chunk lengths on the same
socket, summing to the complete frame. Reject missing, extra or reordered bytes,
wrong sockets and early completion. Do not merely make old gates optional.
Keep old captures/readers immutable and bind new runtime sources to new accepted
qualification; two-cut diagnostics are not five-cut qualification.

The next diagnostic should add narrowly scoped frame-construction and receive-
allocation measurements, CPU time, page faults, queue occupancy and response-
phase memory peaks. Expensive sampling belongs in separate runs. The current
baseline observer takes clock readings per recv_into even though it aggregates
events; thousands of reads make a controlled instrumentation on/off comparison
necessary for small effects. Report client completion and executor completion
separately, preserve failed captures, and do not add overlapping spans or equate
logical copy counts with hardware DRAM traffic.

## Scope and artifacts

Connection pooling, RDMA, a new compiler, removal of GPU exclusion, speculative
state-copy elimination, broad transparency work and a 70B/L4 campaign are not
responses supported by this bottleneck. The panel proposes no manuscript edit,
new application search or restoration of historical speedup claims.

No production code changed and no GPU work ran during this review. The only new
execution was CPU characterization of helper semantics. Source hashes, code and
three passed helper-characterization assertions are in
`/mnt/djinn-replay/reviews/h100_design_panel_20260910/` as
`characterize_helpers.py` and `characterization.json`. The small in-memory
decoder variant is recorded separately as `decoder_view_characterize.py` and
`decoder_view_characterization.json`. The prior sealed H100 profiles remain
under `/mnt/djinn-replay/runs/h100_profile_v1`.
