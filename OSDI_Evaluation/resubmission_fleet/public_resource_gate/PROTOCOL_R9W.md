# R9-W — public shutdown and generation-pressure qualification

Selected 2026-09-09 after the owner authorized the next priorities, using
parallel agents and local resources first. The local A40 is empty; host RAM
is sufficient. No `na1`, installs, commits, cloud, manuscript or full matrix.
Pre-edit source is sealed in `20260909_r9w/prework_v1`.

## Source and execution ownership

Three agents own disjoint shutdown, pressure and independent-audit helpers and
tests. Main owns the public harness integration, targeted retry-history repair,
prospective protocol, GPU scheduling and custody. Every GPU acquisition is
sequential under the existing R9-T locks/monitor. Preserve five-second census,
96-GiB owned-RSS and 8-GiB host-available limits. An ACK is not a shutdown;
actual client/worker exit and final empty census are separate gates. No timeout
relaxation, automatic retry, forced interpreter exit or foreign-process control.

The existing public worker may gain explicit optional evaluation-extension
hooks; ordinary invocation must retain its behavior. Pinned host draining is
harness-only, after real closes, stopped producers, ended asyncio work/default
executor, expired tensor/storage aliases and a final CUDA fence. The private
Torch API is exact-build pinned and invoked once only; live owners, unsupported
API, incomplete work or worker failure cannot grant a drain/qualification.
Event-backed host active-byte counters are not reference-liveness proofs.
Checkpoint loading leaves an actual tqdm progress-monitor thread. Before GPU
execution, select exact installed-build handling: only after serving work ends
and zero real progress bars remain, signal its known stop Event and join within
the existing five-second bound. Unknown/live producers still refuse; do not
ignore the thread or use its unbounded `exit()` join. Capture the installed
monitor implementation as well as Torch sources.

## Preliminary source finding: unsuccessful lookup is not KV history

Before GPU work, the actual manager/binder CPU sequence reproduces this defect:
get/create with no forward gives step1 and accepts fresh input; a second lookup
gives step2 and incorrectly reports SESSION_STATE_LOST although no KV ever
existed. `retry_before_v1` preserves the inspected runtime and raw result; it is
not a wire-admission test. Select a narrow monotone `had_authoritative_kv` flag
on actual creation/update/restore, rather than treating lookup count as proof of
published KV. Preserve the fail-closed rule for genuinely lost/parked state,
including legacy objects without the new field. Add direct production-path CPU
controls before execution; do not avoid the issue by changing the target owner
or silently closing/recreating it after refusal. Any further runtime change
requires a separately stated concrete defect and source/CPU gate.

## Fixed sequence: one acquisition per selected stage

All use Qwen/Qwen2.5-7B-Instruct at
`a09a35458c702b33eeacc393d103063234e8bc28`, FP16/SDPA, batch-one generation,
G2 greedy/no-EOS and the existing 8,192-token R9-S workload/reference. Entire
returned/decoded final vectors, IDs and actual causal prefixes must match the
sealed native evidence. Reuse FP32 likelihood witnesses only for identical
prefix/token pairs under the unchanged 0.05-nat contract; no new FP32 run or
application-quality claim. Every offered response, error and final close stays
in the capture. A failed acquisition is retained and not rerolled.

1. `small`: default/full case0 generate → park → restore → pending+8 tool tokens
   → continue → authoritative close → new shutdown epilogue → actual exit.
   Two responses. This specifically qualifies the new transfer-backed epilogue,
   not a repeat of the old unchanged smoke. It gates the larger acquisition.
2. `fleet`: default/full first visits for cases0..79, each independently generated
   under a distinct session and parked. Observe all80 physical host images
   simultaneously, their distinct allocations, actual payload and reservation.
   Expected logical bytes37,585,551,360; leaf reservation at this geometry70GiB.
   Close79 parked sessions, restore case0 and perform its pending/tool continuation,
   close it and qualify shutdown. Exactly81 responses; onlycase0 completes both
   visits. This is not160 responses or80 completed work histories. No cloned,
   tiled or synthesized replacement images. Default/full avoids making this
   shutdown gate an unselected80-case projection experiment.
3. `pressure`: a fresh worker. Warm the exact opt-in case0 first visit and its
   actual continuation, then close warmup. Create four separately generated
   case0 blocker sessions using that same opt-in request (not four distinct
   application cases). Capture their real disjoint KV and workspace observations.
   Derive R=max(actual current phase high-water, actual request logits floor),
   retaining all observed high-waters and M=2.5GiB. Clear only unused setup device
   cache before planning. Compute one held-ballast allocation targeting driver
   free R+M−128MiB, tolerance32MiB; do not tune after observing outcomes.
   Offer case0 under the target owner: require a decoded RESOURCE_EXHAUSTED
   response with exact numeric boundary and no actual executor/model forward.
   Park all four real blockers. Retry identical input/options/owner once as the
   prospectively selected changed-state control; require real generation and
   pending/tool continuation, full numerical qualification and complete cleanup.
   Exactly eight successful generation responses plus one explicit refusal.

Pressure's **prospective live-device cap is41GiB**, distinct from the old
model-free copy fixture's40GiB. On the44.451-GiB A40, the earlier matching opt-in
workspace implies ~3.90GiB targetfree, so total used before subtracting context/
allocator slack can exceed40GiB.41GiB leaves >3.45GiB outside live allocations;
it does not lower the2.5GiB admission reserve. Actual warm peak, known floor,
current allocator slack and conservative fresh-allocation bounds must make both
states safe before ballast. Impossible arithmetic refuses the stage; do not
raise the cap or prime/lower high-water to obtain a desired outcome. V2's
synthetic batch-eight copy demand/ballast is not a model workspace estimate.

## Evidence and decision

Freeze all executed helper/runtime sources and pass focused CPU tests before
each acquisition. Independent reduction checks decoded payloads, all expected
responses, source/reference identity, real placement/copy/pressure observations,
shutdown order/ownership, host deallocation and external process/monitor results.
Mutation tests must discriminate missing rows, false success/refusal, no-op
parking, live aliases/pending work and failed census—not just producer PASS flags.

The small shutdown cannot certify the80-state footprint; the actual fleet gate
must do so. Conversely, a default/full fleet drain is not projected service
performance. Pressure is a bounded controlled-memory witness, not a workload,
maximum capacity, sustainable density or comparative win. Runtime retry repair
is a correctness obligation, not new publication credit.

Only after these gates pass may the next packet select a small fresh matched
complete-work comparison with capable offload/recompute alternatives. No
automatic pressure_v3/36-cell matrix, old timing import, baseline handicap,
host-packing optimization or promotion beyond NARROW. Preserve every capture
and copy-verify it outside worktrees; same-disk backup is not independent storage.

## Selected repair after the first small acquisition

`cpu_v1` passes346 tests plus11 subtests, withfour gated skips. `small_v1`
completes its two responses and exits cleanly under unchanged monitoring, but
`small_audit_v1` refuses promotion: the private drain frees72 of73 segments,
leaving one33,554,432-B allocation. All224 watched KV storages have expired;
the remaining physical footprint equals the actual pre-request baseline.
Source `UnifiedVMU.__init__` creates a permanent32-MiB pinned `staging` tensor.
This identifies an omitted process-lifetime owner candidate, not a KV leak or
proof from matching bytes alone. Both original captures remain sealed/failed.

Select a concrete harness-only terminal-lifecycle repair before any new GPU
acquisition: observe the existing VMU's actual staging tensor/storage identity,
pinning, shape and declared size before requests; never create a VMU for this
purpose. Retain staging throughout serving. Only after all serving producers
end and the final CUDA fence completes may the epilogue release that same named
reference. Require actual C++ storage expiry after GC; a replacement, unexpected
geometry or surviving alias refuses. Do not unload models, reset VMU globals,
subtract a baseline, whitelist residual bytes, relax the zero-reserved gate or
drain repeatedly. The ordinary worker invocation remains unchanged.

Freeze the revised helper/auditor and pass a new captured CPU gate before
`small_v2`; this is changed-source qualification for a demonstrated omission,
not an unchanged retry. It alone can unlock the originally selected fleet and
pressure stages. A passing revised run cannot promote `small_v1` retrospectively.

`cpu_v2` is retained as failed:362 tests and17 subtests pass, four gated tests
skip, but the real-progress-thread positive exceeds its CPU fixture's artificial
30-ms join budget. The actual worker's selected budget is five seconds; even
the first small acquisition's observed signal/join bracket took about108ms.
Select a test-only correction: real-thread positive controls use the actual
five-second contract; deliberately unfinished-thread negative controls keep an
explicit short test deadline. Do not alter the worker or monitor deadlines.
A fresh `cpu_v3` must pass before the still-unrun `small_v2` can start.

## Selected audit correction after pressure acquisition

The preceding paragraph records the prospective selection, not current status.
`cpu_v3` subsequently passed363 tests and17 subtests (four existing gated
skips). Changed-source `small_v2` and then `fleet_v1` passed their independent
audits, unlocking the one selected `pressure_v1` acquisition. All original
failed captures remain sealed.

`pressure_v1` exits cleanly but `pressure_audit_v1` is retained as failed. Three
checks used the wrong production schema: the controller normalizes workspace
map keys to `prefill` but retains `llm_prefill` in ReservationSample and the
error message; the actual wire metrics also include typed error metadata and
queue latency, not just the four reservation fields. Select an auditor-only
correction against the executed controller/serializer contract, with CPU
production-path regression controls. Require the exact reservation fields,
phase, RESOURCE_EXHAUSTED code and physical_hbm_reservation reason; unrelated
wire metadata must not replace those checks. No numerical, physical-memory,
shutdown, monitoring or safety threshold changes are selected.

Pass a new captured CPU gate before re-reducing the SAME sealed `pressure_v1`
into a fresh audit directory. Bind the changed auditor and its CPU source freeze
separately from the unchanged executed acquisition. Do not rerun the GPU,
rewrite the old audit, or pretend the revised auditor was used during execution.
