# R9-AA — original-axis readiness and bounded public turnover

Date: 2026-09-09 UTC. Authority: master plan §§14.41–14.42. No commits.

## Outcome and scientific standing

The current worker now supports explicitly requested, quiescent model retirement
and reactivation through the public service. One local A40 acquisition executes
GPT-2 → distilGPT-2 → the **same retained GPT-2 object**, reusing one constrained
ring without reloading that checkpoint or restarting the worker. Full outputs
match independent native execution. The corrected saved-data reduction passes
**53/53** checks. Final focused integration passes **250 CPU tests**, with no
failures or skips. These are bounded readiness results, not a performance ratio.

The owner selected improved resubmission of the original OSDI contribution and
confirmed ASPLOS eligibility after administrative retraction. A newly discovered
C2/C3 application advantage is not a prerequisite for replaying the retained
evaluation families. Their earlier negative findings remain valid for those
applications; withdrawn numerical claims remain withdrawn. This packet does
not edit the submitted manuscript or establish publication readiness.

## Implemented boundary

- Explicit `REGISTER_MODEL` control with `model_cache_action=retire|reactivate`
  and a known fingerprint; default disabled. The opt-in worker requires an
  allowlisted Hugging Face model and an immutable 40-hex revision.
- The actual requesting async task must own the GPU execution guard. Requests
  are tracked before payload reads and through response delivery. Other relevant
  outstanding requests, live sessions, KV owners, persistent entries or pending
  work prevent retirement. A merely idle/expired lease is insufficient.
- A thread/cache/model/scope-bound permit is revalidated under the runtime locks.
  Issued compute/copies finish, authoritative pinned host state is reconstructed,
  parameter/buffer ring views and execution hooks are detached, stale module
  forwards are fenced, and only then are registration ranges reusable.
- Reactivation retains checkpoint object identity. Expected capacity conflicts
  refuse without mutation; unexpected partial turnover is unservable and requires
  restart. Default unregister/clear refusals remain in place.
- Review found a same-object reactivation defect before the public acquisition:
  GPT-2's nonpersistent attention buffers stayed on CPU while the executor's
  placement cache remembered the model object. Reactivation now restores those
  buffers before its final CUDA fence and publication. It does not move all
  parameters wholesale or disable streaming protection.

Runtime paths changed in this packet: `model_cache_v23.py`,
`ring_buffer_model_cache.py`, `ring_buffer.py`, `weight_hooks.py`,
`weight_streamer.py`, `gpu_serialization.py`, `server.py`, and new
`djinn/server/model_turnover.py`. Earlier edits in these files remain part of
the dirty source; this is not a new clean commit. Three agents divided runtime,
public qualification and other-axis work; main integrated the service boundary
and ran the two scheduled GPU acquisitions. Review crossed those ownerships.

## Public acquisition: what actually ran

Capture: `artifacts/resubmission/20260909_r9aa_turnover_public_v1/`.

| Field | Observed / declared value |
|---|---|
| Hardware and environment | A40 44.45 GiB; pinned Python 3.11, torch 2.8.0+cu128, transformers 4.44.2 |
| A / B identities | `gpt2@607a30d783dfa663caf39e06633721c8d4cfcd7e` / `distilgpt2@2290a62682d06624634c1f46a6ad5be0f47f38aa` |
| Work | Batch 1, **23 input tokens**, eager FP16 full forward; each delivered tensor `[1,23,50257]` |
| Output oracle | Separately executed ordinary HF native; exact native repeats; A and B differ; A1/B/A2 each match all native logits exactly |
| Ring | 343,597,383 B (0.32 GiB), VMU Text tail; individual registrations fully resident |
| A / B aligned registration footprint | 326,074,368 / 241,019,904 B; aggregate 567,094,272 B exceeds the ring |
| A reactivation | Same worker, ring and Python model; one checkpoint load each for A/B; 24 auxiliary buffers already CUDA-resident **before** A2 forward |
| Refusals | Real live continuation state prevents retirement; retired-model wire execution returns `RING_MODEL_RETIRED` without a forward |
| Terminal worker observation | Active cache/registrations/persistent entries empty; both retained models' complete parameter and buffer inventories on CPU |
| Process boundary | Native/client/worker exit successfully; ongoing outer GPU census has no foreign process; final GPU context list empty |

The worker executed four successful forwards: A1, the live-state control's A
capture, B, A2. The outer launcher lasted 14.8616 s including setup, native
reference, controls and shutdown. **This is not switching latency.** The client
was GPU-free. A `WARMUP_GPU` warning is retained: that operation is outside the
selected profile, not universally supported by this qualification.

Transfer instrumentation records actual ring-associated `Tensor.copy_`/`to`
operations, not every CUDA transfer or hardware DMA counters. A retirement
independently traces 248,879,616 B of ring-associated parameter D2H; A
reactivation traces 326,074,368 B of ring H2D. The auxiliary payload of
12,582,936 B is receipt-reported, not covered by that tracer; the complete
24-buffer inventory's CUDA→CPU→CUDA placement is independently observed.
Tied GPT-2 weights consume duplicate ring allocations under this
declared `separate` alias policy: 326,074,368 ring bytes versus 248,879,616 unique
parameter bytes. Exact output is not evidence that this allocation is efficient.

The VMU slab remains allocated while the worker lives. The final worker
observation reports 22,800,367,616 live CUDA-allocated bytes **process-wide**,
including that slab; this is not an independently measured slab size.
Retirement proves **ring-range reuse and model-tensor detachment**,
not release of that slab to other processes. The observer intentionally retains
host modules; terminal cache emptiness is not zero host memory. This qualification
has no concurrent live sessions across model switches, disjoint resident GPU
coexistence, public fractional-streamed turnover, or 50-token generation trace.

## Review changed the checks, not the GPU observation

The acquisition's original `reduction.json` remains intact at 50/50. Independent
review demonstrated blind spots: empty buffer inventories, a final retained B
parameter on CUDA, stale-session close error, and contradictory normalized versus
decoded wire errors could pass. They were genuine reducer defects even though
the corresponding saved observations were correct.

The corrected reducer requires complete parameter **and** buffer inventories;
ordinary HF meta construction from the pinned configs independently validates
149/77 parameter names and 24/12 buffers. It also checks both final retained
models, stale close, and the full decoded error envelope. Separate audit
`20260909_r9aa_turnover_reducer_audit_v3` reproduces the old result exactly,
records 53/53 corrected checks, and records ten old-PASS/new-FAIL raw-data
mutations. Another reviewer exercised twelve mutations independently. No GPU
rerun, numerical-tolerance change, or overwrite of old evidence occurred.

Two review invocations inadvertently generated bytecode inside copied source
directories. Exact file-set verification refused both: first two added `.pyc`
files, then one recreated `.pyc`. All 511 manifest-listed historical files were
verified unchanged. Only those generated extras were moved, recoverably, to
`20260909_r9aa_review_bytecode.sgBmdq` and
`20260909_r9aa_reducer_audit_bytecode_recovery`. Failed audit v2 is preserved.
The audit now disables bytecode writes and executes frozen source without an
import-cache loader; a normal-Python regression tests this custody boundary.
Use `-B`/`PYTHONDONTWRITEBYTECODE=1` for any future frozen-source review.

## Other original axes and regression evidence

`original_axes/` exercises the actual current continuation executor/state store,
an independent full-forward oracle and a retained-worker control. Three-layer
GPT-2/Llama/OPT fixtures, two seeds, every cut, unchanged/modified state and
immutable reuse reach **the same complete final logits**. Actual block, final
normalization, projection and head visits are checked. Removing final Llama
normalization is detected. The inherited FP32 policy is unchanged.

- `20260909_r9aa_original_endpoint_cpu_v1`: 18/18 component cases.
- `20260909_r9aa_original_endpoint_cuda_v1`: separately scheduled local A40,
  18/18 tiny FP32 component cases; source boundary and outer census preserved.
- `20260909_r9aa_integration_cpu_v1`: 231/231 focused tests before stronger
  reducer/custody tests; preserved, not replaced.
- `20260909_r9aa_integration_cpu_v2`: **250/250** collected node IDs and matching
  JUnit cases across eleven test files; no failures/skips/collection errors;
  CUDA invisible and uninitialized before/after; executable sources unchanged.

These counts overlap; do not add them into an independent sample count. The
tiny component GPU capture predates final turnover integration and applies to
its copied source, not recertification of the later full build. Main verified
all **287 runtime Python files** in the public capture still match the runtime
after final CPU qualification. The full repository suite was not run. Earlier
broader focused runtime checks included unmarked CUDA tests despite a
`not gpu` marker filter; those are mixed CPU/CUDA, not CPU-only evidence.

The readiness matrix also records three original-source discrepancies: mixed
completed-block-count versus zero-based cut labels; an inspected overhead
script's `"Hi"` input versus the declared 128-token experiment; and the current
meta-plan path being observability-only, not admission authority. Script
inspection does not identify an unrecovered historical cloud invocation.

## Remaining order: original comparisons, not another application hunt

1. Short **three-model cache-policy witness**: actual disjoint coexistence, hits,
   competing LRU victims, and native-qualified 50-token generation before timing.
   Use guarded retirement/reactivation, not legacy `ModelSwitchCoordinator`
   eviction/defrag. The parallel `switching_policy/` packet is CPU preparation,
   not a delivered or qualified GPU comparator.
2. Equal-byte-budget pinned-host retained-worker LRU is the capable comparison.
   The original pinned no-cache arm is explanatory only. Keep CPU-authoritative
   weights legal: a competent immutable baseline need not D2H on eviction.
   Charge Djinn's actual D2H, tied duplication and fragmentation; do not impose
   its inefficiencies on the baseline. If retained host backing is selected for
   Djinn later, account its memory and requalify before comparison.
3. Once that gate passes, one bounded 200-request declared Zipf pilot; then select
   publication trials prospectively. Separately prepare matched 128-token
   forward overhead and actual 13B/70B checkpoint correctness before H100/L4.
   A40 stand-ins do not certify those original models or reinstate old speedups.

The parallel `switching_policy/` preparation is now complete: **38 stdlib CPU
tests pass**, with separate planning and independent history reduction. The
deterministic 12-request trace uses explicitly synthetic geometry; it is not
the original Zipf distribution. Separate packed/contiguous modes keep ring
fragmentation from being imposed on the comparator. Independent review's trace
and timing mutations fail. The corrected timing schema admits legal post-response
cleanup, charges it to the full service cycle, and separately records response
delivery and close acknowledgment. Source, complete test/dry-run logs and the
deliberately refused launch are captured in
`20260909_r9aa_switching_policy_cpu_v1`. Actual checkpoint revisions, measured
budgets, G50 native correctness and the public/baseline driver remain unqualified.
This is additional CPU preparation, not part of the 250-test integrated gate.

`na1` was checked repeatedly but retained nine foreign GPU processes, roughly
16 GiB. No remote GPU, other-user process, installation, cloud instance,
submission, or commit was touched. Both local GPU acquisitions ended cleanly.

## Source and custody

HEAD is `3d4e6b7fb740779758253cd46df1bd323e3ab11d` plus captured dirty/untracked
sources. Public source boundary has 488 entries; its full seal has 511 files.
Key manifest identities:

- Public v1: `632f747e8e079e6159421d854048ac8c5869ff4f58415e749b9f0eb35f84401b`.
- Corrected audit v3: `941fcbdfb0098f3c91ecd8bb2428fdb6ed2375a23a6ca25457607c5c585a6b73`.
- Final CPU v2: `a04cf457600255767d171fcf40089347c9c8b8680b0df86c8c166031a3d7eae2`.

Copy-only closure destination:
`/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/r9aa_20260909_OsJDwdSB/`.
Its root manifest covers captures, guard sidecars, failed audit, recoverable
bytecode incidents, final packet sources and planning records. Copies and
original seals are checked at closure; originals are neither moved nor deleted.
This is same-disk protection against worktree loss, not independent storage.
