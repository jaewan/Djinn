# Resubmission closure packet — 2026-09-06

Owner authorization: the user requested implementation and assessment of the
preceding safety, N-MEM, N-CAP and C3/application-value items, sequentially.
No commits, external correspondence, new application campaign, or venue
eligibility decision is inferred from that authorization.

Starting build: HEAD 3d4e6b7 with existing tracked and untracked work. Preserve
that work. The other agent's stream-reuse change already exists; do not replace
it or claim it as this packet's implementation. GPU was idle at preflight.

## Work sequence and acceptance

1. Ring containment: reject a new model if either it or an existing registration
   requires fractional residency. Same-id reuse and non-overlapping fully
   resident registrations remain available. Rejection precedes buffer writes;
   test both registration orders and preserve the first model's bytes/metadata.
   Eviction flags alone do not retire outstanding ring views or streaming slots.
2. Generation input contract: unsupported masks/position controls must not be
   silently discarded. Keep the supported unpadded single-sequence path; test
   rejection before a forward and retain the independent generation oracle.
3. N-MEM: inspect existing captures, then measure native stream identity and
   current allocated/reserved memory through repeated requests and close.
   Distinguish finite stream/allocator caches from unexplained retention. A
   finite linear prefix does not establish unbounded growth. Do not use
   per-request empty_cache to manufacture stability.
4. N-CAP: freeze supplied token IDs, checkpoint, fp16 semantics, resource
   budget, baseline configuration, ordering and oracle before new timings.
   Preserve every attempt; startup checks and ongoing GPU ownership sampling
   are mandatory. Report single-request latency only, not C2 success.
5. C3 and application value: consolidate the existing code/evidence/prior-art
   review, test a concrete remaining uncertainty only if the operation is
   independently meaningful, and record an explicit application decision.
   Do not invent trace demand, idle delays, a customer SLO or a novelty win.
6. Prepare (do not send) venue-eligibility questions for the human authors,
   including exact prior publication status and applicable AI-use policy.

## Progress

- Preflight: no AGENTS.md found in the repository or checked ancestors; pinned
  Python environment remains the sibling .venv-a40-py311. No active GPU context
  at the initial device check. Other-agent logs show completed memory probes;
  their conclusions have not yet been independently qualified here.
- Safety: initial interactive test run failed 19 cases and passed 4 on the
  unguarded source. A second run intended to preserve that baseline overlapped
  patch application and instead passed all 23: `safety_before.*` is mislabeled
  POST-PATCH evidence, not a captured negative baseline. Preserve it; do not
  claim otherwise. Follow-up mutations run only in isolated process memory.
- Ring exclusivity and explicit unsupported generation input rejection added.
  Focused CPU regression: 122 passed / 21 skipped (CUDA and gated real-weight
  tests), recorded in `artifacts/resubmission/20260906_closure/safety_after.*`.
  GPU follow-up passed 67 focused tests, recorded in `safety_gpu.*`; this is
  not a claim that the full repository suite has no new order interactions.
  In-memory removal of the ring guard, generation mask guard and shape guard
  made their targeted tests fail (12, 4 and 3 failures respectively). The first
  shape mutation selected two AST nodes and aborted before testing; its log is
  preserved and is not counted as a detected mutation. Corrected selection is
  recorded separately in `mutation_generation_shape_fixed.*`.

## N-MEM run declaration (before execution)

Run the existing independent-oracle public harness with an additional
request/close observer, first on OPT-125m at its pinned cached revision, ring
0.18 GiB, two exact slots, 48 supplied prompt IDs, eight generated tokens.
Use 64 warm calls plus one cold generation in each fresh worker: production
reused stream, then counterfactual fresh pool stream per executor call. Native
stream IDs, worker thread IDs, current allocated/reserved/driver-free bytes,
allocator retries and KV-session absence after close are required observations.
The counterfactual retains today's ordering rules; it is not historical HEAD.
Then qualify production reuse on OPT-30B with the existing pinned independent
reference and eight warm calls. These are synchronized diagnostics, not latency
results. Each capture owns its GPU exclusively and retains every outcome.

Finite-run classifications: observed stable tail, observed continuing growth,
or incomplete/invalid. Neither a finite stable tail nor a finite linear prefix
proves general boundedness/unboundedness. Do not infer large-model retention
from the small-model result. No separate cache-clearing arm is planned.

First memory attempt `mem125_reuse` did not reach streaming: setting the ring
size does not force ModelCacheV23 to select it. The observer then failed on the
missing streaming marker. This is a harness/preflight error, not an output
mismatch demonstrated by the model. Preserve the FAIL capture. Subsequent
small-model runs explicitly set the existing `GENIE_VMU_RING_THRESHOLD=0.001`
knob and record it in the worker configuration; no runtime selection change.

## N-CAP qualification declaration (before FlexGen execution)

First qualify the supplied-ID adapter on cached OPT-125m, then OPT-30B. Call
FlexGen 0.1.8's existing OptLM.generate with its default overlapping, separate
attention/MLP, pinned-weight path. Batch one, fp16, GPU KV/activations, no
compression, no early stop. Read the independent reference's 48 input IDs and
eight expected output IDs verbatim. Verify eight complete converted tensors
against the pinned HF snapshot, spanning embeddings and early/middle/late
layers; this is not full-checkpoint conversion verification.

The independent-oracle call additionally observes first-step logits without
changing the computation. It precedes timing. Exact IDs and exact first logits
are the existing gate; a mismatch is retained and STOPs the comparative timing
campaign. Do not derive a new tolerance from the failing baseline. Such a failure
would mean the current oracle cannot qualify this implementation, not that the
baseline is necessarily incorrect or that Djinn wins.

Resource ceilings for a future qualified comparison: 40 GiB whole-process GPU
usage and 112 GiB process host RSS, on this one A40. Observe real allocations and
external process use, not percentage-derived bytes. Initial qualification
policy: 66% GPU / 34% CPU weights. If the oracle qualifies, source-inspect and
predeclare at most three feasible placement candidates under those ceilings,
then freeze the chosen comparator before the reversed-order repeat campaign.
No comparison ratio is authorized by successful baseline bring-up alone.

Qualification outcomes so far: OPT-125m passed. OPT-30B matched all generated
IDs and first logits exactly, but `flex30b_qualification` is EXCLUDED because
sample 760 of 979 recorded unexpected GPU PID 1243355 (356 MiB) during loading.
The process identity beyond its PID was not captured; do not attribute it to a
particular agent. All our recorded pytest runs finished outside that interval.
No warm comparative calls ran. Actual baseline weight homes matched the source
prediction: CPU 24,663,224,320 B and CUDA 36,006,555,648 B at policy 66/34.

The existing `/tmp/djinn-resource-locks/gpu0.lock` was not held by this first
attempt. Next GPU work will hold the shared host-performance lock and exclusive
GPU lock, in addition to preflight and continuous process monitoring. One
qualification retry is permitted after the unexpected process has exited and
the locks can be acquired; if another collision occurs, stop GPU work for owner
coordination. The owner has also been asked to pause the other coding session.
Future captures record unexpected process command/status where still available.

The locked retry `flex30b_qualification_r2` passed, with exact eight output IDs
and the full first-step logit vector, no source drift and no unexpected GPU
process. Load time was 1,055.626 seconds and is not a decode measurement.
The real wire refusal probe also passed: four explicit mask/position inputs
returned the named unsupported-input error, bracketed by two successful
unpadded requests with the same generated IDs. This is a refusal qualification,
not padded-generation support or a load result.

The first campaign invocation stopped before launching any arm: a port bind
returned EADDRINUSE immediately after the wire probe. A follow-up socket check
found no listener; the transient cause was not captured. The campaign had
incorrectly required Djinn's ports even for its local FlexGen arm. That
preflight was narrowed to the resources each arm uses; the stopped declaration
is preserved in `capacity_campaign/`. `capacity_campaign_r2/` uses the same
declared policy screen, warm counts, ordering and acceptance rules. It does not
reuse failed timings (none existed).

N-MEM has completed: see `NMEM_RESULTS_20260906.md`. Production reuse and the
fresh-stream counterfactual both reach stable observed tails; the latter uses
32 native streams and retains exactly 31 additional 8,519,680-byte workspaces.
The OPT-30B public reuse capture also passes its independent oracle and has a
stable warm before-execution memory baseline. Do not treat these synchronized
diagnostics as comparative latency data.

C3 source/prior-art assessment and the bounded CPU composition test are
complete: 47 focused tests passed, repeated after adding an RNG-preservation
fixture so the new test does not leave altered global CPU RNG state. No C2
instance was selected and no GPU application campaign was started. The venue
eligibility packet is a human draft, not correspondence or an eligibility
decision.

The new capacity capture helpers passed seven CPU tests, then nine after adding
owned-child cleanup checks. These discriminate changed converted values,
missing source tensors, wrong checkpoint revision, foreign GPU PIDs and PID
reuse. They do not replace running the actual campaign. The campaign records
resource observations and terminates only its own newly created process group
if its controlling observation fails; it never signals a competing process.

Before comparative timing, the declared policy screen is FlexGen 50/60/66,
three warm calls per policy, followed by three fresh-process pairs with five
warm calls per arm in D/F, F/D, D/F order. Selection uses minimum median screen
request time, with lower percentage breaking an exact tie. The GPU ceiling is
40 GiB including non-weight allocations; the aggregate host process-RSS
ceiling is 112 GiB. Cold setup and oracle calls are excluded from warm timing
but retained in the capture. No cumulative average per output token is labeled
steady-state decode latency: the 48-token prefill and seven one-token decode
steps are also retained separately. A completed warm request is the comparison
endpoint; Djinn includes its public interface and extra result materialization,
while FlexGen uses its native API. The comparison does not pretend those APIs
or service semantics are identical.

The screen completed with median request seconds 10.666436 / 10.400792 /
8.697825 for policies 50 / 60 / 66, selecting 66 by the declared rule. These
screen calls are not reused as the final paired baseline. The first completed
pair is Djinn 9.819283 s / FlexGen 8.689269 s; the second is Djinn 9.901180 s /
FlexGen 8.691733 s. Before the third pair started, another port bind returned
EADDRINUSE after the preceding Djinn process exited. No third-pair arm had
started. A follow-up socket check again found no listener; do not claim an
observed TIME_WAIT state when that transient was not captured.

`capacity_campaign_r2/` remains STOPPED_INCOMPLETE. A bounded continuation in
`capacity_campaign_final/` copies the seven completed captures without changing
their bytes or recorded invocation, verifies their inventories, current arm
source identities and raw resource observations, and executes only the missing
third pair. The controller records the original declaration/source and each
preserved path. Its readiness check now waits at most 90 one-second retries for
EADDRINUSE before any arm starts; other failures still stop immediately. No
listener is terminated and no GPU ownership check is relaxed. This controller
change does not alter the measured arm sources, policy selection, warm counts,
ordering or acceptance rules.

That continuation then stopped during third-pair setup on
`PermissionError: /proc/1261290/io`; it collected no warm calls. The controller
had made an optional disk-I/O counter a fatal dependency of required memory
accounting. Its owned-process-group cleanup terminated only that attempt's
processes; the GPU was verified empty afterward. The original stopped capture
and traceback remain under `capacity_campaign_final/`.

The observer now retains readable RSS/HWM and records unavailable disk counters
as null plus the error. Unreadable required status, or a live process without
RSS, still stops observation. The observer/reducer suites passed 32 tests after
this correction. One final continuation, `capacity_campaign_final_r2/`, again
preserves the seven valid prefix captures and runs only the missing pair. If it
fails, report two completed pairs and an incomplete campaign; do not silently
lower the declared repetition count or keep retrying to obtain favorable data.

The final reducer has 20 passing CPU checks covering cold exclusion, distinct
step/request endpoints, corrupted IDs, failed close, missing steps/copies/pairs,
bad resource observations and changed capture bytes. It checks each arm's
preserved SHA inventory and re-reduces outer resource observations rather than
trusting a PASS label alone. This is tested discrimination, not completeness.

The ghost client's `params` field is explicitly `params_source=config-estimate`:
its simple config formula omits some parameters. It must not be relabeled an
exact checkpoint parameter census or used instead of the observed byte ledger.
This campaign uses actual ring/FlexGen weight inventories and transfer counts.

## Review claims adjudicated

- The fractional-registration collision is a real safety issue. Contain it
  without advertising an unimplemented multi-model scheduler.
- Explicit generation masks/positions were ignored. Refusal closes that silent
  failure for the supported path; it does not implement padded batching.
  The qualified campaign is greedy generation, not the complete Transformers
  generation API. Sampling/beam/compile compatibility is not established; the
  existing loop's `top_p` variable is read but not applied. No sampling claim
  or unmeasured sampler repair is included in this frozen packet.
- An 8,519,680-byte increment alone was not a proof of an unbounded leak.
  Native stream identity and the observed plateau contradict that extrapolation
  in the tested worker. The reserved-memory prefix likewise did not establish
  an OOM after approximately 200 requests.
- Exact output agreement is an important regression gate, not a novelty claim
  or proof of all placement/lifecycle obligations. The independent oracle did
  catch real earlier defects. Neither calling it "trivial" nor calling it a
  complete correctness proof is warranted.
- Batch one is a legitimate narrowly declared latency regime, not automatically
  a disqualifying comparison. It cannot support throughput/batching claims or
  conceal the baseline's stronger regimes. The present campaign reports that
  limitation and performs a bounded baseline placement screen.
- Oversubscription factors such as 1.27x and a prior paper's approximately 11x
  are not a matched-resource performance comparison. Likewise, line count alone
  does not establish generality; compare the actual operation and obligations.
- Reviewer agreement is not evidence that all useful research routes are
  impossible. The defensible current conclusion is narrower: no selected C2
  instance or established useful C3 differentiation, despite real mechanism
  progress. The next research decision must address that gap, not recruit more
  reviewers to repeat a verdict.

This is an execution record, not a replacement research strategy or a claim
that the resubmission core is established.

## Final scientific result and handoff

`capacity_campaign_final_r2/` completed, and the full reducer passed. The final
third pair is Djinn 9.851632 s / FlexGen 8.697818 s. Across the three pairs,
Djinn/FlexGen is 1.130047 / 1.139149 / 1.132656, geometric mean 1.133944.
Actual copied weight bytes differ by 1.129356x; effective request-level byte
rates are similar. See `NCAP_RESULTS_20260906.md` for endpoints, resource peaks,
limitations and every interrupted attempt. No new performance tuning follows.

Final targeted CPU tests passed 58 cases. The C3 fixture was further isolated:
it explicitly constructs CPU/float32 modules, seeds only the CPU generator and
fails if it attempts to reseed CUDA. This test-only correction leaves all
measured arm sources unchanged. A separate broader ring/GPU regression suite
passed 106 cases (`final_ring_gpu.*`). These two overlapping targeted suites
are not a full-repository no-regression result. No GPU contexts remained after
the final suite.

The master plan is R4 and records the packet as closed at its bounded scope.
C2 remains unselected; C3 has real source reuse and composition evidence, not
established application differentiation. The human venue packet remains unsent.
No commits or unrelated cleanup were performed.

Copy-only custody uses the existing approved outside-worktree root
`/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/`. The local pointer
`artifacts/resubmission/20260906_closure/backup_receipt.json` identifies the
authoritative manifest; inspect that manifest's status and hashes. Same-disk
preservation protects against worktree cleanup, not device failure. Independent
storage still needs the owner's destination. `preserve_closure_packet.py` and
its two tested corruption/preservation cases provide the reproducible copier.
