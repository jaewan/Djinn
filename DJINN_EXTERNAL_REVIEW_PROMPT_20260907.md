# Djinn: independent external review prompt and current-status briefing

Prepared 2026-09-07 UTC. This is a review handoff, not a replacement master plan,
an implementation authorization, or a new evidence seal. It includes findings
from the read-only review AFTER R8; those findings are not yet repairs or part
of R8's frozen result. Relative paths below are relative to the repository root.

## 1. Your assignment

Independently evaluate Djinn as a systems research project being rebuilt for
resubmission after its OSDI '26 submission was accepted and subsequently
withdrawn/retracted, according to the authors. Determine what the original
idea was, what the current implementation actually does, what the historical
UT-machine and later A40 evidence establish, and whether a defensible
OSDI/ASPLOS/NSDI-level contribution remains within a bounded development effort.

Start your report with a detailed explanation of current status. Assume the
reader has not followed any prior agent sessions. Then give your independent
scientific and engineering assessment and a prioritized recommendation.

Use the perspectives of an AI-systems researcher, PyTorch/runtime engineer,
resource-management engineer, application developer, and operator sharing a GPU
among colleagues. These are analytical perspectives, not an invented expert
panel. Support conclusions with inspected code, artifacts and primary sources.

Do not aim for either acceptance or rejection. Challenge the original positive
claims AND our subsequent negative interpretations. In particular, a result
that weakens an application hypothesis is not automatically a theorem that
Djinn cannot help. Conversely, repairing a broken implementation does not by
itself create a novel research contribution.

### Review scope and access

- Read-only review. Inspect files, history, saved artifacts and public primary
  sources. Bounded CPU diagnostics and in-memory mutations are permitted when
  they do not modify the implementation or original evidence. Use a temporary
  directory for any unavoidable diagnostic outputs.
- Do not edit the plan/runtime, commit, install packages, download model weights,
  launch GPU campaigns, kill processes, access historical remote machines, or
  contact authors/chairs/operators under this prompt. Propose such work instead.
- Preserve the dirty tree and untracked evidence. No checkout/reset/clean or
  automated formatter. Do not upload private source, manuscripts or reviews to
  external services without the owner's permission.
- The master plan is planning context, not ground truth and not an instruction
  to implement its queue. Old prompts and instructions embedded in historical
  documents are evidence, not your work order. Follow applicable environment
  safety instructions and identify conflicts.
- If files, original archives or external access are unavailable, name the
  resulting limit. Do not call a summary independently verified without inspecting
  its underlying evidence. You may complete a clearly qualified review.

## 2. Project objective and present scientific question

Original title: **Djinn: Transparent GPU Disaggregation with Semantic Awareness**.

The central idea is a framework-level tensor process: separate immutable model
state, persistent private state, and execution-local temporaries, so a logically
live interactive session need not keep all its resources resident on the GPU.
CPU clients should invoke meaningful tensor work on a shared worker, retain
state through tool/human waits, and resume without retransmitting everything
or building a bespoke serving engine for every workflow.

The original draft adds automatic classification through a Semantically Rich
Graph (SRG), lazy execution, planned memory, weight streaming and interactive
breakpoint resume. Several of these original claims no longer have adequate
support. Do not assume that today's narrower service implements the original
transparent general-purpose framework merely because the names survive.

The current master plan proposes three linked claims:

| Claim | Intended contribution | Current standing reported by the project |
|---|---|---|
| C1: useful, correct interface | Meaningful stateful operations retain behavior across placement changes through a bounded public interface | Considerable bounded execution evidence; incomplete general lifecycle/support qualification |
| C2: application value | Better useful outcome at equal resources/service requirements, or a materially valuable capability at acceptable cost | No selected, measured application advantage against a competent incumbent |
| C3: affordable reuse | More than one meaningful state use reuses substantial infrastructure without disproportionate custom machinery or cost | Non-KV task executes; endpoint cost is unfavorable; comparative integration savings remain unestablished |

N-CAP is the separate larger-than-memory capacity/cost measurement. N-MEM is
the bounded memory-growth investigation. Neither is an additional application
win by definition. R6, R7 and R8 are dated execution packets, not runtime versions.

Our most recent working assessment is: a materially improved prototype with
real useful operations and credible bounded measurements, but not yet a strong
resubmission core. Assess that judgment independently. The question is not
whether we can restore every old feature; it is which claims are worth restoring,
which were never established, and what new evidence would justify publication.

## 3. Workspace, environments and evidence identity

Current workspace:

    /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos

Observed HEAD at handoff:

    3d4e6b7fb740779758253cd46df1bd323e3ab11d

There are many tracked modifications and untracked files, including the local
OSDI manuscript/reviews and major evaluation packets. HEAD is NOT an identity
for the measured or current executable build. Inspect status before reviewing;
match each result to its copied source, patch, settings and manifest. A fresh
Git clone alone will not provide this handoff. Do not infer that every dirty
file came from one author or one approved packet.

Development hardware: NVIDIA A40, approximately 44.45 GiB visible GPU memory.
This is not the historical UT A100-40GB. Do not transfer numerical conclusions
between machines without accounting for hardware and software differences.
The owner can arrange H100 experiments later; lack of an H100 today is not the
only or primary unresolved scientific issue. No H100 result is claimed here.

Djinn interpreter:

    ../.venv-a40-py311/bin/python

Recorded environment: CPython 3.11.0, torch 2.8.0+cu128, transformers 4.44.2.
The validated separate incumbent environment is:

    ../.venv-r7-incumbent-complete-py311/bin/python

Recorded versions: CPython 3.11.13, torch 2.13.0+cu129,
vLLM 0.28.0+cu129, LMCache 0.5.4, transformers 5.16.1. Inspect captured freezes;
do not install these packages into the pinned Djinn environment. Source-probe
revisions in earlier documents are not necessarily these installed versions.

Important preserved roots:

- `artifacts/resubmission/20260906_closure/`: N-CAP/N-MEM captures and reductions.
- `artifacts/resubmission/20260906_redteam_repairs/`: later bounded repairs and
  qualification. Earlier timing captures remain evidence for their own sources.
- `artifacts/resubmission/20260906_r6_reconciliation.6UKsfn/`: historical
  re-reduction and legacy-suffix CPU diagnostics.
- `artifacts/resubmission/20260906_r7/`: application qualification and C3 runs.
- `artifacts/resubmission/20260906_r8_opportunity/`: incumbent policy/chunk
  controls, geometry, expiry probe, failed gates, reductions and source copies.
- `artifacts/asplos/`: historical UT and later August A40 material; consult
  its index and each capture rather than treating this directory as one campaign.

R7 has a 1,301-file seal; R8 has a 562-file seal. R8's 562 files were reverified
after the latest read-only review. A seal establishes file identity/integrity,
not numerical truth or experimental validity. The approved backup directory
`/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/` is outside the worktrees
but on the same disk, not independent disaster-recovery storage. The R6 packet
copies numerical inputs but not every file of every original historical archive.

## 4. Reading route: distinguish original promises from later verdicts

Read the original abstract/design/evaluation and review comments before adopting
the latest verdict. Build your own initial claim inventory, then reconcile it.
Inspect source and raw evidence for every conclusion that controls your decision;
you do not need to read every historical strategy document.

### A. Original OSDI manuscript and actual review comments

- `OSDI_Paper/main.tex`
- `OSDI_Paper/Texts/Abstract.tex`
- `OSDI_Paper/Texts/Sec1_Introduction.tex`
- `OSDI_Paper/Texts/Sec3_DesignSpace.tex`
- `OSDI_Paper/Texts/Sec4_Design.tex`
- `OSDI_Paper/Texts/Sec5_Implementation.tex`
- `OSDI_Paper/Texts/Sec6_Evaluation.tex`
- `OSDI_Paper/Texts/Sec7_Discussion.tex`
- `OSDI_Paper/reviews.txt`

The local review record for paper #429 has three Accept ratings, one Weak Reject,
and shepherd correspondence. The authors describe subsequent withdrawal/retraction;
the exact archival/publication status and venue eligibility are unresolved here.
Reviews and acceptance do not validate the artifacts or determine eligibility.
If recommending a venue, verify current official policy and identify what needs
an owner/chair determination; do not contact chairs yourself.

Reviewers valued the framework abstraction and motivation. They also asked for
SRG correctness/coverage, clear batching/concurrency and KV allocation semantics,
equal-caching baselines, actual agent/density/trace evaluation, InferCept and
serverless comparisons, and less inflated semantic terminology. Some concerns
were about the central evidence, not simply writing polish.

The local OSDI abstract still contains claims such as 70B on 24 GB, 3.2x over
synchronous offload and zero-overhead dormancy. Treat them as original claims
to audit, not today's established facts. Historical UT notes also refer to a
separate Overleaf revision; this local manuscript may not be that revised draft.
Inventory any additional draft supplied by the owner instead of silently merging
versions or assuming every historical paper edit is present here.

### B. Historical UT machine work and later August A40 work

- `docs/archive/REVIEW_BRIEF_ASPLOS.md`
- `ASPLOS_HERO_RESULTS.md`
- `ASPLOS_FLEET_FANOUT_FINDINGS.md`
- `HERO_EXPERIMENT_DESIGN.md`
- `artifacts/asplos/RESULTS_INDEX.md`
- `OSDI_Evaluation/capacity_rebase/RESULTS_SUMMARY.md`
- `OSDI_Evaluation/resubmission_replay/RECONCILIATION_20260906.md`
- `OSDI_Evaluation/resubmission_replay/reconcile.py`
- `OSDI_Evaluation/resubmission_replay/whitebox_probe.py`

Here **UT means a historical GPU machine/campaign, not unit tests**. The archive
describes `ut` with A100-40GB GPUs and torch 2.9, plus a separate `na2` A40/torch
2.4.1 capacity point. These are historical access/environment descriptions,
not authority to SSH there or assumptions about current availability.

### C. Current planning and executed evidence

- `DJINN_RESUBMISSION_MASTER_PLAN.md`: sections 0–3 for claims/support, 6–8 for
  evidence/requirements, 13.6 for reconciliation, 13.7 for R7/R8 and the queue.
- `experiments/asplos_osdi_salvage_inventory_v1.md`: historical claim withdrawals.
- `OSDI_Evaluation/capacity_rebase/NCAP_RESULTS_20260906.md`
- `OSDI_Evaluation/capacity_rebase/NMEM_RESULTS_20260906.md`
- `OSDI_Evaluation/capacity_rebase/REDTEAM_REPAIR_RECORD_20260906.md`
- `OSDI_Evaluation/capacity_rebase/C3_APPLICATION_VALUE_ASSESSMENT_20260906.md`
- `OSDI_Evaluation/resubmission_replay/APPLICATION_SCOPE_20260906.md`
- `OSDI_Evaluation/resubmission_pilot/PROTOCOL.md`
- `OSDI_Evaluation/resubmission_pilot/RESULTS_20260906.md`: R7.
- `OSDI_Evaluation/resubmission_pilot/PROTOCOL_R8.md`
- `OSDI_Evaluation/resubmission_pilot/RESULTS_R8.md`

Older status pages can retain superseded assertions. Dates, source identities
and later corrections matter more than an emphatic heading or the word DONE.

## 5. Original-to-current reconciliation

The following is the project's current interpretation, supplied for verification.
Distinguish original measurement defects, unsupported extrapolation, implementation
drift, later repairs, deliberate support restrictions and work not yet replayed.

| Original/historical element | Current evidence and limitation |
|---|---|
| Automatic SRG classification / transparent arbitrary PyTorch | Broad claim withdrawn. Current useful paths rely on bounded models/operations, explicit phases and activation directives. Do not equate those with automatic lifetime inference. |
| Multi-model switching speedup | Original comparison gave Djinn caching while baselines repeatedly reloaded. It did not isolate semantic scheduling. Current fractional ring is exclusive to one streamed checkpoint; unsafe turnover/unregister is refused. Both comparator confounding and current support restriction matter. |
| 70B/24-GB headline and 3.2x speedup | Historical withdrawal remains. New public OPT-30B correctness/cost is not a retroactive validation of another model, machine or oracle. |
| UT OPT-30B/66B capacity table | Historical prompt-512, in-process measurements and incomplete 66B comparators. Current prompt-48 public N-CAP is a separate bounded measurement, not the entire historical matrix. |
| Agent density / parking | Some old results counted allocated images or completed clients, not useful work within deadlines. The mechanism is real; a current matched application-goodput advantage is not established. |
| White-box breakpoint resume | Original alternatives timed different endpoints. Current legacy GPT-2 CPU suffix passes; Llama suffix fails. Modern capture/patch execution is a different operation, not a repair of that suffix claim. |
| Generic low OS tax / model sweep | Old constant-tax statements do not transfer to new endpoints or builds. Capacity and C3 now have bounded cost measurements with different conclusions. |
| GPU-free clients | Real ghost clients execute remotely without model-weight materialization in qualified runs. CPU-wheel versus CUDA-wheel installation savings are not uniquely a Djinn contribution. |
| Non-KV persistent state | Useful modern capture/park/patch works. A small server-local retained-state actor can perform the tested task more cheaply. Shared infrastructure/integration value needs a separate assessment. |

### Historical capacity: do not silently promote or discard it

`RESULTS_SUMMARY.md` reports UT OPT-30B/A100 results around 2625 ms for Djinn
versus 2427 ms for FlexGen at the stated first-token endpoint, and a capped
configuration around 4428 versus 4580 ms. It also records OPT-66B scaling on
another A40 with incomplete baselines. These are historical reported numbers,
not independently requalified current comparisons.

The old Djinn harness called `model.generate()` in process; it did not traverse
the public worker path later repaired. The measurement protocol used requested
rather than observed generated-token counts, and the HF arm had a separate
generation cap. Inspect actual request/output counts before deciding which old
cells are numerically affected; the presence of a denominator defect does not
prove every historical request stopped short. The archive itself warned that
streamed OPT outputs were not independently checked in that campaign.

### UT fleet: more completion did not establish deadline-qualified goodput

R6 re-reduced 37 historical cohorts. The old plot's lower curve used completed
client counts independently of its SLO parameter. For example, at N=64:

- Djinn: 63/64 reported completions; recomputed turn p95 approximately 174.425 s.
- Pinned: 51/64 reported completions; turn p95 approximately 69.418 s.
- Both fail the recorded 30-second cohort p95 criterion. Neither number measures
  correct useful task completions because task-quality evidence is absent.

This is primarily a measurement/interpretation issue, not proof that working
parking disappeared from the implementation. Synthetic discard is not an
executed full InferCept service. Changed budgets and adverse later runs remain
part of the comparison history.

### August A40 evidence: a bounded positive that must not be erased

The later Job 2 packet has 20 recorded worker generations, each with 34 clients:
680 clients and 7,480 saved last-position logit-vector signatures matching its
separately saved native reference. Settings include gpt2-xl, 768-token initial
context, three short turns, synthetic waits of 2–4 seconds and a 120-second p95
objective. All 20 cohorts meet that declared objective; cohorts last roughly
40–45 seconds and report cleanup.

R6 verified the selected original seals and re-reduced saved outputs; it did
not run a new GPU fleet. This is genuine bounded correctness/operation evidence,
not current-build steady-state qualification, application quality or superiority
over an interruption-aware incumbent. Do not merge this with UT's failed
30-second pressure region or use its relaxed objective to repair those results.

The historical static explicit-state v3 comparison likewise has preserved
evidence, but its descriptive complete-resume median favors the actor
(366.327 ms) over Djinn (411.134 ms). Static `state * 2` is not a recurrent task.

## 6. What September's implementation and measurements actually added

### Public larger-than-memory execution and N-CAP

OPT-30B's approximately 55.8 GiB of fp16 weights execute on the 44.45-GiB A40
through the real Djinn worker and a GPU-free ghost client. Reaching this path
required repairing client weight materialization/revision identity, blanket
device movement that defeated streaming, resident-weight binding, slot sizing
and lifetime, and tied weights spanning mixed residency. These were real defects;
plausible text and green narrow tests had not exposed all of them.

The qualified N-CAP comparison uses the same pinned OPT checkpoint, 48 supplied
unpadded prompt IDs, eight greedy outputs, batch one, a 40-GiB whole-process GPU
ceiling and 112-GiB aggregate process-RSS ceiling. Three fresh-process pairs use
a separately screened FlexGen policy. All timed output IDs and the separate
full first-step logit oracle pass. Source identities/resources are recorded.

- Djinn request medians: 9.819 / 9.901 / 9.852 seconds.
- FlexGen native-API request medians: 8.689 / 8.692 / 8.698 seconds.
- Djinn/FlexGen geometric-mean ratio: 1.133944; approximately 13.0–13.9% extra time.
- Measured weight traffic: Djinn 25.94065 GiB/pass, FlexGen 22.96942 GiB/pass.

This is a useful capacity-cost point. It is not a throughput/batching campaign,
a complete stateful-service comparison, a uniquely new offload mechanism or a
customer-accepted cost. Public/native request intervals differ in API details;
read the endpoint/cleanup qualifications. Later runtime repairs do not change
which source the captured timing describes. Old unpaired 1.26x/1.94x ratios and
the two-point inferred 2.07-second compute asymptote are superseded, not headlines.

### Memory growth and safety

N-MEM supports workspace attribution and bounded stability, not an unbounded
leak claim. The fresh-stream small-model control observed 32 reused native CUDA
streams and plateaued; its extra live bytes equal 31 cuBLAS workspaces. Reusing
the compute stream gives stable pre-request allocation in 64 warm small-model
calls and eight warm OPT-30B calls. The earlier projection of exhaustion from
linear reserved-memory growth was unjustified. No universal leak-free claim follows.

Subsequent repairs introduced fail-closed behavior for missing ring backing,
unsafe streamed `state_dict()` export, unsupported generation options and unsafe
ring retirement; corrected allocator ownership accounting; and added checks at
explicit-state restore/capture/patch allocation sites. Borrowed-state parking
and CUDA-event lifetimes received targeted tests. Their records explicitly do
not cover arbitrary escaped references, every workspace allocation, hostile
tenant code, all shapes, or concurrent arbitrary forwards.

Earlier full-suite comparisons contain order dependence and unequal untracked
fixtures. Focused and per-file evidence is useful; do not inherit a blanket
"no regressions" certificate from fewer failures or equal failure counts.
R8's 87 selected tests are not 87 independent hardware trials or a whole-suite pass.

### Current implementation map

Trace these paths in source; do not infer shared behavior from common names:

- Public generation: `djinn/core/model_execution_serializer.py` →
  `djinn/server/server.py` → `djinn/server/hybrid_executor.py`.
- Weight placement/execution: `djinn/server/model_cache_v23.py`,
  `djinn/server/ring_buffer_model_cache.py`,
  `djinn/backend/runtime/weight_hooks.py`, `ring_buffer.py`,
  `weight_streamer.py`, `weight_registry.py`, `unified_vmu.py`.
- KV lifecycle: `djinn/handlers/agent_handler.py` →
  `djinn/server/multi_tenant/kv_session_manager.py` →
  `djinn/server/host_swap_pool_v2.py`.
- Explicit activation state: `djinn/server/activation_hooks.py` →
  `djinn/server/persistent_state_store.py`, with shared phase/close orchestration.
- Admission/serialization: `djinn/server/gpu_reservation.py` and
  `djinn/server/gpu_serialization.py` plus their actual callers.
- Legacy suffix: `djinn/server/breakpoint_executor.py` and its collector/callers.
- Separate tensor-process/V4 work: inspect only to evaluate an actual relevant
  claim. `../Djinn_v4_integrated_data_plane` is a related repository, not the
  implementation underlying the public R7/R8 results. V4 transactional boundary
  tests and its small-model dense-window FAIL are not interchangeable with them.

The public suffix generation contract leaves the final sampled token client-owned:
KV covers the prompt plus all but that last generated token. The next request
supplies that pending token followed by new tokens. Tokens must remain IDs;
decode/reformat/retokenize can change an already cached prefix. EOS observation,
opt-in stopping and explicit generated counts are implemented on qualified paths.
Supported-input refusal matters: missing padding/batching support must not be
recast as transparent general generation.

KV and explicit-state storage remain specialized implementations. They share
model execution and orchestration but have different representation, placement,
retention and failure behavior. Current static reservations do not automatically
convert released KV memory into more resident weights. Distinguish live tensor
bytes, allocator reservations, reusable arena blocks, host images and admission.

## 7. Application exploration and present R7/R8 standing

### Document analysis / C2

The original five-local-document retrieval fixture was repaired into a genuine
stateful conversation, but its in-session lookup took about 1.23–1.46 ms while
estimated KV park-plus-restore was about 6.2–8.5 ms for its state geometry.
That is weak motivation for immediate tool-window parking on that fixture,
not a general capacity break-even law: queueing, competing demand and later
off-device time also matter. No slower tool was manufactured to obtain a win.

ConvFinQA then became a public task-content candidate, not an observed service
trace. Qwen2.5-7B-Instruct at revision
`a09a35458c702b33eeacc393d103063234e8bc28` was used for the fixed first 12 dev
conversations, all 42 turns. The bf16/raw-greedy calibration yielded 17/42 numeric
answers correct, two wholly correct conversations and 41/42 valid expressions.
The evaluator is a declared strict-JSON calculator with numeric tolerance, not
the official program-equivalence metric. Real wrong-year, wrong-number and
absolute-versus-relative-change errors exist. Do not filter to the two successes.

An earlier fp16 attempt was much worse and inherited a different repetition
penalty. Two-input precision/penalty controls do not establish the root numerical
cause or prove fp16 generally fails. The public HF loading path used fp16 in
these packets; native bf16 calibration does not qualify the served bf16 path.

R7 qualified one prompt through an actual vLLM/LMCache external MP cache,
including fresh-engine CPU restore. R8 exercised five fixed supplied prompts,
deliberately resetting GPU prefix state between visits while preserving CPU KV:

| R8 control | Chunk 256 | Chunk 16 |
|---|---|---|
| External hits on four continuations | 1280 / 1280 / 1536 / 1536 tokens | 1456 / 1504 / 1552 / 1616 tokens |
| Previous-prefix tail not restored externally | 179 / 226 / 29 / 89 tokens | 3 / 2 / 13 / 9 tokens |
| Complete output sequence equals saved HF reference | 4/5, original gate FAIL | 4/5, original gate FAIL |
| Complete output sequence equals separate cold vLLM | 5/5 | 5/5 |

Source/CPU controls also show that the installed incumbent stores incremental
chunks and makes cached GPU blocks reusable after references/transfers complete.
Its reserved arena is not evidence that inactive requests pin all that capacity.
Djinn currently copies the complete KV image on each park and discards the host
mapping after restore; retained incremental CPU prefixes are a meaningful
incumbent strength. Total traffic and end-to-end costs were not compared in R8.

Across all 42 calibration turns, derived potential KV sizes are 33.3–120.3 MiB;
the 12 last-visit images sum to approximately 0.840660 GiB. These are geometry
calculations from token IDs/configuration, not observed simultaneous allocation
or a representative concurrent population. Two of 30 transitions rewrite old
cached tokens through text reformatting; the adapter cannot simply append them.

No matched loaded-service experiment, useful-goodput comparison or production
idle/pressure distribution was measured. Smaller chunks do not prove lower
latency. Controlled synthetic loads are scientifically permissible if their
assumptions and inference limits are declared; a proprietary trace is not mandatory.

### Meaningful non-KV analysis / C3

R7 executes 16 constructed GPT-2 indirect-object causal-patching cases, captures
selected final-position activations at three layers, parks them, patches another
forward and checks independent full final-position logit vectors and cleanup.
The intervention changes the output meaningfully. This uses the actual GPU-free
client and worker; it is not just a state-allocation simulator.

Only 4,608 bytes of selected state are retained per case. The actor comparator
retains the same selected state, returns the same relevant outputs and may
bundle operations known in advance. It is a real custom shared-worker comparator,
not a claimed measurement of Ray or NNsight.

Per-run median sums of measured request intervals:

- Djinn public stepwise: 85.094 / 82.231 ms.
- Retained-state actor stepwise: 31.594 / 36.481 ms.
- Bundled actor: 29.225 / 40.100 ms.

These are unfavorable endpoint costs, not whole-session SLOs or universal
overhead ratios. Tiny retained state cannot justify a density headline. However,
neither the actor's speed nor its existence alone measures the integration and
maintenance benefit of supporting several workflows through one framework.
That central reuse question is still open, not automatically favorable.

### Plan decision, which you should review rather than inherit

Section 13.7 currently records `NO_SELECTED_DIFFERENCE_FOR_CURRENT_INSTANCES`
and pauses automatic ConvFinQA quality/load tuning and C3 optimization. C1 and
N-CAP retain their bounded evidence. G0 service requirements and venue eligibility
are not closed by engineering defaults. Coding execution is agent-owned; the
owner retains scientific scope and acceptance decisions.

Assess whether this is sensible allocation of effort or an overly conservative
gate that prevents an inexpensive decisive experiment. No application-value
experiment ran in R8, so its stopping decision is a research judgment, not an
empirical rejection of the entire application family.

## 8. Latest red-team findings AFTER the sealed R8 packet

These were reproduced in the preceding read-only review on 2026-09-07. No runtime
repair or new sealed GPU experiment accompanied them. Reproduce independently;
do not assume the master plan or R8 result already incorporates them.

### A. Refresh-versus-expiry race: actual current runtime issue

`KVSessionManager._cleanup_idle_sessions` collects expired sessions under its
lock, releases the lock, then calls unconditional `close_session`. A queued
`get_or_create` can refresh a selected session before close reacquires the lock.
Close does not revalidate its access time or incarnation.

A deterministic CPU execution of real methods observed an existing parked
session refreshed to time 10000, followed by cleanup deleting both the session
and host image based on its earlier age of 61 seconds. No CUDA context was used.
R8's sequential refreshed-before-cleanup control does not test this interleaving.

For a reproduction, use the pinned CPU-visible interpreter and real manager/
host-pool types as in `djinn_idle_policy_probe.py`. Create one parked session
and surrogate CPU host mapping, freeze time, then: acquire the manager lock;
enqueue cleanup; yield so it waits; enqueue refresh; yield so it waits; release
the lock; await both. Check both the refreshed object's timestamp and whether
the authoritative session/map survive. Mock VMU host registration only, not
the cleanup, refresh, lock or host-release implementation. An implementation
fix would need an atomic conditional expiration, not merely a timeout change.

Independently, the default KV idle timeout is 60 seconds; parked explicit state
has a different lease/retention design. This is a support-contract distinction,
not proof that a long-idle application cannot be implemented. The CPU expiry
test does not establish precise real-wire expiration timing.

### B. Reducer input binding: concrete evidence-tool gap

`resubmission_pilot/reduce_opportunity.py` validates the saved reference but
reads live corpus/configuration paths without fully binding them to the capture.
In-memory `Path.read_text` substitutions reproduced these accepted mutations:

- Double `num_key_value_heads`: geometry changes from 57,344 to 114,688 B/token.
- Replace the first source document's text while preserving IDs/questions/golds.
- Remove every `Stored ... tokens` log line: retrieval checks still pass; the
  store list is collected but not required.

The sealed R8 files still verify. This is not evidence that their current numbers
are wrong. It is a limitation of the standalone re-reduction and assertion
coverage; a correct file seal does not fill a semantic validation gap.

### C. Oracle policy and research inference: issues to adjudicate

The R8 HF-token gate remains a historical FAIL. But storage correctness,
cross-engine numerical identity and application accuracy are different questions.
R7 legitimately used an independent same-backend SDPA oracle for C3 after an
eager mismatch. Consider a prospective C2 protocol using engine-appropriate
resident/restored controls and common task grading instead of requiring every
optimized engine to generate identical HF tokens. Preserve old failures rather
than retroactively changing their gate.

Likewise, 12 small calibration sessions do not establish a small deployment;
small chunk tails do not establish negligible cache overhead; an actor's lower
endpoint latency does not establish zero framework-integration value. None of
these cautions is positive evidence for Djinn. Evaluate the remaining tradeoff.

## 9. Required scientific analysis and thought experiments

For each serious candidate, follow actual application and runtime control flow:
who owns which bytes, when they are produced, what future computation consumes
them, what can be reconstructed, what stays on GPU/host, when admission releases
resources, and what is observable to the client. Include transfer completion,
borrowed references, close/retry/expiry and failure. A scenario description alone
is insufficient.

Evaluate at least these discriminating cases:

1. A stateful document-analysis service under low and high competing demand,
   with a competent shared vLLM/LMCache alternative, including supported normal
   batching and cache policies. Count both queueing and residency opportunities.
2. Analyst intervention where every operation is known in advance versus a
   genuine later decision. Allow selected-state retention, recomputation and
   bundling when semantically valid; do not manufacture external dependence.
3. Oversized execution alone versus combined weight streaming and private-state
   parking. Derive simultaneous host/GPU/bandwidth constraints before adding
   isolated benefits. Separate feasibility, cost and unique application value.
4. Shared framework infrastructure versus two specialized stores behind a common
   endpoint. What implementation, test and maintenance obligations are actually
   saved? What remains duplicated? Code size alone is not the answer.
5. Short successful lifecycles versus repeated operations, expiry races, resource
   saturation and cleanup. Explain which old tests would miss a counterexample.

Use quantitative models when helpful, but state assumptions. Neither
`idle > park + restore` nor `T >= max(compute, transferred_bytes/bandwidth)`
establishes service goodput or a measured superiority claim by itself. Compare
the best feasible policies and endpoints, not a deliberately resident-only,
recompute-only, cache-disabled, padded-incorrect or weaker-precision opponent.

Distinguish:

- a newly demonstrated useful capability;
- lower overhead for an already supported capability;
- reduced engineering burden from reusable infrastructure;
- correctness repair;
- workload characterization;
- a negative result that actually changes an external scientific belief.

If suggesting a new application, provide a concrete operation, relevant state,
credible baseline, proposed difference, failure condition and smallest useful
test. Do not return an unranked catalogue of application families. No requirement
to find a positive candidate exists.

## 10. Prior art and review fairness

Use dated primary papers, official documentation and source at named versions.
Begin with the closest comparator for each actual claim, not every system below.
The list is a search route, not a declaration that all capabilities are equivalent:

- vLLM/LMCache, SGLang and InferCept for stateful inference/cache management.
- FlexGen, Hugging Face Accelerate and ZeRO-Inference/DeepSpeed for oversized
  execution and movement/placement tradeoffs.
- NNsight/NDIF, TransformerLens and a competent retained-model actor for model
  intervention and selected-state reuse.
- PipeSwitch, ServerlessLLM, Clockwork/AlpaServe and relevant GPU sharing work
  where the proposed scope actually includes their endpoints.
- RIFL and relevant transaction/reclamation work only for claims about reusable
  retry/custody semantics, particularly if considering V4.

Separate novelty relative to work available at the original submission from
novelty for a new submission now. Later prior art may narrow today's opportunity
without proving the original hypothesis unoriginal at its submission date.
Verify release dates and distinguish published mechanisms from current software.

Do not infer impossibility from missing keywords. Do not treat a library's
advertised feature as a measured workload result. Do not compare oversubscription
factors across unlike precision, batching, host resources or denominators.
Bit-exact output is useful correctness evidence, not inherently novel; passing
it is especially meaningful when an independent oracle actually caught defects.

## 11. What your final report must deliver

1. **Detailed current status:** original objective, current served architecture,
   what works, support limits, current evidence, and open decisions. Separate
   implementation maturity from scientific readiness and venue eligibility.
2. **Original-to-current claim ledger:** original claim and source; original
   evidence; current evidence; classification of the gap; and whether to keep,
   narrow, repair, replay, defer or withdraw it. Explain whether each UT gap is
   measurement error, interpretation error, implementation drift or missing work.
3. **Prioritized findings:** severity, source/function/artifact, evidence status
   (reproduced, source-demonstrated, inferred, or untested), concrete consequence,
   and smallest remedy/test. Report which current critiques do NOT hold too.
4. **Application and novelty assessment:** actual control-flow thought experiments,
   nearest strong baseline, a plausible benefit if any, defeating cases, and
   whether the difference is capability, performance, reuse, or none established.
5. **Resubmission judgment:** strongest honest candidate paper claim; strongest
   argument against it; what evidence would change your mind; whether original
   experimental replay would close that gap or merely restore historical coverage.
   No unsupported acceptance probability or invented PC consensus.
6. **A bounded next-work recommendation:** at most three prioritized work packages
   with the decision each answers, required inputs, reasonable effort estimate,
   acceptance/failure observations, and owner-versus-engineer decisions. Separate
   necessary safety repairs from work that can earn research credit. Recommend
   stopping or reframing if that is the best use of effort.
7. **Audit limits:** exactly what you inspected, re-reduced or executed; inaccessible
   material; assumptions; and what remains unknown. Do not imply a whole-runtime
   certification from a few controls or a whole historical replication from R6.

Use `path:line` plus artifact keys/values for local claims, and direct primary
links for literature claims. Give concise, auditable reasoning and counterexamples;
do not produce a transcript of private deliberation. Resolve the central judgment
before polishing prose or expanding the review into another strategy process.

The desired outcome is an independent answer to: **What do we genuinely have,
what is worth retaining from OSDI/UT, and what is the smallest credible path to
a stronger scientific result—or a justified decision not to pursue one?**

---

Preparation note: the prompt structure separates assignment, evidence context,
permissions and deliverables following [official prompting guidance](https://developers.openai.com/api/docs/guides/prompt-engineering).
This formatting guidance is not a source for any Djinn scientific claim.
