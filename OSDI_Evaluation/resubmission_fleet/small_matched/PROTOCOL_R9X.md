# R9-X: one fresh complete-work comparison

Selected 2026-09-09, before acquisition. Main owns GPU, integration, source
custody and scientific acceptance. Three disjoint CPU workstreams implement the
public arm, incumbent arm and independent reducer. No runtime changes are
selected. This is the next bounded test under master-plan §14.35, not a new
matrix or an automatic publication verdict.

## Question and decision

Does physically retaining the original 80 private 8K histories provide a useful
complete-work cost tradeoff against capable KV offload or legal recomputation?
Each arm must finish both G2 visits of all 80 sessions. A count of parked images
cannot answer this question. One block gives descriptive costs only: no
significance, equivalence, sustainable density, application quality or SLO claim.
NARROW remains until a separate scientific assessment establishes consequential
comparative value. Correctness qualification cannot depend on which arm is fast.

## Fixed workload and resources

- Use the sealed R9-S `native_workload_8192_v2` fixture, not a regenerated or
  selected subset: cases `r9r-s000`–`r9r-s079`, 8,192 input tokens, two generated
  tokens on each of two visits, and eight tool tokens inserted once. Continue
  each arm's own actual first response. Exactly 160 responses/320 generated
  tokens per arm. This is a synthetic stateful workload, not document quality.
- Qwen/Qwen2.5-7B-Instruct revision
  `a09a35458c702b33eeacc393d103063234e8bc28`, served FP16; greedy G2 with EOS
  stopping off. No padding, batching expansion of Djinn, new precision policy,
  weights download or dependency changes.
- Local A40 only. Use the same unchanged exclusive monitor: five-second census
  query deadline, 96-GiB owned-process RSS ceiling, 8-GiB minimum host available,
  continuous process identity checks and final owned/GPU absence. The arm
  deadline is 1,500 seconds, independent of observed performance. No foreign
  process is signalled. No remote GPU and no artificial idle time or ballast.
- Djinn uses its real GPU-free client and public worker, opt-in
  `qwen2_last_position_v1`, 15-GiB Text cap, 48-GiB logical host pool,
  monotone measured phase workspace high-water and the unchanged 2.5-GiB safety
  margin. Do not freeze the numerical high-water at case0's old observation.
- Baselines use the pinned capable R9-S vLLM configuration: normal compilation,
  CUDA graphs, prefix cache, chunking and all80-ready batching; 0.90 GPU
  utilization, max80 sequences, 8,192-token scheduler budget. LMCache receives
  its normal 48-GiB L1 configuration. The connector-free arm may discard KV and
  recompute. No cache reset or timed log-probability instrumentation.
- These are matched inputs and declared resource policies, **not identical
  physical host reservations**. Report actual allocator reservations, logical
  state, owned-process RSS and driver memory separately. R9-W already exposed
  about70GiB reservation for35GiB of logical Djinn KV. Event-lagged/bogus pinned
  active-byte counters are not acceptance criteria; unsupported physical pinned
  accounting is `null`, not zero. LMCache occupancy is not total process pinning.

## Order, timing and qualifications

One prospectively fixed order: **Djinn park → vLLM+LMCache → vLLM without
connector**. First qualify the complete projected Djinn history, including
case78, and use that same acquisition as its one timed observation. Reduce it
independently before launching LMCache. Qualify LMCache before the last arm.
Only compare after all three qualify. This is not replicated/randomized evidence
and cannot estimate temporal drift. No old timing may enter a ratio.

Each arm warms a disjoint32-token request outside cohort timing. For each visit
all80 cases become ready together. Djinn serializes through its current public
interface; incumbent batching is allowed. Round0 ends after all first visits
and Djinn parks; round1 includes all dependent continuations and authoritative
request closes. Incumbent finished-request release suffices: retained legal
APC/LMCache cache entries must not be forcibly evicted to imitate Djinn owners.

Report two endpoints, never replace one with the other after seeing results:

1. Complete cohort: cohort dispatch start after warmup (and Djinn's initial
   before-cohort observation) to all delivered work, required closes and
   barrier observations/receipts completed. Charge actual wire, journaling,
   complete returned tensor capture and lifecycle observation work. No quadratic
   full-fleet snapshot per request is required; retain actual per-call primitive
   execution/admission/publication receipts and a complete80-image barrier.
   Per-request tensor/journal writes are included; final summary JSON and
   independent CPU/FP32 scoring are excluded. Arm-specific evidence costs are
   disclosed, not assumed to cancel. Preserve visit-round and request durations.
2. Complete episode: immediately before creating the worker through its actual
   final exit, including setup, disjoint warmup, cohort and terminal teardown.
   Outer source-copy/hash/seal and independent scoring are excluded. Preserve
   the external monitor's broader wall time as a different quantity.

Every delivered Djinn response must match its independent native full final
vocabulary vector and generated IDs exactly. All arms must meet R9-S's existing
0.05-nat per-token FP32 regret policy at **their actual causal prefixes**. This
is not identical cross-backend trajectories or an application-quality rule.
Reuse a numerical witness only after checking its original seal, source policy,
prefix and chosen-token identity. Keep all matching duplicate witnesses and
take the worst. Missing coverage requires a separately captured full-projection
FP32 score on the actual histories, outside cohort timing. Never change the
tolerance or replace an unfavorable valid score.

Djinn additionally requires all80 actual host images, all80 completed swap and
restore copies, actual published cache boundaries, authoritative81 closes
(including warmup), empty owners and the qualified terminal storage-expiry/
quiescence/fence/private-host-drain epilogue. Actual worker/client exit receipts
are separate obligations. The baseline requires actual finished requests and
owned service/engine/backing exits. Normal declared LMCache lifespan SIGTERM
may return -15 with explicit graceful-shutdown receipts; do not rewrite it to0
or fabricate exit codes for transient compiler descendants. All arms retain the
same strict external monitor and ownership cleanup gate.

## Source lineage and failure handling

Revalidate the sealed R9-W public shutdown/pressure prerequisites against their
relevant unchanged runtime/helper sources, and the R9-S baseline qualification
against its unchanged installed engine/connector/scorer sources. These are
role-specific historical qualifications, not a claim that their whole old
checkout equals the new wrapper. New helper/installed-observer sources and CPU
tests must freeze before the first acquisition and remain unchanged through the
block. Preserve actual files, all285 runtime sources, dependency source copies,
exact commands, raw replies, status/census events and manifests. No HEAD-only
build identity. Audit and source/prerequisite gates fail closed.

Any failure preserves the acquisition and stops this block. A concrete harness
defect may justify an explicitly documented new source/CPU qualification and a
new acquisition identity; never reroll to get favorable timings or outputs.
Partial completion has no complete-work ratio. No full repository suite,
replication campaign, model/hardware sweep, host-packing project or manuscript
work is selected by this protocol.

The imported `na1` packet is preserved unchanged under
`20260909_r9x/na1_handoff_v1`. Its55 CPU tests and exact85-file bundle are useful
preparation, not serving evidence. Adapt its complete-work/negative controls;
do not adopt its old arm order, whole-lock prerequisite circularity, unavailable
host counters, all-descendant exit0 rule or pre-R9-W pressure wording. No writes
or GPU work on na1 were needed.

## Resubmission interpretation

A positive one-block result licenses a bounded replication/attribution decision,
not a headline or acceptance forecast. A negative result narrows this candidate;
it does not prove every Djinn abstraction or application is valueless. Selected
OSDI'26 H100/L4 experiments can later establish scale after choosing supported
claims. Replaying unequal endpoints or cache-disadvantaged alternatives cannot
restore the original claims. Publication/withdrawal status and venue eligibility
remain author decisions, separate from this safe experimental work.
