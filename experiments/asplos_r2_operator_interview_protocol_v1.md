# R2 independent operator-interview protocol v1

Status: **prepared but not activated; no interview may be counted until this file is committed**

Date: 2026-08-19

Purpose: provide the only currently authorized route for reopening operator gate O
after the public-source screen returned `DEFER_O`. This protocol gathers evidence;
it does not authorize semantic gate S, R3, implementation, or a paper claim.

## 1. Population and independence

An eligible participant currently operates, capacity-plans, or is on call for a
repeatedly executed **non-LLM PyTorch GPU** workload. Model authors without
deployment responsibility and reports about LLM-only or CPU-only systems are
ineligible. Record organization and team using blinded identifiers. Multiple
participants from one organization count as one independent organization and no
more than two reports from one organization enter the threshold.

Recruit outside the Djinn author/advisor organization. Disclose prior collaboration,
funding, and whether the participant saw Djinn's design before answering. Exclude the
project authors, current implementers, and anyone coached toward a desired answer.

Obtain the required institutional/ethics determination and participant consent
before collection. Do not publish identifying quotations, traces, or workload facts
without explicit permission.

## 2. Fixed interview instrument

Ask in this order, without describing Djinn until question 10. Preserve negative,
unknown, and not-applicable answers verbatim in the coded record.

1. What non-LLM PyTorch GPU applications do you operate, and what is your role?
2. What is the natural scheduling/request/job boundary and the operator objective?
3. Which GPU-resident objects persist across that boundary: whole model weights,
   model components, optimizer state, activations, or other tensor state?
4. Have immutable weights or components caused a concrete capacity, cost, OOM,
   eviction/reload, cold-start, or SLO event? Describe the most recent event and how
   it was observed. “We expect it could” is recorded as hypothetical, not observed.
5. What model/component identity, arrival, residency, loading/eviction, memory, and
   SLO telemetry exists? Request aggregate or redacted evidence if shareable.
6. Is there a stable phase/component boundary at which only part of the immutable
   model is consequential? Is that boundary already explicit in application code?
7. What do you use today: one live actor/process, Ray, model server, checkpointing,
   manual `.to()`/offload, MIG/MPS, compiler/runtime tooling, or something else?
8. Why is that incumbent insufficient, and what incident or measurement supports
   the answer?
9. Would a policy that automatically chooses component residency at a declared
   boundary change a real decision? What safety/SLO condition must it preserve?
10. After a neutral one-paragraph description of phase-aware PyTorch residency, what
    integration constraints or failure modes would prevent deployment?

## 3. Prospective coding rule

A report qualifies only when all are true:

- the participant and workload meet section 1;
- the non-LLM workload is separable from any LLM fleet claim;
- question 4 records an actual observed or design-forced consequence, not opinion;
- immutable GPU residency is causal to that consequence;
- the consequence is capacity, cost, OOM, eviction/reload, cold start, or SLO loss;
- the evidence is GPU-specific; and
- the current incumbent and its limitation are named.

A report is **phase relevant** only when it also records a stable component/phase
boundary, an operator decision affected by component residency, and why whole-model
caching/offload does not already solve it. A public manual boundary does not count as
automatic semantic advantage; it strengthens the explicit-component baseline.

Two coders independently code every transcript before reconciliation. They must not
know the running threshold count while coding. Publish a disagreement matrix and
retain every exclusion reason. Missing consent or ethics approval makes a report
unavailable, not negative.

## 4. Frozen decision rule

This imports gate O unchanged:

- fewer than 6 qualifying independent reports, fewer than 3 organizations, or fewer
  than 2 phase-relevant reports across 2 organizations -> `DEFER_O`;
- 6 or more qualifying reports across 3 or more organizations, but the phase
  condition fails -> `DEFER_O_PHASE`;
- both thresholds pass -> `PASS_O_PHASE`, which authorizes semantic gate S only;
- unusable provenance, post-hoc coding changes, or unresolved load-bearing coder
  disagreement -> `INDETERMINATE_O`.

Passing O does not establish prevalence, performance, safety, or a Djinn advantage.
It establishes an independently reported owner population worth testing against the
strongest explicit-component and whole-model incumbents. S must still show that
PyTorch semantic information changes a correct action which those baselines cannot
derive from the same public observations.

## 5. Required sealed outputs

Before reading a verdict, seal: recruitment log; eligibility decisions; consent and
ethics status (without private data); redacted transcripts or auditable coded
extracts; both independent code sheets; reconciliation log; organization-deduplicated
counts; reducer output; and plants for every verdict branch. Raw confidential data
must remain outside the repository with a manifest of withheld items and custody.
