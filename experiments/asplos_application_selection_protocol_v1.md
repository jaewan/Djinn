# Prospective ASPLOS natural-idle application selection protocol v1

Status: **FROZEN** 2026-08-18, before any candidate was scored and before any
Djinn measurement on any candidate.

Purpose: select the real natural-idle application that will determine Djinn's
primary endpoint, strongest baseline, execution route, and application-certified
compatibility closure.

This protocol is deliberately **mechanism-blind**. Eligibility does not mention
LazyTensor, exact-dispatch capability levels, strict mode, or any Djinn execution
route. Which route an application uses is a *measured outcome after selection*
and may not retroactively change eligibility. The leadership decision this
protocol implements is: **application first, route second.**

Related records: `ASPLOS_PAPER_SKELETON.md` §§A1.1–A1.2c (compatibility and
capability state), `experiments/djinn_phase1_census_v1.md` (the earlier
continuation/lifecycle census, whose sealed result found insufficient population
for *that* thesis and which supplies no positive population evidence for this
one).

## 1. Eligibility criteria

All ten must hold. Each is recorded per candidate with the evidence used.

1. **Independent existence.** The application exists independently of Djinn, in
   public code or a reproducible external artifact.
2. **Real workflow.** It is an application workflow, not a synthetic tensor loop
   or a tutorial snippet.
3. **Natural external idle.** Idle is caused by a tool, user, sensor, simulator,
   network, storage, or workflow dependency. An injected `sleep` is not idle.
4. **Below-serving-API requirement.** It requires PyTorch-level behavior
   materially richer than an ordinary completion API, and that requirement is
   *demonstrated*, not asserted.
5. **State across idle.** Meaningful immutable reuse, private mutable state, or
   application context is preserved across idle boundaries.
6. **Defensible oracle.** An exact or tolerance-bounded correctness oracle exists.
7. **A40 reproducibility.** It runs reproducibly on the available single A40 under
   pinned dependencies, model revisions, and seeds.
8. **Competent alternative.** A competent practical alternative exists, especially
   a Ray/PyTorch composition, so a comparison is possible at all.
9. **Natural boundary and objective.** It exposes a natural request/session
   boundary and a measurable operator-facing objective.
10. **Mechanism-blind selection.** It is not selected using Djinn latency,
    throughput, capacity, footprint, or compatibility.

Explicitly **not** eligibility requirements: LazyTensor compatibility,
exact-overload availability, strict-mode admissibility, or use of any particular
Djinn route.

## 2. Rejection criteria

A candidate is rejected when any of these holds. The reason is recorded verbatim
and the candidate row is preserved.

- **R1 Serving-complete.** A completion or KV-serving system already expresses the
  entire application.
- **R2 Synthetic idle.** Idle is injected, or has no defensible trace or
  distribution.
- **R3 Negligible state.** Retained state or immutable reuse is operationally
  negligible.
- **R4 Microbenchmark.** It is a tutorial or microbenchmark with no realistic
  workflow.
- **R5 Actor-sufficient.** A competent live actor already solves the stated
  problem without losing a required semantic.
- **R6 Unreproducible.** It cannot be reproduced, or cannot be given an exact
  correctness oracle.
- **R7 Unavailable.** Required hardware, accounts, or datasets are unavailable.
- **R8 Asserted requirement.** Its PyTorch-level requirement is asserted but not
  demonstrated.

## 3. Selection order

Candidates are ordered by these criteria, in this precedence. Ties are broken by
the next criterion down, never by estimated Djinn advantage.

1. evidence that the workflow and its idle are real;
2. necessity of PyTorch-level behavior;
3. reproducibility and oracle quality;
4. relevance of retained state and shared immutable artifacts;
5. availability of a strong baseline;
6. feasibility on the A40.

**Forbidden tiebreaker:** estimated or measured Djinn advantage of any kind.

## 4. Candidate classes to enumerate

At least these five, so the population is not shaped around one lineage:

- C1 interactive model inspection or activation intervention;
- C2 tool-using or workflow-driven ML with actual external I/O;
- C3 streaming or recurrent inference with real arrival gaps;
- C4 online RL or simulation with CPU/environment phases;
- C5 interactive scientific, multimodal, or generative workflows.

## 5. Per-candidate record

Every candidate considered is recorded with all of:

application and revision · maintaining organization · real use case · source of
natural idle · evidence or trace for the idle distribution · PyTorch-level
behavior required · whether completion serving suffices · immutable
model/artifact state · private mutable state · temporary state · natural session
boundary · correctness oracle · strongest incumbent · Ray/PyTorch alternative ·
specialized alternative · A40 and dependency feasibility · eligibility verdict ·
rejection reason if rejected.

## 6. What may and may not be run during screening

**Permitted:** bounded native-only reproduction, to verify that the application
and its boundary are real, and to check dependency and A40 feasibility.

**Forbidden:** any Djinn comparative performance measurement, and any use of a
Djinn result as a selection input.

## 7. Outcome rule

Select one **primary** application and one **fallback from a different
application lineage**.

If no candidate satisfies these frozen criteria, the outcome is
**`NO_ELIGIBLE_APPLICATION`**, which is a `NARROW`/`DEFER` signal for the paper.
Under no circumstance is the correct response to weaken a criterion, reinterpret
a rejection after seeing the population, or construct an application for the
purpose. Reinterpreting these rules after seeing candidate counts makes the
screen development data rather than a result, by the same standard applied in
`experiments/djinn_g4_ray_substitution_accounting_v2.md` §9.3.

## 8. After selection

Route classification happens only after selection, and cannot change it. Each
consequential operation is classified as: `EXECUTE_MODEL` ·
subgraph/materialization · activation intervention · persistent-state lifecycle ·
unsupported/opaque · external effect outside Djinn's guarantee.

If the selected application materially requires the subgraph route, a bounded
`__torch_dispatch__` capture design plus risk analysis is produced as a decision
checkpoint and presented for user direction **before** implementation, because it
changes the ASPLOS critical path.
