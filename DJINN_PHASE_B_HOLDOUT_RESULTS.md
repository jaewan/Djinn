# Phase B — the holdout: draw sound, execution weak

Date: 2026-08-17. Rule: `experiments/djinn_phase_b_selection_rule_v1.md`, frozen
before any candidate was enumerated. Artifacts:
`artifacts/asplos/phase_b_draw_20260817`, `.../phase_b_holdout_20260817`.

## Result, and why it must not be quoted yet

**6 of 6 admitted under RTT**, against the development set's 2 of 6.

That looks like a strong positive and I am not going to present it as one,
because **the execution has two defects that both run in the favourable
direction** and both are mine.

### Defect 1 — I re-implemented the workloads

The harness reproduces each drawn workload's *state shape* rather than importing
upstream code, because several upstream scripts are `__main__`-driven and not
importable. So this measures **whether those state shapes are expressible**, not
**whether the upstream implementations are admissible**.

The holdout existed to remove my influence from *selection*. I removed it there
and reintroduced it in *implementation*. A workload I write, knowing what the
contract handles, is not an independent draw.

### Defect 2 — I standardised the optimizer

All six run `AdamW` with one loss and one backward. Upstream, `mnist` uses
Adadelta with an LR scheduler; others differ too. **Standardising flattened
exactly the variation the holdout was supposed to probe.**

## What the draw did legitimately show

The draw itself is sound, and it produced a finding independent of the execution:
**the population is dominated by plain supervised training loops.**

| drawn workload | shape |
|---|---|
| gat, gcn, siamese, regression, mnist, pyg/autoencoder | model + optimizer, one loss, one backward |

**None** of the development set's blockers appears anywhere in the drawn six:

- RNG consumed inside the transition (blocked DQN and BoTorch);
- non-tensor object state (a live simulator);
- dynamic control flow (beam search);
- a replay buffer with cross-component aliasing.

So the honest reading of 2/6 versus 6/6 is **not** "the development result was
selection-driven pessimism". It is that the development set was **deliberately
chosen for structural diversity and therefore over-sampled hard shapes**, while a
random draw from this population returns the easy shape almost every time.

That cuts both ways, and both belong in a write-up:

- **For the contract:** RTT handles the common case in this population.
- **Against generality:** the holdout does not exercise the hard shapes at all,
  so it says nothing about whether the RNG blocker or the object-state blocker
  generalises. The one thing the holdout was most needed for, it did not test.

## Against the pre-registered acceptance criterion

The rule said a materially different holdout rate means the development result
was selection-driven and every count must be restated. The rate **is** materially
different — and the diagnosis above says the cause is sample composition, not
selection bias in the development set's *evaluation*.

**I am not restating any count on this evidence.** The criterion was written
assuming the holdout would exercise comparable shapes. It did not, and a rule
applied mechanically past its assumption is worse than a rule reconsidered in the
open. What the criterion should have said — and what a v2 of it must say — is
that the comparison is only meaningful if the two samples span comparable state
structure, and that stratifying the draw by state shape is the fix.

## What has to happen before 6/6 means anything

1. **Import the upstream implementations** rather than reproducing their shapes,
   accepting the `__main__` plumbing that requires.
2. **Keep each workload's own optimizer and schedule.**
3. **Stratify the draw by state structure**, so a holdout contains hard shapes in
   proportion to the question being asked — otherwise a random draw from a
   population of supervised loops will keep returning supervised loops.

Until then this is a **negative result about my harness**, not a positive one
about the contract.
