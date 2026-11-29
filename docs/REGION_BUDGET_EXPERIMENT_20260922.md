# Bounded budget experiment and independent application gate

2026-09-22. Written before the new A40 performance acquisition. This executes
the user's two parallel tracks after the qualification review. Historical
results and refusals remain unchanged.

## Hypothesis and scope

The existing retained-state quota prevents useful temporary batching. An explicit
additional region allowance can remove that restriction without granting more
persistent state, larger messages or weaker lifetime guarantees. This is one
bounded policy revision, not a scheduler/compiler/concurrency project.

Implementation: worker `DJINN_REMOTE_REGION_TEMPORARY_BYTES`, default zero;
client explicit `region_temporary_bytes`, exact schema/amount negotiation. The
additional live backing limit applies only to schema-read-only FX-compatible
regions, including cold certification and earlier retained outputs within
`observe_many`. `run` still checks complete final public backing at publication.
Ordinary operations, private-mutating interpreted regions, retained state and
wire limits keep their existing budgets. Aggregate worker/physical/host checks,
dependency restore, custody, completion, quarantine and delivery remain intact.

One agent owns production and focused tests; a second independently attacks
admission/lifetime/negotiation. The parent owns experiment implementation,
source freezes and sequential A40 jobs. A third agent independently screens one
real application opportunity, using native/source evidence before any port.

## Prospective acquisition contract

Use the pinned GPT-2 workflow, independent native oracle and generic centralized
executor from the prior packet. Preserve full composite logits bitwise, declared
exploration tolerance, output trees, aliases, GPU-free clients, survivor checks
and cleanup. Use the same affinity, nominal 2 GiB physical envelope, 64 MiB common
reserve, 1 GiB aggregate worker limit and 1 GiB host setting. Retained/wire limit
stays 512 MiB; Djinn clients request 512 MiB additional temporary allowance.
The central retained-only logical policy and weaker fault guarantees stay explicit.

1. CPU integration/adversarial checks, then A40 correctness controls and a
   two-turn-per-arm batch-144 smoke. A failed smoke stops the performance claim;
   repair only a concrete implementation or harness defect, preserving failure.
2. N=1 frontier at batch sizes **6, 12 and 144**, both arms, **16 measured turns**
   per client, **two counterbalanced arm orders**. Same source across points.
3. Select each arm's best tested batch by the arithmetic mean of its two
   per-cell median turn latencies, requiring both cells to pass. Ties choose the
   smaller batch. This is a best-tested point, not a global optimality claim.
4. At those independently selected batches, acquire **N=2 and N=4**, 16 turns
   per client, two counterbalanced orders. Client work/output and physical
   envelope remain identical even if the chosen decompositions differ.

The frontier and selected-batch campaign are one declared study; no hidden
post-result batch search or larger physical envelope. Native-oracle/pressure
setup is excluded from service timing and remains recorded. Record all failures,
missing cells and unoffered planned work. No population p99 from these samples.

## Predeclared engineering decisions

These are provisional engineering targets for the word "close", not observed
industry requirements or proof of application value. Report each independently:

- **Safety:** every scored cell passes its full numerical, ownership, budget,
  source and cleanup contract. Failed shapes cannot be silently omitted.
- **Warm efficiency:** at each N, Djinn's mean of cell medians is <= **1.25×**
  the best-tested central value. Also report per-order ratios and ranges.
- **Useful throughput:** at N=2/4, the mean observed completion throughput is
  >= **80%** of central at its selected batch.
- **Short-session total cost:** for the declared 16-turn sessions, mean elapsed
  worker-start-to-last-client-close is <= **1.5×** central. This includes worker
  startup, client imports/preparation, capture/certification, measured turns,
  validation, coordination and survivor/close checks; it excludes ballast,
  reference generation and the final inspector. Raw client cold costs are
  reported separately. Do not substitute warm latency for this endpoint.

Any improvement over old Djinn is insufficient to pass these targets. Failure
leads to attribution and a research decision, not an automatic new tuning round.
No numerical threshold will be revised after seeing the result. This experiment
does not establish a deployment SLO, fairness or long-session economics.

## Independent application-opportunity gate

In parallel, inspect a complete real native workflow and its actual state,
decision boundaries and capable alternatives. A parking claim needs measured
useful retention beyond GPU activity; immutable sharing/reusable management can
be a separate opportunity. Do not invent idle time or require unnecessary fault
semantics. Existing SAM2 and SENSE negatives remain negative.

Advance only with a specific responsibility/resource advantage to test, compatible
framework scope, native counterfactual, and a predeclared falsifier. Source-level
plausibility without measured deployment demand must be labelled accordingly.
A negative or evidence-limited decision completes this track; it does not trigger
another port. The result can stop broad platform work even if the budget fix is
safe and faster. Record it in `APPLICATION_OPPORTUNITY_GATE_20260922.md`.
