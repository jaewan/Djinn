# Semantic telemetry vertical slice — implementation plan v1

Status: **implementation plan frozen before integration outcomes**

Date: 2026-08-20

## Outcome sought

Corrected semantic gate S is `INDETERMINATE_S_EVIDENCE` because the natural
operator sources do not bind PyTorch storage topology, tensor effects/versions or
compiler guards to a physical load/retain/evict action and consequence. The next
software artifact is therefore a read-only evidence instrument, not R3, a scheduler
or a ring rewrite.

The vertical slice must answer one question reproducibly:

> Holding a content-complete explicit component controller and policy fixed, does
> adding an observed PyTorch semantic field change the physical decision, and is
> that field naturally linked to the resulting capacity/loading/SLO outcome?

Synthetic tests establish instrument correctness only. They cannot close S without
an independently obtained natural trace or operator deployment.

## Architecture

Three separable layers are required:

1. **Observation record.** Immutable, schema-versioned records bind provenance,
   complete component/artifact identity, logical storage/view topology, optional
   effect/version and guard evidence, physical before/after samples, the selected
   action and its outcome. Process-local storage pointers may correlate one sample
   but must never be serialized as durable identity. Tensor values are forbidden.
2. **Counterfactual controller.** A pure deterministic function runs the same
   policy twice: first with the strongest explicit inputs, then with semantic
   fields enabled. Missing semantic evidence produces `Unknown` or
   `INDETERMINATE_MISSING_NATURAL_LINK`; it never becomes false or zero.
3. **Adversarial gate.** Independent plants verify identity coverage, alias-aware
   byte accounting, deterministic serialization, equal baseline access, temporal
   action/outcome binding, fail-closed unknowns and non-vacuous differentials.

The implementation lives under `experiments/semantic_telemetry/`. It may reuse
`ContinuationBundle`, exact operator identity and the H-SEB storage/effect oracle,
but it must not modify production server, scheduler, LazyTensor, ring, cache or
publication paths.

## Public contracts

The observation layer exports typed records and deterministic canonical JSON/digest
operations. Every decision-relevant field is either observed with authority and
provenance or carries a typed unknown reason. A digest must change when any
decision-relevant identity, semantic observation, physical sample, action or
outcome changes.

The counterfactual layer exports:

- actions: `RETAIN`, `LOAD`, `EVICT`, `PREFETCH`, `REFUSE_UNKNOWN`;
- comparisons: `MATCHED_EXPLICIT`, `DIFFERENTIAL_OBSERVED`,
  `INDETERMINATE_MISSING_NATURAL_LINK`; and
- a deterministic explanation naming the exact field that changed a decision.

The explicit arm receives content/version-complete component identity, measured
unique bytes/load latency, active-use status, arrivals/queue and the same public
PyTorch metadata whenever available. A name-only cache is invalid, not a baseline.

## Acceptance criteria

Before this slice is called usable:

1. canonical serialization is stable under mapping/insertion-order changes;
2. complete identity changes on every planted identity-axis mutation;
3. aliasing is counted by unique backing storage, while views retain shape, stride
   and offset;
4. raw tensor values and process-local pointer identities cannot enter a record;
5. unavailable topology/effects/guards remain typed Unknown;
6. stale versions and guard mismatch cannot authorize reuse;
7. physical samples and outcomes bind the same event/action identity and monotonic
   timestamps;
8. the explicit and semantic arms share the same policy and common inputs;
9. a semantic differential requires observed natural linkage, not merely a
   synthetic plant; and
10. adversarial tests fail when each load-bearing check is removed.

## Engineering method

- Small pure modules with immutable dataclasses and dependency-free reducers.
- Versioned schemas and canonical serialization at boundaries.
- Design by contract: validate at construction and reject partial records.
- Functional core, imperative shell: GPU/NVML/PyTorch sampling is injected; policy
  comparison remains pure and CPU-testable.
- No hidden global state; deterministic fixtures and replayable JSON.
- Property/invariant tests plus planted defects, followed by focused and broad
  regression suites.
- Preserve the dirty worktree and stage only owned files.

## Execution order and stop rules

1. Freeze this plan.
2. Implement observation core and counterfactual controller independently.
3. Run independent adversarial tests before any natural measurement.
4. Integrate only if the interfaces remain fail-closed and equal-access.
5. Run a synthetic local trace to prove instrumentation, explicitly labeled
   non-natural and non-paper evidence.
6. Seek a targeted natural/operator trace carrying the missing fields.

Stop before R3 if the explicit arm matches, natural linkage is unavailable, the
instrument leaks values/pointers, any Unknown authorizes action, or semantic-on and
semantic-off do not share the identical policy and common inputs.
