# Semantic telemetry implementation result v1

**Date:** 2026-08-20

**Plan:** `experiments/asplos_semantic_telemetry_implementation_plan_v1.md`

**Scope:** research evidence instrument only; no scheduler, ring, R3 mechanism or
performance result

## Result

The planned local instrument is implemented under
`experiments/semantic_telemetry/`. It provides:

1. an immutable, canonical, append-only observation record for artifact identity,
   alias-deduplicated storage/view topology, effect/guard identity comparisons,
   physical before/action/outcome/after samples and detached provenance;
2. a pure counterfactual controller that holds common inputs and policy fixed and
   fails closed on missing, unknown, synthetic or unlinked semantic evidence; and
3. a sealed integration boundary that binds the observation to request, complete
   component/runtime/configuration identity, policy, action, latency and physical
   delta.

Natural evidence is accepted only through an injected detached-attestation
verifier over the observation payload. The repository does not contain a signing
key and makes no cryptographic provenance claim. Without a configured verifier,
the ledger rejects `natural_operator` evidence. Synthetic records may exercise
instrumentation but cannot produce a natural semantic-gate result.

## Adversarial findings during implementation

Independent red-team review found and caused repairs to the following
load-bearing defects before this result was recorded:

- unknown effect/guard evidence initially returned an action instead of refusing;
- caller-asserted natural linkage and arbitrary observation digests bypassed the
  ledger;
- the observation initially failed to bind request, policy, artifact and action;
- same-action decisions with different byte estimates were mislabeled physical
  differentials;
- shallow mutable containers could alter a frozen record after construction;
- a public static attestation token was replayable and did not bind the record;
- synthetic all-irrelevant evidence could escape the natural-evidence gate;
- prefixed and bare forms of one digest were treated as different identities; and
- effect/guard validity was initially a one-bit assertion rather than a comparison
  of expected and observed identities.

Plants now cover each class. Public semantic comparison accepts only sealed
observations; the unsealed reducer is private and used only for unit tests.

## Verification

- focused telemetry, counterfactual, integration and adversarial tests: **44
  passed**;
- focused telemetry plus existing R2 semantic-effect and Tensor Process tests:
  **106 passed**;
- broad non-GPU suite with
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`: **1,497 passed, 1 skipped, 29 deselected,
  4 xfailed**.

No GPU experiment and no natural/operator trace was run for this slice.

## Scientific interpretation and authorization

This result establishes that Djinn now has a substantially less gameable
instrument with which to ask whether PyTorch storage, effect or guard semantics
change a physical lifecycle decision under a fixed policy. It does **not**
establish that such a differential occurs in a deployment.

The semantic gate therefore remains **`INDETERMINATE_S_EVIDENCE`**. R2 selects no
resource action; R3--R6, scheduler/ring work and comparative performance campaigns
remain unauthorized. The next valid step is a targeted natural observation from
the already qualifying operator setting, using this exact schema and the strongest
explicit controller with identical metadata. If that observation produces no
semantic-dependent physical action, stop this mechanism rather than broadening the
workload search.
