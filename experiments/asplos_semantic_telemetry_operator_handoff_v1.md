# Operator handoff: one natural semantic observation

**Scope:** Alibaba GenTD26-compatible diffusion component boundary or Roboflow
model-block boundary only

**Research status:** prepared but not deployed; this document does not authorize
R3 or make a performance claim

## What the operator runs

The operator imports
`experiments.semantic_telemetry.operator_recorder.OperatorObservationRecorder` at
the existing retain/load/evict/prefetch decision boundary. The integration must:

1. construct `ArtifactIdentity` from component content, generation, PyTorch/runtime
   and serving-configuration digests;
2. give both controller arms the same `DecisionInput` and `ControllerPolicy`;
3. pass the actual live component tensors to `named_tensors` so storage/view
   topology is measured rather than declared;
4. supply effect and guard fields as observed identity comparisons, typed Unknown,
   or positively evidenced irrelevance—never inferred false from source silence;
5. inject a device-total physical sampler and monotonic clock;
6. wrap the actual component action in `perform_action`; and
7. sign the detached observation payload with an operator-owned secret or external
   signer.

The included HMAC helper is a reference verifier for a controlled study. A real
operator retains the key and independently provisions the verifier. No key is
committed, logged or transferred with the observation.

For external use, prefer `attach_detached_attestation` with the operator's existing
PKI/HSM/library and export `DetachedAttestationEnvelope`. Djinn receives the
canonical record, envelope, public verifier identity and verification result; the
signing implementation remains operator-owned.

## Required preflight

Run:

```bash
../.venv-a40-py311/bin/python -m pytest -q \
  tests/test_semantic_operator_recorder.py \
  tests/test_semantic_telemetry_core.py \
  tests/test_semantic_counterfactual.py \
  tests/test_semantic_telemetry_adversarial.py \
  tests/test_semantic_telemetry_integration.py
```

Then dry-run all ten plants in
`experiments/asplos_semantic_telemetry_natural_observation_protocol_v1.md` before
reading any semantic-on action.

## What may leave the operator

- canonical observation JSON or its digest;
- logical storage IDs, byte counts, dtype/shape/stride/offset and content digests;
- expected/observed effect and guard identity digests;
- physical memory/action/outcome measurements; and
- the detached attestation plus independent verification result.

Raw tensor values, model weights, prompts, process pointers, the attestation secret
and proprietary scheduler code must not leave the operator.

## Acceptance and stop

A record is usable only if the operator-owned verifier seals it and
`compare_sealed_counterfactual` binds the same request, policy and physical action.
A synthetic/local record validates the plumbing only. If the operator cannot expose
one of storage topology, effect/version or guard identity at its real decision
boundary, that field remains Unknown and S remains indeterminate.

Do not tune the policy after observing the arm difference. Do not replace a failed
or matched event with a different workload. Submit the sealed event and its
predeclared plant outcomes for independent review before any R3 implementation.

The one-command local preflight is:

```bash
../.venv-a40-py311/bin/python scripts/asplos_semantic_operator_rehearsal.py
```

Its output must say `synthetic_development_only`,
`INDETERMINATE_MISSING_NATURAL_LINK`, and `closes_semantic_gate: false`.
