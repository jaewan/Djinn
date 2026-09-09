# External semantic-observation package result v1

**Status:** package ready; synthetic rehearsal passes; no natural evidence acquired

**Date:** 2026-08-20

## Implemented

- `make_validity_field` constructs effect/guard records from exact expected and
  observed identity digests, preventing callers from duplicating or weakening the
  evidence-digest rule.
- `DetachedAttestationEnvelope` binds canonical observation JSON, observation and
  payload digests, signature bytes, algorithm and verifier identity.
- `attach_detached_attestation` accepts an operator-provided signer; no private key
  or cryptographic library is embedded in Djinn.
- `make_envelope_verifier` binds the envelope to the source, externally expected
  algorithm/verifier identity and injected signature verifier before the ledger can
  accept natural evidence.
- `OperatorObservationRecorder` now requires an explicit provenance class, so a
  rehearsal cannot silently default to `natural_operator`.
- `scripts/asplos_semantic_operator_rehearsal.py` exercises record, topology
  capture, detached signing, export, verification, sealing and counterfactual
  comparison in one command.

Plants reject changed observations, substituted signatures, changed algorithm,
changed verifier identity, changed source, malformed signatures, changed validity
identities and caller-asserted synthetic provenance.

## Rehearsal result

The local rehearsal records one 16-byte storage with two aliased views, exports no
pointer or tensor value, verifies its detached envelope, and returns:

- evidence class: `synthetic_development_only`;
- comparison: `INDETERMINATE_MISSING_NATURAL_LINK`;
- semantic action: `REFUSE_UNKNOWN`; and
- closes semantic gate: `false`.

The output and provenance are sealed at
`artifacts/asplos/semantic_operator_rehearsal_20260820_358ca07`.

Focused package and telemetry suite: **52 passed**. This is plumbing evidence only.
Broad non-GPU regression with `CUBLAS_WORKSPACE_CONFIG=:4096:8`: **1,505 passed,
1 skipped, 29 deselected, 4 xfailed**.

## Status and next authority

The local package work is complete. Semantic gate S remains
`INDETERMINATE_S_EVIDENCE`. The next action requires an Alibaba or Roboflow operator
to select its verifier, install the hook at the real component decision boundary
and return an independently attested event. No scheduler, ring or R3 mechanism is
authorized meanwhile.
