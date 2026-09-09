# External semantic-observation package plan v1

**Status:** frozen before package implementation or rehearsal outcome

**Date:** 2026-08-20

## Objective

Make the already-authorized operator recorder usable at one Alibaba or Roboflow
decision boundary without expanding into a scheduler or requiring the operator to
share private keys, tensor values, weights or proprietary controller code.

## Minimum additions

1. A helper must construct effect/guard `SemanticFieldRecord` values from exact
   expected and observed identity digests; callers must not manually duplicate the
   evidence-digest algorithm.
2. A portable detached envelope must bind canonical observation JSON, observation
   digest, attestation-payload digest, signature bytes, algorithm and verifier
   identity. The package supplies no cryptographic algorithm or private-key store;
   the operator injects signing and verification callbacks backed by its existing
   PKI/HSM or approved library.
3. The ledger verifier must accept a record only when the envelope, signature
   digest, canonical observation and external verifier all agree.
4. A JSON export must be deterministic, contain no raw tensor values or pointers
   and be independently replayable.
5. A local rehearsal must exercise the full record/sign/export/verify/seal/compare
   chain and be labeled synthetic development evidence.

The existing HMAC helper remains a local controlled-study reference. HMAC is not
described as public-key provenance and no HMAC key may be committed or exported.

## Plants

- mutate canonical observation after signing;
- substitute a signature from another observation;
- change algorithm or verifier identity;
- supply non-hex or empty signature;
- mismatch expected/observed validity kind;
- alter effect/guard identities without updating the sealed field;
- replay the envelope against a different source; and
- verify with a permissive/caller-asserted natural flag but no envelope.

## Stop and authorization

Package completion changes no scientific gate. A local rehearsal cannot close S.
After package verification, local implementation stops. Only an independently
attested event from one of the two frozen operator units can authorize the next
research decision.
