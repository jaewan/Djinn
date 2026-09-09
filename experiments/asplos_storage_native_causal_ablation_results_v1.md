# Storage-native transaction causal ablation results v1

Protocol: `asplos_storage_native_causal_ablation_protocol_v1_1.md` (v1 identity
oracle corrected prospectively, before any result). Implementation and harness:
commit `040882c`. Artifact:
`artifacts/asplos/storage_native_causal_ablation_v1_20260820_040882c`.

## Verdict

`CAUSAL_TRANSACTION_IMPROVEMENT`.

On the A40, replacing full-bundle hashing plus two authority validations with
digest-only backing-storage hashing plus one authority snapshot reduced the
median of five run-level medians by **6.23% at approximately 1 MiB** and
**19.04% at approximately 4 MiB**. All five repetitions were positive at both
sizes. Median run-level p95 improved by 8.11% and 6.13%, respectively.

Every run matched values, storage-content digests, logical-version evolution,
effect closure, staged/hashed bytes, and zero state-payload egress. Independent
graphs retained distinct commit identities. The mechanism plants observed two
authority validations plus full-bundle hashing in L and one validation plus
digest-only hashing in O.

CPU was deliberately non-load-bearing and noisy: -4.09% at 1 MiB and +10.95%
at 4 MiB, including one large negative repetition. It does not enter the A40
verdict and cautions against a universal latency claim.

## Interpretation

The optimization is real, but it explains only part of the earlier 57–78%
canonical-versus-storage-native gap. The causal effect is size-dependent and is
6–19% on the frozen GPU transaction endpoint, not a 2x optimization. The larger
result therefore also comes from avoiding canonical publication architecture
and from the corrected replicated measurement design.

This result establishes neither application benefit nor advantage over an
equal-information Ray resident actor. Those are separate gates.
