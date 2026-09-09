# Storage-native transaction causal ablation protocol v1.1

Status: prospective correction. Supersedes v1 before any implementation result,
timing sample, or arm count was produced. V1 remains immutable at commit
`730a5c8`.

## Correction

V1 incorrectly required two independent graphs to produce an identical
continuation commit identity. A commit digest intentionally binds prior commit,
request identity, logical versions, storage digests, and views. The two arms use
different graph/session/request identities so equality would be an identity
collapse, not semantic equivalence.

Replace correctness item 2 with:

> For byte-identical inputs, both arms must produce identical values, alias
> topology, logical-version changes, storage-content digests, effect/write sets,
> staged bytes, hashed bytes, and zero state-payload egress. Their continuation
> commit identities must be distinct and each must replay only under its own
> complete request identity.

No threshold, arm, workload, seed, repetition, endpoint, or other rule changes.
