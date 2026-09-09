# Storage-native publication protocol v2

Status: prospective optimization and evaluation protocol. Frozen before the v2
hot-path implementation or any v2 comparative outcome is produced.

This protocol preserves the complete v1 record and its
`FAIL_INCREMENTAL_PERFORMANCE` verdict. V2 is a new hypothesis motivated by the
post-v1 phase audit; it is not a rerun or reinterpretation of v1.

## 1. Hypothesis

For the frozen P2 storage graph, a storage-native publication engine can retain
v1's alias, mutation, fencing, failure-atomicity, identity, replay, ownership, and
write-locality guarantees while avoiding serialization work that is not required
to publish a content-addressed resident graph.

The mechanism must remain reproducible by an explicit Ray/PyTorch composition.
The intended Djinn contribution is automatic derivation of the writable storage
closure and its integration with transactional publication, not exclusive access
to caching or CAS.

## 2. Permitted implementation changes

Only the following performance changes are authorized before the first v2 result:

1. Factor continuation storage staging and SHA-256 into one canonical primitive.
   The resident commit path may request per-storage digests without constructing
   tensor metadata, a continuation header, or an immutable payload that it will
   discard.
2. Read and validate the storage-native authority value and version once per
   operation. A returned snapshot may supply both the version precondition and
   the content-authority check.
3. Record phase durations for authority validation, writable-storage cloning,
   captured execution, content hashing, output construction, and CAS/publication.
   Telemetry must not change the decision path.
4. Factor duplicated pure description code if required to avoid a second
   authority read during `read()`.

Not authorized before the first result: weaker hashes, sampled/dirty-page hashes,
asynchronous publication before digest completion, removing CUDA synchronization
without a dependency proof, changing P2, changing state sizes, changing the 40%
threshold, choosing repetitions after observing results, or weakening any v1
plant. GPU hashing and a separate CPU metadata ledger require later protocols.

## 3. Digest equivalence gate

Before performance measurement, the digest-only primitive must equal the storage
checksums produced by `build_continuation` for:

- one contiguous CPU storage;
- multiple views over one storage, including noncontiguous views and offsets;
- equal-valued but distinct storages;
- zero-byte distinct storages;
- multiple dtypes; and
- the same cases on the available A40.

Plants must fail when tensors are keyed rather than storages, when alias groups are
collapsed, when only logical view bytes rather than complete backing storage are
hashed, and when one byte changes.

## 4. Correctness gate

All v1 storage-native plants remain mandatory. V2 additionally requires:

- session death removes storage-native live Data as well as authority state;
- two frontend incarnations in one logical session cannot collide in receipt
  identity;
- an acknowledgement lost after publication is retried through the public
  frontend with the identical request, yielding one execution and a replayed
  receipt; and
- phase telemetry is present, non-negative, and excluded from request identity.

Any correctness, non-vacuity, CUDA, or digest-equivalence failure makes the v2
performance verdict `INDETERMINATE_CORRECTNESS`.

## 5. Performance design

The primary campaign contains only canonical-resident (C) and storage-native (N)
publication. One process owns one worker/server and one frontend per arm. After
arm-specific warmup, C and N boundaries are paired and their within-pair order is
randomized from the frozen seed. Both arms start from byte-identical P2 inputs and
execute the same number of transitions.

Run CPU and A40 at 112 B, approximately 1 MiB (512x512), and approximately 4 MiB
(1024x1024). Use five warmups and 40 measured pairs at 112 B; three warmups and 30
measured pairs at larger sizes. Execute five fresh process repetitions per
device/size using seeds `20260820` through `20260824`. Preserve every raw boundary,
pair order, phase value, framed request/reply byte count, environment identity,
and run-level summary.

Explicit materialization is a separate campaign with the same sizes and seeds. It
must not be interleaved into the primary publication process. Registration, seed,
first-use, and materialization remain outside the resident-boundary endpoint.

The replication unit is the process run. Request-level samples describe tails but
must not be pooled as independent evidence.

## 6. Frozen decision rule

`PASS_V2_PERFORMANCE` requires all of:

1. the correctness and digest-equivalence gates pass;
2. at both approximately 1 MiB and approximately 4 MiB on A40, the median of the
   five run-level median reductions is at least 40%;
3. at least four of five A40 repetitions at each load-bearing size individually
   reach 40%;
4. at 112 B, N's median run-level p95 is no more than 10% above C's; and
5. every N boundary reports staged and hashed unique bytes equal to P2's writable
   base storage and no state payload egress in resident mode.

Otherwise the result is `FAIL_V2_PERFORMANCE`, with every run retained. CPU is a
mechanism control and does not rescue an A40 failure. No earlier v1/development
number can enter the v2 verdict.

## 7. Interpretation boundary

A pass establishes a robust local storage-native mechanism result for frozen P2.
It does not establish application benefit, physical-network benefit, crash
durability, arbitrary-PyTorch coverage, or superiority to Ray. Those require the
already specified strongest resident-handle baseline and real applications after
this gate.
