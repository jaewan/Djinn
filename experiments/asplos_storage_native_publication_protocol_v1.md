# Storage-native incremental publication protocol v1

Status: **FROZEN BEFORE IMPLEMENTATION OR OUTCOME**

Date: 2026-08-20

## 1. Question

Can Djinn retain a live, alias-aware PyTorch storage graph and publish a
transaction by staging and hashing only the storages that the captured ATen
program may write, without weakening the bounded StorageGraph correctness,
identity, fencing, atomicity or replay guarantees?

This is a runtime-mechanism question. It does not claim unique policy, application
value, physical-network performance, crash durability, or superiority over Ray.

## 2. Frozen arms

- **C — canonical resident:** the current `f851387` resident path. It reconstructs
  the committed continuation and canonically republishes manifest plus payload at
  every transaction, while suppressing Data output payload on the wire.
- **N — storage-native resident:** retain one authoritative live unique-storage
  graph. Derive writable input storage groups from the exact captured ATen graph;
  clone only those groups; execute against the staged graph; validate actual
  runtime effects and topology; digest only declared writable storage; and publish
  a small authority record plus request-bound receipt before exposing the new live
  graph. Explicit materialization serializes the current live graph on demand.

Both arms use the same unchanged P1--P3 callables, guards, session/worker identity,
TCP framing, persistent connection, device, request order and output mode. The
captured graph is synchronous, non-escaping, ATen-only and explicitly certified to
have no external effects. Unknown/custom effects and uncarried RNG refuse.

## 3. Identity and authority

N must bind:

1. session, authoritative epoch and worker generation;
2. graph and continuation identity;
3. exact registered-program, captured-graph, guard, runtime and device identity;
4. complete logical storage IDs, view descriptors, alias partition and versions;
5. expected authority version and prior commit digest;
6. request content including scalar arguments and output mode; and
7. the next content identity: prior commit digest, request digest, complete storage
   digest map, complete view table and next logical versions.

The commit digest is a content-bound hash chain rooted in the validated seed
continuation. It is not permitted to be a version-only or caller-asserted token.
Durable pointer values and allocator addresses never enter protocol identity.

## 4. Publication semantics

The actor graph lock serializes transitions. A request stages writable storages
without mutating committed storage. Every output and receipt field is prepared
before publication. Publication conditionally advances one small authority state
under the existing session epoch guard and records the request receipt; the live
graph pointer, logical versions, storage digests, view table and commit digest then
become visible as one actor-memory transition before the graph lock is released.

The guarantee is atomic publication/replay within the live actor process. A worker
process crash loses the live graph and is not recovered from the small authority
record. No cross-process crash durability or external-effect exactly-once is
claimed.

## 5. Correctness requirements

1. P1--P3 values equal the CUDA/CPU native oracle under their existing exact bar.
2. P2 mutation reaches its base; base/view/subview alias partition, shape, stride,
   offset and contiguity equal native after explicit materialization.
3. P3 stages and commits the independent `w1` and `w2` storage groups atomically.
4. P1 stages and hashes zero authoritative bytes. P2 stages/hashes exactly base
   storage, not read-only delta. P3 stages/hashes exactly `w1` and `w2`.
5. Metadata-only writes advance the affected logical version and view descriptor
   even when content digest is unchanged.
6. Any exception before publication leaves values, topology, versions, authority
   version and receipt table unchanged.
7. Ack-loss replay returns the identical receipt and executes once. Reusing the
   request ID with changed program, argument, expected identity or output mode
   refuses.
8. Reads and later resident requests see either the complete old graph or complete
   new graph, never a mixed set of storages.

## 6. Mandatory plants

- key storage by tensor object instead of unique storage;
- omit an alias path from static write derivation;
- stage a read-only storage or fail to stage a writable storage;
- mutate then raise;
- fail output construction before publication;
- stale authority, logical version, epoch and worker generation;
- reuse a receipt with changed content or output mode;
- lie about an ATen schema write or omit an observed write;
- rebind authoritative storage with `set_`;
- metadata-only transpose with unchanged bytes;
- corrupt seed content or a stored digest;
- publish authority without installing the matching live graph;
- install a live graph without publishing authority; and
- materialize while a writer is paused before publication.

Each plant must fail when the named protection is removed or the row remains
unverified.

## 7. Diagnostic performance protocol

Correctness precedes timing. Compare C and N with randomized arm order on CPU and
A40 at 112 B, approximately 1 MiB and approximately 4 MiB unique state. Use at
least five warmups and 40 measured boundaries for 112 B, and at least three
warmups and 30 measured boundaries for larger states. Report median, p95, exact
framed request/reply bytes, staged unique bytes, hashed unique bytes and explicit
materialization cost separately.

The optimization gate passes only if:

- N has no correctness or plant failure;
- N stages/hashes exactly the frozen write set;
- N lowers median resident boundary time by at least 40% versus C at both the
  approximately 1 MiB and approximately 4 MiB sizes; and
- N has no p95 regression greater than 10% at 112 B.

Registration, seed and first-use costs are reported separately and cannot be
folded into steady-state boundaries. Single-host results remain loopback mechanism
diagnostics.

## 8. Decision levels

- `PASS_NATIVE_CORRECTNESS`: every correctness row and plant passes.
- `PASS_WRITE_LOCALITY`: staged and hashed bytes equal the declared writable
  storage closure for P1--P3.
- `PASS_INCREMENTAL_PERFORMANCE`: the frozen median and p95 rules pass.
- `EXPLICIT_REPRODUCIBLE`: a trusted Ray/PyTorch actor could implement the same
  storage-native transaction when given the same graph/effect information. This
  is the default interpretation unless later comparative evidence disproves it.

Only the conjunction of the first three authorizes replacing canonical
publication in the bounded experimental frontend. None establishes ASPLOS impact;
that still requires a process-safe deployment path, strongest-baseline comparison,
physical deployment and a real application-level causal endpoint.
