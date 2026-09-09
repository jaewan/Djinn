# Guarded-capsule resource-safety and mutable-footprint protocol v1

Date frozen: 2026-08-21. Status: **PROSPECTIVE ENGINEERING GATE**.

This protocol is frozen before any implementation result is read. It authorizes
only repairs to the guarded-capsule research path. It does not authorize a
physical-network, security, crash-durability, performance, capacity, or ASPLOS
claim.

## 1. Motivation and scope

The loopback process result proved a CUDA-hidden client can invoke a resident
GPU capsule through the typed non-pickle continuation codec. A subsequent
systems audit found that the same path has three resource-safety hazards:

1. a tensor view serializes its complete backing storage without an explicit
   disclosure decision;
2. threaded clients can allocate host/HBM inputs before capsule serialization
   or admission; and
3. each new request retains an unbounded GPU replay-output snapshot.

The mutable capsule also checks module layout but not the complete topology of
its Python persistent-state mapping, and it retains gradients in both module
slots even though gradients are outside the declared logical state.

V1 repairs and tests those bounded issues. Raw-binary transport, resident
handles, selective storage staging, terminal-write commit, authentication, and
physical networking are later protocols.

## 2. Frozen invariants

### S1 — request identity is never synthesized on retry

The RPC execute boundary rejects an absent, non-string, or empty request ID
before invoking a capsule. If a higher-level API later permits omission, the
client must generate one non-empty ID once and resend that identical value.

### S2 — whole-storage disclosure is explicit

The upload path may transmit a complete backing storage without additional
authorization only when the submitted tensor group contains a contiguous view
starting at storage offset zero whose logical byte length equals that backing
storage's extent. Otherwise the client must explicitly authorize whole-storage
transfer. Refusal occurs before socket transmission. This is a conservative
rule: false refusals are allowed; silent extra-byte disclosure is not.

This rule covers client uploads. Server output disclosure remains a separately
declared same-tenant limitation until resident handles and authenticated
ownership exist.

### S3 — admission precedes device materialization

The server bounds active connections and applies read deadlines. For an execute
request it derives declared raw payload bytes from the validated manifest and
reserves them against a global in-flight raw-byte quota before
`materialize_continuation(..., device=cuda)`. Quota refusal must not invoke the
capsule or allocate the request on CUDA. Reservations release on every exit.

The existing per-frame bound remains necessary but is not sufficient.

### S4 — replay retention is bounded without silent re-execution

Each capsule has explicit maximum replay entries and replay-output bytes. A new
request that cannot fit is refused before authority, versions, learned effect
certificates, or RNG publication changes. Existing retained request IDs still
replay. V1 does not evict old IDs and then re-execute them; when the bounded
window is full, it rejects new work. A later acknowledgement/tombstone protocol
may provide bounded reclamation without weakening retry identity.

Replay bytes are unique backing-storage bytes, not tensor logical bytes, so
aliases are charged once.

### S5 — persistent topology is part of the transaction

Before publication, the mutable capsule requires the persistent mapping to
retain its exact key set, storage alias partition, storage extents, dtype,
shape, stride, storage offset, device, layout, conjugate/negative flags, and
`requires_grad`. Values and version counters may change only through observed
admitted tensor writes. Replacing, adding, deleting, or re-aliasing entries
refuses with committed state and logical versions unchanged.

### S6 — gradients are explicitly ephemeral

Parameter `.grad` is outside the capsule's logical state and receipt identity.
After a successful slot flip, gradients retained by the inactive source slot
must be cleared. The active slot may retain the just-computed gradients only as
ephemeral implementation state. This repair must not change parameters,
buffers, persistent state, outputs, logical versions, or native application
results.

## 3. Required plants

Every plant must fail when its corresponding check is removed.

1. Empty request ID: body invocation count stays zero.
2. Partial backing-storage view without authorization: no request is sent.
3. The same view with explicit authorization: values and topology round-trip.
4. Connection/in-flight quota: refusal occurs before device materialization and
   all reservations return to zero.
5. Unique request beyond replay-entry capacity: no state/version publication.
6. Output beyond replay-byte capacity: no state/version publication.
7. Existing request at capacity: exact replay remains available.
8. Persistent add/delete/replace/re-alias: each refuses without publication.
9. Successful mutable commit: inactive gradients are `None`; native values and
   versions remain exact.

## 4. Deferred hazards, not silently closed

- Arbitrary non-default CUDA streams can outlive a Python exception. V1 records
  this as open; enforced execution must eventually restrict streams, poison and
  drain failed slots, or isolate execution by process.
- Raw `module`/`persistent_state` access has no borrow lease. V1 tests only the
  serialized execution path; concurrent reader snapshots remain open.
- Default CPU/CUDA generators are process-global while capsule locks are local.
  Cross-capsule RNG isolation remains open.
- Authentication/TLS, worker-generation identity, slow-reader output pressure,
  restart durability, and durable replay remain open.

No document may cite this gate as closing those items.

## 5. Acceptance and stop rules

The safety slice passes only if all required plants fire, existing capsule and
RPC correctness tests remain green, and the word-LM/DistilGPT2 application
oracles remain unchanged. Any state publication after a quota or topology
refusal rejects the slice.

After a pass, the next order is:

1. freeze raw-binary TCP v2 and measure its complete copy path;
2. connect networked resident handles and explicit materialization;
3. freeze mutable-memory accounting;
4. implement alias-group-selective slots; and
5. evaluate dense terminal-write commit separately under its weaker, explicit
   failure contract.

For a transaction with total authoritative state `S` and unique potentially
writable storage `D`, the target selective-slot bound is `S + D` plus derived
artifacts/workspace, not `2S`. No improvement is predicted when `D ~= S`, as in
the current dense word-LM update. CUDA VMM/page-COW is deferred unless a natural
workload first demonstrates a consequential page-local dirty fraction.
