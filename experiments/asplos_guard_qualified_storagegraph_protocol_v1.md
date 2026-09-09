# Guard-qualified StorageGraph integration protocol v1

Status: **FROZEN BEFORE IMPLEMENTATION OR OUTCOME**

Date: 2026-08-20

This protocol tests a bounded integration opportunity.  It does not amend the
StorageGraph M0 result, revive the failed LazyTensor claim, or authorize an
ASPLOS performance claim.

## 1. Hypothesis

An unchanged ordinary PyTorch callable can be captured once into StorageGraph's
guarded ATen specialization, executed transactionally against worker-owned
storage, and exposed through one reusable session boundary.  Exact PyTorch
storage topology and specialization identity can conservatively select an
admission action that a shape-only profile cannot select without over-reserving.

The equal-information explicit baseline receives the same alias topology and
guard identity.  If it reproduces the action, the policy is not unique to Djinn;
the residual contribution is automatic derivation plus transactional integration.

## 2. Frozen scope

- Programs: frozen P1, P2 and P3.
- Runtime: PyTorch 2.8, CPU and the available A40.
- Capture: deployment-time `make_fx` through StorageGraph M0; callable bodies are
  unchanged and are not rewritten into LazyTensor operations.
- Binding: one explicit named-state binding per session.  This is not claimed to
  be zero-annotation or arbitrary-Python transparency.
- Effects: guarded registered ATen graph, no external effects or uncarried RNG.
- Publication: actor-process/session-fenced Djinn-state atomicity only.
- Network: loopback or single-host routed TCP is a software boundary, never a
  physical-disaggregation result.

## 3. Correctness requirements

1. P1 output and committed state equal native.
2. P2 mutation reaches the base; base/view/subview values, strides, offsets,
   contiguity and shared-storage partition equal native at the client boundary.
3. P3 loss and both in-place weight updates equal native.
4. Returned views that alias authoritative state are rebound to the synchronized
   local mirror; they may not be separate equal-valued allocations.
5. Guard, continuation, logical/physical version, ownership, epoch and request
   identity mismatches refuse before execution/publication.
6. Local mutation of a bound mirror between calls is detected and refuses rather
   than silently overwriting or ignoring caller state.

## 4. Admission contract

`ResourceEnvelope` binds program digest, captured-guard digest, runtime identity,
device, and a conservative declared Stack upper bound.  The request observation
binds the committed continuation digest, logical versions, alias-deduplicated
resident storage bytes and naive per-view bytes.

Actions are `ADMIT`, `REFUSE_CAPACITY`, or `REFUSE_UNKNOWN`.  Missing envelope,
identity mismatch, non-finite/negative bounds, or incomplete topology must return
`REFUSE_UNKNOWN`.  Safety is lexicographic: no measured benefit rescues an unsafe
admission.

Three controllers are reported separately:

- static worst-case capacity;
- shape/profile baseline charging every tensor view independently;
- storage/guard controller charging unique storages plus the same Stack bound.

An equal-information explicit controller given the unique-storage count and
guard identity must be allowed to reproduce the storage/guard action.  That
outcome defeats policy uniqueness but not integration correctness.

## 5. Plants

Every load-bearing check needs a planted failure:

- split aliases into independent tensors;
- return copied P2 views;
- omit mutation synchronization;
- reuse stale physical or logical versions;
- change a scalar/shape/stride/offset/backing extent/alias guard;
- mutate a synchronized local mirror between calls;
- omit guard or program identity from an envelope;
- count views instead of unique storages;
- admit with an Unknown envelope;
- reuse a receipt under changed content; and
- reconnect a TCP socket per operation while claiming persistent transport.

## 6. Performance protocol

Performance is diagnostic until correctness passes.  Measure separately:

- registration/capture time;
- seed/upload time;
- execute server time;
- state synchronization/output reconstruction time;
- encoded request/reply bytes; and
- end-to-end boundary time.

Compare reconnect-per-call TCP with a persistent framed TCP connection using the
same requests.  Optimize only a measured bottleneck.  Report median and p95 over
at least 30 post-warmup boundaries with randomized arm order.  A persistent path
must preserve bounded frames, one-request/one-response ordering and clean failure
recovery.  No loopback number is called network latency or physical remote speed.

## 7. Decision rule

`PASS_INTEGRATION` requires all P1--P3 correctness and plants.  Admission novelty
is reported independently:

- `PROFILE_DIFFERENTIAL` if storage semantics change an action relative to the
  shape/profile arm;
- `EXPLICIT_MATCHES` if the equal-information explicit arm reproduces it; and
- `UNIQUE_ACTION` only if an equal-information arm cannot reproduce the action
  without application-specific information not already available to it.

`EXPLICIT_MATCHES` forbids presenting admission policy as unique Djinn novelty.
The integration may still be useful, but an ASPLOS claim then needs measured
automation, correctness, or end-to-end value on real applications.
