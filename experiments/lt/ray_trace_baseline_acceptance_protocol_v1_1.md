# Ray/PyTorch trace-baseline acceptance protocol v1.1

Status: **FINAL FREEZE CANDIDATE, not yet confirmatory.**  It was written before
the first local Ray/GPU run, then amended when that development run exposed the
Ray client's internal CPU-torch import and further red-team review required a
trusted synchronous component contract plus adoption tokens.  No comparative
count or performance result was read.  Commit the exact protocol, code, tests and
plants together, then rerun every prerequisite; only that post-commit rerun can be
confirmatory.  This supersedes v1, retained as development history.

Everything in v1 stands except where narrowed here.

## 1. Identity and transaction amendments

- The exact serialized program bytes in request identity are the only program
  authority.  The core deserializes them; no separate callable is accepted.
- Input identity includes content, layout and the recursive cross-input storage
  partition.  One safe-codec graph transfer preserves nested tensors and aliases.
- Handles have authoritative versions.  Execution stages the complete
  session-owned handle graph in one alias-preserving object.  Only successful
  program execution **and** successful output/copy/accounting preparation reach
  the actor-mailbox publication point.  Exceptions leave authoritative bytes,
  topology and versions unchanged.
- Versions follow storage authority: a changed backing storage advances every
  handle/view in that storage group, including a disjoint view whose logical
  values did not change.  Expected handle versions are request-bound.
- Programs are trusted, bounded and synchronous under the same worker-code trust
  parity as Djinn; arbitrary untrusted Python, background threads and capability
  escape are outside both arms.  `validation` mode fingerprints tensor/storage
  state plus module mode/config/hooks, restores from the pinned loader and refuses
  mutation.  The measured `trusted_sync` hot path removes that validation cost
  and relies on the frozen contract; it does not deep-copy multi-GB models.
- Retained results are copied as one graph before handle minting, preserving their
  internal aliases while breaking aliases into inputs, staged handles and cache.
- A retained-handle receipt may not outlive the handles it names.  Session,
  handle and receipt TTLs are request-bound.
- Mapping keys are strings.  No `str(key)` coercion is part of identity.

Atomicity is **actor-memory, single-mailbox atomicity only**.  Actor loss destroys
handles, receipts, generations and cache; no durable restart claim is made.

## 2. Reconnection authority

Reopening an existing `session_id` requires its unguessable actor-issued adoption
token, increments its monotonic actor-memory generation and fences the old
generation.  It deliberately adopts handles owned by that authorized session,
matching the previously frozen T4/H-LT1 decision.
Adoption requires each handle's current authoritative version; the new generation
does not reset, weaken or silently infer versions.  Other session ids remain
unable to resolve the handles.

## 3. Component identity and capacity scope

`content_sha256` and declared capacity bytes are pinned artifact-mapping facts,
not hashes of the post-load GPU layout.  The service separately measures and
reports unique loaded tensor-storage bytes plus a loaded-state digest.  It never
calls the caller's source-artifact digest physically verified.  Confirmatory
manifests must independently verify the pinned artifact bytes before loading.
Cache admission is charged by the prospectively mapped declared resident bytes;
observed tensor bytes and CUDA allocated/reserved/total remain separate physical
endpoints.  Any discrepancy is retained, not normalized away.

## 4. Attach equality and client/process boundary

Confirmatory attachment validates dtype, cache capacity, component loader,
TF32/numerical mode, attention implementation, pinned PyTorch and Ray runtime,
and required resident component identities.  The facade only looks up an already
provisioned named actor and directly imports neither torch nor actor implementation.  A
separate worker-side launcher provisions the GPU actor.

The local B12 row requires a fresh facade process, a distinct Ray actor PID, a
Ray-assigned GPU, `CUDA_VISIBLE_DEVICES` empty with zero initialized client CUDA
devices (Ray serialization may internally import CPU torch), and a real GPU
operation.  This is still loopback.  It cannot satisfy the physical two-host
row, transport-wire accounting, or Path 3.

## 5. Complete plant set frozen for the next run

In addition to v1's plants: dual program authority; input alias-partition
collision; omitted session TTL; unversioned mutable handle; disjoint-view shared
storage; mutate-then-raise; mutate-then-output-failure; retained input/component
alias; mutable non-tensor component snapshot; receipt outliving handle; nested
CUDA result not recursively normalized; generation adoption without version
authority; and attach mismatch on every configuration axis.

CPU plant success is a prerequisite, not acceptance.  Local Ray/GPU plants must
run next from the matched environment.  Physical two-host and trace-event rows
remain `NOT_RUN`; therefore the strongest-baseline gate remains
`INDETERMINATE_PHYSICAL_TRACE` even if local acceptance passes.

## 6. Specialized incumbent positioning

The equal-information actor is the matched mechanism baseline, not a claim that
Ray alone is the strongest diffusion server.  The SoCC'25 production-diffusion
and Rock CLUSTER'25 policies remain separately reported faithful abstractions as
specified in v1 section 2.1, including their unavailable-feature/scale gap table.
