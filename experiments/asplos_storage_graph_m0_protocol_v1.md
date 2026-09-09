# StorageGraph M0 remote protocol v1

**Status:** frozen bounded implementation protocol, not performance evidence

**Freeze date:** 2026-08-20

**Scope:** registered P1--P3 correctness milestone only

## 1. Boundary and non-claims

M0 is a worker-authoritative StorageGraph path for server-registered tensor
programs.  It is not a LazyTensor repair, arbitrary-Python transport, custom-op
system, or claim of transparent PyTorch.  It reuses Djinn's validated
`ContinuationBundle`, content-derived `TransitionRegistry`, session fence, and
atomic multi-state CAS.  No individual ATen overload or P fixture may receive a
special implementation.

The exact boundary admits only a module-level registered program whose derived
identity is addressed by digest and whose deployment registration certifies
`aten_only_no_external_effects`.  Opaque Python, custom dispatch, external I/O,
hooks, RNG without carried generator identity, and an ATen call without exact
overload/schema identity fail closed.  The certification is an admission premise,
not a proof about arbitrary Python.

## 2. Authoritative state

One graph belongs to exactly one live session and consists of:

- a durable graph identity and continuation identity;
- a worker generation and monotonically fenced session epoch;
- unique logical storage IDs minted by the worker;
- one committed non-negative version per logical storage;
- named tensor descriptors `(storage_id, dtype, shape, stride, storage_offset)`;
- a validated continuation payload containing each unique storage once; and
- two physical store states (`manifest`, `payload`) published by one CAS.

Logical storage IDs survive every commit.  Bundle-local storage IDs and process
pointers are never protocol identities.  Two names sharing one native storage
must carry one logical ID.  Metadata whose descriptors disagree with the restored
native graph is corrupt and refuses execution.

## 3. Requests and execution

`SEED` accepts a validated continuation for a newly created live session.  The
worker mints graph/storage identities and returns the two physical state IDs,
their versions, logical storage versions, worker generation, and session epoch.

`EXECUTE` names all of:

- owner session, graph and continuation;
- request ID;
- derived program digest and schema version;
- worker generation and session epoch;
- exact current physical-state versions;
- exact current logical-storage versions; and
- an ordered, closed argument tree containing tensor-name references or JSON
  scalar/list/record values.

The complete request digest binds those fields and the committed continuation
digest.  A repeated request ID with the same digest replays its retained receipt
and output bundle without execution or publication.  Reuse with different
content collides.

The worker takes one version-consistent snapshot, validates the embedded graph,
restores unique storages once, and executes the registered program natively on
that private staged graph under an ATen effect recorder.  Exact overload and
schema digest, runtime reads, schema writes, and returned alias descriptors are
retained.  Runtime mutation absent from schema writes, unknown/custom dispatch,
or uncarried randomness aborts with no publication.

## 4. Publication and outputs

Only authoritative input storages remain Data.  Fresh result storages are Stack:
they are returned in a validated output continuation and retained with the
request receipt, but are not silently promoted to durable state.  Returned views
of authoritative storage name its durable logical ID.

Every schema-written authoritative storage advances exactly once, including a
value-preserving write.  Read-only storage does not advance.  Before publication,
the worker revalidates ownership, worker generation, session epoch, physical
versions, logical versions, graph identity, and request identity.  It then stages
the complete next manifest/payload and publishes both with one guarded CAS.
Observers see the entire old graph or the entire new graph.  Any validation,
execution, staging, or guard failure leaves committed bytes, versions, and
receipts unchanged.

The receipt includes request/program/graph identity, versions before/after, exact
operation effects, authoritative output alias descriptors, continuation digest,
and `external_effects_covered=false`.  The result claims exactly-once Djinn state
publication and acknowledgement-loss replay only.

## 5. Frozen P1--P3 oracle

Inputs and program bodies are exactly `experiments/lt/inputs.py` and
`experiments/lt/programs.py` as present at freeze.  Native eager execution on the
same initial bytes is the value/layout oracle.

- **P1:** output loss is bitwise/equality-tolerance equivalent to native; all
  authoritative inputs remain byte-identical at version 0.
- **P2:** mutation is visible in committed `base`; returned base, transpose, and
  narrow share its logical storage; shapes, strides, offsets, contiguity, and
  values match native; only base advances to version 1.
- **P3:** loss and updated `w1`/`w2` match native; returned weights alias their
  respective authoritative committed storages; `w1` and `w2` each advance once,
  while `x` and `y` do not.

All three must cross a real TCP socket into a worker service and reconstruct on
the client.  Local service calls alone do not pass M0.

## 6. Mandatory adversarial plants

Tests must show effect-free refusal for stale physical or logical version, wrong
owner, stale epoch, stale worker generation, unknown program, request-ID
collision, corrupted alias metadata/payload, undeclared changed storage, RNG,
and execution exception.  They must also show acknowledgement-loss replay,
overlapping three-view identity, non-contiguous metadata before client use, and
concurrent same-version writers producing at most one commit.

## 7. Stop rule

M0 passes only if P1--P3 and every mandatory plant pass over TCP on CPU, plus the
same tests on an available CUDA worker.  Absence of CUDA is reported separately
and cannot be called GPU confirmation.  A need to patch a fixture or individual
operator, weaken alias/layout checks, omit a publication guard, or deserialize
callable code is an architectural failure and stops the implementation.
