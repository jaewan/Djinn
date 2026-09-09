# StorageGraph M0 remote protocol v1.1

**Status:** final frozen bounded implementation protocol, not performance evidence

**Freeze date:** 2026-08-20

**Supersedes:** v1 after pre-confirmatory red-team hardening

**Scope:** registered P1--P3 correctness milestone only

V1.1 retains v1's worker-authoritative logical storages, views, versions,
staging, guarded atomic publication, output continuation and non-claims.  The
following rules replace v1 wherever they differ.

## 1. Admitted program is a captured specialization

The original registered Python callable never executes for a remote request.
Deployment registration requires:

1. a module-level callable whose artifact identity is derived by
   `TransitionRegistry`;
2. an exact example argument tree;
3. an explicit deployment-authority certification of
   `aten_only_no_external_effects`; and
4. successful `make_fx` capture on a private, alias-preserving clone of the
   example tree.

The capture must contain only exact `OpOverload` ATen targets plus the pure
structural `operator.getitem` projection.  Other Python calls, modules and method
nodes refuse.  Every captured ATen overload/schema identity, tensor constant,
complete example guard, captured graph, PyTorch runtime and original deployed
artifact contribute to the registered identity.

An ATen target tagged `nondeterministic_seeded`, or any schema naming a Generator,
refuses registration.  This is schema/tag based rather than an operator-name
heuristic and covers `rand`, `uniform_`, `exponential_`, `poisson` and other
registered RNG overloads.

`make_fx` proves only what was captured for that specialization.  It does not
prove absence of arbitrary Python effects in the original registration call.
Explicit deployment audit/certification remains an admission premise.  Refusing
that certification must happen before invoking the callable.  A remote request
executes only the captured graph, never the original Python body.  Receipts still
record `external_effects_covered=false`.

## 2. Complete specialization guard

The request argument tree must exactly match the captured tree structure.  Each
non-tensor argument is type- and value-exact.  NaN and infinity are outside the
canonical tree.  Each tensor guard binds:

- dtype, exact shape, stride and storage offset;
- backing storage extent in bytes;
- exact device, strided layout and `requires_grad`;
- conjugate and negative view flags; and
- the complete bidirectional alias partition across all tensor arguments.

Non-strided tensors refuse.  These guards prevent a Python branch selected during
capture from being reused for a different layout, device, backing extent or alias
relationship.  Programs whose Python behavior depends on tensor values or other
facts outside this guard are not certifiable in M0.

## 3. Storage identity and topology

Committed metadata must form a bijection between restored physical storages and
durable logical storage IDs.  Validation checks both directions: one physical
storage cannot claim two logical IDs, and two physically distinct storages cannot
collapse onto one logical ID, even when their bytes are equal.

Execution records every authoritative tensor's restored StorageImpl token before
running the private captured graph.  If any authoritative tensor is rebound to a
different storage (for example by `set_`), the staged result refuses and the old
graph remains authoritative.  Metadata-only writes such as `transpose_` are
admitted when captured by an exact write schema: their storage version advances
even when payload bytes do not change, and the committed descriptor changes
atomically.  A resize is admissible only when it retains StorageImpl identity,
passes continuation bounds/topology validation, and is an exact schema write.

Bundle-local storage IDs remain serialization details.  Logical IDs remain in the
committed manifest and do not change when bytes or view metadata change.

## 4. Request and publication identity

`EXECUTE` must bind and validate the owner session, graph ID, continuation ID,
request ID, captured program identity/schema, worker generation, session epoch,
exact physical versions, exact logical versions, committed continuation digest
and guarded argument tree.

Version keys must be nonempty strings and values must be non-boolean non-negative
integers; coercion from float, bool or string is forbidden.  Wrong owner,
continuation, worker generation, epoch, version, digest, guard or program refuses
before graph execution.  Epoch and generation are checked again at the guarded
CAS publication point.

Physical versions are authoritative only in `PersistentStateStore`.  Logical
versions and graph topology are authoritative only in the atomically committed
manifest.  There is no independently updated side version ledger.

## 5. Frozen P1--P3 oracle and transport

P1--P3 program bodies and deterministic inputs remain exactly those named by v1.
Each is separately captured for the CPU worker and CUDA worker under its complete
guard.  Native eager execution from byte-identical input is the value/layout
oracle.  P1 advances no logical storage; P2 advances base and preserves the
base/transpose/narrow topology; P3 advances exactly `w1` and `w2`.

All results must cross the bounded, canonical-JSON, non-pickle TCP codec.  TCP
loopback establishes the remote software boundary only.  It is not a physically
separate-host or physical-network result.

## 6. Mandatory plants and decision rule

In addition to v1 plants, v1.1 requires effect-free refusal of:

- uncertified registration before callable invocation;
- escaped mutation absent from the captured ATen graph;
- RNG detected by schema/tag (`rand_like`, `uniform_`, `exponential_`, `poisson`);
- layout, backing-extent, alias-partition and scalar specialization substitution;
- two equal-byte physical storages forged to one logical ID;
- authoritative `set_` topology rebinding;
- wrong continuation and wrong-owner execution; and
- boolean/float physical or logical versions.

It also requires positive metadata-only write publication, acknowledgement-loss
replay, differing-content request collision, concurrent same-version exclusion,
payload corruption refusal and a value-dependent native execution exception with
no publication.

M0 passes only when the final frozen suite passes on CPU and, under the repository
GPU lock, on the available CUDA worker.  Any prior development run under v1 is
superseded and is not the final M0 decision.
