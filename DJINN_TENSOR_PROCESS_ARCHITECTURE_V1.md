# Djinn Tensor Process Architecture v1

Status: canonical prospective architecture; not an experimental result, paper claim,
or submission authorization

Date: 2026-08-22

Supersession scope: this document supersedes architectural instructions that make
legacy `LazyTensor`, universal Python transparency, inferred lifecycle, SRG, or
compiler-derived writable sets the semantic or novelty center of Djinn. It does not
withdraw historical measurements and does not override the current evidence verdict
`NO_DEFENSIBLE_ASPLOS_CORE` in `experiments/asplos_osdi_salvage_inventory_v1.md`.
The architecture below is a new, falsifiable development hypothesis.

## 1. Decision

Djinn will be developed as a **PyTorch-native Tensor Process runtime**, not as a
transparent remote GPU device, a new PyTorch implementation, or a model server.

> A Tensor Process is a location-independent execution context containing
> persistent tensor storage, executable PyTorch regions, and transactional identity.
> Ordinary PyTorch tensor programs execute near that state while preserving a
> declared subset of PyTorch's storage and failure semantics.

The prospective system thesis is:

> Djinn provides bounded location transparency for stateful PyTorch programs. It
> preserves tensor values, metadata, views, aliasing, mutation, and failures across
> explicit remote program boundaries while executing native optimized PyTorch near
> persistent GPU state.

This thesis is not established. It survives only if the implementation passes the
semantic, compiler, systems, and equal-information baseline gates in §12.

## 2. Claim boundary

“Transparent” has a bounded meaning:

> Inside an explicit Djinn session, transaction, or compiled-program boundary,
> admitted tensor expressions retain native PyTorch value, metadata, alias,
> mutation, and failure semantics and are submitted as bounded remote regions.

It does not mean:

- arbitrary Python or arbitrary library effects;
- invisible lifecycle inference from Python reference counts;
- arbitrary CUDA-context or in-flight-kernel migration;
- automatic support for every resolvable ATen overload;
- silent local execution after a remote failure;
- atomicity across an undeclared graph break;
- unique lifecycle, persistence, weight sharing, caching, or compiler effects;
- a general distributed shared-memory abstraction.

The intended transparency levels are:

| Level | Contract | Decision |
|---|---|---|
| T0 | model-specific RPC | incumbent baseline, not Djinn's edge |
| T1 | explicit arbitrary remote program | Ray baseline, not sufficient novelty |
| T2 | ordinary tensor code inside an explicit remote region | required minimum |
| T3 | `djinn.compile` automatically forms admitted regions and handles safe breaks | desired paper target |
| T4 | drop-in remote device for arbitrary PyTorch/Python | optional future work |
| T5 | transparent arbitrary process/lifecycle virtualization | permanently out of scope |

## 3. Problem and incumbent landscape

Remote GPU systems expose several useful abstractions. None should be reduced to a
straw baseline:

1. **Fixed model-serving APIs** provide efficient, controlled execution when the
   service author knows the operation surface in advance.
2. **Stateful actors and cloud classes** retain GPU-resident Python state and expose
   explicit methods. Named or detached actors may outlive their creating client.
3. **Generic program shipping** sends functions, closures, classes, or containers to
   execute near state. This is highly expressive when client code is trusted.
4. **Remote Python environments and notebooks** move the whole interactive process
   near the GPU and naturally support changing programs.
5. **Remote-object and distributed-tensor interfaces** provide handles to remotely
   owned values, but expose their own invocation, lifetime, and failure contracts.
6. **Deferred intervention or computation graphs** capture changing programs for a
   specialized domain, as NNsight/NDIF does for model interventions.
7. **Stateless or job-scoped compiled execution** works well when the complete
   program and its state boundary are known at submission time.

These systems can computationally cover most trusted workloads. Djinn must not claim
that changing programs or persistent remote state are individually unavailable.
The possible gap is narrower: systems commonly require either a predeclared method
surface, an entire remote Python environment, or execution of client-supplied
arbitrary code. Djinn asks whether an admitted PyTorch tensor-program abstraction is
useful between those choices:

> How can an application execute changing PyTorch tensor programs over persistent
> remote GPU state without manually building a model-specific service, while
> retaining native tensor-storage semantics and a precise distributed failure
> contract?

“Can another system execute the workload?” is not the decision question. A generic
actor or remote notebook usually can. The decision question is:

> Under equal trust, information, correctness, persistence, and failure
> requirements, does a Tensor Process provide a materially better programming or
> systems tradeoff than the strongest competent incumbent?

Three challenges are load-bearing:

1. **PyTorch semantics.** Remote handles must preserve values, dtype/device, shape,
   strides, offsets, storage aliases, views, in-place and `out=` mutation, failures,
   synchronization, and the declared autograd boundary.
2. **Execution granularity.** Per-ATen RPC is a correctness reference, not a viable
   steady-state architecture. Djinn must form coarse native execution regions.
3. **Distributed state.** Process, program, request, storage, view, generation, and
   placement identity must govern ownership, replay, cleanup, failure, and
   relocation.

### 3.1 Operational definitions

The application hypothesis may not rely on loose uses of “dynamic,” “stateful,” or
“transparent”:

- A **changing program** changes its operator graph, mutation behavior, or admitted
  effects across submissions. Different tensor values, scalar parameters, or shapes
  alone do not establish a changing program.
- An **adaptive boundary** exists only when program `P[i+1]` cannot be fully selected
  until the application observes result `R[i]`. A graph submitted in full before
  execution is pre-bundleable, not adaptive.
- **Persistent state** means mutable or intermediate application state that remains
  remotely usable across independently submitted regions. Resident immutable model
  weights alone do not satisfy this definition.
- **Manual service construction** is measured as application-specific client code,
  worker methods, trusted wrappers, marshalling, identity plumbing, and engineering
  work. It is not inferred from surface syntax.
- **Native storage semantics** means the prospectively admitted subset of values,
  metadata, views, aliases, mutation, failures, synchronization, and autograd in
  §§2 and 8; it does not mean arbitrary PyTorch coverage.
- A **precise failure contract** states request identity, effect-once behavior,
  reply-loss replay, ownership and generation fencing, client reconnect, cleanup,
  and the explicit worker-failure limit.

### 3.2 Workload-necessity hypothesis

A strong Tensor Process opportunity requires a conjunction, not merely one appealing
property. A candidate workflow is prospectively scored on:

1. an adaptive boundary;
2. real program variation;
3. material persistent mutable/intermediate state;
4. no reasonable fixed method surface;
5. load-bearing tensor storage semantics;
6. load-bearing distributed effect or reconnect semantics;
7. a concrete reason an entire remote Python process or arbitrary client code is
   undesirable; and
8. enough capturable work per region to amortize physical-network execution.

No single item proves an opportunity. In particular, “changing program + persistent
state” is insufficient because a programmable actor already provides that
combination.

The most plausible but unestablished population is a controlled multi-tenant or
provider-owned service that accepts changing tensor programs over protected remote
models/data/state without granting arbitrary Python execution. Possible classes
include hosted model auditing, controlled model editing, user-defined tensor
evaluation, and autonomous tensor-program agents. These are candidate populations,
not paper use cases or permission to select a flattering example.

### 3.3 Current evidence

No positive workload-necessity result exists at the date of this document:

- activation intervention was covered by NNsight/NDIF and matched by a competent
  Ray actor; its private state did not support the density argument;
- canonical diffusion editing was pre-bundleable and its corrected retained state
  was non-material;
- AdaBN's derived writable set tied `named_buffers() union requires_grad` under the
  competent all-buffers baseline;
- the frozen effect-opportunity census found no positive candidate in its population;
  and
- G4 and H-LT1 found competent Ray implementations with lower application code on
  the measured workloads/programs, while legacy `LazyTensor` preserved fewer
  semantics.

These results do not falsify the new architecture, but they place the burden of proof
on an independently selected workflow population. They may not be omitted when
motivating the next study.

## 4. Prospective contribution and threat model

No ingredient is unique alone. Ray provides actors and persistent state;
`torch.compile` captures and specializes graphs; PyTorch schemas describe aliases
and mutation; model servers cache weights; checkpoint systems move state.

The prospective contribution is their composition:

> Persistent remote storage identities remain usable across automatically formed
> PyTorch regions while storage aliasing, mutation, compiler guards, request
> identity, and process ownership remain consistent.

The potential advantage over an explicit actor is not syntactic resemblance alone.
It must be automatic formation of native remote tensor regions plus a uniform
storage and transaction contract across independently submitted regions.

This is defeated if a competent equal-information Ray/PyTorch service offers equal
semantics and performance with comparable or lower application integration cost.
NNsight and specialized model servers remain required baselines where applicable.

### 4.1 Trust and admission decision

There are two materially different research branches:

1. **Trusted-program branch.** The client may submit arbitrary Python, as in a
   programmable Ray actor. Here Djinn must win through materially lower integration
   cost, stronger semantics, or systems performance. Prior evidence makes this a
   high-risk novelty path.
2. **Admitted-program branch.** The service accepts a bounded tensor program but not
   arbitrary client Python. Here the admission boundary, resource bounds, and
   malformed/adversarial program behavior become load-bearing contributions.

The implementation must choose and freeze one branch before a claim-bearing
application comparison. It may report both, but may not use arbitrary-code Ray for
expressiveness and then compare its trust surface against a restricted Djinn arm.

If the admitted-program branch is selected, FX or `torch.export` is not presumed to
be a security sandbox. A claim-bearing design requires a structured non-pickle wire
format, exact operator/schema admission, allocation and shape bounds, controlled
custom operators and RNG, no Python callbacks or external I/O, bounded compilation,
tenant authorization, and adversarial validation. Until those exist, use the term
“admitted subset,” not “safe” or “untrusted execution.”

## 5. Sprite-derived design principles

Sprite is an intellectual ancestor, not a novelty claim. The transferable lessons
are:

1. Distribution belongs in the abstraction, not in workload-specific RPC adapters.
2. Resources need stable location-independent identities.
3. Every state class must be transferred, forwarded, reconstructed, or rejected.
4. Execute near state; do not forward every fine-grained operation.
5. Initially move only at committed semantic boundaries.
6. Transfer ownership atomically; copying bytes does not transfer authority.
7. Minimize residual dependencies on abandoned clients and old workers.
8. Separate mechanism from placement and eviction policy.
9. Measure the resource opportunity before implementing policy.
10. Extend the host ecosystem rather than reimplementing it.

For Djinn, the last principle means delegating operator semantics, compilation,
autograd, and kernels to PyTorch rather than maintaining a parallel implementation.

### 5.1 State treatment

| State | Initial treatment |
|---|---|
| immutable weights/artifacts | content-addressed and worker-cached; sharing is substrate, not novelty |
| mutable tensor storage | one authoritative worker owner; transfer only for relocation/checkpoint |
| views and aliases | one storage plus view descriptors and authoritative versions |
| registered parameters/buffers | explicit shared-read-only or process-private policy |
| RNG | worker-owned and included in the transaction state or rejected |
| saved tensors/autograd | worker-owned within a whole training transaction |
| optimizer state | persistent mutable Tensor Process state |
| compiled programs | cached by program, guards, runtime, hardware, and state contract |
| CUDA streams/events/graphs | reconstruct or declare nonportable; never silently transfer |
| request ledger | authoritative for retry/replay within the declared failure model |
| Python objects and external I/O | client-owned or explicitly admitted; otherwise outside the guarantee |
| data-dependent scalar | explicit synchronization/materialization point |
| custom extension | registered schema/fake contract or fail closed |

## 6. Public programming model

Placement and transaction boundaries are explicit; admitted tensor computation is
ordinary PyTorch.

```python
process = djinn.TensorProcess.create(
    artifacts={"model": model_spec},
    placement="gpu",
)

@process.compile
def step(model, x, state):
    y = model(x)
    state.add_(y)
    return state.relu()

with process.transaction() as tx:
    y = step(tx.handle("model"), x, tx.handle("state"))
```

The decorator is a local capture interface, not necessarily the wire format. In the
admitted-program branch, the Python function is captured client-side and only a
validated structured tensor program plus bounded arguments crosses the service
boundary. Pickle, cloudpickle, Python closures, arbitrary constructors, and module
import side effects are forbidden on that path. In the trusted-program branch these
may be permitted, but their trust and environment-coupling costs are reported.

The exact eager and adaptive path is explicit too:

```python
with process.eager() as tx:
    x = tx.tensor("activation")
    y = x.transpose(0, 1)
    y.add_(correction)
    tx.publish("activation", x)
```

Required process operations are:

```text
create, attach, register_program, execute_transaction, materialize,
checkpoint, relocate, detach, terminate, inspect
```

`relocate` initially means transactional relocation at a committed boundary, not
arbitrary GPU-process migration.

## 7. Tensor Process authority

The logical control record—not the originating Python client—is the process's home:

```text
TensorProcessRecord
|- process ID and authorization domain
|- authoritative generation and placement epoch
|- current worker
|- runtime/PyTorch/hardware identity
|- immutable artifact references
|- mutable storage graph and committed versions
|- RNG and optimizer state
|- registered program variants and guards
|- active transaction
|- request/receipt ledger
|- lease and cleanup state
`- checkpoint/relocation record
```

A normal process must remain usable after the creating client exits. A fresh
authorized client may attach. No abandoned client or old worker may remain necessary
for routing, publication, replay, cleanup, or normal execution unless the limitation
is explicitly part of the failure contract.

The minimum tensor descriptor is:

```text
tensor ID, storage ID, view ID, storage version, shape, stride,
storage offset, dtype, logical device, layout, requires-grad state
```

CUDA pointers and local `_cdata` values are never distributed identities.

## 8. Two execution planes

### 8.1 Exact eager correctness plane

Build a new `RemoteTensor` from the principles demonstrated by
`djinn/frontend/core/remote_tensor_v2.py`:

- one real wrapper subclass;
- exact `OpOverload` through `__torch_dispatch__`;
- `__torch_function__` disabled;
- no arithmetic dunders;
- no overload inference or operation-name normalization;
- no semantic adapters, dtype coercion, or silent local fallback;
- native worker invocation exactly once;
- authoritative output metadata, aliases, and versions returned by the worker;
- exact session/runtime ownership checks;
- PyTorch alias correction for mutable returns and `out=`.

A scoped `TorchDispatchMode` handles factory operations with no remote tensor input.
It is active only inside a Tensor Process scope. The new path must not globally
monkey-patch the `torch` namespace.

Mixed placement is explicit:

| Expression | Initial behavior |
|---|---|
| remote + remote in one process | execute remotely |
| remote + local scalar | execute remotely |
| remote + local tensor | explicit upload or refusal |
| remote + foreign-process tensor | refuse |
| `.cpu()` / client materialization | explicit transfer and synchronization |
| remote logical-device conversion | remote native operation |

This plane is the semantic oracle and graph-break fallback. It is not expected to
be competitive over a physical network when used once per ATen operation.

### 8.2 Compiled remote-region plane

The steady-state path is `djinn.compile`. Initially, do not require Dynamo to trace
live runtime-owning `RemoteTensor` wrappers; the current V2 flatten/unflatten path is
not FakeTensor-compatible.

Instead:

1. capture an ordinary function/module using native or FakeTensor examples;
2. let Dynamo/export produce FX/ATen regions, guards, and specializations;
3. bind exact overload schemas and input/output alias contracts;
4. register the program on the worker;
5. return a callable that accepts remote handles;
6. validate handle descriptors and storage versions against the guards;
7. execute the complete region natively or through Inductor in one request;
8. return remote handles and authoritative descriptors; and
9. use exact eager execution only at declared breaks.

Graph breaks have visible semantics. A break may finish one region and continue
with remote handles, synchronize a scalar required by Python, explicitly materialize
a requested tensor, or fail closed. Atomicity does not cross a break unless an
enclosing explicit transaction provides it.

Training initially executes forward, loss, backward, optimizer update, and publish
as one worker-side transaction. Per-operation remote autograd is only a semantic
debugging path.

## 9. Native worker and cold certification

The worker owns concrete storage, native autograd, CUDA streams, kernels, compiled
variants, and transaction publication. The client receives handles and bounded
metadata receipts.

The guarded semantic capsule becomes a cold-path oracle:

1. execute the first or audited invocation under exact native PyTorch observation;
2. validate reads, writes, aliases, failures, and external-effect assumptions;
3. bind the observed contract to program/runtime/storage identity;
4. use cheap identity, version, layout, and compiler guards on warm executions; and
5. re-audit after relevant changes or according to an explicit sampling policy.

The Python dispatch observer must not remain on every warm execution. Warm execution
uses native PyTorch, Inductor where beneficial, and native cuDNN/FlashAttention.
Compiler-derived effects are correctness/certification machinery, not novelty.

## 10. Protocol

An eager or region request binds at least:

```text
process ID, generation, placement epoch, transaction ID, request ID,
content digest, program/operator identity, schema digest, guards,
argument pytree, input tensor descriptors, and requested retained outputs
```

A receipt binds at least:

```text
request/content identity, program/operator identity, input storage versions,
written storage versions, output descriptors, exception classification,
commit status, replay status, and worker/runtime identity
```

Native exceptions are never used as namespace-fallback signals. Duplicate request
identity with different content is refused. A genuine retry returns the committed
receipt or executes the effect once.

## 11. Transactional relocation

Relocation is initially legal only at a committed boundary:

1. stop admitting new transactions;
2. finish or abort the active transaction;
3. freeze the committed storage graph and versions;
4. record RNG, optimizer, request-ledger, and program state required by the contract;
5. ensure no unpublished kernel reference remains;
6. select the destination and reuse content-addressed immutable artifacts;
7. transfer mutable storage once per storage identity;
8. reconstruct all views from descriptors;
9. increment the placement epoch;
10. atomically publish the new worker as authority;
11. fence the old worker; and
12. select or compile hardware-compatible program variants.

Relocation is system completeness until a prospectively selected population shows a
material capacity, preemption, or recovery benefit over checkpointed actors.

## 12. Falsification gates

### G0 — prospective workload necessity

Before major compiler, relocation, scheduler, or deployment work, freeze an external
workflow catalog and draw transactions mechanically. The unit is a workflow
transaction—not a model—and rejected candidates remain in the denominator.

The population must span multiple independently sourced application classes. Score
the §3.2 criteria without consulting Djinn performance or selecting for current
operator support. For each candidate preserve:

- the source and pinned revision;
- the result-to-next-program dependency;
- representative program differences;
- persistent-state identities, sizes, aliases, and recomputation/egress costs;
- whether a fixed API, generic actor, remote notebook, NNsight, or specialized
  system already provides the needed behavior;
- whether arbitrary remote Python is acceptable and why;
- required retry, reconnect, ownership, and failure behavior; and
- the expected compilable region and synchronization points.

Activation intervention and diffusion remain negative cases and may not be erased
from the record. Require at least two independent workflows to survive before
treating application necessity as a paper hypothesis. If no such population can be
defined without inventing a workflow around Djinn, stop the Tensor Process paper
program. A small G1 feasibility slice may proceed in parallel, but G2–G6 do not.

### G1 — real remote eager semantics

Across a spawned process and the real transport, require exact native agreement for:

- values, shapes, dtype, logical device, stride, offset, and storage sharing;
- view and transpose behavior;
- mutation through a view;
- in-place, `out=`, detach, and mutable-return identity;
- native error category and diagnostic preservation;
- factory operations under the scoped mode;
- foreign process/session/version refusal;
- retry/replay and fresh-client attachment; and
- H-LT1 P2 and P3.

Any silent divergence defeats the transparency claim for that surface.

### G2 — compiler-region correctness

Require a functional graph, views plus mutation, dynamic-shape guard invalidation,
one safe graph break, scalar synchronization, one unsupported custom operator that
fails closed, one registered custom operator, RNG treatment, and one complete
worker-side training transaction.

Current status before this document: failed on a basic V2/Dynamo FakeTensor trace.

### G3 — causal request reduction

Compare the same programs under exact remote eager, compiled Djinn regions, and a
competent programmable Ray actor. Require one execution request per region, native
semantic agreement, separate cold/compile cost, and a prospectively frozen practical
steady-state latency band relative to Ray. Beating per-operation eager is only a
construction check.

### G4 — neutral application value

Run the implementations on the G0 survivors. Add no model-specific worker method.
Give Ray/NNsight/remote-process baselines the same trust and information. Measure
application changes, workload-specific code, service-side methods, trusted code,
unsupported behavior, engineering effort, correctness, and performance. For an
admitted-program claim, include a competent restricted-program service baseline;
arbitrary-code Ray is informative but not guarantee-equivalent.

If the competent substitute remains equal or simpler, transparency cannot be the
paper headline regardless of semantic correctness.

### G5 — process and failure semantics

Test client exit/reconnect, reply loss and retry, stale generation, stale worker
after relocation, cleanup, checkpoint/recovery, and the declared worker-failure
scope. Audit residual dependencies on all abandoned clients and workers.

### G6 — deployment

Physical-network and rented-hardware experiments begin only after G1–G4 pass. Then
measure CPU-only clients, separate GPU workers, cold/warm performance, bandwidth,
concurrency, cache behavior, recovery, relocation, and heterogeneous workers.
Hardware cannot create a programming-model advantage.

## 13. Existing-code disposition

| Component | Decision |
|---|---|
| legacy `LazyTensor` | freeze as historical/control; do not incrementally repair |
| global factory interceptor | retire from the new claim-bearing path |
| `RemoteTensorV2` | semantic seed for the new eager frontend |
| exact operator resolution | reuse |
| semantic dispatcher adapters | avoid; retain only representation normalization with proof |
| StorageGraph | reuse storage/alias concepts and explicit-program tests |
| Tensor Process RPC/session code | reuse transport, identity, fencing, receipt, and transaction machinery |
| guarded semantic capsule | cold certification and differential oracle |
| guarded compiled capsule | reuse cold-audit/warm-fast-path pattern |
| compiler-selective capsule | optional strict backend, not the universal frontend |
| `EXECUTE_MODEL` | retain as a separate model-native route |
| SRG/refcount lifecycle inference | historical; never semantic authority |
| compiler-derived effect scheduler | do not implement without new prospective evidence |

The new implementation should live in an isolated `djinn/tensor_process/` package
and must not import legacy `LazyTensor` internals.

## 14. Implementation order

1. Freeze the exact Tensor Process semantic contract and state classification.
2. Freeze and run G0's external workflow-necessity screen before major engineering.
3. Freeze the trusted-program or admitted-program branch and equal-trust baselines.
4. Create the isolated package and process/tensor/protocol descriptors.
5. Move V2 semantics across the existing real RPC without legacy imports.
6. Add scoped factory capture and explicit upload/materialization policy.
7. Pass G1, including H-LT1, before compiler performance work.
8. Integrate process ownership, generations, reconnection, receipts, and cleanup.
9. If G0 has at least two survivors, implement native/FakeTensor-based
   `djinn.compile` program registration.
10. Execute registered regions natively on the worker and add graph-break plus
    whole-training-transaction semantics.
11. Freeze and run the equal-information incumbent comparison on G0 survivors.
12. Run G3–G4 and decide whether a positive ASPLOS core exists.
13. Only then implement relocation and physical multi-host evaluation.

Do not optimize sockets, add a scheduler, broaden workloads, or rent hardware ahead
of the semantic and equal-information gates.

## 15. Paper framing if the gates pass

The paper would make four bounded contributions:

1. the Tensor Process abstraction for persistent remote PyTorch storage and program
   identity;
2. a storage-based semantic contract for views, aliases, mutation, failures, and
   transactions across remote regions;
3. a dual exact-eager/compiled-region architecture that retains native PyTorch
   execution; and
4. evidence that this combination provides application value over equal-information
   programmable actors and specialized systems.

Until G0–G4 pass, only the first three are design hypotheses. The fourth is absent,
and this document does not authorize a manuscript or positive claim.

## 16. Primary intellectual lineage

- J. Ousterhout et al., *The Sprite Network Operating System*, UCB/CSD-87-359,
  1987.
- F. Douglis and J. Ousterhout, *Transparent Process Migration: Design Alternatives
  and the Sprite Implementation*, Software—Practice & Experience 21(8), 1991.
- J. Ousterhout, *A Brief Retrospective on the Sprite Network Operating System*.
- PyTorch dispatcher, wrapper-subclass, Dynamo/export, FakeTensor,
  functionalization, AOTAutograd, and Inductor documentation for the pinned runtime.
- Ray actors, named/detached actor lifetime, serialization, and actor fault-tolerance
  contracts as the generic programmable-state baseline.
- PyTorch RPC/RRef ownership, lifetime, retry, and distributed-autograd contracts as
  prior remote-object and remote-execution abstractions.
- NNsight/NDIF's intervention graph and remote execution as the direct specialized
  baseline for model-internal experimentation.
- Remote notebook, container, and stateful cloud-class systems as whole-process and
  explicit-method alternatives; use pinned primary documentation for any system
  admitted to an experiment.

Sprite supplies design lessons and prior art for single-system images, migration,
state transfer/forwarding, and residual dependencies. Djinn must not claim those
ideas as new. Its possible contribution is their PyTorch-specific realization around
tensor storage and automatically formed native execution regions.
