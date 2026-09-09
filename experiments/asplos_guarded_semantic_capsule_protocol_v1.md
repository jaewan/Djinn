# Guarded Semantic Capsule feasibility protocol v1

Status: **FROZEN BEFORE IMPLEMENTATION OR APPLICATION OUTCOMES**

This protocol tests a bounded replacement for Djinn's legacy LazyTensor and
all-ATen `make_fx` execution seam. It does not authorize claims of arbitrary
PyTorch compatibility, physical-network performance, scheduling benefit, or a
complete PrivateUse1 backend.

## Hypothesis H-GSC1

A PyTorch-native split can preserve the original Djinn abstraction more
faithfully than the legacy frontend:

1. a conformant remote tensor represents storage identity and exact views;
2. a guarded semantic capsule identifies a native PyTorch region without
   requiring complete ATen decomposition;
3. worker-side dispatcher observation validates actual effects; and
4. StorageGraph stages and publishes persistent state transactionally.

The milestone passes only if both the frontend semantic gate and the optimized
application gate pass. Performance is descriptive until correctness passes.

## Frozen scope

Runtime: the repository's pinned PyTorch 2.8 CUDA environment. The mechanism
may feature-detect private Dynamo RNN support, but must record and fail closed
when it is unavailable.

Frontend fixtures:

- P1: a pure matrix/elementwise/reduction program;
- P2: transpose, narrow, and in-place mutation through a view;
- `out=` mutation and mutable-return identity;
- detach and metadata reconstruction in the declared non-live-autograd scope.

Applications:

- native `nn.LSTM` forward on CUDA, with cuDNN left enabled;
- a word-LM training boundary comprising native module forward, backward,
  optimizer mutation, and hidden-state update. The implementation may divide
  this into explicit semantic capsules, but may not replace the RNN, disable
  cuDNN, or claim a whole-program capture that did not occur.

## Required identity

A capsule identity binds program/code or graph digest, complete input tensor
guards, module parameter and buffer identities/versions, PyTorch/CUDA/cuDNN
runtime identity, device identity, training mode, autocast/determinism/TF32
configuration, and any derived backend-layout generation. Runtime receipts bind
the exact nested ATen overload/schema identities and observed state effects.

Backend flat-weight packs and workspaces may be classified as derived physical
artifacts only when they are reconstructible from bound logical state and
runtime identity, do not escape as application state, and are rebuilt or
refused when stale.

## Gate F: frontend semantics

The new frontend passes only if:

- P2's base, view, and subview preserve the native storage partition, shapes,
  strides, offsets, and mutation visibility;
- mutable returns and `out=` preserve native object/alias behavior;
- exact overload identity is never weakened to an overload packet;
- uncertain alias or effect behavior refuses rather than materializing or
  substituting silently;
- no fixture requires a hand-written operator-specific dunder or semantic
  adapter; and
- compiler flatten/unflatten reconstruction preserves the declared metadata.

Kill the wrapper route if satisfying these fixtures requires an expanding
per-operator patch table.

## Gate A: optimized native application

The application gate passes only if:

- the CUDA LSTM execution observes native `_cudnn_rnn` and the training path
  observes native `_cudnn_rnn_backward` when supported by the pinned build;
- no `UntypedStorage` is serialized across the program boundary;
- cold and warm backend-pack executions are distinguished or covered by one
  conservative effect contract;
- an exception after a planted state mutation cannot modify committed logical
  state or advance its versions;
- stale state, stale capsule identity, stale backend pack, and an unexpected
  authoritative `set_` are refused;
- every committed authoritative byte/layout change is covered by an observed
  effect and one logical version advance; and
- outputs, hidden state, parameters, optimizer state, alias topology, and the
  subsequent step agree with the native reference under a prospectively stated
  numerical oracle.

The first unseen guard variant must stage every reachable candidate persistent
storage. Selective staging is permitted only after a cached write closure is
bound to the complete capsule identity and checked against runtime observation.

## Mandatory plants

1. Missing named overload must not fall back to its overload packet.
2. A resolved native `NotImplementedError` must not trigger another operator.
3. Missing external-effect certification must refuse registration.
4. Mutation through an alias must update the authoritative base.
5. Undeclared authoritative mutation must refuse publication.
6. Exception after mutation must leave committed state unchanged.
7. Storage rebinding of authoritative Data must refuse unless executed as an
   explicitly validated private layout transaction.
8. Reuse of a backend pack after a parameter-version or backend-config change
   must refuse or rebuild.
9. RNG consumption without bound RNG state/policy must refuse.
10. A changed runtime nested-effect signature must invalidate the capsule.

## Strong baseline and interpretation

The eventual baseline is a competent Ray/PyTorch actor given the same trusted
program scope, explicit state, and effect metadata that Djinn derives. This
feasibility milestone does not claim superiority over that baseline.

H-GSC1 is narrowed or defeated if ordinary applications require workload-written
write declarations comparable to the Ray arm, if conservative staging remains
full-model copying in steady state, if the native optimized path is lost, or if
the frontend again grows operator-specific semantics.

Passing establishes only a correct local/process-separated vertical slice. A
paper claim additionally requires a physical boundary, a multi-tenant resource
action causally enabled by the semantic information, an equal-information
baseline, and crash-inclusive performance/capacity evaluation.
