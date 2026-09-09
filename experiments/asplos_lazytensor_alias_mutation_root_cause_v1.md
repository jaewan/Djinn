# LazyTensor alias/mutation root-cause audit v1

Status: **diagnostic design record**, 2026-08-19. This is not a new
confirmatory experiment and does not amend the sealed H-LT1 artifact.

## 0. Decision

The H-LT1 P2 failure is architectural. It must not be repaired with an `add_`,
`transpose`, `narrow`, P2, or P3 special case.

The current LazyTensor representation is a value-DAG whose executor discovers
work by walking backward from the value being materialized. PyTorch mutation is
an effect on storage and can change values reachable through objects that are
not descendants of the write node. A value-only backward traversal cannot
represent that ordering relation.

Consequences:

- the existing functional-DAG results remain useful;
- mutation and alias-producing overloads are outside the sound declared subset;
- broad mode may explore them but must not be described as semantics-preserving;
- strict/application certification may not admit them until the storage/effect
  invariants below are implemented and tested;
- repairing this gap cannot by itself restore H-LT1, because the independently
  measured marginal-code condition remains in Ray's direction.

## 1. Evidence chain

### 1.1 Capture creates independent result objects

`LazyTensor.__torch_dispatch__` and `__torch_function__` create a new
`LazyTensor(operation, inputs, kwargs)` for an intercepted operation. The
constructor records operation inputs and an object-identity tensor id. It does
not record a storage object, storage version, view transform, or effect token.

The capability manifest can *classify* schemas containing alias annotations
(`Tensor(a)`) or writes (`Tensor(a!)`) as `EXACT_WITH_ALIAS_TRACKING` and
`EXACT_WITH_MUTATION`. Classification is not execution support: no corresponding
storage/effect representation is consumed by LazyTensor or the subgraph builder.

### 1.2 Materialization is ancestor-only

`SubgraphBuilder.build_remote_subgraph(target)` starts from `target` and visits
only its `inputs`. A write captured after `base` is therefore reachable from the
write result, but not from `base` or an earlier view. Materializing `base` after
`subview.add_(delta)` sends no write node.

This explains H-LT1 P2 directly: the worker cannot execute an operation that is
absent from the submitted graph. It is more fundamental than whether ATen's
worker-side `add_` implementation is correct.

### 1.3 Symbolic layout is assumed contiguous

`LazyTensor.__init__` initializes `_is_contiguous = True` for every result.
`is_contiguous()` returns it, and `stride()` computes a contiguous stride from
shape. No transpose/view transform updates either property. Hence a `(4,5)`
base transposed to `(5,4)` reports stride `(4,1)` instead of native `(1,5)`.

### 1.4 Executable structural probe

Run:

```bash
../.venv-a40-py311/bin/python scripts/djinn_alias_mutation_audit.py
```

The probe constructs the storage-reference → transpose → narrow → `add_` graph
directly, then asks the real subgraph builder what each possible target reaches.
It succeeds only when it observes both current architectural gaps:

- `add_` is reachable from the write result but not from the base;
- LazyTensor transpose metadata differs from native PyTorch.

The probe characterizes the present implementation; it is not a correctness
test to preserve after a redesign.

## 2. What H-LT1 did and did not establish

Established by P2:

- the mutation through the view did not affect the materialized base;
- the client reported the transpose as contiguous;
- native and Ray produced the same mutated value and non-contiguous status.

Not established by P2:

- storage-offset fidelity;
- storage-sharing observability or fidelity;
- which individual mechanism caused P3's final checksum divergence.

P3 contains transpose views, clone, boolean-index mutation and two in-place
parameter updates. Its divergence is corroborating coverage evidence, not an
operator-level causal isolation.

## 3. Required design for a real repair

A principled repair needs a storage/effect model, not more dispatcher adapters:

1. **Remote storage identity.** Every symbolic tensor refers to a storage id plus
   dtype, size, stride and storage offset.
2. **View transforms.** Alias-producing schemas create new tensor descriptors
   over the same storage id; they do not create independent values.
3. **Storage versions.** A write advances one authoritative version of the
   aliased storage.
4. **Effect ordering.** Captured writes participate in an explicit effect chain
   (or equivalent token), so materializing any alias after a write depends on it.
5. **Mutation return semantics.** The returned tensor and all extant aliases see
   the same post-write storage version.
6. **Metadata fidelity.** Shape, stride, offset and contiguity are computed from
   the descriptor, not guessed from shape.
7. **Boundary preservation.** Serialization, worker execution, persistence and
   materialization preserve the alias partition and versions.
8. **Fail closed.** An alias/mutation overload lacking certified handling is
   rejected before execution in the paper's enforced mode.

PyTorch's dispatcher schema supplies useful alias/write annotations, and
functionalization may help lower mutations internally, but neither automatically
provides remote object identity or the externally visible view/mutation contract.

## 4. Bounded-repair gate

Before implementation, write and freeze a new protocol. Authorize the repair
only if a short prototype demonstrates all four conditions:

- one storage identity survives a chain of at least three overlapping views;
- a write becomes reachable when any post-write alias is materialized;
- metadata matches native without materialization;
- functional programs remain unchanged and batching is not lost.

If this requires replacing the frontend capture/IR or changes the main remote
execution route, it is a major post-submission mechanism, not an ASPLOS cleanup.
For the ASPLOS cycle, the safe alternative is a sound functional declared subset
with alias/mutation schemas refused in enforced mode.

## 5. Relation to the paper thesis

LazyTensor is retained as a frontend candidate, not as the architectural
contribution. The positive ASPLOS hypothesis must come from the original GPU
disaggregation system: a real remote worker plus a causally exercised resource
mechanism that beats a cache-equivalent programmable Ray/PyTorch service on a
meaningful capacity or SLO endpoint. Alias/mutation repair is a correctness
precondition for claimed coverage, not evidence of system value.
