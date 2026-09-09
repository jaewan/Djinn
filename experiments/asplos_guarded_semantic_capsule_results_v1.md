# Guarded Semantic Capsule v1: implementation checkpoint

Status: **DEVELOPMENT FEASIBILITY RESULT; NOT A PAPER PERFORMANCE RESULT**

Protocol: `experiments/asplos_guarded_semantic_capsule_protocol_v1.md`, committed
before implementation at `da77c13`, SHA-256
`fc95d4c7e3cd86caedac6c6f6f5ddbd27525aaab7387891f6e48eafd1a2387ec`.

## What was implemented

The implementation tests a replacement architecture for the correctness-critical
part of legacy LazyTensor:

1. `RemoteTensorV2` is a small wrapper subclass with exact metadata. Ordinary
   PyTorch reaches it through `__torch_dispatch__` as a real `OpOverload`; it has
   no operator-specific dunders or semantic adapters. Its loopback worker owns
   concrete tensors and logical storage/view identities.
2. `GuardedSemanticCapsule` owns two stable native `nn.Module`/persistent-state
   slots. It stages a private slot, runs the unmodified native module under a
   dispatcher effect recorder, validates the observed writes and layout, and
   publishes by one authoritative slot switch plus logical-version advances.
3. Full request identity binds code, initial module content and structure,
   complete input tensor metadata and content, expected logical versions, and
   PyTorch/CUDA/cuDNN/device/autocast/determinism/TF32 configuration. Exact
   nested ATen identities and effects are recorded in receipts.
4. cuDNN flat-weight storage is treated as a derived backend layout. Worker-side
   native execution may observe backend-local `set_.source_Storage`; a `set_`
   that targets authoritative logical state refuses.
5. Read-only modules share one validated resident instance after an isolated
   first execution. Mutable modules retain double-buffered state. The first
   execution of an effect-compatible guard receives the full byte oracle;
   subsequent executions retain exact effect-trace and tensor-version checks.

Two older fail-open paths were also repaired: exact named overload resolution no
longer weakens to an overload packet, and the executor no longer interprets a
native operator's `NotImplementedError` as permission to run a manual fallback.
External-effect certification now defaults to false.

## Correctness results

The frontend gate passes for its frozen bounded scope:

- P2 transpose/narrow/in-place mutation preserves base/view/subview storage
  sharing, stride, offset, value visibility, and versioning.
- `out=`, mutable return identity, detach, and tensor flatten/unflatten pass.
- Cross-runtime operations and uncertain exact operator identity refuse.
- No fixture required an operator-specific dunder or adapter.

The native application gate passes locally on the A40 for correctness:

- a CUDA `nn.LSTM` executes `aten::_cudnn_rnn.default`;
- the pinned PyTorch word-LM executes one native cuDNN forward and one
  `aten::_cudnn_rnn_backward.default` per boundary;
- two consecutive training boundaries match the native loss, every parameter,
  hidden state, and cell state exactly;
- a pinned DistilGPT2 (`2290a626...`) matches native fp16 logits exactly, retains
  tied embedding/decoder storage, and uses native FlashAttention;
- optimizer state is empty in the selected upstream manual-SGD word-LM; no
  general optimizer-state result is claimed.

Mandatory plants cover missing overload, native-error fallback, missing
certification, alias mutation, exception rollback, output-construction rollback,
request replay/content conflict, RNG refusal, runtime-config drift, initial
weight identity, read-only write attempts, storage rebinds in the pre-existing
StorageGraph path, and changed nested-effect signatures. Returned and replayed
outputs are detached snapshots, so a caller cannot mutate committed state or a
future replay through an output alias.

## Descriptive A40 cost

`scripts/asplos_guarded_capsule_benchmark.py` ran five measured samples after one
warm-up. These thresholds were not frozen, so the numbers diagnose engineering
cost and produce no confirmatory performance verdict.

| application | native median | capsule median | ratio | staged module/state |
|---|---:|---:|---:|---:|
| word-LM training boundary | 6.386 ms | 14.582 ms | 2.283x | 56,014,712 B |
| read-only DistilGPT2 forward | 3.662 ms | 19.992 ms | 5.460x | 0 B warm module |

The word-LM receipt attributes 0.689 ms median to slot synchronization and
11.783 ms to monitored native execution. DistilGPT2 attributes 13.820 ms to
monitored execution. An earlier implementation that copied all state to CPU for
every byte digest took 134.630 ms versus 5.993 ms native (22.46x); separating
full request identity from effect-compatible structural identity removed that
avoidable steady-state cost. The remaining dominant cost is Python
`TorchDispatchMode` observation, not loss of the optimized cuDNN/Flash kernels.

## Verification

Environment: PyTorch `2.8.0+cu128`, A40, driver inherited from the repository's
matched environment, with `CUBLAS_WORKSPACE_CONFIG=:4096:8` and the GPU lock.

- focused CPU/frontend/capsule tests: 32 passed before the final plants; the
  capsule CPU file alone finishes with 10 passed and 2 GPU tests deselected;
- repository non-GPU suite: 1,668 passed, 1 skipped, 34 deselected, 4 strict
  xfailed;
- repository GPU suite under the A40 lock: 33 passed, 1 skipped, 1,673
  deselected;
- the initial broad invocation without an explicit repository `PYTHONPATH`
  encountered a collection-only name collision between `tests/state_census`
  and the real top-level `state_census` package. Direct import succeeded and
  the correctly rooted invocation produced the counts above.

## Interpretation and remaining gates

This result changes the technical diagnosis: optimized RNN state is not
inexpressible at the PyTorch dispatcher boundary. The earlier failure came from
`make_fx` encountering cuDNN's `aten.set_.source_Storage` during flat-weight
preparation. Native execution under a guarded capsule preserves cuDNN forward
and backward while exposing exact logical effects.

It does **not** yet make the system ASPLOS-ready. H-GSC1 remains incomplete
because the slice is in-process, mutable training permanently double-buffers
model state, and Python dispatch observation is 2.3--5.5x slower on the measured
micro-applications. There is no physical-network, multi-tenant resource-action,
equal-information Ray comparison, crash-durability, or capacity result.

The next engineering gate is therefore not another workload search. It is a
lower-overhead enforcement plane: either a C++ dispatcher observer, or a
guarded compiled fast path whose write closure is checked by cheap native
version/layout guards and periodically/auditably revalidated. That design must
retain fail-closed behavior and exact receipts. After it approaches native
performance, connect the handle frontend to the existing non-pickle
StorageGraph RPC in a separate worker process, then run the frozen
equal-information baseline and causal resource-action evaluation.

Legacy LazyTensor remains historical/control code. This checkpoint does not
support describing it as semantically transparent or as the architectural
centerpiece.
