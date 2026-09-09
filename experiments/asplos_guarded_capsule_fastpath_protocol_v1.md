# Guarded capsule fast-path protocol v1

Status: **FROZEN BEFORE FAST-PATH IMPLEMENTATION OR OUTCOMES**

Parent result: `experiments/asplos_guarded_semantic_capsule_results_v1.md`.
That bounded correctness slice passed, but Python `TorchDispatchMode` cost
2.283x native for word-LM and 5.460x for read-only DistilGPT2. This protocol
tests whether PyTorch guard/graph information can remove that cost without
weakening publication safety or pretending cached evidence was freshly
observed.

## H-GSC2

A guarded fast path can approach native execution by separating two evidence
classes:

1. **STATIC_GRAPH**: a full, graph-break-free PyTorch/Dynamo region whose exact
   captured targets are checked for mutation and bound to runtime guards; and
2. **CACHED_WRITE_CLOSURE**: a bounded, explicitly certified static-control-flow
   transaction that still executes on a private slot and whose post-execution
   tensor version/layout changes must be a subset of a previously observed
   write closure.

`OBSERVED_RUNTIME` remains the cold/audit evidence class. A receipt must state
which class authorized it. Cached or static evidence may never be labelled as a
freshly observed runtime trace.

## Scope

- PyTorch 2.8 pinned environment and A40.
- Read-only application: pinned DistilGPT2 revision `2290a626...`, fp16,
  `use_cache=False`, the same input and runtime configuration as v1.
- Mutable application: the pinned upstream word-LM transaction used by v1,
  including native cuDNN forward/backward and manual SGD.
- Local in-process execution only. Passing does not authorize physical-network,
  scheduling, or Ray-superiority claims.

## Static read-only admission

The compiled route is admitted only if all conditions hold:

1. Dynamo invokes the recording backend exactly once under `fullgraph=True`;
   graph breaks, eager fallbacks, or an empty capture refuse.
2. Every executable graph target has an exact, frozen identity. An opaque target
   requires an explicit registered effect contract; an unknown target refuses.
3. No captured target may mutate a parameter, buffer, or input according to its
   schema/contract. The full parameter/buffer content and alias partition are
   checked on the first execution.
4. Graph, guards available through the pinned interface, module content and
   structure, runtime configuration, and input guard form the fast-path key.
5. Output construction completes before the receipt is published.
6. RNG-tagged operations require carried RNG authority even for a read-only
   module.

The worker executes the compiled callable directly without a Python dispatch
observer only after admission. A `STATIC_GRAPH` receipt carries the captured
target/schema digest, not a claim of runtime observation.

## Mutable cached-write admission

The mutable route may skip runtime dispatch observation only after one
`OBSERVED_RUNTIME` execution for the same effect-compatible guard and only when
deployment explicitly certifies bounded synchronous execution with no external
effects and no data-dependent Python control flow.

It must continue to:

- synchronize and execute a private standby slot;
- bind full request content and predecessor versions;
- snapshot native tensor version counters and logical layout after staging;
- reject and discard the private slot if any changed logical tensor is outside
  the cached write closure, if an expected write target disappears, if layout
  or runtime identity changes, or if output construction fails;
- advance each logical version at most once per committed transaction; and
- restore carried RNG on every aborted attempt.

This path does not prove the exact operator sequence executed. Its receipt is
`CACHED_WRITE_CLOSURE`, contains the source audit receipt digest and cached
closure, and is forbidden from claiming a freshly observed nested trace.

## Mandatory plants

1. A graph break or uncaptured Python branch cannot receive `STATIC_GRAPH`.
2. A captured mutable op cannot receive the read-only fast path.
3. A changed module weight, graph digest, input guard, or runtime flag misses or
   refuses the cached artifact.
4. A forged `STATIC_GRAPH`/`CACHED_WRITE_CLOSURE` label without its source
   certificate refuses.
5. A mutable fast execution that writes outside the cached closure is discarded
   without publication or version advance.
6. Mutation followed by exception remains failure-atomic.
7. Returned/replayed outputs cannot mutate authoritative state.
8. RNG consumption without carried authority refuses; aborted RNG execution
   restores the predecessor state.
9. Audit and fast executions agree on output, state, alias topology, and logical
   version transitions.
10. Disabling every semantic check while retaining the same compiled/native
    callable is measured as the execution-only ablation.

## Performance method and gates

After two excluded warm-ups, measure at least 20 paired boundaries per arm.
Alternate native-first/fast-first ordering by sample. Synchronize CUDA around
each boundary. Report medians and bootstrap 95% intervals over paired ratios,
plus cold certification, staging, execution, output, and total time. Do not pool
operators or tokens as independent samples.

The engineering gate passes only if correctness and every applicable plant pass
and:

- read-only DistilGPT2 fast/native median ratio is at most **1.25x** with zero
  warm model-staging bytes; and
- mutable word-LM fast/native median ratio is at most **1.50x**, while native
  `_cudnn_rnn` and `_cudnn_rnn_backward` remain present in the source audit.

The band is intentionally stricter for read-only inference because it need not
copy model state. These are engineering thresholds, not an ASPLOS end-to-end
claim.

## Interpretation

Pass: proceed to real separate-process TCP integration, then freeze the
equal-information Ray and resource-action experiment.

Narrow: if only the static read-only path passes, use capsules as an inference
mechanism and do not claim efficient transactional training.

Stop: if full-graph coverage is unavailable for the selected read-only app, if
the mutable path requires workload-written write sets, if a plant corrupts
authority, or if either applicable performance threshold fails. The next
implementation would then require a C++ dispatcher/enforcement component rather
than more Python fast-path exceptions.
