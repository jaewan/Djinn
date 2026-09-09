# C3 state-program boundary: actual CPU counterexample

This packet preserves a known counterexample and controls. It does **not** repair
runtime code, qualify C3 application value, or invalidate previously checked pure
scientific programs. Exit 0 means the diagnostic reproduced the defect, **not**
that runtime correctness passed. No model, GPU, socket or remote host is used.

## Observed path and contract

`state_program_executor.execute_state_program` says it executes from a consistent
snapshot and atomically publishes outputs. Its validator accepts the `aten::`
namespace syntactically (`state_program_executor.py:24,98`), without rejecting
writes. The current default dispatcher mode is BROAD, which attempts exact native
behavior; that is not an effect-safety guarantee.

The actual path is:

1. `PersistentStateStore.borrow_many_for_execution` (`:326`) version-checks and
   pins state; `_begin_borrow_locked` (`:416`) returns its authoritative tensor.
2. `execute_state_program` (`:275,302`) passes that tensor to the real bounded
   executor. `SubgraphExecutor.execute_bounded_program` (`:480,497,509`) retains
   same-device aliases and dispatches exact ATen operations without working copies.
3. The store's compare-and-swap publication occurs only after successful execution
   (`state_program_executor.py:360`). A process-wide GPU guard cannot prevent an
   earlier operation in the *same request* from changing the borrowed bytes.

The CPU test starts state A/a at `[1,2]`, version 0, and an unrelated B state.
An accepted `aten::add_.Tensor(+10)` followed by an invalid reshape raises, yet
A/a becomes `[11,12]`, version 0, with no transition receipt. A read-only view
followed by the same write also changes the original. The pure `add.Tensor`
failure control leaves `[1,2]`; its success control publishes `[11,12]` at version
1. Both owners close cleanly. This is a serial atomicity/snapshot violation in
the accepted unrestricted program surface, not a CUDA race or authenticated
tenant-isolation result.

The server routes `EXECUTE_STATE_PROGRAM` through the same executor
(`server.py:2817,2851–2856`). This diagnostic calls the real validator, store,
bounded executor and dispatcher directly; it does not execute that transport,
epoch authority or lease layer. The only device adaptation sets the actual
executor's `device` to CPU. No production method is transplanted or stubbed.

## Bounded execution and source custody

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  ../.venv-a40-py311/bin/python -B \
  OSDI_Evaluation/resubmission_composition/c3_boundary/probe.py \
  --out artifacts/resubmission/<fresh-c3-boundary-capture>
```

The parent starts one child with a default 30-second timeout (maximum 120), waits
for its actual exit, retains stdout/stderr, and seals a fresh capture using the
existing `evidence` helper. Actual selected source files are copied, not only
hashed; identity is checked again after the child. Failures remain sealed too.
This finite subprocess boundary is not a GPU process monitor. The reducer checks
complete cases, later-operation errors, exact values/versions, receipts, unrelated
owner preservation and cleanup. Mutation tests establish discrimination for
these obligations, not completeness of the implementation or scientific claim.

The first capture, `20260909_c3_boundary_v1`, preserves a reader false rejection:
JSON makes integer state-input keys strings, but the original reader compared
the raw Python dictionaries. All four actual observations completed. The reader
now compares canonical JSON and a child-roundtrip regression test exercises that
boundary. V1 remains intact; a corrected capture is separate, never overwritten.

## Minimum proposed effect-safe subset — not implemented

Do **not** solve this by cloning every input without accounting for its costs,
or by claiming general functionalization/transparency. A bounded research PoC may
explicitly support only independently qualified pure programs.

- Before borrowing or executing anything, validate the *entire* program (and
  every batch step) against a worker-owned finite operation/overload policy for
  the selected workload. Unknown/fallback operators refuse before the first op.
  Bind the policy and installed schemas in the source/protocol. Namespace syntax
  and successful resolution are not an effect policy.
- Reject write-alias schemas and `out=`/out overloads, even when a spelling has
  no trailing underscore. `add_.Tensor` and `add.out` are both mutable in the
  installed PyTorch schemas. Reject `out` before argument dispatch; a wire format
  that currently cannot encode a particular tensor kwarg is not a safety rule.
- Read-only aliases such as `t`, `view`, `squeeze` and `unsqueeze` are necessary
  for the existing Kalman/CG graphs. They may remain if *every downstream write*
  is refused and publication stages an independent value. Rejecting all writes
  avoids needing a general alias-analysis engine for this selected subset.
- Schema `is_mutable=False` alone is insufficient: installed `batch_norm.default`
  is so marked but tagged `maybe_aliasing_or_mutating`. Reject that tag and
  unaudited schema-specific adapters/fallbacks; do not infer purity from one bit.
- Reject RNG/global-effect operators for this pure subset unless a different
  explicit state/RNG contract is selected. `rand_like.default` has a read-only
  schema but `nondeterministic_seeded` tag. This packet only records that metadata;
  it does not demonstrate a separate RNG rollback defect or require randomness
  support for the existing deterministic tasks.
- The frozen application inventory is `gru_cell`; and the out-of-place
  `add/sub/mul/div/matmul/dot/linalg_inv` plus read-only `t/squeeze/unsqueeze` used
  by Kalman/CG. Current specs use legacy packet names, so a repair must either
  canonically map those exact known forms with checked arguments or prospectively
  version the specs to explicit read-only overloads. Do not silently reject all
  existing programs while claiming compatible hardening. Preserve pure-failure,
  pure-success, view-then-write, `out=`, unknown-op and effect-tag controls.

Actual metadata is captured from this installed torch, including canonical
schemas, SHA256, write aliases and tags. It is evidence about this build, not a
universal guarantee that every side effect is annotated. The finite allowlist
and actual selected operator tests remain load-bearing.

## C3 interpretation

Residual and head producers already reuse one store, with existing actual CPU
owner-isolation/reuse tests. KV still uses separate specialized backing;
`core/persistent_state.py` explicitly says so. Shared close/phase orchestration
is not one KV/activation allocation implementation. Existing R9-Q capture-version,
failed-capture cleanup and cancellation boundaries also remain separate.

For the selected serialized fixed-model histories, the strongest reasonable
baseline is NNsight/Accelerate plus one explicitly accounted owner-indexed table,
independent originals, out-of-place transforms, scoped patches and completed-work
cleanup. Its exact new factoring is not implemented; neither zero effort nor
equal productivity follows. Requiring unused CAS, asynchronous cancellation or
arbitrary model replacement would inflate its obligation.

This counterexample motivates a narrow correctness/scope decision before claiming
unrestricted composition. Repairing it would establish that narrower mechanism,
not consequential reuse value, a better application, or a publication core.
