# C3 bounded state-program validity repair — 2026-09-09

Outcome: **QUALIFIED for the declared component/control-flow scope.** Strong
comparative C3 remains unestablished; overall **NARROW**. This is a correctness
repair, not a useful-application result, speedup, or general atomicity proof.

## Why this work was selected

The actual pre-repair CPU counterexample accepted an in-place ATen operation
on a borrowed authoritative tensor, followed by a failing view. State changed
from `[1,2]` to `[11,12]` at version0, with no transition receipt. The store's
consistent borrow and later CAS cannot undo that write. A second case reaches
the same failure through a read-only view. Those original diagnostic captures
remain unchanged and are already included in R9-Z custody.

The selected application screen did **not** find a new consequential C3 witness:
residual/head share concrete machinery, but KV remains separately managed and
the execution routes reject the proposed mixed operation families. Delayed
decisions and separate owners do not, by themselves, defeat a factored worker
with retained originals and an owner-indexed table. This is not measured equal
engineering effort or rejection of every possible application.

## Implemented boundary

- `state_program_pure_v1` resolves a finite reviewed native ATen subset, checks
  whole-program effects before state borrowing, and checks strict capability
  admission before execution. Required arithmetic, GRU, Kalman, CG and read-only
  views remain. In-place/write/out/RNG/unknown operations, kwargs, structured
  result selection, and arbitrary generic fallback are refused. No whole-state
  defensive clone or generic functionalizer was added; wire digests stay bound
  to the original operation spellings. Broad operator transparency is deferred.
- The actual state-program handler shields its worker join handle and keeps the
  execution guard until the thread finishes, including repeated cancellation.
  This is completion-before-cleanup, **not** immediate cancellation, rollback,
  or a guarantee that a cancelled request never publishes. Batch publications
  remain per-step; committed prefixes retain their existing replay semantics.
- The actual executor drains its current stream inside the borrow context on
  both success and later-operation failure. Successful execution already had
  one drain. Existing borrow events protected cleanup before this patch too;
  the change closes failure-path execution-guard ordering, not an observed
  use-after-free. Arbitrary side streams and poisoned CUDA contexts are outside
  this guarantee.
- Client/store docstrings now describe this finite policy and the actual
  authoritative-alias obligation. Generic borrowing is not silently certified.

Exactly six runtime paths differ from this packet's captured prework: four
functional paths (including the new effects module) and two docstring-only paths
(`core/persistent_state.py`, `server/persistent_state_store.py`). The runtime
inventory grows from285 to286 Python files. Existing unrelated dirty edits are
preserved; no commits or installs were made.

## Executed qualification

Root: `artifacts/resubmission/20260909_c3_repair/`.

| Capture | Result | What it establishes |
|---|---|---|
| `cpu_v3` |167 passed;2 explicitly moved to GPU; no skips | Actual applied effects/workload/control-flow tests and mutation-tested readers;317 frozen source/input files |
| `gpu_v1`, completion probe | Two unsafe cases refused; old/new fence discrimination passed | Real A40 tensor/state preservation and queued-work completion on this pure failure path |
| `gpu_v1`, existing tests |6 passed; no skips;2.64s test process | Three complete mathematical smoke sequences, GRU read-only/replay, two generic capability-receipt tests |
| `audit_v2` |QUALIFIED on the same acquisition | Independent raw-observation, exact JUnit population, source, monitor-command/exit/cleanup reduction |

The controlled event began pending in both arms. The copied pre-fence function
returned with it pending; the applied live function returned after completion.
Both retained `[1,2]` at version0, preserved the other owner, and emitted no
receipt. Actual GPU in-place and view-then-write programs were refused at
validation, with no completed subgraph or changed state. Final close leaves zero
store entries. The old-function arm is explicitly a copied pre-repair function
with **current globals and current pure executor**, not the historical full build.

The 600,000,000-cycle artificial delay is a discrimination control, not a real
application idle interval or a performance sample. GPU controls ran once. The
two managed subprocess episodes lasted3.581s/3.791s; each has a real bound
driver exit0, empty cleanup, and an empty final GPU census. No remote GPU,
model loading, full campaign, numerical-rule change, or GPU reroll occurred.

Cancellation tests use the AST-loaded **actual applied handler** and the real
GPU execution guard, with CPU compute and authority substitutes. They exercise
single/batch, normal/error, zero/one/two cancellation and incomplete-repair
controls, preserving the first cancellation. They are **not public-socket or
GPU cancellation qualification**. CPU stream-spy tests separately establish
drain-after-execution and before-borrow-release placement. The GPU probe establishes
actual stream completion. Combining these scopes does not invent an end-to-end
socket cancellation experiment.

## Preserved failures and review corrections

- `cpu_v1`:126 passed/2 failed. Main wrongly selected two actual-GPU generic
  receipt tests as CPU-only. Both attempted `.to(cuda:0)` with CUDA hidden.
- `cpu_v2`: the same failure, because main initially used absolute `--deselect`
  selectors but pytest had repository-relative node IDs. Both exact unchanged
  tests were subsequently transferred to GPU qualification. No test was dropped.
- Independent review required full pre-repair manifest-member verification,
  a fixed old-function hash, exact GPU test identities rather than a count,
  and raw monitor command/exit/cleanup bindings. These changed the checker before
  final CPU/GPU acquisition. Passing mutation classes do not prove completeness.
- `audit_v1`: main passed a relative `--gpu-capture`; the gate resolved it but
  the reader reconstructed literal commands from the relative path. It refused
  command equality. `audit_v2` uses the canonical absolute paths against exactly
  the same source and acquisition; no source, test, output or tolerance changed.
  For this frozen runner use absolute `--cpu-gate`/`--gpu-capture` paths in audits.
- A pre-execution closer import probe selected a same-named helper from the wrong
  directory. Explicit fleet helper precedence corrected it before the final
  source freeze; its read-only scope check then passed.

The old `probe.py` is a **known-defect reproducer**. It is not expected to report
that defect as reproduced after the repair. Its original observations are not
rewritten; repair qualification uses the new tests/probe and its own source identity.

## Research decision and custody

R9-Z's capable baseline completes the80/8K two-visit cohort within its declared
20-GiB observed GPU envelope. That removes the old default-reservation argument
for a large intrinsic Djinn GPU-memory advantage, not every possible resource
tradeoff. This C3 repair establishes only a narrower valid mechanism. It does
not establish C2/C3 novelty, a substantial abstraction benefit, or readiness
for a strong resubmission. No new paired ratio combines Z with old Djinn timing.

Close these selected comparative branches. Reopening requires one named useful
task, a necessary responsibility, a competent factored alternative, and a
consequential falsifiable benefit. No new candidate is selected here; do not
substitute another adapter, memory sweep, or cloud scale replay for that witness.

All attempts, including failures, use copied executed source and sealed manifests.
Copy-only custody is established by the separate
[closure receipt](CLOSURE_C3_REPAIR_20260909.json), not by this text or test counts.
The approved destination is outside worktrees on the same disk. Originals are
retained; replication to independent storage remains outstanding. Historical
fleet evidence remains tied to its historical runtime build, not recertified
by these C3 changes.
