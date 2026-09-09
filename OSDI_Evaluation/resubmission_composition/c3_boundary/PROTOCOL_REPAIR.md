# Bounded C3 validity repair — 2026-09-09

Owner selected work on C2/C3. R9-Z custody is complete before these runtime
changes. Select three repairs, not a new application or a performance claim:

1. `state_program_pure_v1`: finite, reviewed, read-only native ATen DAGs.
   Reject write aliases/in-place/out variants, RNG, unknown effects and arbitrary
   fallbacks before borrowing authoritative state. Preserve GRU/Kalman/CG and
   original wire names/digests. This deliberately narrows accepted programs;
   broad remoting/transparency and the generic executor are not certified.
2. State-program cancellation means completion-before-cleanup: preserve the
   worker-thread join handle and hold the execution guard through completion,
   including repeated cancellation. No immediate abort or rollback promise.
3. Drain the bounded current stream before releasing borrowed inputs on both
   success and later-operation failure. Existing borrow events already protect
   cleanup; the change closes a failure-path execution-guard ordering gap.

Fresh actual-source CPU tests must pass before one tiny local A40 qualification.
CPU tests cover effects, selected workload equations, immutable failure, replay,
strict admission, actual handler control flow/guard (CPU compute substituted),
and stream-fence ordering (only the CUDA branch/stream simulated). A separate
reader is mutation-tested. No full-repository no-regression claim follows.

GPU: first run two mutation-refusal cases and a pure add -> invalid-view failure.
Compare the actual repaired function with only the pre-repair function loaded
from copied source, using current globals and the current pure executor. Queue
600,000,000 cycles of controlled sleep and an event before each failure. Both
must begin with the event pending; the old function must return while pending,
the new function after completion. Always drain both arms before inspection and
cleanup. This artificial delay is a discrimination control, not a workload or
latency sample. Degenerate controls fail; do not reroll to obtain a pass.

Then execute the existing four workload GPU tests: three complete smoke workload
sequences against independent native CUDA equations, plus GRU read-only state
and replay. Also run the two existing real-GPU generic capability receipt tests
named in the runner, for six passes total and no skips. Exclude the separate full-size CG
initial-reduction demonstration, which is not needed for this repair.

`cpu_v1` is a preserved orchestration failure:126 tests passed, while the two
generic receipt tests failed because they execute `.to(cuda:0)` with GPUs hidden.
Main had incorrectly classified them as CPU-only. Move those exact two unchanged
node IDs to the GPU stage, explicitly deselecting them only from the CPU stage;
no test disappears from qualification and no production/assertion change is
made for that failure. A fresh CPU gate must pass before any GPU acquisition.
`cpu_v2` preserves the same failure because the initial deselection used absolute
paths while pytest's collected node IDs were relative. Correct the two literal
selectors and test that binding. The independent pre-GPU review also requires
verification of every pre-repair capture member (a pinned manifest hash alone
does not check its contents), a separately fixed old-function hash, and exact
GPU JUnit identities rather than only a count. No GPU run preceded these fixes.

Use the existing exclusive-GPU monitor, no competing users/processes, bounded
300-second subprocesses, unchanged host-memory bounds, source manifests and
fresh captures. No network, installation, remote GPU, full benchmark, repeats
or numerical-policy changes. Preserve failed captures. Independently reduce the
raw completion observation and JUnit records after acquisition; success requires
matching CPU/current/acquisition source identities and clean process exits.

The resulting statement is bounded implementation validity. It does not
establish public-socket cancellation, immediate cancellation, every side stream,
GPU-context recovery, arbitrary tensor subclasses/custom dispatch/autograd,
capture-adoption semantics, cross-family KV+derived-state transactions, full
API transparency, comparative C3 usefulness, or an optimal/fast implementation.
Historical evidence remains tied to its historical build, not recertified by
this repair. C2's smaller-budget capable baseline remains a negative value
screen; the selected task-backed C3 comparative witness remains absent.
