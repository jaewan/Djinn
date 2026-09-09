# Djinn real state-workload protocol v5

Status: prospectively frozen after the v4 W2 result and before any v5 frozen
comparative measurement. Date: 2026-08-15 UTC.

## Motivation and excluded diagnostics

V4 is immutable negative evidence: 90/90 trials passed every correctness,
transaction, traffic, resource, and cleanup oracle, but only 23/30 strict paired
time-and-byte comparisons passed. Its classification remains
`V4_W2_correct_no_differentiated_advantage`.

Profiling isolated repeated synchronous admission as the remaining state-program
cost. Protocol-v5 implementation commit `5b42e6c` adds bounded replay-safe
continuation batches. The pre-protocol diagnostic directories below are retained
but are not comparative evidence and cannot be relabeled as v5 trials:

- `artifacts/asplos/real_state_batch_gru_diag_20260815` (failed wire encoding);
- `artifacts/asplos/real_state_batch_gru_diag_20260815_r2` (diagnostic only);
- `artifacts/asplos/real_state_batch_all_diag_20260815` (diagnostic only).

Those diagnostics used 10 ms injected waits, not the frozen 250 ms waits, and
must never be compared directly with v4 frozen complete-cycle times.

## Frozen fixture and arms

V5 retains the v4 canonical A40 initial-state artifact, workload generation,
dimensions, step counts, workload seed `2026081501`, five independent block
seeds `2026081511` through `2026081515`, fresh worker per trial, endpoint
isolation, full-output oracle, workload-complete transition chains (128 GRU,
256 Kalman, and 24 CG links),
version/constant/retry/collision/resource/traffic/cleanup oracles, and 250 ms
wait at each of the three quarter boundaries.

The six arms are:

1. `local_resident`;
2. `server_local_actor`;
3. `djinn_client_publish`;
4. `djinn_state_program_batch`;
5. `djinn_state_program_batch_park`;
6. `client_checkpoint`.

The sole comparative mechanism change is replacement of each unbatched
state-program arm by its batched counterpart. Each continuation is divided at
the existing quarter boundaries: four ordered batches with the same three real
I/O waits. No wait is removed, shortened, or moved outside `complete_cycle_ns`.
Every batch step retains its own invocation ID, input-bound digest, expected
versions, chain link, synchronized execution, and atomic publication. A batch
retry replays the entire first 32-step segment and the changed-input collision
probe resends that segment; all resulting bytes and time remain charged.
Per-step result tensors are disabled. Limits are 128 steps, 65,536 operation
invocations, and 256 MiB of ordinary inputs per batch.

## Frozen randomized order

The deterministic v5 arm orders are:

- `2026081511`: local, checkpoint, actor, batch, client-publish, batch-park;
- `2026081512`: batch, actor, batch-park, checkpoint, client-publish, local;
- `2026081513`: batch, batch-park, local, client-publish, actor, checkpoint;
- `2026081514`: actor, batch, client-publish, batch-park, checkpoint, local;
- `2026081515`: client-publish, batch-park, local, actor, batch, checkpoint.

The canonical identifiers are the arm names above; the shortened labels in this
table are descriptive only.

## Acceptance and decision rule

Before GPU use, the focused batch contract tests, full CUDA-hidden suite, State
Census suite, and targeted A40 state tests must pass. A missing trial, failed
oracle, non-finite tensor, incomplete chain, traffic mismatch, typed-error
failure, cleanup leak, timeout, crash, or excluded/replaced attempt yields
`V5_W4_incorrect_or_incomplete`. All 90 attempts are retained.

Only `djinn_state_program_batch` is used for the differentiated-advantage test.
For every workload and every block, it must strictly improve both:

- `complete_cycle_ns`; and
- total logical client-boundary tensor bytes (`client_sent + client_received`)

against both `djinn_client_publish` and `client_checkpoint`. This is 30
prospectively required comparisons. All 30 must pass for
`V5_W1_correct_differentiated_advantage`; otherwise a correct complete campaign
is `V5_W2_correct_no_differentiated_advantage`. Medians or pooled observations
cannot override a failed pair.

The paper remains unchanged until design and implementation work is complete.
