# Prospective A40 Job 2 protocol v4

Status: implementation gate only; no operating envelope is declared.

This protocol supersedes v3 after its retained valid N=1 trial found exact
initial-prefill equivalence but divergence at every continuation output. The
runtime attached session KV only to one-token decode calls; a multi-token tool
result was classified as prefill, ran without the authoritative cache, and reset
the context. V4 requires the reviewed runtime fix: every continuation in a named
session receives its authoritative KV regardless of token count, and missing KV
after history or restore fails closed as `SESSION_STATE_LOST`. No prior point is
promoted or reused.

V4 otherwise retains every frozen v3 mechanic: exact per-client/per-step A40
references, explicit non-executing registration and close barriers, one
reservation controller and finite GPU queue deadline, intrinsic allocator
telemetry, complete RNG schedules, supervised worker generations, fresh workers,
immutable artifacts, crash-inclusive classification, and zero tolerance for
silent divergence, cleanup leakage, untyped failure, telemetry loss, or worker
loss.

## Prospective sequence

1. On one reviewed commit, seal the full CPU suite, full M0 gate, and a fresh
   55-seed resident reference for the fixed token schedule.
2. Rerun N=1 as a fresh full-path output, state, and cleanup oracle.
3. If and only if N=1 is clean, run the fresh-worker Fibonacci ladder
   N=2, 3, 5, 8, 13, 21, 34, 55, stopping at the first non-clean result.
4. A capacity boundary is valid only when every preceding output matches and all
   failures are pre-launch typed `RESOURCE_EXHAUSTED`; any other failure versions
   the protocol again.
5. Freeze a candidate strictly inside the last clean interval before running at
   least 20 independent sustained trials.
6. After zero-failure sustained acceptance, run exactly one prospectively chosen
   point beyond the frozen envelope and stop.

The v2 launcher parse failure and v3 continuation divergence remain retained
primary audit evidence and must not be replaced or described as clean trials.
