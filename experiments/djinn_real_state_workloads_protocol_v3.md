# Djinn real state-workload protocol v3

Status: prospectively frozen after v2 negative evidence and fast-path diagnostics,
but before any v3 frozen comparative outcome. Date: 2026-08-15 UTC.

## Why v3 exists

Protocol v2 and its 90 attempts remain immutable negative evidence. All 60 GRU
and Kalman trials passed, while every one of the 30 conjugate-gradient trials
failed because the frozen 128-step iteration continues after float32 convergence
and becomes non-finite. The v2 campaign is `V2_W4_incorrect_or_incomplete` and
must never be relabeled.

The v2 worker receipts also localized a general-path interpreter cost: median
Kalman worker execution was about 21.48 ms per transition. A diagnostic bounded
interpreter using the same validated DAG and ATen dispatcher measured about
1.04 ms. V3 admits that implementation optimization but freezes its evaluation
before measuring a v3 comparative outcome.

## Frozen repair

V3 retains the v2 workload seed, GRU and Kalman configurations, five block
seeds, deterministic six-arm shuffles, three 250 ms idle intervals, tensor and
chain oracles, fresh-worker rule, traffic boundary, and all transactional,
retry, collision, epoch, close, and cleanup guarantees.

The only workload change is conjugate gradient: width 2048, rank 16, and **24
iterations** instead of 128. The diagnostic sweep observed finite residual norms
through 32 iterations (about `1.43e-37` at 32), and the first tested non-finite
horizon was 40; 24 leaves an eight-iteration margin and ended near `1.26e-27`.
Every reported final tensor must additionally pass an explicit all-finite
oracle. Any non-finite final value invalidates the trial even if byte digests
match.

The optimized state-program path may bypass diagnostics, progress logging,
profiling discovery, and client-result transfer only after the ordinary bounded
program validator and digest check succeed. It must use the same native ATen
dispatcher, retain resident borrows through execution, synchronize outputs
before publication, and use the unchanged atomic CAS/replay path. Unsupported
or non-tensor results fail closed.

## Arms, endpoints, and decision

The six arms and all primary/secondary endpoints are exactly protocol v2. A
reduced run remains diagnostic. A complete campaign contains 90 fresh trials.

The differentiated-advantage rule is stricter than v2: in every workload/block
pair, `djinn_state_program` must improve both complete-cycle time and total
logical client-boundary tensor bytes against both `djinn_client_publish` and
`client_checkpoint`. Otherwise a complete correct campaign is V3_W2. Any
missing/failed oracle is V3_W4. No paper claim is updated until the complete v3
campaign and red-team review finish.
