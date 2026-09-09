# Emformer concurrency capacity — frozen protocol v1

Status: **prospectively frozen**, 2026-08-16, before the measurement was written.

## 1. Why this replaces the long-session value experiment

The requested experiment was: does parking state admit additional SLO-qualified
work, on long sessions where state is large? **Its premise is refuted.**
`DJINN_STATE_GROWTH_MEASUREMENT.md` shows the continuation payload saturates at
~5.2 MiB by boundary 25 and stays flat to boundary 999; my earlier 183 MiB / 1.07
GiB extrapolation was wrong by ~150×. Long sessions do not have large state.

Running that experiment now would be testing a hypothesis already measured false.
Instead this measures the claim the whole value argument rests on, which has so
far only ever been *derived* from arithmetic:

> **Memory is not the binding resource for Emformer on this GPU.**

That claim (compute caps concurrency at ~4.4 streams; their combined state is
~31 MiB on a 48 GB card) is label **D**, derived. This experiment makes it **O**,
observed — or refutes it.

## 2. What is measured

One shared decoder — a multi-tenant deployment shares model weights, so
replicating them per stream would measure the wrong thing — and **N independent
streaming states**, each its own continuation.

For each `N` in **{1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32}**:

- run **40 rounds**; a round advances every one of the N streams by one boundary;
- record the **round wall time**, which is the per-stream boundary period because
  all N share one GPU;
- record `torch.cuda.max_memory_allocated` and `max_memory_reserved`;
- discard the first **5** rounds as warm-up, recorded not deleted.

## 3. Pre-registered definitions

- **SLO**: a stream meets real time iff its boundary period ≤ **160.0 ms**, the
  audio duration of one chunk.
- **Capacity `N*`** := the largest `N` whose **median** round time ≤ 160.0 ms.
- **State at capacity** := `N* ×` steady-state continuation size, measured
  directly rather than assumed.
- **Memory headroom** := device total − memory in use at `N*`.

## 4. Pre-registered prediction

`N* = 4`, from 160.0 / 36.4 = 4.40. Memory at capacity ≈ 293 MiB shared weights
+ 4 × ~5.2 MiB ≈ **314 MiB**, about **0.7%** of a 48 GB A40.

Recorded so it can be wrong. **The interesting outcomes are the ones that refute
it**: if `N*` is much larger than 4 the compute model is wrong; if memory at `N*`
is far above 314 MiB then per-stream overhead is not the continuation size and
the "memory is not binding" claim needs revisiting.

## 5. Decision rule — frozen

| Outcome | Condition | Meaning |
|---|---|---|
| **VALUE CASE DEAD** | memory in use at `N*` < 5% of device memory | reclaiming state cannot admit more work; compute is the binding resource |
| **VALUE CASE OPEN** | memory in use at `N*` ≥ 25% of device memory | memory is plausibly binding; a parking experiment is warranted |
| **AMBIGUOUS** | between 5% and 25% | neither |

The bands are asymmetric on purpose. Killing the value case requires a strong
result (under 5%), because a negative here ends a line of work.

## 6. Scope and what this cannot show

Single GPU, single process, one workload, no network. It measures whether memory
binds *before* compute for Emformer on this device. It says nothing about
placement or migration value, nothing about workloads with genuinely large state
such as LLM KV cache, and nothing about a low-duty-cycle deployment with
thousands of mostly-idle sessions — which is a different deployment model and
would need to be justified as realistic before being measured.

A VALUE CASE DEAD result kills the *memory-reclamation* argument for this
workload only, which is the argument every transport experiment in this project
has implicitly served.
