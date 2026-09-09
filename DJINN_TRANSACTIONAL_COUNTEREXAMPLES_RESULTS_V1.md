# CPU transactional counterexamples v1 results

Date: 2026-08-15 UTC

Decision: **Tier 1 is not implemented and is blocked by seven reproduced
counterexamples.**

## Outcome

The prospectively frozen CPU harness recorded eight deterministic hostile
histories against the current implementation. Seven histories violated their
desired generation-scoped, single-state transactional invariant. The supervised
worker-generation-loss history satisfied its narrower existing contract: a lost
reply remained queryable while the generation lived, and worker death after
admission returned a typed `WORKER_GENERATION_FAILED` result with
`session_survived=false`.

`counterexample_reproduced` is a failure label, not a green transactional test.
This study characterizes the current API; it neither repairs nor certifies Tier
1.

## Prospective lineage and execution

- frozen protocol commit: `e537e11`;
- diagnostic implementation commit:
  `e7add58bc23dc76f27792e5ccbfc29f0ba6a26c4`;
- execution environment: `../.venv-a40-py311/bin/python` on CPU;
- scheduling: barriers and events only, with no randomized scheduling or
  timing sleeps;
- denominator: 8/8 retained histories, with no retries or exclusions.

The authoritative sealed artifact is:

```text
artifacts/asplos/cpu_transactional_counterexamples_v1_20260815_e7add58/
```

It contains six manifest-covered files and passed exact file-set and SHA-256
verification with zero missing, extra, or mismatched files.

## Blocker matrix

| history | result | observed current behavior | minimum future mechanism |
|---|---|---|---|
| lost update | counterexample reproduced | two successful increments publish final value 1 | version/CAS |
| retry collision | counterexample reproduced | equal operation ID with a different digest aliases/replays the first request | digest-bound receipt |
| read mutates identity | counterexample reproduced | unknown epoch-bearing result query creates a session at epoch 7 | no-query-mutation rule |
| epochless strict-mode gap | counterexample reproduced | state-affecting execution without an epoch succeeds | mandatory epoch |
| admission-only fence | counterexample reproduced | epoch-1 operation publishes success after an epoch-2 fence completes | commit-time epoch check |
| close/lease versus borrow | counterexample reproduced | close releases the store entry while an admitted borrowed tensor remains usable | operation pin/drain |
| receipt expiry and ID reuse | counterexample reproduced | the same ID executes again after its full receipt expires | tombstone |
| generation loss | invariant satisfied | live receipt is queryable; supervised worker death is typed and does not claim survival | typed generation loss already present on this path |

Every history contains stable session/state/execution identifiers where
applicable, canonical request digests, monotonically indexed and timestamped
events, operation kind, phase, response, and details. The emitted report also
contains the executable reference-model verdict and the complete blocker matrix.

## Acceptance evidence

After adding the diagnostic harness:

- focused transactional/runtime tests: 40 passed, 1 warning;
- complete non-GPU suite: 659 passed, 22 deselected, 2 warnings;
- State Census suite: 326 passed, 1 warning.

These green test commands establish that the diagnostic is stable and did not
regress the existing test surface. They do not negate the seven explicitly
reproduced failures or constitute a Tier 1 pass.

## Limits and next authorization boundary

The histories run on CPU and do not establish CUDA completion-versus-publication
ordering. A GPU race diagnostic would require its own prospectively frozen
protocol. No CAS, copy-on-write, transaction registry, or other Tier 1 repair was
implemented in this work.

The minimum coherent future transition remains a worker-owned registered
operation over immutable state and delta that publishes one fresh, non-aliasing
version only after expected-version CAS, mandatory epoch and commit-time fence
checks, and that retains digest-bound receipts/tombstones while draining live
borrows on close. Implementing that transition requires separate authorization.
