# Djinn batch-arrival sensitivity results v1

Date: 2026-08-15 UTC. Decision: **`S2_complete_characterization`**.

## Outcome

Djinn preserved its exact transactional contract in every frozen cell, and
batching has a measurable arrival-rate boundary. Larger batches robustly
reduced complete-cycle time for GRU and Kalman when independent inputs were
available immediately or every 2 ms. At a 10 ms input-release interval, no
larger batch size was robustly faster than size one for any workload. CG was
less stable and supported only three robust time-improvement cells.

This is boundary evidence, not a natural-application success claim. Only batch
size one is a proxy for an output-dependent stream in which the next input
cannot legally be submitted before the preceding result.

## Authoritative evidence

- Protocol: `experiments/djinn_batch_arrival_sensitivity_protocol_v1.md`.
- Protocol commits: `7ff163e`, `38e8d52`, and clarification `dbe6a4f`.
- Harness commit: `819ecc33e1d9cdb013d1dc29b50937c8f0ff0eea`.
- Full-size acceptance gate:
  `artifacts/asplos/real_state_sensitivity_gate_20260815_819ecc3`.
- Frozen campaign:
  `artifacts/asplos/real_state_sensitivity_frozen_20260815_819ecc3`.
- Frozen manifest verification: 2,214 covered files, zero missing, extra, or
  mismatched files; the artifact is read-only.

The protocol was amended before the full-size gate to include maximum batch
size 64 because the pre-existing Kalman quarter contains 64 transitions. The
only intervening run was a seven-step GRU `batch=2`, `interval=2 ms` diagnostic;
its comparative timing was not used. The 63-trial full-size gate subsequently
passed before the five-block campaign began, and none of its trials were reused
as frozen observations.

## Denominators and correctness

- 315/315 fresh-worker frozen trials passed; zero exclusions or replacements.
- 42,840/42,840 complete transition-chain links matched.
- 315/315 exact final-output, version, constant-state, replay, collision,
  resource, traffic-reconciliation, and cleanup checks passed.
- All trial identifiers were unique.
- Every actual batch respected its declared maximum and quarter boundary.
- All zero-interval trials requested zero release wait; every positive release
  wait was observed for at least the requested duration.
- The paired analysis contains all 270 prospectively required comparisons.

## Robust time boundary

A cell is robust only when its complete-cycle ratio versus maximum batch size
one is strictly below one in all five fresh-worker blocks.

| Workload | Release interval | Robust larger maximum sizes |
|---|---:|---|
| GRU | 0 ms | 2, 4, 8, 16, 32, 64 |
| GRU | 2 ms | 2, 4, 8, 16, 32, 64 |
| GRU | 10 ms | none |
| Kalman | 0 ms | 2, 4, 8, 16, 32, 64 |
| Kalman | 2 ms | 2, 4, 8, 16, 32, 64 |
| Kalman | 10 ms | none |
| Conjugate gradient | 0 ms | 4, 16 |
| Conjugate gradient | 2 ms | 8 |
| Conjugate gradient | 10 ms | none |

Overall, 27/54 workload/interval/larger-size cells were robust time
improvements. Maximum sizes above a workload's quarter length have identical
actual segmentations: GRU 32 and 64 both produce four 32-step batches, while CG
8 through 64 all produce four 6-step batches. Timing differences among those
duplicate segmentations are noise, not distinct mechanisms.

For GRU at 0 ms, median time ratios ranged from 0.7815 to 0.9019; at 2 ms they
ranged from 0.8211 to 0.9145. For Kalman at 0 ms, medians ranged from 0.5715 to
0.7900; at 2 ms they ranged from 0.6698 to 0.8393. At 10 ms, every larger
Kalman size had a median ratio above one, and no larger size in any workload
passed the five-block rule.

## Byte interpretation

No larger-size cell was a robust joint time-and-logical-tensor-byte improvement
over size one. Logical tensor-byte ratios ranged from 1.0001 to 1.4404. This is
the prospectively expected consequence of charging the replay/collision oracle:
it resends the entire first actual batch, so its ordinary-input payload grows
with batch size.

This does not contradict protocol v5. V5 compared Djinn batching with
client-publish and client-checkpoint, whose state movement dominated traffic.
This study compares one Djinn batch size with another while retaining a
batch-size-dependent hostile retry probe.

## Acceptance record

- Focused protocol and batch tests: 25 passed.
- Full CUDA-hidden suite: 389 passed, 11 skipped, 21 deselected, 2 warnings.
- State Census: 325 passed, 1 skipped, 1 warning.
- Targeted A40 state tests: 8 passed, 1 warning.

An initial targeted-GPU command omitted `CUBLAS_WORKSPACE_CONFIG`; three tests
passed and five were rejected before their deterministic CuBLAS kernels ran.
The same tests were immediately rerun with the protocol-required
`CUBLAS_WORKSPACE_CONFIG=:4096:8` environment and all eight passed. This was an
acceptance-command error, not a campaign attempt or excluded measurement.

## Scientific interpretation and next gate

The v5 performance result depends on sufficiently prompt independent-input
availability. It should not be generalized to a 10 ms arrival regime or an
output-dependent loop. The next highest-value falsifier remains a matched
networked actor with the same batching, state semantics, exact oracle, and
traffic accounting. After that, a prospectively selected natural application
must determine whether useful lookahead actually exists.

The paper remains unchanged. Forbidden claims remain: natural application,
closed-loop benefit, real-network advantage, multi-tenant fairness, crash
durability, automatic lifecycle discovery, or economic value.
