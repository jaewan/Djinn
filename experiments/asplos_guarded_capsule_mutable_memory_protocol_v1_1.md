# Guarded-capsule mutable-memory accounting protocol v1.1

Date frozen: 2026-08-21. Status: **PROSPECTIVE CORRECTIVE AMENDMENT**.

This document supersedes the causal-baseline and closure/accounting clauses of
v1. No confirmatory memory campaign or candidate decision existed when it was
written. All v1 applications, correctness plants and stop rules otherwise
remain in force.

## 1. Observed writes are not a may-write proof

The current native audit produces `D_obs`: the alias-group closure of writes
seen in one execution by schema effects or before/after bytes. Its `exact` bit
means exact for that observation only. It must not be called the complete
may-write closure. A planted data-dependent branch demonstrates non-vacuity: an
input that skips a mutation yields `D_obs/S = 0`, while another input under the
same coarse tree guard writes state.

For the frozen ResNet candidate, selective staging is authorized only after all
of the following:

1. the body is certified to contain no Python/data-dependent tensor control
   flow and is bound to an exact capsule/code/runtime/shape/layout identity;
2. five fresh processes each execute two warm-ups and twenty frozen boundaries,
   and the observed logical write closure is identical at every boundary;
3. plants exercise classifier parameter writes and training-mode BatchNorm
   running-statistic writes, including the write missed by schema annotations;
4. a copy-all first execution establishes the closure before any storage is
   shared; and
5. subsequent selective execution refuses on any runtime schema/effect trace,
   guard, topology or version disagreement. Unknown effects fall back to
   copy-all before execution, never after a shared authoritative storage may
   have been mutated.

Until all five hold, report `OBSERVED_LOWER_BOUND` and do not read the `D/S <=
0.10` authorization rule. This is a bounded application certification, not a
general proof for arbitrary Python or custom kernels.

## 2. Inactive-gradient causal ablation

The excluded pre-repair observation is not a baseline. The causal comparison
uses the same committed implementation with one prospectively declared
ablation that retains gradients on the newly inactive private slot after a
successful commit. The default arm clears them. All other code, inputs, seeds,
warm-ups, allocator handling and correctness checks are identical. The flag is
measurement-only and must not affect staging, execution or publication.

The v1 `0.8 * parameter-set bytes` and correctness thresholds are read only
from five paired fresh-process runs of this same-commit ablation. Without that
ablation the causal endpoint is `INDETERMINATE`, regardless of descriptive
before/after totals.

## 3. Allocator, NVML and residual accounting

Each arm/application run owns a fresh process and holds the repository GPU lock
for its complete CUDA lifetime. Synchronize before every snapshot. After
construction and again after excluded warm-ups, reset CUDA peak statistics;
record both baselines explicitly. Measured-boundary peaks start from the
post-warm-up reset.

Accounted storage is the union of physical storage identities across all live
categories. Category totals may overlap and must never be summed. Returned
outputs and replay-retained outputs are separate categories; acknowledgment or
cleanup is explicit so neither silently accumulates across boundaries.

The residual denominator is measured-boundary
`torch.cuda.max_memory_allocated`, as required by v1:

`residual = peak_incremental_allocated - accounted_incremental_union_bytes`.

The gate uses `abs(residual) / max_memory_allocated`; it does not divide by a
non-peak current allocation. Negative residuals are retained, not clamped away.
Report per-process NVML usage separately from device-total usage, with other
processes and device baseline disclosed. NVML device totals are not attributed
to Djinn by subtraction unless exclusivity is verified.

## 4. Statistical and interpretive limits

Five fresh processes are the statistical units; twenty boundaries inside one
process are repeated observations, not independent samples. Arm order is
alternated. Raw records bind PID, GPU UUID, environment, commit, seeds and
input digests. Any failure to acquire the lock, unexplained competing process,
closure instability, missed plant, or environment drift makes the affected
endpoint indeterminate.

Random-init ResNet remains mechanism-only. A passing narrow selective result
would establish that a PyTorch-derived certified effect closure can reduce
transactional redundancy for this frozen training pattern; it would not
establish deployment prevalence or a general mutable-memory advantage.
