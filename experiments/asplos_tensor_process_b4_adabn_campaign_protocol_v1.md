# Tensor Process B4 — AdaBN capacity campaign protocol v1

**Date:** 2026-08-21  
**Depends on:** last-stretch design
`experiments/asplos_tensor_process_last_stretch_design_v1.md`;
AdaBN freeze
`experiments/asplos_tensor_process_b4_adabn_application_freeze_v1.md`;
B3 results.  
**Status:** campaign protocol frozen. **GPU run authorized** by user 2026-08-21
(AdaBN as the product) and **executed**; results in
`experiments/asplos_tensor_process_b4_adabn_campaign_results_v1.md`.
Do not retcon arms, trunk, or named outcome.  
**Label:** `LOCAL_LOOPBACK`  
**Not a paper result until the run exists and a stop rule has not fired.**

This protocol may not change the trunk, arms, or named outcome after seeing
numbers (`STOP_RETCON`).

## Program (pinned)

Wide-ResNet-101-2, B3 construction: `weights=None`, seed `20260821`, `train()`,
all parameters `requires_grad=False`, new 10-way `fc` trainable, BN affine
frozen, `track_running_stats=True`, batch 2 × `3×224×224`, `cuda:0` under
`flock -s host-performance.lock` + `flock -x gpu0-a40.lock`.

Do not drop CAS, `_ReadOnlyStorageBarrier`, live R byte-check, or replay.
Do not execute the decomposed graph as authority.

## Arms

| arm | writable set | Text | replay |
|---|---|---|---|
| Djinn | capsule certificate | shared | production `request_id` |
| EI-cert | same certificate | shared | `request_id` table |
| EI-trainable | `requires_grad` only | shared | `request_id` table |
| Clone | certificate or equivalent | unshared (N copies of R) | production-equivalent |

EI-cert is mandatory. EI-trainable must not read `certificate.d_groups`.

## Phase 0 — isolation (N=2), before any OOM hunt

Two sessions, disjoint mean-shifted input streams, interleaved train-mode
steps. Compare session B’s `running_mean`, `running_var`, and
`num_batches_tracked` (all 312 B3 mutation names; print `bn1.running_mean`)
to an isolated native replica that consumed only B’s stream in the same
order.

| expected | Djinn / EI-cert | EI-trainable |
|---|---|---|
| bytes vs isolated native B | match | **differ** |
| BN storage tokens across sessions | distinct | identical (shared Text) |

If EI-trainable does not produce the byte gap: `DEFER_NOT_CONSEQUENTIAL`, stop.
If Djinn or EI-cert diverges from isolated native: fail, do not proceed to
capacity. If EI-cert matches Djinn: record `PORTABILITY_TIE` (required, not a
defect).

## Phase 1 — capacity

Frozen N grid: `{1, 8, 16, 32, 48, 64, 80, 87, 96, 112}` then stop at first
OOM or first N where clone unique-R bytes exceed 40 GiB *and* shared still
fits, whichever makes the bind readable. Do not extend the grid after seeing
results.

Endpoints, all arms that still admit:

- unique Text storage tokens
- `physical_state_bytes` (and certificate `R_bytes`, `D_bytes`)
- allocator reserved bytes
- A1: snapshot bytes copied per step, extra ms vs a debug build that skips
  the compare (optional one-N ablation only; production runs keep A1 **on**)
- correctness: zero isolation failures on a 2-session shadow at that N
  (Djinn/EI-cert only; EI-trainable is expected unsafe)

Bind criterion: clone `N·R + 2N·D > 40 GiB` at a completed N; shared
`R + 2N·D ≤ 40 GiB` at that N. Else `DEFER_NO_BIND`.

## Stop rules (B5)

`DEFER_NO_BIND`, `DEFER_POLICY_SAFE` (do not run if AdaBN is not the product),
`DEFER_NOT_CONSEQUENTIAL`, `STOP_INVARIANT_WEAKENED`.

## Non-goals

Latency vs EI TCP, SLOC, two-host, QAT/PT2E, EfficientNet, ResNet-50, Tiny,
ack-loss (already tied vs EI-cert), paper submit.

## After a clean local bind

A separate two-host protocol may confirm the same four arms. It does not
start from this file.
