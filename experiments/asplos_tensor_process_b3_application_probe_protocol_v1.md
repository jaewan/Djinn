# Tensor Process B3 — application feasibility probe protocol v1

**Date:** 2026-08-21  
**Depends on:** B2 freeze `3b82a4e` /
`experiments/asplos_tensor_process_b2_application_selection_protocol_v1.md`  
**Status:** executed 2026-08-22; results in
`experiments/asplos_tensor_process_b3_application_probe_results_v1.md`.
**Not a paper result. Not a capacity campaign.**  
**Label:** `LOCAL_LOOPBACK`

B2 is committed. This probe may run. It may not retcon B2 criteria. It may not
adopt N sessions or measure SLO.

## Purpose

For each allowed torchvision trunk (`weights=None`), frozen except a new `fc`,
record whether train-mode certification yields `mutation_witness=present`, the
unique `R`/`D` bytes, and the N at which `N·R` exceeds 40 GiB. Record eval-mode
as a `DEFER_POLICY_SAFE` check: if eval admits with `absent` and BN on Text,
train-mode residue is optional engineering, not forced.

## Candidates (frozen list)

1. `resnet18` — ineligible reference only (B2 §4).
2. `resnet50`
3. `wide_resnet101_2`
4. `efficientnet_b3`
5. `efficientnet_b7`

Construction: `train()`; all parameters `requires_grad=False`; replace `fc` or
`classifier[-1]` with a 10-way Linear that requires grad. Inputs: batch 2,
`3×224×224`. Same seed `20260821`. Device: this A40 under `flock`.

## Columns

| Column | Definition |
|---|---|
| mutation_witness | certificate field |
| n_BUFFER_MUTATION | `len(mutation_targets)` |
| R_bytes / D_bytes | capsule group unique storage |
| N_for_40GiB_R | `ceil(40 GiB / R)` |
| shared_at_that_N | `R + 2 N D` |
| unshared_at_that_N | `N R + 2 N D` |
| clone_binds | unshared > 40 GiB |
| shared_fits | shared ≤ 40 GiB |
| eval_witness | same construction in `eval()` |

## Decision (probe, not paper)

1. No train-mode `present` candidate with `clone_binds` and `shared_fits` →
   `B3_NO_BIND`. Phase B4 unauthorized.
2. Train `present`, clone binds, shared fits, **and** eval is `absent` →
   eligible **only if** the paper can argue train-mode BN updates are the
   honest app. Flag `POLICY_SAFE_IF_EVAL`.
3. Do not pick EfficientNet over ResNet-50 for architecture tourism if both
   are the same effect class (normalization statistics).

## Non-goals

N-sweeps, EI-cert, two-host, QAT, EMA, second effect class, Jupyter.
