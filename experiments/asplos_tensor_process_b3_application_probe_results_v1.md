# Tensor Process B3 — application probe results v1

**Date:** 2026-08-21 (A40 run 2026-08-22 02:43–02:44 UTC)  
**Protocol:** `experiments/asplos_tensor_process_b3_application_probe_protocol_v1.md`  
**Harness:** `experiments/tp/b3_application_probe.py`  
**Artifact:** `artifacts/asplos/tp_b3_application_probe_20260821/result.json`  
**Label:** `LOCAL_LOOPBACK`  
**Status:** complete. **Not a paper result. Not a capacity campaign. B4 is not authorized.**

Device: NVIDIA A40 (`cuda:0`), idle at start (1 MiB, 0% util), `flock -s`
`host-performance.lock` + exclusive `gpu0-a40.lock`. Seed `20260821`.
`weights=None`. Frozen trunk, new 10-way head, batch 2 × `3×224×224`.
Capsule construction includes production native certification (export +
decompose + certify), not a separate N-sweep.

## Decision

`POLICY_SAFE_IF_EVAL`

Train-mode ResNet-50 and Wide-ResNet-101-2 admit with
`mutation_witness=present`, `clone_binds` at `N = ceil(40 GiB / R)`, and
`shared_fits`. Both eval copies admit with `mutation_witness=absent` and BN
on Text. That is the B2 disqualifier `DEFER_POLICY_SAFE`: if the honest trunk
mode is `eval()`, the residue vanishes.

ResNet-18 remains the ineligible reference (`N=961 > 768`). EfficientNet-B3
and B7 refuse certification (Dropout RNG), train and eval.

Do not start B4 until the user picks (a) train-mode BN updates as the honest
application, and (b) **one** of ResNet-50 or Wide-ResNet-101-2. They are the
same effect class. Do not authorize QAT/EMA from this probe.

## Train-mode unique storage

| Trunk | witness | BUFFER_MUTATION | BN modules | R | D | N for 40 GiB R | shared at N | N > 768 | role |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| resnet18 | present | 60 | 20 | 42.64 MiB | 57.7 KiB | 961 | 150.9 MiB | yes | ineligible reference |
| resnet50 | present | 159 | 53 | 89.67 MiB | 288.0 KiB | 457 | 346.7 MiB | no | eligible *if* train-mode is honest |
| wide_resnet101_2 | present | 312 | 104 | 476.22 MiB | 619.4 KiB | 87 | 581.5 MiB | no | eligible *if* train-mode is honest |
| efficientnet_b3 | — | — | — | — | — | — | — | — | refuse `aten.bernoulli.p` |
| efficientnet_b7 | — | — | — | — | — | — | — | — | refuse `aten.bernoulli.p` |

Mutation names are BatchNorm `running_mean` / `running_var` /
`num_batches_tracked`. Trainable is the replaced head (`fc.weight`,
`fc.bias`). Unique Text tokens = `r_groups` (60 / 159 / 312).

`clone_binds` at `N = ceil(40 GiB / R)` is automatic once R > 0. The
discriminating columns are **N vs the prior harness max 768** and
**shared_fits**. Shared always fits here because D is the BN+head closure,
not the trunk.

Measured R vs the B1 planning table: ResNet-18 45 MB → 42.6 MiB; ResNet-50
102 MB → 89.7 MiB; Wide-ResNet-101-2 504 MB → 476.2 MiB. Directionally the
same; EfficientNet never produced an R.

## Eval-mode (DEFER_POLICY_SAFE)

| Trunk | witness | BUFFER_MUTATION | R | D |
|---|---|---:|---:|---:|
| resnet18 | absent | 0 | 42.67 MiB | 20.0 KiB (head only) |
| resnet50 | absent | 0 | 89.88 MiB | 20.0 KiB |
| wide_resnet101_2 | absent | 0 | 476.74 MiB | 20.0 KiB |
| efficientnet_b3 | refuse | — | — | `seeded raw graph target aten.dropout_.default` |
| efficientnet_b7 | refuse | — | — | same |

Eval still traces Dropout on EfficientNet; the RNG fail-closed rule rejects
the raw graph even when Dropout is disabled. That is a coverage hole for
Dropout trunks, not a size problem.

## Interpretation (not a paper claim)

1. Binding size exists: Wide-ResNet-101-2 at N=87 puts `N·R` over 40 GiB
   while shared Text + two Data copies stay under 0.6 GiB.
2. The mutation is the same class already proven on Tiny/ResNet-18
   (normalization statistics). A second application still needs QAT or
   in-graph EMA and a separate authorization.
3. The paper still has to argue that **train-mode** BN updates on a frozen
   trunk are the honest app (B3.1 personalization / probing). If reviewers
   accept `eval()` on the trunk, there is no residue and nothing to share
   that `requires_grad` would get wrong.
4. Do not treat EfficientNet as a near-miss to patch. Admitting Bernoulli
   would be a trust-surface change, not a probe tweak.

## Non-goals held

No N-sweep, no EI-cert latency, no two-host, no QAT/EMA, no B4 campaign, no
commit in this step.

## Follow-on (not a B3 rewrite)

B3 numbers above are unchanged. The remaining BN path, if the user will defend
live per-session statistics rather than `eval()`, is frozen in
`experiments/asplos_tensor_process_b4_adabn_application_freeze_v1.md`
(Wide-ResNet-101-2 only). That freeze does not authorize B4. A sibling QAT
observer export probe is the other next-step path and is a different effect
class; this result still does not admit QAT or EMA.
