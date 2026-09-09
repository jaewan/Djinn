# Tensor Process B4 — AdaBN campaign results v1

**Date:** 2026-08-21 (A40 run 2026-08-22 04:43–04:48 UTC)  
**Protocol:** `experiments/asplos_tensor_process_b4_adabn_campaign_protocol_v1.md`  
**Design:** `experiments/asplos_tensor_process_last_stretch_design_v1.md`  
**App freeze:** `experiments/asplos_tensor_process_b4_adabn_application_freeze_v1.md`  
**Harness:** `experiments/tp/b4_adabn_campaign.py`  
**Artifacts:** `artifacts/asplos/tp_b4_adabn_20260821/`  
**Label:** `LOCAL_LOOPBACK`  
**User authorized AdaBN as the product.** Not two-host. A1 live R check stayed on.
Not a paper submit.

Device: NVIDIA A40, idle at start and end (1 MiB, 0% util), `flock` on
`host-performance.lock` + `gpu0-a40.lock`. Trunk: Wide-ResNet-101-2,
`weights=None`, seed `20260821`, `train()`, frozen parameters except 10-way
`fc`, batch 2 × `3×224×224`.

## Decisions

| Phase | Decision |
|---|---|
| 0 isolation N=2 | `PORTABILITY_TIE` |
| 1 capacity | `BIND` at N=87 |

No B5 stop fired. Two-host is still a separate protocol.

## Phase 0 — named byte gap

Four interleaved train-mode steps, disjoint mean-shifted streams
(`+2.5` / `−2.5`). Isolated native B consumed only B’s stream.

| Arm | BN tokens A vs B | Bytes vs isolated B | `bn1.num_batches_tracked` live / isolated | max abs |
|---|---|---|---|---:|
| Djinn | distinct | **match** (0 differing of 312) | 4 / 4 | 0 |
| EI-cert | distinct | **match** (0 / 312) | 4 / 4 | 0 |
| EI-trainable | **identical** | **differ** (312 / 312) | **8 / 4** | 9.15 |

Witness `bn1.running_mean[0]`: Djinn/EI-cert/isolated B = `0.067136`;
EI-trainable live = `0.005703`. Unique Text tokens: Djinn/EI-cert 312;
EI-trainable 624 (BN sits on Text). Certificate R = 476.22 MiB, D = 619.4 KiB.

EI-cert matches Djinn. That is portability, not a Djinn win. EI-trainable
mixes all 312 BN names. The gap is application-level: session B’s
`num_batches_tracked` is no longer the count of B’s forwards.

## Phase 1 — capacity

Grid `{1,8,16,32,48,64,80,87,96,112}`. Djinn, EI-cert, and EI-trainable
completed the grid with **312 unique Text tokens** (624 for EI-trainable)
invariant in N. Clone unique tokens scaled as `N × 312`.

At **N=87** (first N with `N·R + 2N·D > 40 GiB`):

| Arm | Unique Text tokens | Physical state | CUDA allocated | Status |
|---|---:|---:|---:|---|
| Djinn | 312 | 581.5 MiB | 1.57 GiB | admitted |
| EI-cert | 312 | 581.5 MiB | 2.51 GiB | admitted |
| EI-trainable | 624 | 490.3 MiB | 2.41 GiB | admitted, **unsafe** |
| Clone | OOM while adopting session 86 | 39.63 GiB at 85 sessions | 43.65 GiB / 44.45 GiB GPU | **cannot admit 87** |

Clone last complete N=80: unique 37.30 GiB, allocated 40.81 GiB. Allocator tax
hit the A40 during the step from 80 to 87, which is also the first accounting
N over 40 GiB unique storage. Shared Djinn at N=112 is still 611.7 MiB unique,
1.60 GiB allocated.

Text tokens at N=8 clone = 2496 = 8×312. Shared arms stay at 312. That is the
slope ResNet-18 had without a GPU bind.

## Claim rank (do not invert)

1. Export still does not name these writes; decomposed graph does (312
   `BUFFER_MUTATION`, `mutation_witness=present`).
2. Certificate is sufficient: EI-cert byte-matches isolated native and shares
   Text (`PORTABILITY_TIE`).
3. `requires_grad` is not: EI-trainable shares BN and corrupts all 312 names.
4. Derivation licenses the shared curve. Caching the certificate does too.
   Hand-written D does not.
5. On this AdaBN WRN, clone binds the GPU at N=87; share does not.

## Disclosures

- Application is AdaBN (live per-session BN), not `eval()` serving.
- Single effect class. C0 MinMax remains coverage, not a second B4.
- LOCAL_LOOPBACK. A1 full-Text snapshot stayed on; no skip-A1 latency
  ablation was run.
- EI-trainable is cheaper than Djinn (BN folded into Text) and wrong.
- Two-host not run.

## Non-goals held

No EI TCP latency, SLOC, QAT/PT2E, EfficientNet, Tiny/ResNet-18 clones,
ack-loss, manuscript submit.
