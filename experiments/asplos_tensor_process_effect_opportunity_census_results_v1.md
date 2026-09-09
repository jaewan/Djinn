# Tensor Process effect-opportunity census results v1

**Date:** 2026-08-21 (A40 run 2026-08-22 05:57–05:58 UTC)  
**Gate:** `experiments/asplos_tensor_process_effect_opportunity_census_protocol_v1_2.md`  
**Frame:** `deaafaa`
`experiments/asplos_tensor_process_effect_opportunity_census_frame_freeze_v1.md`  
**Harness:** `experiments/tp/effect_opportunity_census.py`  
**Artifacts:** `artifacts/asplos/tp_effect_census_20260821/`  
**Label:** `LOCAL_LOOPBACK`  
**Not a paper result. Not two-host.**

The frame-freeze commit preceded the draw. The harness was untracked at run
time; treat this as an internally confirmatory execution of `deaafaa`, not a
fully sealed paper experiment. Rerun under a committed harness only if a paper
must cite the table.

Device: NVIDIA A40, idle 1 MiB / 0% at start and end. `flock` on
`host-performance.lock` + `gpu0-a40.lock`.

## Decision

**`KILL_EFFECTS_NOVELTY`**

Compiler-derived writable sets did not produce a material opportunity in the
frozen full-model torchvision transaction frame. That statement is the
investment-gate result. It is not a theorem about every future PyTorch
application, and 13/16 `UNSUPPORTED` must not be reported as “Djinn supports
19% of torchvision” (several refusals measure the frozen uniform mapping).

| Gate | Result |
|---|---|
| N / C | 16 / 4 |
| `k_store / N` | **0 / 16** |
| `k_sched / N` | **0 / 16** (`boundary=NONE` by frame) |
| H-storage | fail |
| H-scheduling eligibility | fail |
| `UNSOUND` | 0 (no `STOP_UNSOUND`) |

Stop the effects-as-novelty program. Do not implement an effect scheduler, do
not go two-host, do not write a compiler-effects headline. Keep Tensor Process
as architecture and AdaBN as a correctness fixture. Return submission effort
to transparent PyTorch GPU-disaggregation salvage.

## Coverage (denominator includes refusals)

| coverage | n |
|---|---:|
| `SAFE` | 3 |
| `UNSUPPORTED` | **13** |
| `INCOMPLETE_CAPTURE` | 0 |
| `UNSOUND` | 0 |

13/16 rows never received a certificate. That is a census result, not a
reason to redraw.

## Storage (SAFE rows only)

| Row | `storage` | D all-buffers | D derived | ratio | witness |
|---|---|---:|---:|---:|---|
| `classification/convnext_base/eval` | `TIE` | 354365856 | 354365856 | 1.000 | absent |
| `video/mc3_18/eval` | `NON_MATERIAL` | 46820320 | 46781760 | 0.999 | absent |
| `video/mc3_18/train` | `TIE` | 46820320 | 46820320 | 1.000 | present (60 BN) |

The only derived shrink is **37.7 KiB** of eval-mode BN buffers on `mc3_18`.
That is not ≤ 50% and has no measured 40 GiB or end-to-end consequence.

## UNSUPPORTED causes (retained)

| Cause | Rows |
|---|---|
| `aten.dropout` / `native_dropout` | alexnet eval/train; both DeepLab eval/train; mvit eval |
| `aten.bernoulli.p` | convnext train; mvit train |
| Faster R-CNN `cell_anchors` mutation during export | both detection eval |
| Faster R-CNN train targets (plain tensor batch, as frozen) | both detection train |

DeepLab `get_model(..., weights=None)` still downloaded ImageNet backbone
checkpoints (torchvision constructor behavior). Not a redraw.

## Hypotheses

- **H-storage:** no `OPPORTUNITY` row. Ordinary full-model `requires_grad`
  makes all-buffers ≈ derived D. Eval BN residue is tens of KiB.
- **H-coverage:** no unsound certificate on SAFE rows. The claimed domain is
  sparse: Dropout/Bernoulli/detection APIs are out. Fail-closed export is
  working; it does not yield a population.
- **H-scheduling:** not eligible (`boundary=NONE` frozen for this catalog).

## Non-goals honored

No replacement draws, no AdaBN head-swap, no codebook hunt, no scheduler, no
network.
