# Tensor Process effect-opportunity census frame-freeze v1

**Date:** 2026-08-21  
**Gate:** `experiments/asplos_tensor_process_effect_opportunity_census_protocol_v1_2.md`  
**Status:** **frame-freeze.** Catalog and entry-to-transaction mapping are
named here. **Do not inspect write sets before this file is committed.**  
**Not a paper result. Not two-host. Not a scheduler implementation.**  
**Label:** `LOCAL_LOOPBACK`

This commit is the missing v1.2 frame. After it lands, every row below is
drawn mechanically. No replacement. Export failure is the row outcome.

## Catalog

| Field | Value |
|---|---|
| Source | `torchvision.models.list_models` in this A40 venv |
| Revision | `torchvision==0.23.0+cu128` (import `torchvision.__version__`) |
| Pin | `weights=None`; seed `20260821`; `cuda:0` under `flock` |
| Replacement | **none** |

## Source-defined classes (C = 4)

Taken from torchvision’s own packages, not from Djinn mutation taxonomy.

| Class | How the ordered list is obtained |
|---|---|
| `classification` | `list_models()` names that are **not** in the segmentation, detection, video, optical_flow, or quantization packages, retaining `list_models()` order |
| `segmentation` | `list_models(module=torchvision.models.segmentation)` |
| `detection` | `list_models(module=torchvision.models.detection)` |
| `video` | `list_models(module=torchvision.models.video)` |

Draw: the **first 2** names of each class list. Eight catalog entries.

Verified order at freeze time (names only; no export, no D bytes):

| Class | #0 | #1 |
|---|---|---|
| classification | `alexnet` | `convnext_base` |
| segmentation | `deeplabv3_mobilenet_v3_large` | `deeplabv3_resnet101` |
| detection | `fasterrcnn_mobilenet_v3_large_320_fpn` | `fasterrcnn_mobilenet_v3_large_fpn` |
| video | `mc3_18` | `mvit_v1_b` |

## Entry → transaction mapping

Each catalog name yields **two** rows, in this order: `eval`, then `train`.
Mode is not chosen by looking at buffers. torchvision documents both
inference and training; the expansion is exhaustive for the drawn names.

**N = 16.** Class span **C = 4**.

Transaction (identical contract for every row; this is the capsule region):

| Field | Frozen value |
|---|---|
| Boundary name | `forward_ce_sgd_1` |
| Python region | `module(*inputs)` then `FunctionalCrossEntropy` then `FunctionalSGD(0.01)` |
| Forward | yes |
| Loss | yes (`FunctionalCrossEntropy`) |
| Backward / optimizer | yes (`FunctionalSGD`, one step, all `requires_grad` parameters as constructed) |
| Hooks added by us | no |
| RNG / generator | module default; no extra generators |
| Steps | 1 |
| Construction | `torchvision.models.get_model(name, weights=None)` |
| `requires_grad` | constructor default (do **not** freeze a backbone; do **not** replace the head) |
| Module mode | `eval()` or `train()` per row |
| State ownership | one shared replica; torchvision does not define per-session adapters |
| `boundary` | **`NONE`** for every row (frozen here, not after seeing writes) |
| Unbuildable / export fail | `coverage=UNSUPPORTED`; do not redraw |

`boundary=NONE` implies `SCHED_ELIGIBLE` is false for this frame. That is
intentional: this catalog is not a concurrent adaptive product. H-scheduling
eligibility will fail; H-storage and H-coverage are still scored.

## Inputs and targets (deterministic)

Batch size 2. Targets are class index tensor `[2, 7]` on device unless noted.

| Class / name | `example_inputs` | Target |
|---|---|---|
| classification / any | `(randn(2,3,224,224),)` | `[2, 7]` |
| segmentation / any | `(randn(2,3,224,224),)` | `[2, 7]` (capsule CE; dict outputs → UNSUPPORTED) |
| detection / any | `(randn(2,3,224,224),)` as a plain tensor batch | `[2, 7]` (list-image APIs → UNSUPPORTED) |
| video / `mc3_18` | `(randn(2,3,16,112,112),)` | `[2, 7]` |
| video / `mvit_v1_b` | `(randn(2,3,16,224,224),)` | `[2, 7]` |

Video spatial sizes come from the published Weights metadata in torchvision
0.23 (`crop_size` 112 vs 224, `clip_len=16`), not from a trial run.

## Row IDs (draw order)

1. `classification/alexnet/eval`
2. `classification/alexnet/train`
3. `classification/convnext_base/eval`
4. `classification/convnext_base/train`
5. `segmentation/deeplabv3_mobilenet_v3_large/eval`
6. `segmentation/deeplabv3_mobilenet_v3_large/train`
7. `segmentation/deeplabv3_resnet101/eval`
8. `segmentation/deeplabv3_resnet101/train`
9. `detection/fasterrcnn_mobilenet_v3_large_320_fpn/eval`
10. `detection/fasterrcnn_mobilenet_v3_large_320_fpn/train`
11. `detection/fasterrcnn_mobilenet_v3_large_fpn/eval`
12. `detection/fasterrcnn_mobilenet_v3_large_fpn/train`
13. `video/mc3_18/eval`
14. `video/mc3_18/train`
15. `video/mvit_v1_b/eval`
16. `video/mvit_v1_b/train`

## What the census will record (after this commit)

v1.2 orthogonal labels, unique D vs all-buffers, native-vs-certificate
mutation (UNSOUND → `STOP_UNSOUND`), production peaks including live Text
verification when deploy succeeds. No e2e 20-trial latency unless
`D_derived ≤ 0.50 * D_all_buffers` (timing is only a systems-consequence
path when the byte clause already holds).

## Non-goals

Choosing a codebook, AdaBN head-swap, freezing the trunk, two-host,
scheduler code, paper headline, rerunning EI-all-buffers.
