# Sharing SAM’s model-owned positional encodings on the A40

**Keeping the model’s 84 MiB of positional grids out of every private SAM continuation cut median two-annotator workflow time by 59% with resident state and 65% with CPU offload.** At a 900 MiB allocator cap, the optimized resident Djinn worker completed both users’ workflows in both fresh runs. The original Djinn worker failed both. The same immutable backing also helps native SAM, which remains the faster recovery implementation on these inputs.

| Placement | Recovery worker | Whole workflow, median s | Alice’s correction, median ms | Peak live GPU allocation, MiB |
|---|---|---:|---:|---:|
| Resident | Original Djinn | 4.291 | 562.8 | 1,027 |
| Resident | Djinn with model references | 1.760 | 220.0 | 711 |
| Resident | Original native | 0.604 | 27.6 | 839 |
| Resident | Native with shared grids | 0.607 | 27.1 | 671 |
| CPU offload | Original Djinn | 5.877 | 1,024.2 | 1,074 |
| CPU offload | Djinn with model references | 2.039 | 255.7 | 735 |
| CPU offload | Original native | 0.559 | 27.5 | 825 |
| CPU offload | Native with shared grids | 0.574 | 25.6 | 657 |

The timing baseline above was rerun in the same campaign. All four matched worker blocks favored the optimized Djinn workflow in each placement. The peak counts the shared model and both sessions. Native saves about 168 MiB of live allocation while its end-to-end timing changes little. [Full measured results](summary.json) · [Process samples](campaign)

![Complete workflow time and peak GPU allocation by worker and placement](comparison.png)

## Where the gain comes from

A control used the shared grids in the image encoder but continued to serialize them in each Djinn continuation. Its measured workflow medians were 4.00 s resident and 4.62 s offloaded, compared with 1.76 s and 2.04 s with scoped references. The inline control had one process per placement and is descriptive. In the separate instrumented correction, omitting 84 MiB from each of four copy stages removes **336 MiB of counted host/device traffic**. The resident correction fell from 497.5 to 161.5 MiB and the offloaded correction from 521.3 to 185.3 MiB. The stage counts include restore, rebuild and publication. Private state still crosses those stages. [Transfer breakdown](summary.json) · [Inline control, resident](campaign/resident-roomy-djinn-inline-1.json.gz) · [Inline control, offloaded](campaign/offloaded-roomy-djinn-inline-1.json.gz)

## Which workloads fit?

Each count pools the two placements. Their completion counts agreed at every tested cap. Dashes indicate untested configurations.

| A40 allocator limit | Original Djinn | Djinn with model references | Original native | Native with shared grids |
|---|---:|---:|---:|---:|
| 800 MiB | 0/4 | 0/4 | 0/4 | 0/4 |
| 900 MiB | 0/4 | **4/4** | 0/4 | **4/4** |
| 1,000 MiB | 0/2 | **2/2** | — | **2/2** |
| 1,536 MiB | 2/2 | 2/2 | — | 2/2 |

At 900 MiB the original Djinn worker failed to open Bob’s session and later failed Alice’s track. The optimized worker completed every offer, including Alice’s fresh correction, with both sessions still open during tracking. At 800 MiB the optimized resident workers could open both sessions but could not finish tracking within the cap. These observations establish admission on this allocator, model and schedule. They do not establish a deployment frequency or an intrinsic advantage over informed native code. [Matched 900 MiB Djinn receipts](campaign/resident-900-djinn-shared-1.json.gz) · [Matched original Djinn receipts](campaign/resident-900-djinn-baseline-1.json.gz)

## What is shared

The pinned SAM 2.1 image encoder maps both videos to a common input size. Its sine position encoder already caches model-specific spatial grids. On a cache hit it calls `repeat` to produce batch-sized tensors. With batch size one this still makes a copy. The image feature cache retains three FP32 grids of 64, 16 and 4 MiB for the latest frame. Their values depend on the model and spatial coordinates. Each annotator’s pixels, image-derived feature pyramid, clicks, previous logits, masks, revisions and replay receipts remain private. [Pinned position encoder](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/sam2/modeling/position_encoding.py) · [Model-owned grid implementation](../model_positions.py)

The opt-in worker uses a contiguous view of each warmed grid in the pinned single-image FP32 inference path. Batch counts other than one, other dtypes or devices, unseen shapes and gradient-enabled calls take the upstream path. Native recovery directly uses the shared tensors. Djinn also encodes the exact registered tensor object as a scoped reference in its continuation. Restore verifies the table scope and resolves the reference locally. A private tensor with identical values takes the ordinary snapshot path. Each table belongs to one live predictor. Moving a referenced continuation to a different model instance or recovering it after process loss would require another protocol. The pinned application reads these shared tensors. The code provides no general immutability guarantee for arbitrary PyTorch programs. [Djinn adapter](../djinn_worker.py) · [Reference isolation test](test_model_position_refs.py)

The A40 identity check compares each grid bit for bit with the upstream output, verifies that the two private clips refer to the same three grid objects, checks that private image and pyramid storage is disjoint between clients and from the model grids, and hashes every grid again after both clients edit and track. [Identity check](identity_check.py) · [Identity receipt](identity.json)

## Comparison and scope

The primary timing uses the full Djinn registered transition, persistent continuation store, session holds, epoch checks, atomic state-and-reply publication and TCP recovery adapter. Native has its own recovery worker on the same loopback transport. Both users open and edit, Bob tracks, Alice replays her first edit, corrects, and tracks, Bob replays his track, and both close. The client checks every delivered mask against the same-placement isolated upstream oracle. A separate fault qualification checks exact logit hashes, rollback after staging failures, lost replies, retries, revocation and reply-budget refusal. [Unmodified isolated oracle](../oracle.py) · [Qualification and receipts](qualification)

Each of four matched unconstrained configurations ran in four fresh processes per placement. Starting order rotated across blocks. Each process ran one warmup and two measured episodes. The inline control ran in one fresh process per placement with the same warmup and two measured episodes. Reported user latencies run from sending a request to receiving its decoded response. The workflow clock also charges client verification. GPU memory is the maximum live PyTorch allocation across measured requests, including the shared model. Model initialization and first-use warmup are outside the timing window. Pairing repeats the same two source clips and constructed request order. It does not estimate how often independent annotators would contend in a service. [Order, source hashes and device](campaign/manifest.json) · [Measurement harness](measure.py)

The 800 and 900 MiB admission tests use two cold workers per configuration and placement. Additional 1,000 and 1,536 MiB controls use one for each of baseline Djinn, optimized Djinn and optimized native. Each request sees an enforced PyTorch allocator ceiling. The card itself had spare memory. A failed model operation is retained with the allocator OOM counter, subsequent missing prerequisites stay in the denominator, and all live sessions still receive a close. An episode only counts when all eleven obligations succeed. The comparison isolates grid sharing with the ordinary retain-cache policy. The earlier native study also evaluated queueing and idle discard on a different offer sequence. [Capacity controls](capacity) · [Prior native policy comparison](../reclaim_study/REPORT.md)

## Reproduction

From the SAM experiment directory on this handoff, use new output directories on an idle A40. The runners use the existing GPU and host locks and qualified upstream oracles. The same copy-stage comparison can be recomputed from the raw events by selecting the committed lost-reply correction and summing its reported CPU↔CUDA transfer stages. These are instrumented byte counts.

```bash
study=position_study
out=$(mktemp -d)
bash "$study/qualify.sh" "$out/qualification/shared" shared
bash "$study/qualify.sh" "$out/qualification/baseline" baseline
python -B "$study/measure.py" "$out/campaign" --qualification "$out/qualification/shared"
python -B "$study/capacity_controls.py" "$out/capacity"
python -B "$study/identity_check.py" "$out/identity.json"
python -B "$study/analyze.py" "$out/campaign" "$out/qualification" "$out/capacity" > "$out/summary.json"
../../../.venv-a40-py311/bin/python -B "$study/figure.py" "$out/summary.json" "$out/comparison.png"
```
