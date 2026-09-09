# §3.1 + §3.4 landed, and the first co-tenancy measurement

> **SUPERSEDED — see `RESULTS_COTENANCY_CONTROLLED_20260905.md` and
> `ERRATA_20260905.md` E1/E1a/E1b.** Every bandwidth figure below is
> withdrawn, for two independent reasons: weight bandwidth was averaged over
> the uncontended warm-up plus the burst while the KV rate covered the burst
> alone and the two rates were then summed; and the CUDA caching allocator was
> not normalised between repeats, so free VRAM drifted (22.3 GiB on one repeat,
> 14.4 on the next) and the resulting rates are not comparable. Re-measured on
> one interval with free VRAM pinned, co-tenancy completes the same bytes
> **3.5-4.2% faster than sequential** -- not because the link has spare
> capacity (it is saturated by either tenant alone) but because KV restore
> alone reaches 19.89 GiB/s where a large-chunk stream reaches 21.50, and
> co-scheduling recovers most of that shortfall. Figures are GiB/s, not GB/s.


Date 2026-09-05. A40 44.45 GB, `.venv-a40-py311` (torch 2.8.0+cu128).

## Part 1 — budget honesty (§3.1) and cap derivation (§3.4)

**Changed** (3 files, production runtime):

| file | before | after |
|---|---|---|
| `server/resilient_model_handler.py:72` | `max_vram_gb=80.0` hardcoded ("# Adjust based on GPU type") | derived from `torch.cuda.get_device_properties().total_memory` |
| `server/resilient_model_handler.py` | ring window = `ring_buffer_capacity_gb` verbatim | derived from the VMU Text budget; an explicit oversize request is clamped with a warning naming all three numbers |
| `config.py:153` | `ring_buffer_capacity_gb = 48.0` | `0.0` = derive (a fixed default cannot be right across cards) |
| `server/host_swap_pool_v2.py:37` | `MAX_SWAPPED_SESSIONS = 100` used as the default | now a **floor**; default derived as `pool_gb*1024 / 16 MB` so the pool's **byte** budget binds |

Verified on the A40:

```
device=44.45 GB   text_budget=20.73 GB
ring engaged  -> max_vram_gb 44.45 (was 80.0), ring 20.73 GB (was 48.0)
GENIE_VMU_RING_BUFFER_GB=48 -> clamped to 20.73 with a warning
HostSwapPool(32 GB)  -> max_swapped_sessions 2048   (floor 100)
HostSwapPool(96 GB)  -> max_swapped_sessions 6144
```

This matters beyond tidiness: the ring was previously configured to stream into
**1.8× the physical card** and a window **2.3× its own Text budget**, so
`GENIE_VMU_RING_BUFFER=true` was not survivable on a 48 GB card. And the density
sweep's `N = 100/(1-active_fraction)` artefact — measuring the constant rather
than the mechanism — can no longer happen by default.

**Regression gates, all green**
1. `asplos_m0_real_worker.py`: exit 0, `argmax_last_match` true, top-5 identical,
   `max_abs_err 0.057259` — bit-for-bit the same as before the change.
2. swap/host_pool/restore/park/session/ring selection: **117 passed**.
3. Full suite: 1844 passed / 26 failed vs a 1846 / 24 baseline. The two extra are
   `test_tensor_process_vertical_slice.py::{test_plant_11_crash_cuts,
   test_steady_admit_uses_pinned_lineage_fence}`. Both pass in isolation and the
   whole file passes 15/15; the failing *set within that file* shifts run to run
   (baseline plant_14+16, now plant_11+14+16+steady_admit). The file references
   none of `HostSwapPool`, `ring_buffer`, `resilient_model_handler` or
   `max_swapped`, and `enable_ring_buffer` is still `False` by default, so the
   changed code is unreachable from it. Order-dependent flakiness, not regression.

## Part 2 — co-tenancy: Text streaming vs Data parking on one card

Never measured before: exp2 streamed weights with no parking, expB parked KV
with weights resident. Three arms, same card, median of 3.
`text_only`/`cotenant` drive a standing large pinned H2D load as a stand-in for
ring weight streaming — faithful in traffic shape (big contiguous transfers on a
private stream), **not** the `WeightRingBuffer` itself. The KV side is the real
production `HostSwapPool`.

**K = 16 concurrent restores, 512 MB KV/session**

| arm | KV burst wall | KV issue P50 | weight BW |
|---|---|---|---|
| data_only | 404.5 ms | 215.4 ms | — |
| text_only | — | — | 21.36 GB/s |
| cotenant | 512.8 ms (**1.27×**) | 254.1 ms | 11.35 GB/s (**0.53×**) |

**K = 32**

| arm | KV burst wall | KV issue P50 | weight BW |
|---|---|---|---|
| data_only | 802.5 ms | 413.8 ms | — |
| text_only | — | — | 21.29 GB/s |
| cotenant | 983.3 ms (**1.23×**) | 490.1 ms | 8.72 GB/s (**0.41×**) |

### The result contradicts the prediction

I predicted destructive contention on a saturated link. **Aggregate link
utilisation goes up, not down.**

```
K=16   data_only  KV 19.78 + weight  0.00 = 19.78 GB/s
       text_only  KV  0.00 + weight 21.36 = 21.36 GB/s
       cotenant   KV 15.60 + weight 11.35 = 26.95 GB/s   (1.26x the better single tenant)
K=32   cotenant   KV 16.27 + weight  8.72 = 24.99 GB/s   (1.17x)
```

The A40's PCIe 4.0 x16 link is ~25–28 GB/s practical (31.5 theoretical).
**Neither mechanism alone saturates it** — each tops out near 20–21 GB/s. Run
together they reach 25–27 GB/s. So Text streaming and Data parking are
*complementary at the link level*: co-tenancy is a better use of the interconnect
than either workload alone. That is a positive result for the paper's
combined-claim story, and it is the opposite of what I expected.

### But the split is unfair, and that is the actionable part

Degradation is very asymmetric:

| tenant | K=16 | K=32 |
|---|---|---|
| KV restores | 0.79× rate | 0.82× |
| weight streaming | **0.53×** | **0.41×** |

The KV path — many small transfers issued under a global lock — crowds out the
weight path's large contiguous copies, taking roughly 60–65% of the combined
link. Nothing arbitrates this. It is the same conclusion the concurrent-restore
experiment reached from the other side: **the mechanisms are sound; what is
missing is a scheduler.** A QoS split across the two tenants would let the
operator choose the trade instead of having the transfer shape decide it.

## What this does not establish

The Text side is a traffic-shape proxy, not `WeightRingBuffer` driving a real
model; a real ring adds prefetch scheduling and layer-order dependencies that
could change the split. No model executes in either arm. Single card, single
link, one KV geometry (MHA 512 MB), median of 3. The §3.2/§3.3 work (ring Text
budget and host accounting actually routed through one arbiter) is not done, so
this measures contention between two *unarbitrated* tenants — which is the
current production behaviour, and the point.

## Artifacts
`expB_session_density/cotenancy_harness.py`,
`expB_session_density/results_cotenancy/cotenancy_mha_s1024_k{16,32}.json`
