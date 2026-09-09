# Co-tenancy and restore bandwidth under controlled VRAM headroom

**Date:** 2026-09-05 (A40, 44.45 GB, PCIe 4.0 x16)
**Supersedes:** `RESULTS_COTENANCY_20260905.md` and errata E1 / E1a.
**Errata entry:** E1b.

## Why this run exists

Every earlier co-tenancy and restore number was taken without normalising the
CUDA caching allocator between repeats. The allocator retains freed blocks
inside a process, so free VRAM drifted across repeats of the *same*
configuration -- repeat 1 started at 22.3 GiB free, repeat 2 at 14.4 GiB. Rates
measured against a moving amount of free memory are not comparable to each
other, and the 15.2 GiB/s KV baseline that anchored errata E1a was an artifact
of that drift.

`expB_session_density/vram_control.py` now calls `empty_cache()`, then pins free
VRAM to a stated target with a ballast tensor, refusing to run if the target is
unreachable. All three harnesses record `mem_get_info` beside every timed
interval.

## Restore rate against free headroom: flat, then a cliff

K=32 (16.0 GiB of restore destinations), free VRAM pinned per row:

| free VRAM | wall (ms) | issue p50 (ms) | GiB/s |
|---|---|---|---|
| 22.0 | 803.0 | 411.03 | 19.93 |
| 20.0 | 801.9 | 412.42 | 19.95 |
| 18.0 | 804.5 | 412.15 | 19.89 |
| 17.0 | 802.6 | 414.27 | 19.94 |
| 16.0 | -- | -- | restore OOMs |

**There is no memory-pressure degradation band.** Restore holds ~19.9 GiB/s
across a 22 -> 17 GiB sweep and then fails outright when the destinations no
longer fit. The predicted operating envelope does not exist; the earlier
appearance of one was allocator state.

At 16.0 GiB the failure is clean: `HostSwapPool.restore_and_copy` catches the
OOM, records a failure metric, **retains** the host mapping and returns `None`;
`KVSessionManager.restore_kv_from_host` turns that into a raise without clearing
`is_swapped`; and the three call sites reject with `KV_RESTORE_FAILED` rather
than running decode on a missing cache. `tests/test_kv_restore_oom_fails_closed.py`
pins both guards and both were mutation-checked.

## Co-tenancy: +3.5-4.2%, and not for the reason previously claimed

Free VRAM pinned at 20.0 GiB. Three independent trials, three repeats each,
K=32 (16.0 GiB KV) against a 512 MB-chunk weight stream. Aggregate is
`(weight_bytes + KV_bytes) / one common interval`, never a sum of rates taken
over different intervals.

| quantity | mean | min | max |
|---|---|---|---|
| weight stream alone | 21.496 GiB/s | 21.496 | 21.497 |
| KV restore alone | 19.891 GiB/s | 19.807 | 19.995 |
| cotenant aggregate | 21.020 GiB/s | 21.008 | 21.044 |
| **concurrent vs sequential, same bytes** | **1.0395x** | 1.0346 | 1.0423 |
| KV burst slowdown under co-tenancy | 1.205x | 1.202 | 1.211 |

Moving 16.0 GiB of KV and 4.5 GiB of weights takes 975 ms concurrently against
1017 ms sequentially. The spread is 0.008 on an effect of 0.040, so unlike
E1a's +3.3% this is separable from run-to-run noise.

**The mechanism is not spare link capacity.** Cotenant aggregate (21.02) sits
*below* the weight stream alone (21.50): the link is saturated either way. KV
restore alone reaches only 19.89 where a large-chunk stream reaches 21.50, and
co-scheduling the large-chunk stream recovers most of that 7.5% shortfall. At
19.89 GiB/s against a measured 20.4-21.4 GiB/s ceiling, restore has little
headroom left to recover, which bounds how large this effect can ever get.

The weight stream, not the KV burst, absorbs the contention: it retains 0.22x of
its solo rate at K=32 while the KV burst degrades only 1.205x.

## What this supports and what it does not

Supported: co-scheduling weight streaming with KV restore is a small, repeatable
scheduling win (+3.5-4.2%) whose size is bounded by KV restore's 7.5% shortfall
against large-chunk DMA.

Not supported, and withdrawn: "+17-26% aggregate link use"; "complementary, not
destructive"; "KV leaves roughly 6 GiB/s idle"; "~29% host-side gap in restore";
and any restore-versus-headroom operating envelope.

Artifacts: `expB_session_density/results_cotenancy/pinned_k{16,32}.json`,
`trial{1,2,3}.json`; `expB_session_density/vram_control.py`.
