# Host memory: the published comparison is not commensurable — 2.25x is 1.31x

Date 2026-09-06. Evidence: `artifacts/host_rss_decomposition_20260906/`.
Nothing committed. No performance claim follows.

## What was wrong

`NCAP_RESULTS_20260906.md` reports "setup-inclusive peak sampled aggregate host
RSS": Djinn 73.80-87.84 GiB versus FlexGen 37.80-39.10 GiB, a 2.25x ratio. That
row has two defects:

1. It reports a **setup-inclusive peak** for what reads as a steady-state
   resource claim. Djinn's loader mmaps 7 `.bin` shards; the peak occurs during
   registration and is not warm demand. FlexGen allocates its destination first
   and streams tensor-by-tensor, so its peak is its warm value. Comparing the
   two peaks compares loader strategies, not memory demand.
2. It aggregates categories that differ in kind. On this system **CUDA pinned
   host memory is billed to `RssShmem`**, verified directly: a 2 GiB
   `pin_memory()` yields +2.01 GiB shmem and +0.02 GiB anon. A `VmRSS` ratio
   between two arms with different pinning behaviour is not a comparison.

## Measured, both arms, identical fields

OPT-30B fp16 @ `ceea0a90...`, A40, prompt 48, gen 8, batch 1. Djinn at
54.1% resident (33.16 GiB ring, 2 exact slots) sampled inside the worker at
4 Hz; FlexGen `--percent 66 34 100 0 100 0` sampled from its parent at 4 Hz
(1479 samples). Warm = mean of the last third.

| | Djinn | FlexGen | ratio |
|---|---:|---:|---:|
| PEAK VmRSS | 74.14 GiB | 39.30 GiB | 1.89x |
| **WARM VmRSS** | **46.25 GiB** | **35.16 GiB** | **1.32x** |
| pinned (`RssShmem`) | 45.05 GiB | 34.35 GiB | **1.31x** |
| `RssAnon` | 0.86 GiB | 0.51 GiB | 1.69x |
| `RssFile` | 0.34 GiB | 0.30 GiB | 1.13x |

Both arms are ~98% pinned. Anonymous and file-backed demand are under 1 GiB on
both sides. **The published 2.25x is 1.31x when measured commensurably.**

## Residency dependence (Djinn)

Warm host RSS is strongly residency-dependent, so any single figure must state
its operating point:

| ring | resident | streamed | PEAK | WARM |
|---:|---:|---:|---:|---:|
| 8 GiB | 7.3% | 52.4 GiB | 109.71 | 92.10 |
| 20 GiB | 27.7% | 40.9 GiB | 99.41 | 63.15 |
| 34 GiB | 51.2% | 27.6 GiB | 77.14 | 49.25 |
| 34 GiB, 2 exact slots | 54.1% | 25.9 GiB | 74.14 | 46.25 |

## Unattributed pinned memory: present in BOTH arms

| | accounted | measured | unattributed |
|---|---:|---:|---:|
| Djinn | 28.24 GiB (25.94 streamed `host_buffer` + 2.30 slots) | 45.05 | **16.81** |
| FlexGen | 26.97 GiB (22.97 CPU-homed + 4.0 `TorchDisk` relay) | 34.35 | **7.38** |

Ruled out for Djinn's excess, each by direct test rather than inference:
VMU pinned staging (32 MB, logged); `CachingHostAllocator` growth from
pageable->device copies (+0.0 MiB over four 4 GiB copies); `expandable_segments`
VMM mappings billed as shmem (+0.01 GiB for a 6 GiB device allocation);
`HostSwapPool` (logs a 32 GB limit, allocates nothing at init).

Because FlexGen shows the same phenomenon at 7.38 GiB, this is **not** a
Djinn-specific defect. Identifying it needs a pinned-allocation trace on both
arms; it is not explained here.

The one durable normalized difference: **pinned bytes per streamed byte,
Djinn 1.74x versus FlexGen 1.50x.** Both over-pin relative to the volume they
move; Djinn by about 16% more.

## Consequences

* The host-RSS row in `NCAP_RESULTS_20260906.md` should be withdrawn and
  replaced with the decomposition above, on both arms.
* Claims derived from 2.25x are withdrawn, including a session-density
  inversion argued from it. At 1.31x on the per-model term the arithmetic does
  not invert for any plausible session count.
* Pinned memory is page-locked and unswappable, so it is the density-relevant
  quantity, not `VmRSS`. Future host accounting should report
  anon/file/shmem separately by default; the fields come from the same
  `/proc/PID/status` read already parsed.

## Limits

Single run per configuration; no replicate pairs. Djinn sampled in-process,
FlexGen from its parent (its copy workers are threads, sharing the address
space, so the parent's counters cover them; this was reasoned from
`pytorch_backend.py`, not separately verified). One model, one GPU, batch 1.
No latency claim: the FlexGen run here reported 8.783 s total against the
campaign's 8.689-8.698 s, and is not a repetition of that campaign.
