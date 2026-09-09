# GQA geometry + concurrent arrivals — A40, 2026-09-05

> **CORRECTED — see `../ERRATA_20260905.md` E3, E4.** The sustainable-density
> table is a conditional model, not measured serving capacity. Bandwidth
> figures are GiB/s. Original text preserved.


Same production objects as the density sweep (`HostSwapPool`, real pinned host
memory, real D2H/H2D). One A40, 44.45 GB, host pool 96 GB (density) / 64 GB
(concurrency), `DJINN_MAX_SWAPPED_SESSIONS=100000` so memory binds, not the cap.

## 1. Does the density advantage survive GQA?

Modern 7B models use grouped-query attention, shrinking KV 4× versus the
MHA llama-2 geometry the earlier sweep used.

| geometry | KV/session | af | djinn | pinned | ratio |
|---|---|---|---|---|---|
| MHA (llama-2-7b, seq 1024) | 512 MB | 0.10 | 214 | 60 | 3.57× |
| MHA (llama-2-7b, seq 1024) | 512 MB | 0.20 | 241 | 60 | 4.02× |
| **GQA (mistral-7b, seq 2048)** | **256 MB** | 0.10 | **427** | **117** | **3.65×** |
| **GQA (mistral-7b, seq 2048)** | **256 MB** | 0.20 | **481** | **117** | **4.11×** |

**The ratio survives; the motivation weakens.** Both arms scale as 1/KV, so the
ratio is geometry-independent — it is set by `host_pool / (GPU_free · (1−af))`,
not by the model. Predicted 480 at af 0.2; measured 481.

But the absolute baseline nearly doubles: a plain resident engine already holds
**117 sessions** on one A40 with GQA, against 60 with MHA. The swap mechanism
still multiplies density by ~4×, yet the number of deployments that *need* it
falls, because more of them now fit natively. That is a motivation problem, not
a mechanism problem, and it gets worse with every KV-shrinking advance
(GQA → MLA → quantized KV).

## 2. What happens when K agents return at once

The density harness rotates one session at a time, so it never queues. Real
agents return concurrently. Two serialization points are visible in the source:
`restore_and_copy` holds one global `threading.Lock` for the whole issue path
(`host_swap_pool_v2.py:452`), and every restore is issued on **one shared**
`self.restore_stream`, so concurrent H2D is stream-ordered rather than parallel.

K threads released simultaneously from a barrier; wall time measured to real GPU
completion (`cuda.synchronize` after all K); median of 3 repeats.

**MHA, 512 MB/session**

| K | wall (ms) | per restore (ms) | issue P50 (ms) | aggregate GB/s |
|---|---|---|---|---|
| 1 | 27.8 | 27.8 | 27.2 | 18.0 |
| 4 | 103.2 | 25.8 | 65.1 | 19.4 |
| 8 | 201.0 | 25.1 | 112.7 | 19.9 |
| 16 | 409.3 | 25.6 | 213.9 | 19.5 |
| **32** | **798.7** | 25.0 | **409.4** | 20.0 |

**GQA, 256 MB/session**

| K | wall (ms) | per restore (ms) | issue P50 (ms) | aggregate GB/s |
|---|---|---|---|---|
| 1 | 16.7 | 16.7 | 16.1 | 14.9 |
| 4 | 56.4 | 14.1 | 36.1 | 17.7 |
| 16 | 211.6 | 13.2 | 113.7 | 18.9 |
| **32** | **421.9** | 13.2 | **216.1** | 19.0 |

Wall time is **exactly linear in K**; per-restore cost is flat; aggregate
bandwidth is flat at **19–20 GB/s** from K=4 onward.

Read carefully, this is half good news. The serialization wastes no bandwidth —
20 GB/s is at the practical ceiling of one PCIe 4.0 x16 link, so extra streams
could not help. What it costs is **fairness**: with 32 simultaneous returns the
median agent waits 409 ms (MHA) just to be issued, sixteen times the 25 ms the
restore itself takes. There is no admission control or prioritization on that path.

## 3. The consequence: density is bandwidth-bound, not memory-bound

Steady state, duty cycle `af`, tool-call duration `T`: each session needs one
restore per cycle, so demand = `N(1−af)/T` restores/s, and serialized capacity is
`1/restore_ms`.

| geometry | capacity | T=0.5 s | T=2 s | T=5 s | **memory ceiling** |
|---|---|---|---|---|---|
| MHA 512 MB | 40 /s | N ≤ 25 | **N ≤ 100** | N ≤ 250 | 241 |
| GQA 256 MB | 80 /s | N ≤ 50 | **N ≤ 200** | N ≤ 500 | 481 |

At a realistic 2 s tool call the sustainable density is **~2.4× lower than the
memory ceiling** — 100 rather than 241, 200 rather than 481. At 0.5 s tool calls
it is an order of magnitude lower. Only at ≥5 s tool calls does memory become
the binding resource again.

**So the headline number this experiment was built to produce is the wrong
number.** "How many sessions fit" is not the claim to make; "how many sessions
can be *served*" is, and it is set by restore bandwidth over one PCIe link.

## 4. Bearing on reviving the paper

- The density claim is real but must be **restated as a bandwidth claim** with a
  duty-cycle-and-tool-call envelope. Stated as a memory claim it is ~2.4×
  optimistic at realistic tool-call durations.
- GQA does not erode the ratio but does erode the motivation: the resident
  baseline now reaches 117 sessions unaided on one A40.
- The single-lock, single-stream restore path is the first thing a reviewer who
  understands serving will ask about. Better to price it (as here) than be asked.

## 5. Still not established

No model executes — real buffers, real geometry, real DMA, but no prefill or
decode, so none of this is tokens/s. The concurrency test measures a burst from
a barrier, not a steady arrival process with queueing discipline. Single node,
single GPU, single link. n = 3 repeats for concurrency, n = 1 per density point.
No Clockwork/AlpaServe/LRU baseline.

## Artifacts
`results_gqa/expB_mistral-7b_*_gqa_s2048_af{0.1,0.2}.json|csv`
`results_concurrent/concurrent_{mha_s1024,gqa_s2048}.json`
`concurrent_restore_harness.py` (new)
