# Actual70B host-backing trade-off on the A40 host — 2026-09-13

> **Historical interpretation notice — 2026-09-13 expert review.** Preserve the
> recorded measurements and refusals below. The current
> [implementation plan, §§2 and 5](../../../DJINN_IMPLEMENTATION_AND_BENEFIT_PLAN_20260912.md)
> supersedes this note's broader interpretations: the headings/claims that bounded
> staging cannot be made fast, does not parallelise, or cannot match pinned backing
> are not established by these microbenchmarks. Neither policy reached a measured
> 70B forward. Assumptions below that retained source mappings are clean and freely
> reclaimable are also not a current backing/physical-residency qualification.
> The newer Tiny observation found anonymous CPU sources; it does not determine
> the earlier 70B sources. A prospective common host contract, actual provenance
> and a qualified execution trace must govern further design decisions. No new
> resource limit or performance conclusion is selected by this notice.

Two labelled resource diagnostics, same model, same ring, same machine, one per
host-backing policy. Neither reached generation. **Actual70B correctness remains
unestablished.** What they do establish is the shape of the trade-off, measured
rather than argued, and it is a result about the architecture rather than about
a threshold.

Evidence: `artifacts/djinn70b_readiness_20260913/actual70b_{bounded,pinned}_v1{,_guard}/`.

## The two policies, measured

Llama-2-70b-hf, 34 GiB ring, 2 exact slots, streamed payload 97.71 GiB.

| | `pinned` (fast path) | `bounded` (capacity fallback) |
|---|---:|---:|
| Host memory the policy commits | **97.71 GiB** | **3.19 GiB** staging |
| Peak committed actually observed | 35.87 GiB (still climbing) | 5.31 GiB (settled) |
| Peak RSS | 120.90 GiB | 120.61 GiB |
| Min host available | 83.71 GiB | 116.01 GiB |
| Per-pass weight delivery | DMA only, overlapped | host copy **then** DMA |
| **Estimated** cost per forward | ~4.2 s | ~15–21 s |
| Refused by | owned swap > 256 MiB at 938.8 s | owned/system swap > 256 MiB at 869.5 s |

**Those per-pass figures are estimates, not measurements.** Neither 70B arm
reached generation, so no forward pass was ever timed. They are the streamed
payload divided by a bandwidth: 97.71 GiB over an *assumed* 25 GB/s of effective
PCIe (never measured on this link), and over the 5.0–6.9 GB/s spanned by the
microbenchmarked host copy.

An earlier revision quoted 9.5 GB/s and "**measured** cost per forward ~11.0 s".
Both were wrong. That first microbenchmark allocated its source with
`torch.empty`, so untouched anonymous pages were served from the shared zero
page and the copy looked faster than it is; re-measured against pre-faulted
buffers it is 6.3–6.4 GB/s, and 5.0–6.9 GB/s across the thread sweep. The
corrected estimate is therefore *worse*, not better. What is solid is only the
ordering: the copy is several times slower than the transfer it feeds.

## Why `bounded` cannot be made fast

The staging copy is pageable→pinned host memory. Measured on this machine for a
1.59 GiB Llama-2-70B layer:

```
threads  1: 5.0 GB/s     threads  8: 6.9 GB/s
threads  4: 4.9 GB/s     threads 16: 6.7 GB/s     threads 32: 6.2 GB/s
```

It does not parallelise, and it tops out around **7 GB/s against ~25 GB/s of
PCIe**. Making the staging asynchronous would remove the serialisation — today
the copy runs on the forward thread inside the block pre-hook, before the block
computes.

**Asynchronous staging was deferred, and the measurements do not prove it
useless.** They show the copy is slower than the transfer, so a perfectly
overlapped pipeline would become copy-bound rather than transfer-bound. They do
**not** establish what end-to-end latency would result: compute per block is
unmeasured, the copy could be parallelised differently or issued from several
threads, and no overlapped implementation was built or timed. The honest claim
is that overlap cannot make `bounded` as fast as `pinned`, not that it cannot
improve `bounded`. `bounded` is a
memory-capacity fallback for hosts that cannot pin the payload. It is not a
performance path, and the earlier wording — "one host copy per block, charged to
the prefetch" — understated that.

## Why `pinned` did not finish here

Pinned memory is unswappable. As packing accumulated it, the pool available to
everything else shrank and the kernel pushed cold anonymous pages out:

| pinned (committed) | our swap |
|---:|---:|
| 1.1 GiB | 0 |
| 1.0 GiB | 85 MiB |
| 35.0 GiB | 141 MiB |
| 35.9 GiB | **406 MiB** |

Across the pinning phase that is roughly 10 MiB of swap per GiB pinned, which
extrapolates to ~1 GiB at the full 97.71 GiB — modest on a 125 GiB host. But the
final sample jumped 141 → 406 MiB in about three seconds as available memory
fell, so the relationship is **accelerating, not linear**, and the linear
extrapolation should not be trusted.

Host availability never fell below 83.71 GiB, so the machine was never in
danger. The run was stopped by the swap budget, not by the host.

Releasing each block's source mapping after packing would *not* fix this. Those
pages are clean and the kernel can already drop them for free; the swap is
anonymous memory displaced by the growing unswappable pinned pool. The pressure
is inherent to pinning 78 % of RAM on a host that must also read a 128.48 GiB
checkpoint.

## The competitive fact this exposes

The preserved native reference for this exact cell — `primary36_v2`,
Llama-2-70b-hf at the same revision, 50 tokens, 36 GiB GPU and a 102 GiB CPU
budget — **succeeded on this same machine**. HF Accelerate places weights across
GPU and CPU without pinning the payload, so it never creates the unswappable
pressure that stopped `pinned` here.

What that supports, exactly: **Accelerate completed this cell on this machine;
Djinn has not completed it under its recorded guards.** That is the whole of it.

It does **not** support "Djinn cannot fit on this host" — no Djinn run was
allowed to continue to completion, and the `pinned` arm was stopped at 35.87 GiB
committed by a swap budget, not by an allocation failure. Nor does it support
"the bounded path fits": that arm never finished either. An earlier revision of
this file asserted both; both went beyond the evidence.

## What is still open, and what should not be done

- **Actual70B has produced no correct output under Djinn.** Three attempts,
  three distinct refusals: RSS, system-wide swap, owned swap.
- The 256 MiB swap budget is the third proxy in a row calibrated for a smaller
  workload class. **It should be reset prospectively, for both arms, as part of
  the common resource contract — not nudged again after seeing an outcome.**
  This session has already changed two guard rules; a third relaxation chosen
  because a run failed is how a resource contract stops meaning anything.
- The honest alternative is a host with real headroom over 128.48 GiB, where
  `pinned` runs without pressure and the fast path can be measured as designed.

## Repairs made while establishing this

- Streamed blocks are packed directly into their pinned buffer instead of
  `torch.cat` then `.pin_memory()`: **0.915 s → 0.279 s** per 1.59 GiB block,
  byte-identical, one fewer transient copy. About 39 s off 70B registration.
- The guard's swap refusal is ownership-scoped. The earlier `bounded` run was
  refused on 256.2 MiB of system-wide growth while our own processes held
  150.0 MiB; this run was refused on 406 MiB that really was ours.
