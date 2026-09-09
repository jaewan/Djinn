# Making the restore path concurrent-aware — attempted, measured, reverted

> **CORRECTED — see `../ERRATA_20260905.md` E4.** Bandwidth figures are GiB/s.


Date 2026-09-05. A40, host 125 GB, torch 2.8.0.
**Outcome: the change is a regression. It is reverted. `djinn/` is unmodified.**
The rejected patch is kept as `rejected_concurrent_restore.py.txt` for reference.

## The hypothesis

`HostSwapPool.restore_and_copy` held one global `threading.Lock` across the
entire restore — the `torch.empty_like` GPU allocations, the async H2D issue,
and the DynamicCache rebuild (`host_swap_pool_v2.py:452`). K agents returning
from tool calls simultaneously therefore serialised behind one another's Python
and allocator work before any could enqueue compute. Since `restore_and_copy`
returns after *issuing* (the compute stream is ordered behind the copy via
`wait_event`), returning the handle sooner should let each agent enqueue its
forward pass earlier.

## The change

Three phases instead of one critical section:
1. **locked, O(1)** — pop the mapping: an atomic claim, so a concurrent restore,
   evict or expiry cannot double-claim and `allocate_and_swap` cannot re-park
   mid-flight;
2. **unlocked** — allocation, async H2D issue, cache rebuild;
3. **locked, O(1)** — stats.
Failure after the claim re-inserts the mapping under the lock, preserving the
original semantic that parked state survives a failed restore.

## Correctness (patched build)

All 10 checks passed:
- restored bytes bit-identical to parked bytes;
- of 8 concurrent restores of the **same** session, exactly 1 wins, and its data
  is correct; the session is no longer marked swapped;
- an injected `OutOfMemoryError` after the claim returns `None`, leaves the
  mapping re-inserted, and the session is restorable afterwards;
- 16 concurrent restores of **distinct** sessions all succeed with unmixed data.

Repository suites: `9 failed, 70 passed, 4 skipped` on the `swap or host_pool or
restore or park or session` selection — **identical counts on original and
patched**, so those 9 are pre-existing and unrelated.

## Performance: it made things worse

Barrier-released burst, 512 MB/session, 3 repeats, alternating
patched / orig / orig / patched so a time trend cancels.

| K | metric | original | patched |
|---|---|---|---|
| 1 | wall ms | 29.1 / 29.0 | 28.9 / 29.2 |
| 8 | wall ms | 199.4 / 204.7 | 203.7 / 205.3 |
| 8 | **issue P50 ms** | **113.1 / 113.5** | 185.0 / 187.0 |
| 32 | wall ms | 795.7 / 797.0 | 819.9 / 817.5 |
| 32 | **issue P50 ms** | **406.6 / 410.2** | **755.3 / 757.6** |

Replicates agree to within 1%. Wall time is ~3% worse; per-agent issue latency
is **65–85% worse**.

## Why — and this is the useful part

The global lock was not merely overhead; it was acting as an **implicit FIFO
admission queue** on a resource that is serialised anyway. Under it, thread *i*
finishes issuing at roughly *i* × 25 ms, so agents leave in staggered order and
the median agent gets its handle at about half the burst duration. Remove it and
all 32 threads pile into the CUDA caching allocator and the single shared
`restore_stream` at once; they contend on the allocator mutex and the finite
async launch queue, and nearly all of them return at the *end* of the burst
instead of spread across it.

Fair-share access to a serialised resource is worse for individual latency than
FIFO. Aggregate bandwidth was already at the PCIe 4.0 x16 practical ceiling
(~20 GB/s), so there was never throughput to recover — only ordering to spoil.

**The lock is not the bottleneck. The absence of a scheduler is.**

## What would actually help

1. **Ordering, not concurrency.** Wall time is fixed by PCIe. The only lever is
   *which* agent's KV lands first: an explicit priority or deadline queue in
   front of the restore path, so an agent whose tool call has already returned
   is served before one still waiting. This is a policy change and it would show
   up in tail latency, not in bandwidth.
2. **Fewer bytes on the critical path.** Layer-wise restore — bring back layer 0,
   start the forward pass, stream the remaining layers behind the compute — would
   cut effective time-to-first-token rather than redistribute it. This is the
   larger and more promising change, and it touches model execution, not just
   the pool.

Neither is attempted here.

## Artifacts
`results_concurrent/ab_{patched,orig}_{1,2}.json`, `rejected_concurrent_restore.py.txt`
