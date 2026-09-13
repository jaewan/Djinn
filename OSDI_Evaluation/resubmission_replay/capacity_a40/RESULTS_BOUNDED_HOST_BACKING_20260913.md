# Bounded host backing — 2026-09-13

Found by scrutinising the implementation against the thesis rather than by a
failing test. **Correctness and host-cost evidence only: no latency, throughput
or capacity claim follows, and no 70B run has been made under this policy.**

## The defect in the design, not in the code

`ring_buffer.py` gave every streamed block its own concatenated, **pinned** host
copy. Pinned host memory therefore scaled with the streamed payload, not with
the ring. Derived from the checkpoint geometry this repository actually
recorded (803 tensors, 68,976,653,312 elements, 128.48 GiB at fp16) and the
ring's own exact-slot rule:

| Llama-2-70B, 34 GiB ring, 2 exact slots | |
|---|---:|
| Largest block | 1,711,308,928 B (1.59 GiB) |
| Pinned host backing, `pinned` policy | 104,914,124,800 B (**97.71 GiB**) |
| Host DRAM available on this A40 machine | ~121 GiB |
| Share of host DRAM pinned | **81 %** |
| Relative to the card's own HBM (~45 GiB) | **~2.2×** |

That memory is unswappable and irreclaimable. So the implementation converted a
GPU-capacity shortfall into a host-capacity shortfall of the same order, which
is an odd foundation for a claim about *bounded* oversized execution — and the
cost appeared nowhere, because the byte ledger described the device only. Both
baselines the plan names (HF Accelerate big-model inference, FlexGen) can stream
from disk, so on host memory the implementation was strictly more expensive than
the alternatives on the axis its capacity claim lives on.

This also reframes the 2026-09-12 host diagnostic. That run was refused during
loading with 110.89 GiB of *clean, reclaimable* page cache and ~2.1 GiB actually
committed. The pinned staging it never reached is the real constraint, and under
the `pinned` policy it is 97.71 GiB.

## The change

`DJINN_RING_HOST_BACKING=pinned|bounded`, **default `pinned`** — every qualified
capture to date used it, and the new policy needs its own qualification before
anything selects it.

`bounded` keeps the checkpoint's own per-parameter slices (normally mmap views,
so the bytes stay reclaimable page cache instead of becoming pinned anonymous
memory) and stages each transfer through a fixed pinned pool sized by slot
geometry. For the 70B configuration above that pool is **3,422,617,856 B
(3.19 GiB)** instead of 97.71 GiB — **31× smaller, and 2.6 % of host DRAM
instead of 81 %**.

It costs one host copy per streamed block per pass. That copy runs on the
prefetching thread, so it is charged to the prefetch that incurs it. **Whether
it can be hidden under the H2D transfer is not measured here** and is not
claimed.

Two lifetime rules the pool must obey:

- It is reserved when hooks are installed, not on first prefetch, so a pinned
  reservation cannot fail part-way through a decode and is visible to an
  observation taken before the first request. It is never grown afterwards —
  reallocating would drop buffers an in-flight non-blocking copy is still
  reading.
- Reusing a buffer waits on an event recorded after the transfer that read it.

## Measured on the A40

Matched pair, same runner source, same ring, same inputs, same machine.
TinyLlama-1.1B, 0.5 GiB ring, 2 exact slots, P48, 4 tokens.

| | `pinned` | `bounded` |
|---|---:|---:|
| `pinned_host_bytes` | 1,980,932,096 | 0 |
| `host_source_bytes` | 0 | 1,980,932,096 |
| staging pool (pinned) | 0 | 262,144,000 |
| **total pinned host** | **1,980,932,096** | **262,144,000** (7.6× smaller) |
| streamed per pass | 1,980,932,096 | 1,980,932,096 |
| resident weights | 219,164,672 | 219,164,672 |

Both **QUALIFIED** under the `/3` reader against the same native oracle —
`pinned` 50/50, `bounded` 51/51, no unknowns, 313 source files rehashed, guards
PASS with teardown cleared. Generated IDs `[29889, 13, 1576, 21118]` and **final
logits identical between the two policies** and to the native reference.

The bounded figure, 262,144,000, is exactly the ring's own staging area
(2 × 131,072,000). That is the point: it is a function of ring geometry, so it
does not grow with the model.

## The reuse hazard, and why it was nearly invisible

With two staging buffers and two slots the two indices advance in lockstep, so a
buffer is only refilled after compute has already read the slot it fed. The
event wait is redundant there, and removing it changes nothing — a GPU test at
two slots passes either way.

At the **default three slots** the indices desynchronise. Removing the wait then
lets a refill overwrite a buffer whose H2D copy is still in flight, silently
handing one block another block's weights: **28 of 30 passes returned wrong
values**, with the wait restored, 0 of 30. That case is now a GPU regression
(`test_gpu_staging_reuse_waits_for_the_transfer_it_would_overwrite`), and it
fails under mutation.

## Evidence

```
artifacts/djinn70b_readiness_20260912/
  tiny_public_v6_pinned{,_guard}    tiny_public_v6_pinned_comparison_v3.json    50/50 QUALIFIED
  tiny_public_v6_bounded{,_guard}   tiny_public_v6_bounded_comparison_v3.json   51/51 QUALIFIED
```

`tests/test_ring_bounded_host_backing.py` — 19 tests, CPU and GPU.
607 tests pass across everything this work touched; per-file baselines unchanged
(252 → 252); pollution check clean.

## What is still open

- **No 70B run under `bounded`.** The 3.19 GiB figure is arithmetic from
  recorded geometry and the slot-sizing rule, not a measurement.
- **The added host copy is unmeasured at scale.** On a 1.59 GiB block it is a
  real cost; whether prefetch depth hides it behind the PCIe transfer is exactly
  the question a 70B run would answer.
- `bounded` is not the default and should not become one until it has its own
  qualification on the selected roster.
- This does not make the capacity claim; it removes a host-memory obstacle that
  would have made the claim expensive to defend, and makes the remaining cost
  explicit in the ledger.
