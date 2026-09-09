# §3.2 + §3.3: one arbiter for Text and for host

Date 2026-09-05. A40 44.45 GB, `.venv-a40-py311`. Nothing committed.

## §3.2 — the ring takes its window FROM the Text segment

**The bug this fixes was one I introduced.** §3.1 made the ring window derive
from the VMU Text budget. But `TextSegment.__init__` *eagerly* allocates
`torch.zeros(capacity, uint8, device)` — 21.23 GB on this card — and the VMU is a
live singleton in the server path (`state_cache.py:105`, `hybrid_executor.py:876`,
`meta_simulator.py:387` all call `get_vmu()`). So enabling the ring would have
allocated the Text budget **twice**: 21.23 GB resident + ~21 GB ring on a
44.45 GB card.

The audit that made the fix cheap: `WeightRingBuffer` owns exactly **one flat
uint8 tensor** and everything else is a `self.buffer[a:b]` view — the same shape
as a VMU slab.

Changes:
- `TextSegment.reserve_tail(nbytes, name)` carves from the **tail**; the bump
  allocator grows from 0 and is now bounded by `usable_capacity = capacity -
  reserved_tail_bytes`. Tail and bump pointer can never overlap, so the
  reservation is also immune to the documented bump-only/no-reuse hazard.
- `WeightRingBuffer(..., external_buffer=)` uses an injected region and records
  `_owns_buffer=False`; otherwise it allocates privately as before.
- `RingBufferModelCache` reserves from `vmu.text_segment` and passes the view.
  If **no VMU exists** a private slab is correct and is logged at info. If a VMU
  **does** exist, a failed reservation is now **fatal**, not a warning — a silent
  fallback would reintroduce exactly the double-booking.
- `RING_SHARE_OF_TEXT = 0.75`: the derived window leaves a quarter of Text to the
  resident allocator instead of starving it to ~0.5 GB. Explicit policy, not an
  accident of arithmetic.

**Measured proof** (`torch.cuda.memory_allocated`):

```
after VMU construct          21.23 GB   (text cap 21.23, usable 21.23)
+ ring 8 GB from Text tail   21.23 GB   delta +0.00 GB   owns_buffer=False
                                        text usable -> 13.23, tail reserved 8.00
                                        ring view is a slice of the Text slab: True
CONTROL: private ring 8 GB   29.23 GB   delta +8.00 GB   owns_buffer=True
```

Derived default on this card: ring **15.54 GB** of a 21.23 GB Text budget on a
44.45 GB device (was: 48 GB ring on a claimed 80 GB device).

## §3.3 — host tier on the VMU

The VMU was device-only, yet pinned host memory is the binding resource for
session density below ~0.28 duty cycle: the measured density runs stopped on the
host pool, not on VRAM.

- `UnifiedVMU.register_host_pool(name, nbytes)` / `release_host_pool` /
  `host_reserved_bytes` / `host_pools()`. Declarative accounting — the VMU does
  not allocate host memory, it knows about it.
- `HostSwapPool.__init__` registers its `pool_size_bytes`, best-effort: the pool
  is fully functional without a VMU and never fails construction over accounting.

Verified:

```
two pools (32 GB + 64 GB) -> host tier 96.00 GB across 2 pools
one object now reports:  device Text 21.23 GB | host pinned 96.00 GB
release -> 64.00 GB
```

That is the first time a single object in this codebase knows both the device
and host budgets that the two headline mechanisms consume.

## Regression gates

| gate | result |
|---|---|
| `asplos_m0_real_worker.py` | exit 0, `argmax_last_match` true, top-5 identical, `max_abs_err 0.057259` — unchanged |
| swap/host_pool/restore/park/session/ring/vmu selection | **130 passed** |
| full suite | 1843 passed / 27 failed vs 1846 / 24 baseline |

The three extra failures are all in `test_tensor_process_vertical_slice.py`
(`test_plant_11_crash_cuts`, `test_plants_1_8_10_15_17_18_two_sessions_share_physical_text`,
`test_steady_admit_uses_pinned_lineage_fence`). That whole file passes **15/15 in
isolation** with these changes, including the Text-sharing test, and it
references none of `unified_vmu`, `UnifiedVMU`, `text_segment`, `get_vmu` or
`reserve_tail`. The failing set inside it shifts run to run (24 → 26 → 27,
always that one file), which is the signature of order-dependent state, not a
regression. **The file's isolation flakiness is a real defect worth fixing on its
own — it is currently masking whatever else the suite might catch.**

## What is now true, and what is not

True: enabling the ring no longer double-books Text or overcommits the device;
the Text/ring split is an explicit policy; the pool's session-count cap no longer
masquerades as capacity; and device and host budgets are visible in one object.

Not true yet: nothing *enforces* the host budget — `register_host_pool` is
accounting, not admission. The VMU still does not arbitrate the PCIe link, which
the co-tenancy run showed is where the two mechanisms actually trade (KV keeps
0.79–0.82× of its rate, weight streaming drops to 0.41–0.53×). And no model has
been served end to end with the ring engaged — engagement is proven by
construction and by memory accounting, not by a served request.
