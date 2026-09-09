# Scope: one resource authority for Text and Data

> **CORRECTED — see `ERRATA_20260905.md` E4.** Bandwidth figures are GiB/s.


Date 2026-09-05. Scoping only — nothing implemented, nothing modified.

## 0. Correction to the previous recommendation

I proposed lifting V4's `resources.py` into production as the arbiter. Reading
the code, **that is the wrong graft**: `djinn/backend/runtime/unified_vmu.py`
*already is* the three-segment arbiter, already in production, already speaking
the paper's vocabulary — `text_used/capacity_bytes`, `data_reserved/capacity_bytes`,
`stack_allocated/capacity_bytes`, with per-segment slab allocators,
`load_model_to_text`, `reserve_session_arena`, `allocate_volatile`.

The graft is therefore **ring + swap pool → UnifiedVMU**, all three already in
the production tree. **No V4 code is required for the device side.** V4 remains
relevant only for host-tier accounting (§3.3).

## 1. What is actually broken

Neither consumer consults the arbiter:

| component | budget it uses | source | consults VMU? |
|---|---|---|---|
| `RingBufferModelCache` | `max_vram_gb=80.0` | hardcoded, `ring_buffer_model_cache.py:62`, `resilient_model_handler.py:72` ("# Adjust based on GPU type") | **no** |
| ring window | `ring_buffer_capacity_gb=48.0` | `config.py:153` | **no** |
| `HostSwapPool` | `pool_size_gb=32.0` | `config.py` / constructor | **no** |
| `MAX_SWAPPED_SESSIONS` | `100` | `host_swap_pool_v2.py:37` | **no** |

On the A40 (44.45 GB usable) the VMU derives 41.45 GB after `os_reserve_gb=2.0`
and `safety_margin_gb=1.0`, split `text_ratio=0.5 / data_ratio=0.35 /
stack_ratio=0.15`:

```
text   20.73 GB     data   14.51 GB     stack   6.22 GB
```

Against that: the ring's default window is **2.3× its Text budget**, and its
hardcoded device size is **1.8× the physical card**.

## 2. The finding that shapes the work

**Enforcing the current VMU ratios would roughly halve measured density.**

Measured `pinned` baseline (VMU bypassed): 60 resident sessions at seq 1024
— (44.45 − 13.5) / 0.5 GB. Under the default Data ratio: 14.51 / 0.5 = **29**.
A **2.1× regression**.

That is *why* both components bypass the arbiter. Static segment ratios are
worse than a free-for-all for any single workload, so each subsystem took the
whole card instead. The bypass is not an oversight; it is an adaptation.

So the graft cannot be "route through the VMU and keep the numbers." It must
also make the split **demand-derived** rather than a fixed 50/35/15, or the
integration buys accounting at the price of the headline result. This is the
paper's own thesis — semantic segmentation should be informed by tensor intent —
and it is precisely the part that is not implemented.

## 3. Work items

### 3.1 Budget honesty (small, independent, no behaviour change when ring is off)
- `resilient_model_handler.py:72` — derive `max_vram_gb` from
  `torch.cuda.get_device_properties(gpu_id).total_memory`, not `80.0`.
- `config.py:153` — `ring_buffer_capacity_gb` default derived from the Text
  budget rather than `48.0`; refuse (fail closed) if the request exceeds it.
- **Test:** construct `ResilientModelHandler` on the A40 with the ring enabled
  and assert the ring window ≤ Text budget ≤ device memory.
- Size: ~1 day. Risk: low. This alone makes `GENIE_VMU_RING_BUFFER=true`
  survivable on a 48 GB card, which it currently is not.

### 3.2 Ring Text budget under the VMU (medium)
- `RingBufferModelCache.__init__` accepts a VMU handle (`get_vmu(device_id)`)
  and takes its streaming window as a Text reservation.
- Seam risk: the ring's allocator may assume it owns a contiguous private
  region; a VMU-issued slab offset may or may not satisfy it. **Unknown until
  read** — `backend/runtime/ring_buffer.py` is 1487 lines and was not audited
  for this.
- Size: 3–5 days including that audit. Risk: medium.

### 3.3 Host-memory accounting (medium — the only place V4 is relevant)
The VMU is **device-only**. `HostSwapPool.pool_size_gb` (32 GB default, 96–100 GB
in my runs) is entirely unmodelled, yet it is the binding resource for density
below ~0.28 duty cycle. Two options:
- **A. Extend UnifiedVMU with a host tier.** Consistent with the existing
  arbiter; more code.
- **B. Adopt V4 `resources.py`** for host only — it already has
  `WARM_PINNED_HOST` / `DURABLE_HOST` categories, is stdlib-only, zero coupling
  to ProcessAuthority or sealing.
- Recommend **A** unless the transactional `prepare_transfer`/`commit`/`abort`
  semantics are wanted; then **B** is a ready-made implementation.
- Size: 3–5 days either way. Risk: medium.

### 3.4 Derive `MAX_SWAPPED_SESSIONS` from the host budget (small)
Already env-overridable (`DJINN_MAX_SWAPPED_SESSIONS`); make the default
`host_budget / kv_per_session` instead of the constant `100`, which the source
itself calls a "cap masquerade". Size: <1 day.

### 3.5 Demand-derived split (the real research item)
Replace fixed 50/35/15 with a split driven by observed Text and Data demand,
so routing through the arbiter does not cost the 2.1× in §2. This is the
contribution, not plumbing. Size: unbounded until §3.2/§3.3 land and the
co-tenancy data exists.

## 4. The experiment this unlocks

**Ring engaged + sessions parked, on one card, at once — never run.** exp2
streamed weights with no parking; expB parked KV with weights resident. Sweep
the Text/Data split and measure density and TTFT together. Both mechanisms
contend for one PCIe link measured today at **19–20 GB/s saturated**, with
concurrent restores serialising linearly (32 returns = 799 ms, median agent
waits 409 ms). Whether the paper's two headline claims coexist is unknown, and
this is the measurement that answers it.

## 5. Regression gates (must not break)

1. `scripts/asplos_m0_real_worker.py` — GPU-free client, real distilgpt2,
   `argmax_last_match`, top-5 identical, `server_imports: []`.
2. expB density: djinn 241 / pinned 60 at af 0.2 seq 1024 (MHA);
   481 / 117 (GQA).
3. capacity_rebase: OPT-30B TTFT ≈ 2625 ms, within ~8% of FlexGen.
4. Full suite: 1846 passed / 24 known-failing (17 isolation-order, 7 frozen-probe
   custody) in `.venv-a40-py311`.

## 6. Not in scope

- **V4 authority, certification, sealed AOTI.** Capability regression (offline
  sealing; 13/16 census UNSUPPORTED vs runtime `torch.export`), duplicate
  effect-once (`persistent_state_store.py:508-555`), serves no benchmark.
- The concurrent-restore rewrite — measured today as a regression and reverted.
- Admission-path changes of any kind.

## 7. Honest total

§3.1 + §3.4 are ~2 days and strictly improve safety. §3.2 + §3.3 are ~2 weeks
with a real unknown inside the ring allocator. §3.5 is research, not scheduling.
If the goal is the resubmission rather than the architecture, **§3.1 plus the §4
experiment is the whole critical path** — everything else can follow the paper.
