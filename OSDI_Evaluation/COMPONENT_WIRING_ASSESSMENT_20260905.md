# Component inventory, wiring status, and synergy — 2026-09-05

> **CORRECTED — see `ERRATA_20260905.md` E1, E4, E5.** Any statement below that
> co-tenancy is complementary or raises aggregate link use is **withdrawn**;
> bandwidth figures are GiB/s. Original text preserved.


Evidence-derived, not from documentation. Import graph walked from
`djinn/server/server.py`; config defaults read from `djinn/config.py`;
engagement verified by instantiating `ResilientModelHandler` both ways.

## 1. Inventory by era

**OSDI era (Dec 2025) — the three published experiments**

| experiment | mechanism stack |
|---|---|
| exp1 semantic scheduler (3.1× multi-model switch) | `server/model_switch_coordinator`, `server/model_weight_swap_pool`, `policies/model_lru`, `backend/runtime/ring_buffer`, `backend/runtime/weight_hooks` |
| exp2 virtual memory (oversubscription) | `backend/runtime/{ring_buffer, weight_hooks, weight_streamer}` |
| exp3 whitebox debugging (sub-100 ms resume) | `core/coordinator`, `core/enhanced_model_manager`, `core/ghost_loader`, `backend/runtime/initialization` |

**In-between (Jan–Aug 2026)**

| component | purpose |
|---|---|
| `OSDI_Evaluation/capacity_rebase` (Aug 2) | retired 70B/L4 → OPT-30B/A100 + OPT-66B/A40; matches FlexGen within 8% |
| `OSDI_Evaluation/expB_session_density` (Aug 2) | honest replacement for the fabricated "80 vs 48" |
| `server/host_swap_pool_v2`, `server/multi_tenant/kv_session_manager` | KV park/restore, pinned host pool |
| `server/semantic_idle_detector`, `handlers/agent_handler` | phase hints; IO_WAIT → park, COMPUTE → restore |
| `server/tensor_process_runtime` + `compiler_selective_capsule` + `guarded_semantic_capsule` + `persistent_state_store` | production Tensor Process on wire ops 0x1E/0x1F (composed 2026-08-21) |
| `backend/runtime/unified_vmu` | Text/Data/Stack segment arbiter |
| `frontend/core` + `wire` | GPU-free client |

**Today (V4, `Djinn_v4_integrated_data_plane`)**

`tensor_process/authority.py` (ProcessAuthority) + `tensor_process/v4/*`
(transaction, publication, async_runtime, ring, transfer, paged_kv,
append_extent, certification). Requires an offline-sealed, separately-qualified
AOTI package per model+shape.

## 2. Wiring status in the production server

**Live and on**
`persistent_state_store` (20 refs — state authority *and* effect-once via
`transition_id`+`transition_digest`, `:508-555`), `tensor_process_runtime` (6),
`kv_session_manager` (7), `host_swap_pool_v2` (4), `semantic_idle_detector` (4),
`unified_vmu` (1).

**Wired but OFF — this is the headline finding**
`server.py` → `ResilientModelHandler` → `ring_buffer_model_cache` →
{`ring_buffer`, `weight_streamer`, `model_switch_coordinator`,
`model_weight_swap_pool`}, gated at `resilient_model_handler.py:57-60` on
`vmu_config.enable_ring_buffer`, whose default is **`False`**
(`config.py:152`; env `GENIE_VMU_RING_BUFFER` defaults `"false"`).

Verified by construction:

```
GENIE_VMU_RING_BUFFER=true  -> model_cache = RingBufferModelCache
(default)                   -> model_cache = MemoryAwareModelCache
```

This also explains the 2026-08-11 ring path audit
(`a40_job6_ring_path_audit_gpt2xl`): `resident_parameters_bound_to_ring: 0`,
`streamed_parameters_replaced_by_placeholders: 0`, `binding_complete: false`,
all 581 parameters misbound, yet logits exact and the "streamed" run *faster*
than reference — consistent with the ring never being engaged and the model
simply running resident. That audit measured the flag being off, not a broken
mechanism.

**Not wired to the server**
`ghost_loader`, `enhanced_model_manager` (reachable only from
`frontend/core/model_loader_interceptor`). All of V4.

## 3. Benchmark → mechanism → status

| OSDI benchmark | mechanism | in production? |
|---|---|---|
| expB session density (measured 4.0–4.2×) | swap pool + KV session mgr + idle detector | **yes, live** |
| exp2 / capacity_rebase (matches FlexGen ±8%) | ring buffer + weight hooks + streamer | wired, **OFF by one flag** |
| exp1 multi-model switching (3.1×) | switch coordinator + weight swap pool + LRU | wired, **OFF by the same flag** |
| exp3 whitebox debugging | ghost loader + enhanced model manager | **not wired** |

**One of four benchmark stacks is live. Two are one environment variable away.**

## 4. Synergy — and the contention nobody has measured

The naive plan is "turn everything on." The measurements from today say that is
where the risk is, because the two headline mechanisms compete for the *same
two* scarce resources:

- **VRAM.** `ring_buffer_capacity_gb` defaults to **48.0 GB**, which alone
  exceeds the A40's 44.45 GB usable. Any co-tenancy with resident KV needs this
  budgeted, not defaulted.
- **PCIe.** Measured today: H2D saturates at **19–20 GB/s** (practical ceiling
  of one PCIe 4.0 x16 link) and concurrent KV restores serialise *linearly* —
  32 simultaneous returns take 799 ms with the median agent waiting 409 ms.
  Weight streaming draws on that identical link.

Density says "park KV to host, pull it back over PCIe." Capacity says "stream
weights from host over PCIe." **No experiment has ever run both at once.**
exp2 streamed weights with no session parking; expB parked KV with weights
resident. Their sum is not their combination.

Where synergy is real: **shared Text**. Weights shared across sessions mean N
sessions cost N·KV rather than N·(W+KV) — expB already exploits this (13.5 GB
shared once). That is genuinely complementary and is the paper's own
segmentation thesis. The missing piece is that `unified_vmu` — which exists and
is imported — does not arbitrate *both* the ring's Text budget and the swap
pool's Data budget under one accounting. Making it do so is the real
integration work, and it is exactly the story the paper wants to tell.

## 5. Recommendation, ranked by value/effort

1. **Flip `GENIE_VMU_RING_BUFFER=true` and re-run capacity_rebase *through the
   production server*.** Converts the strongest surviving edge from a
   standalone-harness result into a production-path result, which directly
   answers "the measured system is not the described system." Cost: one flag,
   plus a capacity budget that fits the card (`ring_buffer_capacity_gb` ≤ ~20 GB
   on an A40, not the 48 GB default). Highest value/effort by a wide margin.
2. **Route ring Text budget and swap-pool Data budget through `unified_vmu`**,
   then measure the two together on one card. This is the unmeasured
   combination and the paper's actual thesis.
3. **Do not wire V4.** Assessed separately: capability regression (offline
   sealing; 13/16 census UNSUPPORTED vs runtime `torch.export`), duplicate
   semantics (production already has effect-once), and it serves *no* OSDI
   benchmark. Its ~437 µs/token fixed cost is ~2% at 1.5B scale and immaterial
   at 7B+, so performance is **not** the objection — relevance is.
4. **exp3 / ghost_loader last.** The salvage audit already narrowed that claim.

## 6. What this does not tell us

Engagement was verified by construction (`RingBufferModelCache` is built), not
by serving a model through it end to end. Flipping the flag on a 44.45 GB card
with a 48 GB default ring is untested and expected to fail; the budget must be
set. The PCIe contention argument is arithmetic over two separately-measured
numbers, not a measured co-tenancy run.
