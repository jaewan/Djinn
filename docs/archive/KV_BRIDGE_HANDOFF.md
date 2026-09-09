# Real-KV parking for the agent-fleet hero — build handoff (fresh-session spec)

Feed this to a new session. Goal: measure the agent-fleet density hero on REAL
per-session KV. **Read the MEASURED STATE below first.** Short version: the real-KV
park/restore path is now proven reachable and correct end-to-end EXCEPT one missing
type-adapter — `host_swap_pool_v2` can't serialize a modern
`transformers.cache_utils.DynamicCache`, so eviction returns 0 bytes and the KV
stays resident. That adapter (in a NON-frozen file whose scaffolding already exists)
is the whole remaining blocker for single-session real-KV parking. TASK 1 is now a
bounded build, not a diagnosis.

Branch `paper/asplos-runtime` on ut `~/Djinn_asplos`. Companion docs:
`HERO_EXPERIMENT_DESIGN.md` (the hero; its ⛔ gating finding is SUPERSEDED by this
doc), `scripts/kv_park_probe.py` (the original probe — see why it read 0.0).

## 0. Bootstrap (cold-start commands)
```bash
ssh ut && cd ~/Djinn_asplos
git fetch -q && git log --oneline -1            # expect >= d2e066f (positive-control probe + this handoff)
source ~/beanstalk-reasoning/.venv/bin/activate  # env of record: torch 2.5.1+cu121, transformers 5.14.1
                                                 # NOT ~/Djinn/.venv (torch 2.9)
# CPU test suite (hide the GPU or cuda.Stream-on-cpu tests ValueError):
CUDA_VISIBLE_DEVICES='' python -m pytest tests/ -q -m 'not gpu'   # expect 578 passed / 21 deselected
python -m pytest tests/state_census/test_audit_decisions.py -q    # census gate: 11 passed
# Single-command milestone gates:
python scripts/asplos_m0_gate.py                 # M0 10/10 (~15 min, incl idle windows)
python scripts/op_support_probe.py               # op matrix: 10 OK / 3 REFUSED / 0 silent / 0 hang
```
GPU protocol (this box is shared): take the shared `host-performance.lock` (flock,
shared) + an EXCLUSIVE `gpuN.lock`; **use gpu0** (a parallel agent tends to gpu1);
ports 15000–15999; `CUDA_VISIBLE_DEVICES=0`. Never kill another process. See any
`scripts/asplos_m0_*parking*.py` for the exact flock boilerplate to copy.

Local macOS mirror (read-only backup): `/Users/yoonh9/jae_workspace/Djinn_asplos`
(stale — `git fetch` before trusting it). Paper repo is a SEPARATE local clone.

## MEASURED STATE (2026-08-03, positive control on gpu0)
Two probes, both committed, both run under host+gpu flock:

**`scripts/kv_park_probe_phased.py`** (natural intercepted-HF forward): measured
`kv_sessions_ever_seen = 0` and `IO_WAIT ack=false`. Root cause: the client sends a
`session_id` (from `djinn.session`) but **`execution_phase = null`**, so the KV block
(`get_or_create`/`update_kv`, `server.py:2717/2733/2876`) never runs, and IO_WAIT is
rejected by the lease gate (`agent_handler.py:110`, satisfied only by `djinn.persist`).

**`scripts/kv_park_probe_positive.py`** (forces the recipe — injects
`semantic_hints={'execution_phase':'prefill'|'decode','session_id':SID}` into the
client's own `execute_remote_model` calls + one `djinn.persist` for the lease). Measured
(artifacts/asplos/kv_park_probe_positive.json): **`kv_sessions_ever_seen=1`,
`kv_has_kv=true` (real KV, 1.2 MB), `io_wait_ack=true`**, evict scheduled, restore
scheduled, post-restore forward OK. The path is REACHABLE and correct end-to-end —
**except the session never flips to `swapped`.** The server log pins the one cause:
```
ERROR host_swap_pool_v2: Unknown KV type for <sid>: <class 'transformers.cache_utils.DynamicCache'>
WARNING kv_session_manager: Eviction returned 0 bytes - leaving KV cache resident
```
`transformers` 5.14.1 returns a `DynamicCache`; `host_swap_pool_v2` only serializes
the legacy tuple-of-tensors format and raises on anything else
(`host_swap_pool_v2.py:172, 231`). It already has a `data_type="dynamic_cache"` slot
(`:43`) and reconstruction comments (`:180, 336`) — the adapter was stubbed and never
finished.

**Senior read:** the whole subsystem works; the only blocker to single-session real-KV
parking is a `DynamicCache` (de)serialize adapter in a NON-frozen file. This is
routine engineering, not research — confirming the earlier gut call.

## TASK 1 (do FIRST) — finish the DynamicCache adapter in host_swap_pool_v2
NON-frozen file `djinn/server/host_swap_pool_v2.py`. The gate is
`scripts/kv_park_probe_positive.py` (its `parked on IO_WAIT` verdict must flip to YES,
and the post-restore decode must match a resident reference).
1. **Evict side** (`_prepare_for_swap`/serialize, around `:154-231`): detect
   `transformers.cache_utils.DynamicCache`. Convert via `cache.to_legacy_cache()` →
   the tuple-of-(key,value)-per-layer form the pool already handles, and stamp
   `data_type="dynamic_cache"` so restore knows to rebuild. (Or move
   `cache.key_cache`/`cache.value_cache` tensor lists directly.) Do NOT `await`
   inside the forward/hook region (red-team #5).
2. **Restore side** (`restore_and_copy`, `:332-361`): when `data_type=="dynamic_cache"`,
   move tensors back to device and rebuild `DynamicCache.from_legacy_cache(tuple)`.
3. **Correctness:** a decode after park→restore must match a resident-reference decode
   (M1 fp16 tolerance). Add this assertion to the probe (compare logits of the
   post-restore forward against the same forward on a never-parked session).
4. Re-run the positive control; then also confirm the **natural** path by making the
   client attach `execution_phase` (the real fix vs the probe's injection): the
   enricher/hook (`enricher.py:54`, `hooks.py:56`) detects a phase but it is NOT
   riding the `execute_remote_model` request — wire it onto `semantic_hints` so a
   normal `model(input_ids=...)` populates the KV manager without injection. Confirm
   with `kv_park_probe_phased.py` (`kv_sessions_ever_seen` must become > 0 naturally).

**Only after TASK 1 is green** does the hero harness (TASK 2) become measurable.

## TASK 2 — the hero harness (`scripts/asplos_fleet_fanout.py`)
Per `HERO_EXPERIMENT_DESIGN.md` (unchanged): fork `asplos_m0_persistent_parking.py`;
N CPU-only ReAct clients on real Llama-2-7B KV **through the phase-tagged path**;
each client `signal_phase("IO_WAIT")` on tool-call/think-time, `COMPUTE` on resume;
ramp N; Djinn-park vs pinned-resident; Fig.1 = sustained-agents/GPU + $/agent under
a p95 per-turn SLO (NEVER tokens/sec); duty-cycle sensitivity; restore-tail-at-density.
Non-negotiables (OSDI red-team): REAL KV only; no reused/unmeasured numbers; scope
the idle-driven regime (win vanishes as duty→1 — publish it); no cap masquerade —
set `MAX_SWAPPED_SESSIONS` and `DJINN_PERSISTENT_HOST_CAPACITY_GB` so the ceiling is
a real memory bound and report which bound binds.

## Hard constraints
- If TASK 1 forces a code change in FROZEN `server.py`: it has an existing
  AUTHORIZED_DEVIATIONS entry (`state_census/audit/inventory.py`) — EXTEND its
  `reason`, keep FROZEN_SOURCES digest untouched, recompute `current_sha256` LAST,
  and re-run `tests/state_census/test_audit_decisions.py`.
- **Per-session isolation is mandatory** (this is also review finding 2.3, still
  open on the parallel agent's side): parked/restored KV must never cross tenants;
  do not key state on `id(module)` or any process-global identity. The
  interleave/isolation oracle `asplos_m0_two_client_interleave.py` must stay green.
- **Preserve red-team #5:** no `await` inside the forward/hook region.
- Do NOT double-count host bytes (park accounting must not report a copy as
  reclaimed — `persistent_state_store` failure-is-lossless invariant).
- **Do NOT rely on slab reclamation to free VRAM.** `TextSegment` is now bump-only
  (slab reclamation was reverted at `451b857` as a use-after-free, review 3.1);
  VRAM for KV is freed by `evict_kv_to_host`, not by the weight-slab allocator.

## Regression gate (any change is done when)
1. `scripts/kv_park_probe_phased.py`: real-KV parked-delta is non-trivial and the
   restored decode matches the resident reference.
2. M0 gate 10/10; op-support matrix unchanged (10 OK / 3 REFUSED / 0 silent / 0 hang);
   full CPU suite green (578+); census gate 11/11.

## ⚠️ Coordination
A parallel agent may be editing FROZEN `server.py`, `model_cache_v23.py`,
`flow_control.py`, and owns review findings 2.2/2.3/phantom-credits/sample-mode.
`git fetch` first; if it holds server.py, wait for its commit; EXTEND (never clobber)
its AUTHORIZED_DEVIATIONS edits. GPU: gpu0 for you, gpu1 for it.

## Pointers
Plan: `DIRECTION_MEMO.md` v2, `ASPLOS_PAPER_SKELETON.md`. Continuation log:
`ASPLOS_NEXT_SESSION.md`. Hero design: `HERO_EXPERIMENT_DESIGN.md` (gating finding
superseded here). Review fixes landed at `451b857` (3.1 reclamation revert, 2.4
stride key, 4.3 timeout test); the two KV probes + measured state at `ac8d7dd`
(natural) and `d2e066f` (positive control). Current HEAD anchor: `d2e066f`.
