# Fleet-fanout hero (Fig.1) — build status

## UPDATE 2026-08-06: two more root causes found and fixed (5 total now)
Both looked like real capacity signal in the crossover sweep (Run E in
`ASPLOS_HERO_RESULTS.md`) and were reported that way in an earlier draft —
both were wrong, and both are now fixed. Full details, artifact provenance,
and the exact commits: `ASPLOS_HERO_RESULTS.md` §Run F and
`artifacts/asplos/RESULTS_INDEX.md`.

4. **`DataSegment` (VMU per-session arena) allocator leak**
   (`djinn/backend/runtime/unified_vmu.py`) — the allocator was a bump
   pointer with no reuse of non-tail frees. Real multi-tenant churn almost
   never closes sessions in exact reverse-of-creation order, so freed arenas
   became permanently unreachable; the segment appeared to "run out" after a
   roughly constant number of TOTAL sessions ever hosted by the server
   (~226, matching `data_capacity_bytes / default_session_arena_mb` on an
   A100-40GB), independent of concurrent load — a shared server-wide ceiling,
   not a djinn-vs-pinned capacity difference. The module's own docstring
   already flagged this exact gap: `[BLOCKING-P0] Data Segment memory
   compaction not implemented`. **Fixed** with a coalescing free-list
   (`_free_blocks`/`_insert_free_block`/`_take_free_block`); verified
   fail-before/pass-after with 7 new CPU-only tests
   (`tests/test_asplos_vmu_data_segment_reclaim.py`). Frozen-file census
   deviation recorded in `state_census/audit/inventory.py`.
5. **NFS-backed registration-lock hang** (`scripts/asplos_fleet_fanout.py`) —
   the harness serialized all N clients' first registration attempt through
   `fcntl.flock()` on a file in the run directory. That directory lives on an
   NFSv3 mount with `local_lock=none`, so the "lock" was really an NFS Lock
   Manager (NLM) round-trip to the NFS server for every acquire/release.
   Under N=64 concurrent lock/unlock churn, one client's NLM grant callback
   was silently dropped (a documented NLMv3/UDP reliability failure mode,
   not a Djinn bug) and it hung forever holding the lock, queuing every other
   client behind it — while the djinn server itself sat completely idle.
   Confirmed via `py-spy dump` (empty event loop, idle registration thread
   pool) and `/proc/<pid>/wchan` (`nlmclnt_block` on every stuck client).
   **Fixed** by removing the lock entirely: it was solving a problem the
   server no longer has (an O(1) already-registered fast path, an in-process
   `asyncio.Lock` for genuine cold registration, and its own
   `asyncio`-based GPU-execution serialization — none of them touch the
   filesystem). Not a Djinn correctness bug; a harness fragility from
   depending on cross-process file locking over a network filesystem.

Both fixes are in the non-frozen harness / the one frozen file's authorized
deviation; no scheduling/correctness behavior changed for either arm.

## UPDATE 2026-08-04: the multi-client blockers below are FIXED (3 root causes)
The "server hangs / asserts on concurrent multi-client 7B" blocker was three
distinct, now-fixed bugs — all found with server logging routed to a file and
`CUDA_LAUNCH_BLOCKING=1` bisection:

1. **Registration dog-pile** (`17589fe`) — ghost clients used the non-binary
   registration path, which had no dedup/fast-path and loaded the checkpoint
   synchronously on the event loop, so N clients each ran a full `from_pretrained`
   of the same 7B concurrently and blocked the whole worker. Fixed: idempotent,
   coalesced (per-fingerprint lock + double-checked cache), off-loop load. One
   load per fingerprint, shared. **Validated:** N=2 Llama fast-paths instantly.
2. **Concurrent-forward race** (`1ec7ff2`) — HybridExecutor runs each forward on a
   fresh CUDA stream, so concurrent forwards raced on VMU activation scratch →
   device-side assert. Fixed: serialize the forward on a GPU-work mutex.
   **Validated:** N=8 turns=2, both arms, 0 asserts.
3. **Evict/restore-vs-forward race** (`bfbb833`) — async KV evict/restore copies
   raced forwards over VMU-managed memory (record_stream doesn't cover VMU).
   Fixed: promote the mutex to a process-wide GPU-work lock in the new non-frozen
   `djinn/server/gpu_serialization.py`, shared by forward + evict + restore.
   **Validated in principle:** `CUDA_LAUNCH_BLOCKING=1` (which serializes exactly
   this) made djinn N=8 turns=3 complete with 0 asserts; end-to-end no-block GPU
   validation is pending a free GPU (both cards held by a foreign root vLLM).

Net: registration + all three GPU-work paths are now serialized/idempotent. The
full ramp command below is unchanged and should run once a 40 GB card is free.
Census 11/11 and CPU suite 578 green after all three fixes.

---
(historical, 2026-08-03 — superseded by the update above)

# Fleet-fanout hero (Fig.1) — build status & the multi-client blocker

Date: 2026-08-03. Harness: `scripts/asplos_fleet_fanout.py`. Design of record:
`HERO_EXPERIMENT_DESIGN.md`. Depends on the real-KV parking chain (commits
`e93c783` adapter, `12ed8de` natural phase path, `ed3373a` cap fix, `5409dcb`
persistent-server refactor).

## What is DONE and validated
- **Real per-session KV parks and restores end-to-end, correct** — bit-exact
  post-restore decode (`kv_park_probe_positive.py`), natural path with no hint
  injection (`kv_park_probe_phased.py`). This is the paper's mechanism.
- **Harness mechanics proven on distilgpt2** (`--smoke`, gpu1 under flock):
  persistent server + one-time model **anchor** (keeps weights resident so cohorts
  reuse them), N-client cohorts with a file-barrier for concurrent pressure,
  per-client CPU-only isolation (Sentinel + 0 CUDA devices), Djinn arm parks every
  idle session's KV (`swapped == N`), pinned arm parks none (`== 0`), KV drains to
  the anchor baseline between cohorts (no cross-cohort contamination), Fig.1 +
  resume-tail + binding-constraint emitted. Headline multiple 1.0 at trivial scale,
  as expected (win is idle-driven under pressure, absent at N≤3).
- **Llama-2-7B single client works** (`N=1`, twice): registers (~7 min, 13 GB
  safetensors read off the NFS filer), runs, KV parks (`swapped=1`), post-restore
  forward correct. turn p95 ~0.5 s, resume ~0.1 s. Weights downloaded to
  `~/.cache/huggingface/hub` (safetensors only, 13.5 GB; `.bin` shards excluded).
- **Cap masquerade removed** (non-negotiable #5): KV swap pool cap/size are now env
  bound (`DJINN_MAX_SWAPPED_SESSIONS`, `DJINN_KV_HOST_POOL_GB`); the harness sets
  both large and reports the binding constraint. (`ed3373a`)

## ⛔ BLOCKER (measured) — the production server hangs on concurrent 7B multi-client
The full ramp cannot run today. Measured on gpu1 under flock:
- `N=1` Llama-2-7B: OK.
- `N≥4` Llama-2-7B: a cohort client's **model registration hangs**. Reproduced in
  three shapes:
  1. No anchor, N=4/N=8: all clients hit first-forward auto-registration of the
     same fingerprint at once; `cuda_alloc` stays 0, c00 stuck "auto-registering",
     c01 times out at 900 s.
  2. With a fleet-wide registration **file mutex** (serialize the first forward):
     still hangs.
  3. With a long-lived **anchor** holding the model resident (`cuda_alloc≈20 GB`,
     `kv.n=1`) so cohort clients should hit the server's "already registered" fast
     path (`server.py:1483`): a cohort client STILL hangs in the registration RPC
     with `cuda` flat.
- distilgpt2 at the same N is fine — so it is **large-model + concurrent-client
  specific**, not a harness bug.

**Suspected cause (needs server-side confirmation):** `DjinnServer` registration /
admission path under concurrent connections on a big model. Candidates seen in
`server.py`: `_registration_locks[fingerprint]` (asyncio.Lock), the
`_registration_executor` ThreadPoolExecutor (`max_workers=2`), and the
`prefill_semaphore` / `MAX_CONCURRENT_PREFILLS` admission control. The server's
`logger.info` output does not reach the harness's captured stdout, so the exact
stall point was not observable from the client side.

## Next step (server-side, frozen + census-gated — do NOT brute-force with GPU runs)
1. Run the server with its logging routed to a file (or stdout) and reproduce with
   `--n-list 2` Llama-2-7B; find where the 2nd client's registration blocks
   (lock wait vs executor saturation vs prefill-semaphore vs connection accept).
2. `server.py` is FROZEN — any fix extends the AUTHORIZED_DEVIATIONS entry, keeps
   FROZEN_SOURCES digest, recomputes `current_sha256` last, re-runs
   `tests/state_census/test_audit_decisions.py`. Coordinate with the parallel
   agent that owns server.py.
3. Once N≥4 registration is unblocked, the ramp is a single command (below); the
   harness already emits Fig.1, resume-tail, and the binding constraint.

## The command (once the server blocker is cleared), gpu with a free 40 GB card
```
flock -s /tmp/djinn-resource-locks/host-performance.lock \
  flock -x /tmp/djinn-resource-locks/gpuN.lock \
  python scripts/asplos_fleet_fanout.py --server-cuda N \
    --model-id NousResearch/Llama-2-7b-hf \
    --n-list 8,16,24,32,48,64 --turns 3 --prompt-tokens 2048 \
    --reason-tokens 32 --tool-tokens 32 --think-min 10 --think-max 20 \
    --slo-ms 8000 --host-pool-gb 64 --max-swapped 4096 \
    --report artifacts/asplos/fleet_fanout
```
Expected shape: pinned caps at the VRAM/KV bound (~24 sessions at 2048 ctx ≈ 1 GB
KV each on 40 GB), Djinn rises to the host-pool bound — the headline multiple.

## GPU protocol note
gpu0 was intermittently held by a foreign root `VLLM::EngineCore` under NO lock
(a protocol violation by another user) — left untouched; used gpu1 under exclusive
flock. Always `git fetch` and check `nvidia-smi` before a run.
