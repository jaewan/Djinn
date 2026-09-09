# ASPLOS — resume-here handoff (current as of 2026-08-04, post-hero-measurement)

> **2026-08-21: this file is not the live implementation handoff.**
> The Tensor Process production vertical slice is committed (`d1d4a52`–`299970e`).
> Resume from `TENSOR_PROCESS_VERTICAL_SLICE_NEXT_SESSION.md`; do not re-implement.
> Controlling spec:
> `experiments/asplos_tensor_process_production_vertical_slice_protocol_v1.md`.
> Keep this document as density-hero / fleet-fanout memory only.

Feed this to a fresh session on `ut`. It is the up-to-date memory for the ASPLOS
work. Companion docs (current): `ASPLOS_HERO_RESULTS.md` (measured results — the
def-of-record for the hero), `DIRECTION_MEMO.md` / `ASPLOS_PAPER_SKELETON.md` (plan,
but written 2026-08-03 — see "docs needing update" below), `HERO_EXPERIMENT_DESIGN.md`
(hero design; its ⛔ gating finding is SUPERSEDED — real-KV parking now works).
Archived session notes: `docs/archive/`.

## 0. Environment & how to operate (READ FIRST)
- Worktrees: ONE git repo (`~/Djinn`, GitHub origin, default branch `main`) with
  per-branch worktrees. Ours is **`~/Djinn_asplos`** on **`paper/asplos-runtime`**.
  Others: `~/Djinn_nsdi` (paper/nsdi-fabric), `~/Djinn_p2` (integration/pillar2-wire),
  `~/Djinn` (integration/census-audit), a stale a100 worktree (Apr 30).
- Env of record: `source ~/beanstalk-reasoning/.venv/bin/activate` (torch 2.5.1+cu121,
  transformers 5.14.1). NOT `~/Djinn/.venv` (torch 2.9).
- **GPU protocol:** shared box. Take shared `flock -s /tmp/djinn-resource-locks/
  host-performance.lock` + exclusive `flock -x /tmp/djinn-resource-locks/gpuN.lock`.
  Ports 15000–15999. **HAZARD:** a foreign root `VLLM::EngineCore` frequently grabs
  BOTH A100s (~38 GB each) under NO lock — check `nvidia-smi` before launching; do
  NOT kill it. Our runs need ~33 GB free.
- **Leftover-process gotcha:** our `python -c <SERVER_CODE>` children do NOT match
  `pkill -f asplos_fleet_fanout` (different cmdline). Kill by node_id:
  `for p in $(pgrep -f "python -c"); do tr '\0' ' ' </proc/$p/cmdline | grep -q asplos-fleet-fanout && kill -9 $p; done`.
- CPU test suite: `CUDA_VISIBLE_DEVICES='' python -m pytest tests/ -q -m 'not gpu'`
  → 578 passed. Census gate: `python -m pytest tests/state_census/test_audit_decisions.py -q`
  → 11 passed.

## 1. What this session accomplished
Turned the agent-fleet density hero from "cannot be measured" (real-KV parking
unwired) into a working, measured experiment. Commits on `paper/asplos-runtime`
(19 ahead of origin/main, UNPUSHED):
- Real-KV parking: DynamicCache adapter for transformers 5.x + natural phase path
  (`e93c783`, `12ed8de`), bit-exact restore; cap-masquerade removed (`ed3373a`).
- Fleet harness `scripts/asplos_fleet_fanout.py`: N CPU-only ReAct clients,
  djinn-park vs pinned-resident, persistent server + one-time model anchor,
  staggered-arrival mode (`--arrival-window-s`), sustained-agents/$/resume-tail.
- **Four server concurrency bugs root-caused & fixed** (frozen `server.py` via
  census AUTHORIZED_DEVIATIONS; `gpu_serialization.py` non-frozen):
  `17589fe` idempotent coalesced registration; `1ec7ff2` serialize forward;
  `bfbb833` shared GPU-work lock for evict/restore; `38c5f8c` device barrier
  inside the lock (async copies were still racing); `8009cea` harness barrier
  timeout. Result: **0 device-side asserts across ~30 cohorts**.
- Repo cleanup `4a74a8b` (archived session docs, removed scratch).

## 2. The measured competitiveness reality (HONEST — this reframes the paper)
Full detail in `ASPLOS_HERO_RESULTS.md`. Key measured facts (Llama-2-7B, A100-40GB):
- KV = **1.07 GB/session @2048 ctx**; restore ~0.4 s (cheap); parking works
  (djinn parks N idle sessions, pinned parks 0).
- **Prefill spike is ~2 GB, NOT ~13 GB** (Run D diagnostic refuted the artifact
  hypothesis; the meta-sim's 12.8 GB was a plan, not allocation). Scales ~linearly.
- **Baseline is 20 GB for a 13 GB model** (~7 GB VMU/framework overhead) — the real
  ceiling term with KV residency. Diagnose-and-disclose (common-mode; doesn't change
  the djinn/pinned multiple).
- **No raw density multiple yet at the strict 0-failure ceiling** — at 2048 ctx both
  arms cap ~16–24 (synchronized/high-duty runs A/B/C). The measured win so far is
  **robustness**: at overload pinned collapses (0/32) while djinn degrades gracefully.
- **Duty is the latency lever:** djinn p95 20.5 s → 6.1 s from duty 0.4 → 0.1.

## 3. LIVE experiment — the crossover (staggered_v2) — CHECK THIS FIRST on resume
Running (or just finished) on a GPU under flock:
`artifacts/asplos/fleet_fanout_staggered_v2/summary.json`. Staggered arrivals so
djinn's resident KV tracks the ACTIVE set (pinned still accumulates N×KV). Latest
seen: djinn & pinned both 16/16 at N=16, **both 24/24 at N=24** (pinned at 0.8 GB
free = near wall; djinn 1.6 GB free, 21 parked). **Crossover NOT yet reached** —
the decisive N=32/40/48 cohorts were still pending. Check:
```
python3 -c "import json;[print(c['arm'],c['n'],c['n']-c.get('n_failed',0),'/',c['n'],c.get('binding_constraint')) for c in json.load(open('artifacts/asplos/fleet_fanout_staggered_v2/summary.json'))['cohorts']]"
```
**If pinned OOMs ~28–30 while djinn sustains higher → that is the C2 multiple.** Fold
the numbers into `ASPLOS_HERO_RESULTS.md` and update the DIRECTION_MEMO C2 claim.

## 4. Open decisions / next steps (priority order)
1. **Resolve the crossover** (§3). Decides whether C2 is a density multiple or the
   robustness result.
2. **B2 reactive baseline (lead's directive):** the "18 vs 0" robustness win is vs
   NAIVE pinned. The credible control is a reactive pager (vLLM-with-swap / labeled
   reactive-LRU sim). Build this before claiming robustness in the paper.
3. **Merge to main (plan ready, NOT executed).** Branches are a LINEAR chain:
   census-audit ⊂ pillar2-wire ⊂ paper/asplos-runtime, all a pure fast-forward over
   origin/main (0 behind). To consolidate everything-except-nsdi:
   `git push origin paper/asplos-runtime:main` (ff, no conflicts). Excludes nsdi and
   the diverged a100 branch (correct). Run the two gates first. 19 commits unpushed.
4. **KV-dominant config** (alt path to the multiple): small prefill (prompt ~128–256)
   + long decode accumulation, or a bigger card, so KV — not the ~2 GB spike or the
   20 GB baseline — binds → pinned ceiling drops, djinn rises to host-pool bound.
5. Do NOT re-enter the fix loop past MVP (DIRECTION_MEMO §4). Lock claims, then write.

## 5. Hard constraints (unchanged)
- Frozen files (`state_census/audit/inventory.py` FROZEN_SOURCES): server.py,
  model_cache_v23.py, unified_vmu.py, hybrid_executor.py, etc. Any edit EXTENDS the
  AUTHORIZED_DEVIATIONS `reason`, keeps FROZEN_SOURCES digest, recomputes
  `current_sha256` LAST, re-runs `tests/state_census/test_audit_decisions.py`.
- Per-session isolation mandatory (no cross-tenant KV). Red-team #5: no `await`
  inside the forward/hook region. No double-count of host bytes.

## 6. Docs needing update (post-crossover)
- `DIRECTION_MEMO.md` §2 headline ("X× density/$-per-agent") — measured NOT yet
  supported at 2048 ctx; re-scope to the regime + robustness, or to KV-dominant.
- `ASPLOS_PAPER_SKELETON.md` Fig.1/Fig.4 — reflect measured parity + robustness +
  the crossover result; Fig.4 still needs the B2 harness.
- `ASPLOS_HERO_RESULTS.md` — append staggered_v2 crossover once it lands.

## 7. NSDI unblock — separate, concurrent work thread (started 2026-08-05)
A downstream NSDI paper needs three capabilities from this runtime (session
epoch/fencing, retry-safe execution identity, an honest interface ledger) before
it can build a real `WorkerAdapter`. Full brief, current status, and an ordered
plan: **`NSDI_UNBLOCK_NEXT_SESSION.md`** (this repo). **A session may already be
executing that brief concurrently in this same worktree** — check
`git log --oneline -10` and `git status` for `RUNTIME_INTERFACE.md`,
`djinn/server/server.py`, `djinn/server/session_manager.py`,
`djinn/wire/transport/protocol.py`, or `state_census/audit/inventory.py` changes
you don't recognize before starting or re-starting that work, to avoid the
exact multi-writer collision `~/Djinn_nsdi/docs/fabric/N0_INTEGRATION_AUDIT.md`
§5.2 already recorded once against this file. This thread is orthogonal to the
density-hero work above (§1-6) — different files, can proceed in parallel.
