# Hero experiment design — CPU agent fleet over a shared GPU pool

Date: 2026-08-03. Synthesized from the design workflow (infra / baselines /
workload agents, all high-confidence, grounded in code + measured artifacts).
This is the design of record; the harness is `scripts/asplos_fleet_fanout.py`.

## ⛔ GATING FINDING (2026-08-03, measured) — real-KV parking is NOT wired
Before building the harness I probed the hero's non-negotiable (real per-session
KV parking). Measured (`scripts/kv_park_probe.py`, `artifacts/asplos/kv_park_probe.json`,
distilgpt2, gpu0): after a **real forward** the worker holds 72.1 MB and
`signal_phase("IO_WAIT")` drops it **0.0 MB** — the model's KV does **not** park.
The **control** (an explicit `djinn.persist(64 MiB)` in the same session) parks
cleanly: 72.1 → 8.1 MB. So the parking primitive works, but only for explicit
`djinn.persist` handles in `persistent_state_store`; a real forward's
`past_key_values` go to a separate `kv_manager` (`server.py:2866 update_kv`) that
`park_session`/IO_WAIT never touches (`persistent_state_store.park_session` parks
`_session_entries` only).

**Consequence:** the hero as designed cannot be measured today. It requires a
PLUMBING build — bridge per-session model KV (`kv_manager`) into the parkable
`persistent_state_store` so IO_WAIT parks the *real* KV and COMPUTE restores it
into the next forward, with a correctness check (restored-KV forward == resident
reference). This is frozen `server.py` + `kv_manager` territory (deviation +
must preserve isolation), and is the true next step for a real-KV hero.

**This also explains the OSDI density history:** the old "80 agents" result parked
*synthetic* KV-sized tensors through the explicit-persist primitive — exactly the
synthetic KV the red-team downgraded. The real-KV mechanism the hero needs has
never existed. Decision required (see report): (A) build the KV-parking bridge
(frozen, substantial, the honest path), or (B) re-scope the hero.

`kv_park_probe.py` is the regression gate: real-KV parked-delta must become
non-trivial (and match the explicit-persist control) once the bridge is built.

## The claim (DIRECTION_MEMO v2 §2, the hero)
> A fleet of **N CPU-only agent clients** shares **M GPUs** at **X× the sustained
> agents / $-per-agent** of a pinned-resident baseline, because the client is
> GPU-free (no per-client GPU) **and** idle session state parks transparently
> off-GPU. Converts the GPU-free client from an enforced invariant to a *measured*
> contribution.

## Non-negotiables (learned from the OSDI red-team)
1. **REAL per-session KV.** Real model forward → real `past_key_values` flowing
   through the real park/restore path. The old expB harness fakes KV (real
   geometry/DMA, random contents; `--real-model` is dead code) — that synthetic KV
   is exactly what the red-team used to downgrade OSDI Exp1, and it guts C4
   (reproducibility/trust). Real KV or nothing.
2. **No reused/unmeasured numbers.** The OSDI "80 agents vs vLLM's 48" was never
   backed by a concurrent-density experiment (osdi_review.txt:243). Ship a fresh
   measured curve or nothing.
3. **Metric = sustained-agents-per-GPU and $/agent under a p95 per-turn SLO.**
   NEVER tokens/sec (we concede continuous batching to vLLM by design; do not
   table it).
4. **Scope the regime.** The win is idle-driven (pressure + high idle fraction).
   At duty→1.0 Djinn ≈ pinned — publish the duty-cycle sensitivity so the win is
   visibly idle-driven, not claimed universal (H100_RUN_HANDOFF prelim: no-pressure
   pinned=128 vs djinn=32 — the honest boundary).
5. **No cap masquerade.** `MAX_SWAPPED_SESSIONS` and the pinned host pool
   (`DJINN_PERSISTENT_HOST_CAPACITY_GB`) must be set so the measured ceiling is a
   real memory boundary, not a hardcoded constant. Report the binding constraint.

## Workload
Per CPU-only client, a ReAct loop: **Reason** (GPU: decode 32–128 tok) →
**Act** (tool-call sleep = think-time, no GPU held; on entry `signal_phase("IO_WAIT")`
→ proactive park of this session's KV to host) → **Observe** (`signal_phase("COMPUTE")`
→ restore KV, prefill tool result, decode). Think-time uniform(10,20s) (tool calls
dominate wall time). **Duty cycle (active_fraction)** headline **0.1–0.2**, swept
0.05→1.0 as the sensitivity axis.
- **Model:** `NousResearch/Llama-2-7b-hf` (MHA ⇒ ~1 GB KV/session @2048 ctx, so
  VRAM pressure bites at a realistic low N; ungated, already cached on ut).
- **Two driving modes:** (a) **ramp N** for the clean ceiling curve (this session);
  (b) realized **Poisson arrivals** (λ) for the thundering-herd robustness run (later).

## Arms
- **Djinn (proactive park):** shared resident weights; each idle session's KV parks
  to the host pool on `IO_WAIT`, restored on `COMPUTE` (measured 47 ms / 512 MiB;
  frees VRAM to 0 while parked).
- **B1 — pinned-resident (Fig.1 hero baseline):** shared weights, every session's KV
  stays resident in VRAM. Structural ceiling = (VRAM − weights) / KV-per-session.
  Honest, single-node, no external harness. **This is the headline curve.**
- **B2 — reactive paging (Fig.4, separate):** vLLM-with-swap OR InferCept. vLLM is
  **not installed and incompatible** with the env of record (torch 2.5.1+cu121 /
  transformers 5.14.1 → needs vLLM ~0.6.4–0.7.3, which rejects transformers 5.x).
  Honest path: real vLLM in an **isolated venv on gpu1/na2 under exclusive lock**
  (swap **ON** — never claim OOM; frame as proactive-hide-resume vs reactive-
  recompute/block, measured as resume-tail-at-density), or a **labeled reactive-LRU
  simulator** on the in-repo `ModelLRUPolicy`. Deferred; not required for Fig.1.

## Metric + hero figure (Fig.1)
- x = offered concurrent agents N; y = **sustained agents** meeting a p95 per-turn
  SLO (and a companion $/agent = GPUs·price ÷ sustained-agents panel).
- Curves: **Djinn** (rises to the host-pool bound) vs **pinned-resident** (caps at
  the VRAM/KV ceiling). The gap at the pinned cap is the headline multiple.
- Plus the **duty-cycle sensitivity** panel (win vs active_fraction) and a
  **restore-tail-at-density** panel (p50/p95 resume as N grows) grounding the 47 ms.

## N ceiling (compute + measure, don't assume)
`N = N_active + N_parked`. `N_active(per GPU) = (HBM_usable − weights) / KV_active`;
`N_parked = DJINN_PERSISTENT_HOST_CAPACITY_GB / KV_per_session` (pinned). Measure
per-session KV bytes, steady client RSS, and set the pinned pool deliberately (it's
non-pageable). Report which bound binds. Client host-RAM is not binding (~366 GB
free ⇒ 700+ clients at ~0.5 GB RSS).

## Scale / hardware (staged)
- **This session: M=1** (one A100-40GB on **gpu0**), ramp-N, Djinn vs pinned —
  isolates the fan-out curve. gpu1 left free for the parallel agent.
- **Later: M=2** homogeneous A100 pool = 2 server processes (client k → server
  k mod M; server is single-GPU-per-process, `server.py:564`). Cross-host A40
  needs the dormant `GlobalFleetCoordinator` — defer.

## Success / falsification
- **Success:** at the pressure regime + idle-heavy duty (≤0.2), Djinn sustains
  ≥2× the pinned ceiling of agents/GPU at the SLO, with p95 resume flat (~tens of
  ms) as N grows, and the ceiling is the host pool (reported), not a hardcoded cap.
- **Falsified / scoped-out if:** the win vanishes as duty→1 (expected — publish it),
  or the ceiling equals `MAX_SWAPPED_SESSIONS` (fix the cap, re-run), or real-KV
  correctness drifts (streamed/parked KV must match a resident reference).

## Build plan (`scripts/asplos_fleet_fanout.py`, non-frozen, my lane)
Fork `asplos_m0_persistent_parking.py` (already: boot production DjinnServer,
spawn CPU-only client subprocesses, in-worker `persistent_state_store.stats()` +
cuda-mem sampling, lock protocol). Generalize 2→N clients with dynamic ports; add
a real-KV ReAct client (real Llama-2-7B `past_key_values` via the real-model path,
parked on IO_WAIT); add the pinned arm; ramp N to the ceiling; emit the Fig.1 data.
