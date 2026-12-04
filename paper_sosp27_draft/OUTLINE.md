# OSDI'27 paper outline (working; code frozen at integration d5c85e8 = asplos-resubmission be2c22e)

Source of truth for every claim and number: ../CLAIMS_EVIDENCE_20261201.md. Nothing in ../paper_vs_code_20261201/FINAL.md's withdrawn list may appear. All results are labelled as measured on one A40 with scripted clients and synthetic token ids.

## Thesis (one sentence)
Tenants that need a model's internals (activations, interventions, kept context) can share one GPU and one copy of the weights if the runtime owns their per-session tensor state as leased far memory: exact under concurrency, parking and faults, and admitted fail-closed.

## Sections, claims and evidence
1. Introduction (1.25 pp). Who: interpretability/eval researchers, notebook users, agents with hooks, on shared large models (motivation: MOTIVATION_EMERGING_WORKLOADS_20261130.md). Problem: such tenants hold large, mutable, per-session state (KV, captures) between low-duty-cycle steps; today they either duplicate weights (process per tenant), recompute (stateless hook service, NDIF), or lose internals (serving engines). Djinn: one shared weight copy; per-session state owned by the runtime under leases and epochs; exact park/restore to pinned host memory; typed refusals. Contributions; headline results (C1, C3, C2, C4); what we do not claim (speed-up; agent serving).
2. Background and motivation (1 pp). Tensor-level tenants and their state (KV of a 7k-token prefix ~0.94 GB; captures MBs); duty cycles; why server-held mutable state (6-7x per step vs recomputing a 7k prefix: statetenant THEORY); why the obvious options fall short (table: per-process, stateless hook service, prefix cache, serving engine) - including that an offloading prefix cache gets the economics for IMMUTABLE prefixes, but not mutable per-session state or exact ownership.
3. Design (3 pp).
   3.1 Tenant model and API: sessions, model steps, probes on a kept prefix, capture/patch directives (with return and inline values), phase hints (IO_WAIT/COMPUTE). Explicit, not automatic, retention.
   3.2 Ownership contract: leases, epochs, request holds, model-step ledger (exactly-once commit, replay of a lost reply, typed never-executed refusals), park tickets, publication guard. Invariants (list) and how each is enforced.
   3.3 Exact placement: park/restore of KV and persistent state to bounded pinned host memory; tickets; client phases; server pressure parking and idle parking (KV-only background parks, allocator flush off the request path); requests wait out server parks.
   3.4 Admission: byte ledger with next-turn guarantees, shape-aware workspace estimator, typed refusals instead of OOM; what "no OOM" does and does not mean.
   3.5 Execution: one serialized executor per GPU (a stated limit; no batching).
4. Implementation (0.75 pp). PyTorch/transformers, server, client, sizes; pinned slab; chunked transfers; what is not built.
5. Evaluation (4 pp).
   Setup: A40, Llama-3-8B and Llama-2-7B fp16, workloads (12 stateful tensor tenants, 7,168/2,048-token prefixes, think ~30 s, capture/patch mix), budgets via a ballast, baselines (offloading prefix-cache hook service, stateless hook service, vLLM+LMCache for agents), metric (share of steps within s x the isolated step), development caveats.
   5.1 Exactness under concurrency and parking (Table: x-r3, x7) [C1a]
   5.2 Faults (Table: contract c-r1..c-r4) and why baselines avoid them (no mutable server state) [C1b]
   5.3 Density and latency under a memory budget (Fig: slowdown CDFs, 3 seeds, Llama-3-8B; Llama-2-7B; Table: sweep) [C2]
   5.4 Tenants that never signal idleness: robustness (G1 -> G4 progression as a short paragraph or small table) [robustness]
   5.5 Where the time goes (cost breakdown: forward, restore, RPC, protocol; why 1.5x fails on short steps) [C4]
   5.6 Boundary: busy agents (compbase) [negative result]
6. Related work (1 pp): GPU sharing (MPS, MIG, Salus, AntMan, Gandiva, TGS, Orion, Prism), KV management (InferCept, Continuum, LMCache, CachedAttention, Pensieve), far memory (AIFM, Fastswap), leases (Gray & Cheriton), interpretability infrastructure (NDIF/nnsight, TransformerLens).
7. Discussion and limitations (0.5 pp): one GPU type; synthetic token ids (exactness independent of values); serialized execution caps active tenants; no adversarial memory stress; no real interpretability traces; never-signals 1.5x gap.

## Figures and tables (data from data/*.csv, made by scripts/make_data.py from sealed runs)
- T1 options vs requirements (text).
- F1 architecture (to draw).
- T2 exactness results (exactidle x-r3, eval7b x7).
- T3 fault scenarios (contract).
- F2 slowdown CDFs: (a) Llama-3-8B pooled over 3 seeds, three arms; (b) Llama-2-7B.
- T4 sweep and seeds (attainment at 1.5x / 2x).
- F3 per-step cost breakdown (d-time, d-rst, p-kvflush) - stacked bars.
- T5 compbase boundary (busy agents).
