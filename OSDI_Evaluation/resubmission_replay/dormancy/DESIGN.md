# Dormancy multiplexing experiment — design

**What this tests:** the claim the abstract leads with and §6 never measures —
that \sys "eliminates the parking lot effect by multiplexing interactive
sessions with zero-overhead dormancy."

§6.1 measures multi-model *switching*; §6.2 measures capacity; §6.3 measures
white-box debugging. None of them puts many sessions on one GPU and lets them
go idle, which is the workload the abstract describes.

---

## 1. The claim, stated so it can fail

> On one A40, for `N` interactive sessions sharing one model with think time
> `T`, Djinn sustains a larger `N` within a fixed latency SLO than (a) one
> process per session and (b) vLLM — and the margin over vLLM grows with `T`.

**Falsified if** Djinn's `N_max` is less than or equal to vLLM's at every `T`
tested. That outcome must be reported, not re-parameterised away.

## 2. Why the margin over vLLM should exist — the mechanism, before any run

Both systems share weights. The difference is what happens to a session's KV
when memory runs short.

| | on memory pressure | cost to resume |
|---|---|---|
| vLLM | evicts the prefix from its APC / preempts the sequence | **recompute**: full prefill of the prefix |
| Djinn | parks the Data segment to host (`IO_WAIT`) | **restore**: PCIe transfer |

For Mistral-7B at 8192 context these are not close:

- KV per session = 2 · 32 layers · 8 kv-heads · 128 dim · 8192 tok · 2 B = **1.074 GB**
- restore at the measured 20 GB/s H2D = **~54 ms**
- prefill of 8192 tokens ≈ 2 · 7e9 · 8192 FLOPs ÷ ~150 TFLOP/s = **~765 ms**, optimistic

**Recompute costs roughly 14× a restore**, and the ratio grows with context
length because prefill is O(ctx) compute while restore is O(ctx) bytes over a
link that is not the bottleneck. This is the structural reason the experiment
should work, and it is checkable on paper before anyone writes code.

## 3. Expected capacity, from geometry

| arm | per-session VRAM | sessions on a 48.3 GB A40 |
|---|---|---|
| one process per session | 14.48 GB weights + 1.07 KV + ~0.3 ctx | **3** |
| vLLM | 1.07 GB KV (weights shared) | **~29** |
| Djinn, sessions idle | 0 GB (Data parked to host) | **host-pool bound, ~90+** |

The one-process arm is not a straw man: it is the measured status quo. On a401,
18 processes held 86.5 % of an A40 at 0 % utilisation.

## 4. Arms, and how to configure them fairly

**A. Process-per-session.** One Python process per session, model loaded, KV
held. This is the parking lot. Expect OOM at N≈3; record the exact failure.

**A'. Process-per-session under CUDA MPS.** Include this. MPS shares one server
context and is the first objection a reviewer raises. It removes the per-process
context tax but not the per-process weight copy, so it should fail at the same
N≈3. Measuring it closes the objection instead of arguing about it.

**B. vLLM, stock.** One engine, `--enable-prefix-caching`,
`--gpu-memory-utilization` tuned to the highest value that does not OOM at N=1.
Preemption and recomputation are *legal and expected* — do not disable them. A
session's turns are separate requests sharing a prefix; vLLM's APC entry is its
dormant-session equivalent.

**B'. vLLM with an external KV tier (REQUIRED — this is the real incumbent).**
Stock vLLM is not the strongest baseline for this workload, and running only
against it would produce a number that dies in review.

`--swap-space` is *not* the right control either, and it is worth being precise
about why: it swaps **preempted running sequences**. A session idling between
turns is not running. Its state lives as an **APC prefix entry**, and when APC
evicts under pressure, stock vLLM *frees* those blocks rather than swapping
them — which is exactly why the recompute cost in §2 appears. So `swap_space`
does not cover the case this experiment is about.

The true equivalent of parking is an external KV tier: vLLM 0.28 ships
`vllm/distributed/kv_transfer/kv_connector` plus `model_executor/offloader/`,
and LMCache is the usual connector. Configure it with the **same declared host
budget** Djinn receives, and record the connector and its version.

Against B' the §2 mechanism argument **does not apply**: both systems move KV
over PCIe, and "transfer beats recompute" stops being the claim. Three
differences remain, and they are what this experiment actually measures:

1. **Proactive versus reactive.** Djinn parks on declared dormancy, before
   pressure exists. vLLM evicts under pressure, by **LRU**. With think times
   spread over seconds to an hour, recency is a poor predictor of who returns
   next; the phase signal is ground truth.
2. **Zero versus evictable.** A parked session holds **0 GPU bytes**
   immediately. A vLLM idle session holds APC blocks that are merely *eligible*
   for eviction — still resident until pressure arrives. Metric 1 shows this
   directly.
3. **Typed guarantee versus best effort.** A park is leased and its restore is
   contractual. APC is best-effort, and a client cannot ask whether its prefix
   survived.

**Pre-registered expectation.** A large capacity gap over B at large `T`; a
substantially narrower gap over B', possibly a tie on `N_max`, with any
remaining Djinn advantage in **tail latency at the knee** (no recompute spike
for a session that was about to return) and in idle GPU bytes. If `N_max` ties
B', the honest headline is "declared dormancy matches a tuned external KV tier
without requiring one, with a typed guarantee and zero idle residency" — which
is a weaker claim than a win and still more than C2 has today.

**C. Djinn, declared dormancy.** One server. Clients call
`djinn.signal_phase("IO_WAIT")` before sleeping and `signal_phase("COMPUTE")` on
wake (`djinn/handlers/agent_handler.py`). Same model revision, dtype and
attention implementation as the other arms.

**C'. Djinn, inferred dormancy (no client signal).** Same server, idleness
detected by timeout via `djinn/server/semantic_idle_detector.py`, with no phase
call from the client.

C' exists because C is otherwise open to the obvious objection that Djinn is
*told* when each session goes idle while vLLM must infer it. Two things answer
that, and the arm makes both measurable rather than argued:

- The signal is not privileged information. In agentic workloads the framework
  already knows it is making a tool call; hooking that is a framework-level
  integration, and `signal_phase` is its proof of concept. What vLLM lacks is
  not the knowledge but an **interface** — "I will be idle for ~15 s" is
  unrepresentable in an OpenAI-compatible request. That interface gap is a
  contribution in its own right and should be claimed as one.
- Until that hook exists, C' bounds what dormancy is worth without it. The gap
  between C and C' **is** the value of the declaration, and it is better
  reported as a measured quantity than assumed to be zero or assumed to be all
  of it.

**Fairness rules, fixed before running:**
- identical model, revision, dtype, prompts and generated-token counts
- exclusive GPU; no other compute process (assert via `nvidia-smi`)
- the host memory pool available to Djinn is **declared and reported**, because
  its capacity is host-bound; vLLM gets the same host budget for any offload it
  supports
- every arm's failure mode is recorded verbatim, not summarised as "failed"

## 5. Workload

One session = `K = 5` turns. Each turn: submit an 8192-token prompt (the frozen
B1 fixture is already in-tree and reusable), generate `G = 32` tokens, then idle
for `T`. Turn `i+1` submits the previous turns' output plus a fixed suffix, so
the prefix genuinely grows and genuinely must persist.

**Do not assume `T`. Sweep it:** `T ∈ {1 s, 10 s, 60 s, 600 s, 3600 s}`.

The sweep *is* the science. At `T = 1 s` restore demand is `N/T` and the path
saturates — Djinn should lose or tie, and that must be shown. At `T = 600 s` the
restore path is idle and memory binds, which is where the claim lives. Reporting
the crossover is what makes it credible; picking one `T` is what makes it
rhetoric.

## 6. Metrics

**Primary — `N_max(arm, T)`:** the largest `N` where every session completes all
`K` turns and p99 turn latency ≤ SLO. Use SLO = 3× the arm's own single-session
p99, so no arm is judged against another's constant factors.

`N_max` is a feasibility metric: it is hard to game, it is what C2 asks for, and
it does not depend on a latency delta that reviewers will argue about.

**Secondary:**
1. GPU bytes per idle session (`nvidia-smi` + the arm's own accounting)
2. p50/p99 turn latency vs `N` — **the cliff is the result.** vLLM should show a
   sharp knee when APC starts evicting and turns become recomputes; Djinn should
   show a smaller step when parking begins.
3. restore-path utilisation `N(1−af)/T` against `1/restore_ms`, so the
   bandwidth-bound regime is identified rather than inferred
4. per-arm failure mode at `N_max + 1`

## 7. Protocol

```
for arm in (A, A', B, B', C, C'):
  for T in (1, 10, 60, 600, 3600):
    N_lo, N_hi = 1, 128
    binary search N:
      run(arm, N, T, K=5, G=32)
      ok = (no session failed) and (p99 turn latency <= SLO)
    record N_max, latency curve, memory, failure mode
```

Each cell is one fresh process per arm. Warm the page cache for the checkpoint
before the first cell so no arm pays another's disk reads. Record
`nvidia-smi --query-compute-apps` before and after every cell and refuse to run
if anything else holds the device.

## 8. What would make this not work, stated up front

- **`T` too small everywhere.** Then the restore path binds and Djinn's
  advantage never appears. Mitigated by sweeping to 3600 s.
- **Context too short.** At 512 tokens, recompute is ~48 ms and restore ~3 ms —
  the ratio holds but both are small, and vLLM's simpler path may win on
  constants. 8192 is chosen because it is where the mechanism separates and it
  matches an existing frozen fixture.
- **Djinn's host pool is the real limit**, not its mechanism. That is a legitimate
  result and must be reported as such — "Djinn is host-memory bound at N=93" is
  an honest ceiling, not a failure.
- **vLLM offloads KV too — it does; this is now arm B', not a contingency.**
  The installed engine is vLLM 0.28.0 with `kv_transfer/kv_connector` and
  `model_executor/offloader/`. The claim therefore narrows by construction to
  proactive-versus-reactive, zero-versus-evictable, and typed-versus-best-effort.
  Plan for the narrowed claim rather than discovering it in review.
- **Wall clock.** `K=5` turns at `T=3600 s` is five hours per session, so one
  binary-search cell is five hours and that row alone is roughly six days across
  six arms. Either stagger session phase so a cell is bounded by its active
  window rather than by `K x T`, or treat `T=3600` as a single confirmatory
  point at the `N` found at `T=600`. Decide this before scheduling, or the
  schedule decides the science.

## 9. Deliverable

One table, `N_max` by arm × `T`, plus one latency-vs-`N` figure per `T` showing
where each arm's cliff is. If Djinn's column is not larger than vLLM's at large
`T`, the dormancy claim does not hold and the paper should say so.
