# Exp B on the A40 — duty-cycle sweep + simulated tool-call idle

> **CORRECTED — see `../ERRATA_20260905.md` E2, E3, E4.** "Every dormant session
> is woken at least once" is **false as stated** (192 parked vs 48 restores at
> N=241). The sustainable-density figure is a conditional model, not a measured
> result. Bandwidth figures are GiB/s. Original text preserved.


Measured 2026-09-05. One NVIDIA A40 (44.45 GB usable), host 125 GB / 72 cores,
torch 2.8.0, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
Driven through the production `HostSwapPool` (real pinned host alloc, real
D2H/H2D DMA) and real per-session GPU KV tensors of correct geometry.

**A40-appropriate configuration.** The paper's numbers were taken on L4/H100.
Nothing here reproduces those. This is sized for the card we have: a 7B model
(13.5 GB fp16 weights) at seq_len 1024 → **512 MB KV per session**, which puts
both the resident baseline and the swap arm in a measurable range on 44.45 GB.

**Cap override.** The shipped default `MAX_SWAPPED_SESSIONS = 100`
(`djinn/server/host_swap_pool_v2.py:37`) is env-overridable, and the source says
why: so a density run reports "a real bound, not this constant — the *cap
masquerade* the hero design forbids." A first sweep that failed to set it
produced N = 100/(1−af) at every duty cycle, i.e. it measured the constant. All
results below set `DJINN_MAX_SWAPPED_SESSIONS=100000` so a **memory** bound binds.

## 1. Density vs duty cycle

`--active-fraction` = fraction of sessions resident; the rest are parked on the
host and every one is woken at least once by the rotation phase.

| active_fraction | djinn | pinned | ratio | what actually bound djinn |
|---|---|---|---|---|
| 0.05 | 203 | 60 | 3.38× | host pinned pool (96 GB) |
| 0.10 | 214 | 60 | 3.57× | host pinned pool |
| **0.20** | **241** | 60 | **4.02×** | host pinned pool |
| 0.40 | 150 | 61 | 2.46× | **GPU** — resident working set |

Boundaries are binary-search refined; every failure is a real
`torch.cuda.OutOfMemoryError` or a real swap rejection.

The curve has a peak, and that is the point. Below ~0.28 duty cycle the binding
resource is **host pinned memory**; above it, the resident working set exhausts
**VRAM** and density collapses. Predicted from the memory model as
min(96/(0.5·(1−af)), 61.9/af) = 202 / 213 / 240 / 154; measured 203 / 214 / 241 / 150.
The mechanism is understood, not merely observed.

At seq_len 2048 (1024 MB KV/session) the same experiment gives djinn 126 vs
pinned 30 (4.20×), host- and cap-bound together.

## 2. Simulated tool-call idle

N fixed at 160 (well below the 241 ceiling), active_fraction 0.20, 32 rotations.
`--think-ms` sleeps **before** each restore — the agent sitting in its tool call;
`--burst-ms 50` is the compute after waking.

| think_ms (tool call) | restore P50 | mean | P95 | resume tax as % of the tool call |
|---|---|---|---|---|
| 0 | 24.0 ms | 37.1 | 27.5 | — |
| 100 | 24.3 ms | 37.5 | 27.3 | **24%** |
| 500 | 25.4 ms | 39.4 | 32.9 | **5.1%** |
| 2000 | 31.6 ms | 43.9 | 35.0 | **1.6%** |

Two readings. Restore latency degrades only mildly with idle duration
(24.0 → 31.6 ms P50 as idle goes 0 → 2 s; pinned buffers stay warm). And the
"zero-overhead dormancy" claim has an **envelope**: parking pays at realistic
tool-call durations (1.6–5% of a 0.5–2 s call) and does **not** pay for
sub-100 ms tool calls, where a 24 ms resume is a quarter of the idle window.
That envelope is a result worth stating, not a caveat to bury.

## 3. Bearing on the paper's claims

| paper claim | status on the A40 |
|---|---|
| I6/E8 "80 concurrent agents where baselines OOM at 48" | **Replace.** The shape survives; the numbers do not. Measured 241 vs 60 (4.02×) at af 0.2 / seq 1024, or 126 vs 30 at seq 2048. Now measured rather than asserted, with the binding resource named at each point. |
| A4 "zero-overhead dormancy" | **Narrow.** Not zero: 24–32 ms per resume. Defensible as 1.6–5% of a realistic tool call; false for sub-100 ms calls. |
| D12 "20 GB KV ≈ 800 ms" | **Consistent.** 512 MB in 24–32 ms ⇒ 16–21 GB/s ⇒ ~1 s for 20 GB. |

## 4. What this still does not establish

- **No model executes.** Correctly-sized real GPU buffers, real KV geometry,
  real DMA — but no prefill or decode. This is capacity + swap mechanism, not
  end-to-end agent serving, and it says nothing about tokens/s or quality.
- **`think_ms` is a serialized sleep, not an arrival process.** It paces the
  rotation; it does not test queueing under concurrent returns. Whether restores
  keep up when many agents return at once is still untested.
- **Baselines.** `pinned` shares weights and keeps all KV resident — a stronger
  baseline than a stateless engine here — but OSDI reviewer D asked by name for
  Clockwork / AlpaServe or an LRU ablation. Neither was run.
- **n = 1 per point**, single node, single GPU, one model geometry (MHA). A GQA
  model (4–8× smaller KV) would change the density arithmetic substantially and
  was not measured.

## Artifacts
`results_sweep/expB_llama-2-7b_*_s1024_af{0.05,0.1,0.2,0.4}.json|csv`
`results_temporal/expB_llama-2-7b_*_think{0,100,500,2000}.json|csv`
`results/` — earlier seq-2048 3-arm run (djinn 126 / pinned 30 / process <4)
