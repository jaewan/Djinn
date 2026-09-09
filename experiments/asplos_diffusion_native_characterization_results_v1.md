# Diffusion fallback — native characterization and analytical opportunity gate

Screen: `experiments/asplos_diffusion_fallback_screen_v1_1.md`
(SHA-256 `dea1e8fd48bcc48b3bd6fb2c40ff52f71bcac78a42e7091a93367c405797015e`),
steps 1 and 2 of §5. Status: `evidence_only`.

**No Djinn and no Ray were run.** This is native characterization only, so the
opportunity gate can be applied before either arm exists.

Artifact: `artifacts/asplos/diffusion_native_20260818`. Scripts:
`scripts/asplos_diffusion_native_characterization.py`,
`scripts/asplos_diffusion_attention_state.py`. Model
`stable-diffusion-v1-5/stable-diffusion-v1-5` @ `451f4fe1…`, fp16, one A40,
50 denoising steps, resume point step 25, seed 20260818.

## 1. Immutable, shareable model state

| component | bytes |
|---|---:|
| UNet | 1,719,041,928 |
| text encoder | 246,120,960 |
| VAE | 167,307,726 |
| **total** | **2,132,470,614** (2.13 GB) |

Native timing: full generation 2.632 s; denoise-only 1.926 s.

## 2. Two workflow variants, and they differ by five orders of magnitude

The screen's question 1 — is private mutable state substantial relative to shared
model state — has **two different answers** depending on which editing method the
workflow uses. Both are recorded; neither is selected here.

### Variant A — partial denoising restart (latent-only)

The user generates, observes, then resumes from a mid-denoising latent with a
modified prompt or guidance.

| quantity | value |
|---|---:|
| persistent private state (latent, `[1,4,64,64]` fp16) | **32,768 B** |
| private state / model state | **0.0015%** |
| full 50-step trajectory if every latent were kept | 1,638,400 B (0.077%) |
| text embedding, if carried | 118,272 B |
| recompute avoided by resuming at step 25 | **0.963 s** |
| transfer time for the state at 1 GB/s / 100 MB/s / 10 MB/s | 0.033 ms / 0.33 ms / 3.3 ms |

### Variant B — attention-map caching (prompt-to-prompt / attention injection)

The user's second edit reuses the first run's cross-attention maps to preserve
structure while changing content. This is a published, real editing method, and
it is the workload's best case for Djinn.

| quantity | value |
|---|---:|
| cross-attention sites per step | 16 |
| cached attention bytes, one step | 67,717,816 B (67.7 MB) |
| cached attention bytes, all 50 steps | **3,385,890,816 B (3.39 GB)** |
| private state / model state | **158.8%** |
| one step / model state | 3.18% |

**Provenance caveat, stated because it matters.** The Variant B figure is
*analytical*, computed from the observed cross-attention input shapes as
`batch x heads x queries x 77 x 2` bytes. It is the size of the attention
probability matrices a prompt-to-prompt workflow **explicitly caches**. It is not
a measurement of allocator traffic during an ordinary forward: with SDPA or
FlashAttention those matrices are never materialised. So Variant B's state exists
because the *editing method* stores it, not because the model produces it.

## 3. Analytical opportunity gate (screen §6)

| input | Variant A | Variant B |
|---|---:|---:|
| persistent private-state bytes | 32,768 | 3,385,890,816 |
| model / immutable bytes | 2,132,470,614 | 2,132,470,614 |
| measured native recompute time avoided | 0.963 s | up to 1.926 s (full denoise) |
| minimum unavoidable transfer if state is not retained | 32,768 B | 3.39 GB |
| expected transfer time at 1 GB/s | 0.033 ms | **3.39 s** |
| sessions before private state rivals model bytes | ~65,000 | **~0.63** |
| static upper bound on Djinn improvement over a client-holds-state strategy | **3.3 ms** (worst link) | seconds, and GPU-memory-bound |

### Verdicts

**Variant A fails the gate. K1 and K7 both fire.**
Private state is 0.0015% of model state — two to three orders of magnitude worse
than activation intervention's 0.63–5.05%, which was already judged too small.
The entire quantity Djinn could avoid moving is 32 KB, costing at most 3.3 ms on a
slow link against 0.963 s of avoided recompute. Retention beats recompute, but
retention is available to any arm; the *transfer* Djinn uniquely avoids is 0.34% of
the recompute it shares with every competitor. The upper bound cannot affect a
user-visible endpoint.

**Variant B passes the gate.** Private state is 1.59× the model, moving it costs
~3.39 s at 1 GB/s — comparable to or worse than simply recomputing the 1.93 s
denoise — and a single 46 GB A40 holds only about a dozen such caches alongside
the shared 2.13 GB model. Here state size, transfer cost, and concurrency
pressure are all real, and lifecycle control over where that state lives is a
genuine systems question.

## 4. What this does and does not license

It licenses continuing the screen **only for Variant B**, and only through the
remaining kill criteria in the frozen order: K2 (can the edit sequence be bundled
before observing intermediate output?), K3 (do ComfyUI-style graph servers or
diffusers already retain attention state server-side?), K5 (is the consequential
execution only fixed model methods?), K6 (credible idle), and above all **K4** —
whether the strongest *programmable* Ray actor reproduces the lifecycle at
comparable effort, which is what killed activation intervention.

It does **not** license implementing or tuning Djinn. Per screen §5 the Ray arm is
built first, at step 4, and Djinn last at step 6.

Two honest cautions carried forward:

1. Variant B's state exists because the editing method caches it. A reviewer will
   ask whether a practitioner would cache all 50 steps or only a few; at one step
   the state is 67.7 MB (3.18% of model), which is back in the same regime that
   was already judged insufficient. **The number of cached steps is therefore a
   load-bearing workload parameter and must be justified from the method, not
   chosen to maximise the opportunity.**
2. Nothing here establishes natural idle. The application-level idle evidence
   remains as weak as it was for activation intervention, and NotebookOS's
   class-level observation may not be transferred to this workflow.

---

# CORRECTION AND STOP DECISION — 2026-08-18, same day

## 5. Variant B's opportunity was an artifact of my measurement

§2's Variant B figure is **withdrawn**. The original is preserved rather than
deleted:

> ~~cached attention bytes, all 50 steps: 3,385,890,816 B (3.39 GB), private
> state / model state 158.8%~~ — *withdrawn: summed over time, unfiltered.*

Audited against the canonical implementation
(`huggingface/diffusers`, `examples/community/pipeline_prompt2prompt.py`) and
re-measured (`scripts/asplos_diffusion_p2p_live_state.py`, artifact
`artifacts/asplos/diffusion_p2p_live_state_20260818`), the figure was wrong in
two independent ways.

**Temporal overcounting.** `AttentionStore.between_steps()` **adds** `step_store`
into `attention_store` and then clears `step_store`; `get_average_attention()`
divides by `cur_step`. The live set is therefore **one accumulated tensor per
site**, not one per site per step. Multiplying by 50 measured a quantity that
never simultaneously exists.

**Spatial overcounting.** `forward()` stores only when `attn.shape[1] <= 32**2`,
explicitly to avoid memory overhead. Measured query lengths are 64, 256, 1024 and
4096; the 4096 sites are excluded. **5 of 16 cross-attention sites are never
retained.**

### Corrected measurement

| quantity | value |
|---|---:|
| cross-attention sites total | 16 |
| sites kept by the canonical spatial filter | 11 |
| sites excluded (query length 4096) | 5 |
| unfiltered, one step | 66,390,016 B |
| **canonical live state (accumulated, filtered)** | **15,927,296 B (15.2 MB)** |
| canonical live state / model state | **0.747%** |
| withdrawn figure | 3,319,500,800 B |
| **overcount factor** | **208×** |

## 6. Two independent stop conditions now hold

**K1 fires.** Canonical live state is 15.2 MB against 2.13 GB of model — **0.747%**,
squarely inside the 0.63–5.05% regime that was already judged insufficient when
activation intervention was demoted. Variant B is not structurally different from
Variant A after all; it only appeared so because of the 208× overcount.

**K2 fires, independently.** The canonical pipeline runs **source and target
prompts batched together in a single call**, with attention control slicing
`attn[:h//2]` for source and `attn[h//2:]` for target. The canonical edit
therefore contains **no human boundary between producing the source maps and
consuming them**: the whole computation is predeclared and pre-bundleable. The
adaptive boundary the screen requires is not naturally present in this workflow.

Either condition alone stops diffusion. Both hold.

### The deletion plant is moot, and that is recorded rather than skipped

Screen §5 called for a plant that discards each retained tensor and checks
whether a later adaptive edit changes or becomes impossible. That test presupposes
a later adaptive edit. K2 establishes there is none in the canonical workflow, so
the plant has no boundary to probe. It is not run, and it is not counted as
passed.

### On the 50-step cross-request cache

A cache retaining all per-step source maps for later, independently chosen edits
would be **a proposed optimisation, not the canonical workflow**. Under the
screen's rules it may not be used as the primary ASPLOS workload without separate
evidence that practitioners perform it, that reuse reproduces canonical outputs,
and that a 3.39 GB-per-session HBM cost is worthwhile against 1.93 s of
recomputation. It would also motivate an eviction/recompute policy — a resource
management thesis, not evidence for transparent persistence. No such evidence was
sought, because inventing the workflow to fit the mechanism is precisely what the
frozen screen exists to prevent.

## 7. Decision: stop diffusion, and stop the workload search

Diffusion is **demoted**. Per screen v1.1 §7:

> Two independently selected applications losing the same generic capability
> comparison would be strong evidence that application-state persistence is not
> the ASPLOS contribution.

That condition is now met. Activation intervention fell to a 169-line Ray actor
(T4). Diffusion falls before any arm was built, on its own measured state size and
on the absence of the adaptive boundary. **The frozen stop rule is honored: the
search for a more favourable workload ends here.**

Neither the ComfyUI/graph-server incumbent audit (K3) nor the programmable Ray arm
was run, because K1 and K2 fired first and the screen's order makes them
unnecessary. Djinn was never implemented for this workload, as the screen required.

The next step is the one the screen names: return to a direct evaluation of the
original transparent-PyTorch GPU-disaggregation thesis — broad compatibility,
cache-equivalent Ray baselines, real remote execution, end-to-end performance —
rather than further lifecycle machinery or a third workload.
