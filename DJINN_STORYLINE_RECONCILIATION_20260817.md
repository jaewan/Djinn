# Reconciling this session's work with the project's actual thesis

> **SUPERSEDED IN ITS CENTRAL RECOMMENDATION (2026-08-17, same day).** This memo
> was written from `DIRECTION_MEMO.md` (v3, 2026-08-07) and `ASPLOS_HERO_RESULTS.md`
> without reading `DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md`
> or `DJINN_INFRASTRUCTURE_INTEGRATION_DECISION_20260816.md`, **both of which
> postdate it and supersede it.** Its §2 arithmetic is correct and its §3–§5 mostly
> stand, but its recommendation — return to the KV/density hero framing — is
> **wrong**, and is in fact kill criterion #3 of the 2026-08-16 decision. The
> capacity inequality it uses is one of four in the review's §6 model, and the
> traffic inequality closes at exactly the state sizes where capacity opens.
> **Read `DJINN_THESIS_EVALUATION_20260817.md` instead.** Retained unedited below
> the banner as the record of a wrong turn.

Date: 2026-08-17. Written after re-reading `DIRECTION_MEMO.md`,
`ASPLOS_HERO_RESULTS.md`, `docs/0_OVERVIEW.md` and the archived review brief.

**This memo corrects a framing error that runs through several of this session's
results.** The measurements stand; several of the conclusions drawn from them
were scoped wrongly, and one of them was scoped wrongly in a way that pointed the
project away from its own strongest claim.

## 1. What the project actually claims

Djinn's thesis is not a checkpointing thesis. It is an **interposition-boundary**
thesis:

> GPU clusters have recreated mainframe economics, so the industry needs a
> time-sharing layer. **The ATen/meta-device boundary is the unique waist** that
> yields a transparent, unmodified-PyTorch surface *and* a GPU-free client at
> once — above CUDA remoting (rCUDA/DGSF/Bitfusion, which force a CUDA-shaped
> client) and above serving APIs (vLLM, which are not transparent).

Three contributions, in the project's own order:

1. **The boundary argument** — the intellectual core. Mechanisms are its evidence.
2. **The GPU-free transparent client — the HERO.** A CPU-only wheel with zero
   `djinn.server` imports (CI-enforced), running unmodified `from_pretrained`
   plus a tensor-level task **no completion API can express** (activation
   patching), matching a resident reference. 21× install footprint, measured.
3. **Intent-driven per-session residency — supporting.** Proactive off-GPU
   parking beats reactive LRU in the idle/agentic regime (0 ms vs 85 ms; LRU is
   *counterproductive* there), with a pressure-regime density crossover.
   **Explicitly scoped: "KV is the only realized Data instance."**

Plus a fourth: **reproducibility-by-construction**.

The hero result is an economic one: *a fleet of CPU-only agent clients shares
GPUs at higher density, because the client is GPU-free **and** idle session state
parks off-GPU.* Model of record **Llama-2-7b, ~1 GB KV per session at 2048
context, A100-40GB.**

## 2. The framing error, stated plainly

I applied the parking value screen to the six "natural workloads" and let the
result read as a verdict on parking generally. **Those six were selected for
contract *expressiveness* diversity. They were never the value workload** — and
the project's hero workload was never screened at all.

The screen itself was more careful than my summaries of it: it already recorded
`rnn_word_lm` as "**open, at low duty cycle**". The error is narrower and worse
than a sloppy verdict — **I never ran the screen on the workload the project's
own hero result is built on.** Doing that now, at the screen's device (44.5 GiB)
and its `f = 0.25`:

| workload | state MiB | `N* = f·M/S` |
|---|---|---|
| `emformer_online_asr` *(what I screened)* | 4.53 | 2 515 |
| `kv_park_probe` | 1.20 | 9 493 |
| `rnn_word_lm` | 53.44 | 213 |
| **hero: Llama-2-7b KV @ 2048 ctx** | **1024** | **11.1** |

> **The hero workload needs ~12 concurrent sessions to reclaim a quarter of the
> device. Run F measured from N=64 to N=128 — six to twelve times above the
> threshold.**

And by duty cycle, a single hero-scale session reclaims:

| duty cycle | hero reclaimable |
|---|---|
| 50% | 4.5% |
| **22.2%** *(Emformer's forced floor)* | **10.1%** |
| 10% | 22.5% |
| 5% | 44.9% |
| 1% | >100% |

**At the very duty cycle that makes Emformer structurally dead, a hero-scale
session reclaims 10% of the device.** The difference is entirely state size —
226×. An agent that runs a turn then waits on a user or a tool call sits far
below 22%.

**The screen does not refute the project's thesis. Applied to the workload the
thesis is about, it confirms it — and supplies the quantitative condition the
project previously had only as an empirical observation.**

That observation is already in the record: Run F measured parity to N=56, then a
sustained ~20-point success-rate advantage from N=64 to N=128 under genuine VRAM
pressure, with the no-pressure counterpoint (pinned 128 vs djinn 32) reported
honestly alongside it. **The project already knew parking is regime-dependent.
What it lacked was a predicate for which regime you are in.** That is what the
screen supplies, at ten minutes per workload — and `N* = 11` versus `N* = 2515`
is exactly why one of these is a hero and the other is a negative result.

## 3. Three conclusions of mine that need correcting

**"The memory-reclamation value case is dead."** Correct *for Emformer*, which is
compute-bound with 4.53 MiB of state and a duty-cycle floor of 22.2% forced by
real-time audio. **Wrong as a general statement**, and I let it read that way in
every downstream summary — including when I used it to justify shelving Phase D.

**"No transport optimisation can create value — a perfect transport at zero cost
moves no decision."** Correct at 4.53 MiB. **Wrong at 1 GiB.** The hero workload
parks ~226× more per boundary, where transport is a first-order cost. So the six
transport experiments were **not misdirected work — they were measured on the
wrong workload.** The architecture review's finding (four PCIe crossings, ~30×
above the hardware floor, driven by an unparameterised trust model) is *more*
consequential at hero scale, not less. **Phase D should come off the shelf.**

**"C3 — correctness and isolation — should be the thesis."** Wrong. The project
has a stronger thesis already, and correctness was always its *fourth*
contribution. This session's correctness work (F14/F15/G3, D3 exactly-once, D1
topology, DDR-2 provenance) is **evidence for contribution 4 and hardening for
contribution 3** — not a replacement for the boundary argument.

## 4. What this session genuinely adds to the thesis

Read correctly, the work strengthens contribution 3 in the one place it was
weakest — its scope.

**The original scope line is: "KV is the only realized Data instance."** Parking
worked for KV cache and nothing else. This session:

- **identified why** — the StateProgram contract admits 0 of 6 real workloads,
  and the blocker is expressiveness, proven by workloads that pause and restore
  byte-identically and are *still* refused;
- **removed the blocker for a class of workloads** — DDR-1's continuation bundle
  plus registered typed transitions now execute **three** workloads under
  byte-identical six-axis oracles: streaming inference, LSTM training with
  backward and an in-place optimizer, and RL with a replay buffer and a live
  simulator reconstructed from carried metadata;
- **established the properties at hero scale** — H1 holds values, storage
  partition and tamper detection at **2 GiB** and at 4000 structures. That is not
  an abstract scale test; **2 GiB is two hero sessions.**
- **supplied the regime predicate** — the screen;
- **added correctness evidence** for contribution 4, with the prior-art scoping
  that survives review (G1/G2: `torch.save` preserves aliasing within one call,
  `safetensors` refuses such structures, DCP and torchsnapshot do not carry
  topology, Orbax's framework makes the property meaningless, and process
  checkpointing preserves it trivially — so the honest claim is *structured,
  selective* capture);
- **found a real bug** — the autograd leak, ~6.6 MiB/boundary unbounded, which
  contaminated every measurement in the project and also explains the endpoint
  bias five hypotheses could not.

So contribution 3 can now read: **intent-driven per-session residency for
arbitrary structured tensor state, not only KV** — with the admission boundary
measured rather than assumed, and one deliberate exclusion (RNG) that is the sole
remaining blocker for the two testable workloads that refuse.

## 5. What Djinn enables — the impact question

Not "a faster checkpointer". Three things, in the project's own framing:

**You should not need a GPU to use a GPU.** A CPU-only client wheel running
unmodified PyTorch means interpretability research, activation patching, custom
tensor-level work, and CI all run from a laptop or a GPU-less runner against a
shared pool. **No completion API can express activation patching**, and no CUDA
remoting gives you a CPU-shaped client. That is the gap the boundary argument
claims, and it is the durable claim.

**Idle sessions should not hold a GPU hostage.** Agents are idle most of the
time. Parking their state transparently is what turns a GPU from "N resident
sessions" into "N concurrent conversations", and the screen now says exactly when
that trade pays.

**State that moves should arrive correct.** Alias topology, content-addressed
identity, exactly-once under retry, and now recorded provenance — the properties
that make parked state trustworthy rather than merely small. This is what makes
the second point safe to actually deploy.

## 6. What I would do differently, and what to do next

The process failure is now clear and it is not the one I named earlier. I did not
merely optimise before validating — **I validated against a workload the project
had already told me was not the target**, in documents that were in the
repository the whole time. The screen was right; I pointed it at the wrong thing.

Revised priorities:

1. **Apply the screen to the hero workload properly**, with a measured duty cycle
   from a real agent trace rather than an assumed one. This is the number the
   density claim rests on and it should be stated as a predicate, not an anecdote.
2. **Unshelve Phase D.** At 1 GiB per park the layering defect is first-order.
   Trust-domain parameterisation first, async park second, binary manifest third.
3. **Re-run the density experiment with the generalised contract**, showing
   parking of non-KV state — that is the claim contribution 3 could not previously
   make.
4. **Keep the correctness work as contribution 4's evidence**, scoped as G1/G2
   requires.
5. **Phase B's holdout still needs redoing** against real upstream code, and
   stratified by state shape — my re-implementation flattened exactly the
   variation it existed to probe.

## 7. What has not changed

The negative results stand and remain scoped: 0/6 under StateProgram, memory not
binding *for compute-bound workloads with small state*, and the Run I caveat that
sustained many-cycle operation at N=64/128 is less robust than the bounded
measurement. The `%TODO` citations in the positioning table are still unverified.
And none of this session's work touched the boundary argument itself, which
remains the intellectual core and is still carried by prose and a 19-row table
rather than by measurement.
