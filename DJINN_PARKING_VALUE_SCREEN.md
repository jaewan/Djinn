# A screening criterion for state-parking value

Date: 2026-08-17. Status: **derived from measurement, and applied.**

This exists because six frozen transport experiments optimised a mechanism whose
value case for the chosen workload turned out to be dead by a factor of ~1400,
and the measurement that settled it took under ten minutes. This is that
measurement generalised into something you can apply *before* building anything.

## 1. The criterion

State parking can only pay if, at the concurrency the deployment actually runs
at, the parkable state approaches device memory:

```
    reclaimable  =  S / d          need:  reclaimable  >=  f * M

    S = per-session parkable state        d = duty cycle (fraction of wall time
    M = device memory                         a session is computing)
    f = fraction of the device you would    1/d = sessions that fit before
        need to reclaim for it to matter          compute saturates
```

`f = 0.25` is carried over from the frozen capacity protocol's "VALUE CASE OPEN"
band. Only two quantities matter and both are cheap to measure: **per-session
state, and duty cycle.**

Note what is *not* in it: transport speed. A parking mechanism that ran in zero
time would not change any row below. That is the whole point.

## 2. Applied to the six pinned workloads

Device 44.5 GiB. State from the sealed v3 gate; compute measured there.

| workload | state MiB | compute ms | required concurrency | verdict |
|---|---|---|---|---|
| `emformer_online_asr` | 4.53 | 35.51 | **N\* = 4.5 forced** → 0.045% | **structurally dead** |
| `rnn_word_lm` | **53.44** | 10.18 | needs N ≥ 213 | **open, at low duty cycle** |
| `dqn_cartpole` | 0.47 | 2.96 | needs N ≥ 24 426 | dead |
| `sd15_ddim` | 0.05 | 45.57 | needs N ≥ 250 695 | dead |
| `botorch_closed_loop` | 0.02 | 838.36 | needs N ≥ 736 414 | dead |
| *(kv park probe)* | 1.20 | — | needs N ≥ 9 493 | dead as measured |

## 3. The structural finding: two kinds of idle, and only one of them counts

**Emformer cannot pass this screen at any duty cycle**, and that is not a matter
of degree:

| duty cycle | Emformer reclaimable | `rnn_word_lm` reclaimable |
|---|---|---|
| 22.2% *(forced by real-time audio)* | 0.04% | 0.53% |
| 1.0% | 0.99% | 11.73% |
| 0.5% | 1.99% | 23.46% |
| 0.1% | 9.94% | **117.28% — OPEN** |

Emformer never opens even at an absurd 0.1%, and it cannot *reach* 0.1% anyway:
**a streaming ASR session is always streaming.** Its duty cycle has a floor of
22.2% set by the arrival rate of audio.

That exposes the mistake that drove this whole line of work. Emformer was
selected as the transport candidate because it had "structural opportunity and a
genuine application-native idle." It does have idle — **123.6 ms between chunks.**
But that is **intra-boundary idle**, and parking value requires **inter-session
idle**:

- **Intra-boundary idle** — the gap between one session's units of work. You
  cannot park state for 123 ms and get value: the session resumes immediately, so
  the memory is never actually free for anyone else.
- **Inter-session idle** — a session that stops for seconds or minutes while
  others run. This is the only kind that makes parked memory useful.

**Any workload whose sessions run continuously is structurally disqualified,
regardless of how much idle sits between its boundaries.** "Has idle" was the
wrong selection criterion; "has sessions that stop" is the right one.

## 4. The one candidate the screen finds

`rnn_word_lm` is the only pinned workload that opens, and it does so by ~100×
relative to Emformer. Two things must be said honestly about it:

**Its 53.44 MiB is a training state** — weights, optimizer moments, and hidden
state — because the workload is a training loop (its contract reason is
"requires backward, gradient clipping, and an in-place SGD update"). It is *not*
a per-session serving footprint. A serving LM with shared weights would carry
only hidden state and would fail the screen like the rest.

**So the deployment it implies is per-tenant training or fine-tuning**, where
each tenant genuinely owns its own weights and optimizer state, and tenants are
idle between bursts. At 213 concurrent tenants that is ~11 GiB of parkable state.
That is a real deployment shape, and it is not the one this project has been
targeting.

It is also `unsupported_contract` under the StateProgram contract for a reason
that the **RTT extension may not share**: RTT executes arbitrary Python, and
`loss.backward()` is arbitrary Python. Emformer was admitted by RTT after being
refused by StateProgram; whether `rnn_word_lm` is too is untested and is the
obvious next experiment.

## 5. How to use this

Before any further engineering on a workload, measure two numbers and compute one
ratio. If `S/d < f·M`, no amount of mechanism work can produce value, and the
correct action is to stop before starting.

Applied retroactively to this project, the screen would have disqualified the
Emformer transport line in its first ten minutes.

## 6. Limits

- `f = 0.25` is a judgement inherited from the capacity protocol, not a law.
- `d` is a *deployment* property, not a workload property. For workloads without a
  natural period it must be justified as realistic, not assumed — which is why
  the table above reports required concurrency rather than inventing a duty cycle.
- The screen governs the **memory-reclamation** argument only. Placement and
  migration across GPUs, and correctness or isolation motivations, are untouched
  by it and would need their own criteria.
- Single device, single process. Multi-GPU changes `M` and adds a migration
  motive the screen does not model.

## 7. Addendum (2026-08-17) — the workload this screen never ran on

This memo screened the six expressiveness workloads and did not screen **the
project's own hero workload**, whose density claim is the thing the screen most
directly bears on. Correcting that omission, at the same `M = 44.5 GiB` and
`f = 0.25`:

| workload | state MiB | `N* = f·M/S` |
|---|---|---|
| `emformer_online_asr` | 4.53 | 2 515 |
| `kv_park_probe` | 1.20 | 9 493 |
| `rnn_word_lm` | 53.44 | 213 |
| **hero: Llama-2-7b KV @ 2048 ctx** *(`ASPLOS_HERO_RESULTS.md`)* | **1024** | **11.1** |

**`N* ≈ 12`, and Run F measured N=64–128.** The hero workload clears this screen
by 6–12×. A single hero session reclaims 10.1% of the device at Emformer's forced
22.2% duty cycle, and 22.5% at a 10% duty cycle.

Two consequences for how §5 and §3 should be read:

1. **§5's retroactive verdict stands but must not be generalised.** The screen
   would indeed have stopped the *Emformer transport line* in ten minutes. It
   would **not** have stopped the project — it would have redirected the same
   engineering onto the workload that passes by two orders of magnitude.
2. **The structural finding in §3 is about state size, not about parking.** The
   spread from `N* = 9 493` to `N* = 11` is entirely `S`. The screen's real
   content is that **parking is a large-state mechanism**, and the six workloads
   were chosen for contract diversity, which is uncorrelated with state size.

The caveat in §6 that `d` must be justified rather than assumed applies here too:
`N*` above is a state-size result and needs no duty-cycle assumption, but any
claim about a *single* idle agent session still requires a measured duty cycle
from a real agent trace. That measurement has not been made.

Source: `DJINN_STORYLINE_RECONCILIATION_20260817.md`.

## 8. Addendum 2 (2026-08-17) — the joint criterion, and why §7 was too permissive

§7 above, and this memo's original `S/d >= f*M`, use **one** of the four
inequalities in `DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md`
§6 — the device-capacity one. That review predates this memo and its model is
strictly better: it also constrains host capacity, **directional link traffic**,
and the **resume-latency SLO**, and it warns that an atomic `S -> S` update needs
transient `~2S`, which "can erase the parking benefit".

The capacity and traffic constraints pull in **opposite directions in `S`**:

```text
capacity:  N*(1-d)*S >= f*M          <- wants S LARGE
traffic:   N*2S/T    <= u*B          <- wants S SMALL
```

Eliminating `N*S` between them removes `S` and `N` entirely and leaves a
constraint on the **boundary interval `T`** alone:

```text
        T  >=  2*f*M / ( u*B*(1-d) )
```

At the review's own `B = 5.27 GB/s`, `u = 0.5`, `f = 0.25`, `M = 44.5 GiB`:

| duty cycle `d` | `T_min` (restore only) | `T_min` (park + restore) |
|---|---|---|
| ~0% | 4.53 s | **9.07 s** |
| 10% | 5.04 s | 10.07 s |
| 22.2% | 5.83 s | 11.65 s |
| 50% | 9.07 s | 18.13 s |

> **The parked population's state-weighted effective boundary interval must
> exceed roughly ten seconds** under current A40 assumptions, and that bound is
> independent of how large any individual state is.
>
> **Superseded in two ways by §9:** the governing statistic is the *state-weighted
> harmonic* interval, not the mean, and the roughly-ten-seconds figure is a floor
> at minimum useful parked volume rather than a general threshold. Use §9's form.

**This is a population constraint, not a per-session one, and the earlier wording
of it was wrong.** The traffic inequality bounds *aggregate* bytes over a *shared*
link, so one session waiting an hour buys nothing if a hundred others cycle every
second. It is the population mean that must clear `T_min`.

Two consequences that follow only from the aggregate reading, and that the
original wording hid:

- **Bursty or synchronized resumes break the bound independently of the mean.**
  Review §6 says so directly — *"for bursty resumes, aggregate bytes in each burst
  window must also fit; average rates are insufficient"* — and a fleet whose
  sessions wake together is the realistic case, not the adversarial one.
- **A workload mixing active and idle streams cannot be screened as one
  population.** Review §6.3 reaches the same conclusion for ASR from the other
  direction: *"separate active and idle policies rather than applying one policy to
  every stream."*

Measured against real boundary intervals:

| workload | boundary interval `T` | vs `T_min ≈ 9–12 s` |
|---|---|---|
| `rnn_word_lm` | 10.2 ms | dead by ~900× |
| `emformer_online_asr` | ~160 ms *(35.5 ms at 22.2% duty)* | dead by ~73× |
| agent turn (user or tool wait) | ~10–60 s | **feasible, by ~2×** |

Three consequences, one of which corrects §7:

1. **§7's "hero clears the screen by 6–12×" is wrong.** That used capacity only.
   Under the joint criterion the agent turn clears by roughly **2×**, on the
   review's own *optimistic zero-intercept* `B` — and §6.1 puts a 1 GiB state at
   **203.8 ms restore and a 2.45 resume/s link ceiling**, which N=64–128 turning
   over per-turn does not respect. Large state opens capacity and closes traffic
   at the same time.
2. **This is the first quantified value case for the transport work.** `T_min`
   scales as `1/B`, so transport throughput buys directly into the feasible
   region. It does not rescue a 160 ms boundary — that needs ~57× — but it is a
   real lever, which the memo previously concluded did not exist.
3. **It reframes what a census should look for.** Not "large state" but **"long
   boundary interval"**. State size sets *how much* is reclaimed; the boundary
   interval decides *whether anything can be*.

Caveat inherited from the review: `B = 5.27 GB/s` is a zero-intercept planning
figure derived from one size and a median of trial-medians, not a measured
size/latency curve. `T_min` is a screen, not a threshold, until `B` is measured
from 1 MiB to 1 GiB in both directions, cold and warm, isolated and contended.

Source: `DJINN_THESIS_EVALUATION_20260817.md`.

## 9. Addendum 3 (2026-08-17) — the heterogeneous form, and why §8 was optimistic

§8 stated the criterion on the **mean** boundary interval. External review objected
that for heterogeneous sessions the governing statistic is state-weighted, not the
ordinary mean. That is right, and working it through makes the screen **stricter**
than §8 claimed, not merely more precise.

### The general constraints

```text
traffic:  sum_i 2*S_i / T_i  <=  u*B
reclaim:  sum_i (1 - d_i)*S_i  >=  f*M
```

Define the **state-weighted harmonic interval**

```text
T_eff  =  sum_i S_i  /  sum_i (S_i / T_i)
```

Then `traffic = 2*sum(S_i)/T_eff`, and the necessary condition is

```text
        T_eff  >=  2 * sum_i S_i / (u*B)
```

### Why §8's "roughly ten seconds" was a best case, not a threshold

Substituting the *minimum* `sum(S_i)` that satisfies reclaim, `f*M/(1-d)`, recovers
§8's `T_eff >= 2*f*M/(u*B*(1-d))` ≈ **9.05 s**. But the traffic bound depends on the
**actual** parked volume, not the minimum useful one. **Parking ten times more state
than the reclaim threshold requires ten times longer intervals.** §8 quoted the
floor as though it were the requirement.

### The plain mean is not merely imprecise — it is misleading

| population | Σ S | plain mean `T` | `T_eff` | required `T_eff` | link use | verdict |
|---|---:|---:|---:|---:|---:|---|
| 12 × 1 GiB @ 20 s | 12.0 GiB | 20.0 s | 20.00 s | 9.78 s | 48.9% | feasible |
| 100 × 1 GiB @ 300 s **+ 3 × 4 GiB @ 2 s** | 112.0 GiB | **291.3 s** | **17.68 s** | **91.28 s** | **516%** | **infeasible** |

The second population has a plain mean **32× above §8's figure** and overruns the
link **fivefold**. Three fast-cycling large states out of 103 sessions decide the
outcome. A screen on the mean would have passed it.

### Corrected statement

> **Feasibility requires `T_eff >= 2*Σ S_i / (u*B)`, where `T_eff` is the
> state-weighted harmonic interval of the parked population.** The homogeneous
> floor of roughly 9–12 s under current A40 assumptions applies **only** when the
> parked volume sits at the reclaim threshold; it rises linearly with parked
> volume. Every resume burst must separately fit the directional-link and latency
> budgets, which no interval statistic captures.

### What this demands of a census

A per-workload state size and a duty cycle are **not sufficient inputs**. The screen
needs the **joint distribution** over the session population of: state size, wait
duration, duty cycle, resume synchronisation/burstiness, transfer direction, and
next-use predictability. §8's two-number screen cannot decide a heterogeneous fleet,
and the fleets that matter are heterogeneous.

Recorded as an amendment because §8 is cited elsewhere and its number is
circulating. The direction of the error is the usual one: the earlier form was
optimistic.
