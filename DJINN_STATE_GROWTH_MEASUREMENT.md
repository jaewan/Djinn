# Emformer continuation state over a long session — measured

Date: 2026-08-16. Status: **measurement, and a retraction of my own claim.**

## What I claimed, and what is true

`DJINN_PINNED_AND_HASHING_RESULTS_V1.md` reported that the continuation grows
48.6 KiB per boundary and never shrinks, and extrapolated:

| session | **claimed** | **measured** |
|---|---|---|
| 1 minute (375 boundaries) | 22 MiB | **5.2 MiB** |
| 10-minute call (3 750) | 183 MiB | **~5.5 MiB** |
| 1 hour (22 500) | 1.07 GiB | **~7 MiB** |

**The claim is retracted. It was wrong by roughly 150× at one hour.**

The 48.6 KiB/boundary figure was real but was measured over boundaries 6–21 —
sixteen points on the *tail of a saturation curve*, which I read as a linear
trend. Run out to 1000 boundaries, the payload flattens:

```
bnd   payload MiB   manifest KiB   max tokens
  5       4.473          48.0            6
 25       5.285          49.6           14
 50       5.191          51.2           22
100       5.203          55.3           43
200       5.203          63.8           86
300       5.231          72.1          129
400       5.242          81.0          174
500       5.258          89.0          215
599       5.227          97.3          257
999       5.238            —           430
```

**Payload growth from boundary 25 to 999: −0.05 KiB/boundary** — flat, with the
sign of the noise. Tensor count is constant at 150 and unique storages sit at
143–147 throughout.

The mechanism is obvious in hindsight and I should have reasoned it out before
extrapolating: RNN-T beam search holds a **fixed** beam width of 10, and the
Emformer streaming caches are **fixed shape**. There is no tensor in this
continuation whose size depends on session length. The early rise is the beam and
caches filling to steady state over the first ~25 boundaries.

## What does grow, and it is not the payload

The **manifest** grows linearly: 48.0 → 97.3 KiB over 599 boundaries, about
**0.082 KiB/boundary**, because each hypothesis carries an ever-longer token list
and those are serialised as JSON integers. Extrapolated to an hour: ~1.9 MiB.

So total state at one hour is roughly **5.2 MiB payload + 1.9 MiB manifest ≈ 7
MiB**, against my claimed 1.07 GiB.

This *is* genuine unbounded growth, and it is worth recording as a real if mild
defect: the token list never truncates, so manifest size, JSON serialisation
cost, and `check_manifest_bounds` cost all rise linearly with session length
forever. At `MAX_MANIFEST_BYTES` (64 MiB) it would refuse after roughly 9 days of
continuous audio. Not urgent, but unbounded is unbounded.

## Consequence: the long-session value experiment is refuted before it is run

The previous memo argued that long sessions might rescue the value case, because
183 MiB × 4.4 concurrent streams would make memory a real resource. **That
premise is false.** The corrected arithmetic returns to where it was:

- Emformer compute is 36.4 ms per 160 ms boundary → **~4.4 concurrent real-time
  streams** saturate one A40.
- Their combined continuation state at *any* session length is
  **4.4 × ~7 MiB ≈ 31 MiB**, on a 48 GB card.
- Memory is not the binding resource, by roughly **three orders of magnitude**.

Running a "does parking admit more SLO-qualified work" experiment on Emformer
long sessions would be testing a hypothesis I have now measured to be false. I am
not going to run it as theatre. **For this workload the memory-pressure value
case is dead**, and no transport optimisation changes that, including one that
made transport free.

## What remains open for the value question

None of these is measured, and each needs its own frozen protocol:

1. **Placement / migration**, not memory reclamation — moving a session between
   GPUs for load balancing or maintenance. Untestable here: this host has one GPU.
2. **A workload whose state genuinely is large.** LLM KV cache is the obvious
   candidate and is what the integration memo targets. Note the protected
   `kv_park_probe_positive.json` records `kv_max_session_bytes_mb = 1.2` and an
   allocation change of 19297.6 → 19295.4 MB, so even that probe's "positive" is
   about the mechanism firing, not the magnitude mattering.
3. **Very high session counts at low duty cycle** — thousands of mostly-idle
   sessions rather than 4.4 busy ones. That is a different deployment model than
   the SLO-saturated one assumed throughout, and would need to be justified as
   realistic before being measured.

## Method note to myself

This is the second extrapolation in two turns that measurement refuted, both in
the same direction: a short window read as a trend. The 48.6 KiB/boundary figure
was *correctly measured* and *wrongly generalised*, and it took 1000 boundaries
and about four minutes of compute to find out. The cost of checking was trivial
compared to the cost of the claim, which had already been committed to a results
memo and reported as the headline finding.

**Rule going forward: no extrapolation beyond the measured range gets stated as a
quantity.** Either measure the range that matters or state the bound and stop.
