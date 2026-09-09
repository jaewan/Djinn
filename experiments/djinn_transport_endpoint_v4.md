# Transport endpoint — frozen design v4

Status: **prospectively frozen**, 2026-08-16, committed before the harness change
was written and before any v4 number was observed.

v3 was a large improvement over v1/v2 and it failed its own control on the third
use. This fixes the two defects that failure exposed. **Thresholds are unchanged
from transport v1. Qualification criteria are unchanged from v3.**

## 1. The two defects

**D1 — a systematic slot bias that was always present.** Null medians across three
v3 qualifications: −0.046, −0.088, −0.147 ms, with **22 of 27 runs negative**. The
first two passed only because their intervals grazed zero (+0.001, +0.023). v3
randomises the *order within a pair*, which removes ordering asymmetry, but
nothing randomises the *slot*: arm A is always the first-constructed and
first-warmed decoder. The bias makes `T = t_B − t_A` an **underestimate**.

**D2 — pairing does not cancel multiplicative drift.** One v3 run had arm A at
1.343× the across-run median and its paired difference at 1.293× — near
proportional, because subtracting two quantities both scaled by *k* leaves a
difference scaled by *k*. **A null control is structurally blind to this**: its
true difference is zero and zero scales to zero. That run raised the spread from
1.61 ms to 8.38 ms while the null still reported a half-width of 0.057 ms.

## 2. Change 1 — randomise the slot where the mode allows

For `null` and `spike`, which decoder occupies slot A is chosen per run from a
frozen seed, and recorded. This removes D1 at its source rather than correcting
for it.

It **cannot** be done in `djinn` mode: arm B must be the Djinn path by
construction. So slot randomisation makes the *control* unbiased, which is
exactly what is needed for change 2 to be sound.

## 3. Change 2 — subtract the measured bias instead of only detecting it

The null control measures the instrument's systematic error. A measured
systematic error should be **subtracted with its uncertainty propagated**, not
merely flagged:

```
T_corrected = T_measured - null_median
CI_corrected  = bootstrap over the 9 run-level values, shifted by null_median,
                with the null's own CI half-width added in quadrature
```

The null must come from the **same session and the same code**, run alongside the
decision measurement, never carried over from a previous run.

Note the direction: the bias is negative, so correction makes `T` **larger**. This
change makes results *more* conservative, which is the right direction for a
correction whose sign was discovered rather than predicted.

## 4. Change 3 — drift rejection, and a disclosure

A run is **drift-rejected** if its arm-A median departs from the across-run
median of arm-A medians by more than **15%**.

*Justification, independent of any observed value:* by D2, a multiplicative drift
of *x*% produces approximately an *x*% error in `T`. At `T ≈ 30 ms`, 15% is
±4.5 ms, which is the point at which drift error reaches the endpoint's stated
precision budget of ±5 ms. Above that the run cannot contribute usable
information.

*Disclosure, because it matters:* I have already seen a run at 34% departure, and
this threshold excludes it. To remove any discretion from that, **the endpoint is
reported both ways — with and without drift rejection — and a verdict is returned
only if both agree.** If they disagree the result is INDETERMINATE. Rejected runs
are recorded in the artifact, never deleted, with their departure ratio.

## 5. Unchanged from v3

Feature pre-pass; paired interleaved arms with seeded per-boundary order
randomisation; 3 s clock preload; W = 5 warm-up boundaries recorded but
discarded; N = 16 measured; R = 9 fresh processes; percentile bootstrap
(10 000 resamples, seed `20260816`) over run-level medians.

Qualification, all of which must pass before any decision run counts:

- **Q1 null:** `|median| ≤ 2.0 ms`, CI covers 0, half-width ≤ 3.0 ms
- **Q2 spike:** recovers `S = 20.0 ms` within [18.0, 22.0]
- **Q3 precision:** null CI half-width ≤ 5.0 ms

## 6. Decision rule — thresholds unchanged

`I` = 123.6 ms. `[T_lo, T_hi]` is the **corrected** 95% interval.

| Outcome | Condition |
|---|---|
| **PROCEED** | `T_hi ≤ 30.9 ms` and compute+transport ≤ 128 ms |
| **AMBIGUOUS** | `[T_lo, T_hi] ⊂ (30.9, 61.8]` |
| **STOP** | `T_lo > 61.8 ms`, or any correctness gate fails |
| **INDETERMINATE** | the CI crosses a threshold, **or** the drift-rejected and unrejected analyses disagree |

## 7. What v4 still cannot do

It corrects a bias it can measure and rejects drift it can detect. It cannot
detect a multiplicative drift that is *stable across all nine runs* — that would
scale every run equally and look like a real effect. Nothing in this design
guards against that; only comparing against an independent absolute measurement
would. Recorded as a known limitation rather than solved.
