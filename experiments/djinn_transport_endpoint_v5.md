# Transport endpoint — frozen design v5

Status: **prospectively frozen**, 2026-08-16, committed before the harness change
and before any v5 number was observed.

v5 changes **one thing**: the null qualification criterion. Everything else —
pairing, slot randomisation, bias subtraction, drift rejection, thresholds,
bootstrap, warm-up, N, R — is carried over from v4 unchanged.

## 1. The problem being fixed, which is mine

v4 §3 subtracts the measured slot bias with uncertainty propagated. v4 §5 kept
Q1's requirement that the null CI **cover zero**. Those cannot both bind: Q1
demands the bias be zero, which makes the correction machinery unreachable. I
shipped a protocol whose gate makes its own central change dead code, and it
failed on both uses.

**This is a relaxation of a gate that failed twice, and it is disclosed as such.**
The justification below is independent of the observed values, and the new
thresholds are set from the decision resolution, not from what would just pass.

## 2. Why correction is the right treatment, not elimination

Detect-then-correct is the standard handling of a systematic error you can
measure precisely and cannot remove. Requiring zero bias is stricter than the
science needs: what threatens a verdict is *uncorrected* or *unstable* systematic
error, not systematic error as such.

I did look for the mechanism before concluding this. **Four hypotheses were
tested and none reproduces the effect:**

| hypothesis | test | result |
|---|---|---|
| decoder construction order (slot) | v4 randomised the slot | bias survived in both groups (−0.076 swapped, −0.108 not) |
| the seed-bundle build between warm-ups perturbs arm A | run null with the build removed | −0.017 vs −0.027; no effect |
| asymmetric warm-up structure | build a matching bundle from arm B too | −0.066; no effect |
| warm-up order | warm B first, then A | +0.013; no effect |
| the fixed per-boundary order pattern | fixed vs varied order seed | +0.015 vs −0.050; if anything reversed |

In-process the effect is ~±0.05 ms with scatter exceeding its own size. It is
visible only across fresh processes, where it has been consistently negative
across four qualifications (−0.046, −0.088, −0.147, −0.108) and 30 of 36
individual runs.

So: **small, sign-stable, mechanism unidentified after five tests.** That is
precisely the profile of an error to be measured and subtracted rather than
chased further, and the tests above are recorded so nobody re-litigates them.

## 3. The change — Q1 replaced

**Old (v3, v4):** `|median| ≤ 2.0 ms`, **CI covers 0**, half-width ≤ 3.0 ms.

**New (v5):** the null control passes iff

1. **`|bias| ≤ 1.0 ms`** — small relative to the decision resolution. The nearest
   threshold is 30.9 ms, so a 1.0 ms systematic is under 3.3% of it. Observed
   values are ~0.1 ms, so this is a ~9× margin and is not tuned to just pass.
2. **bias CI half-width ≤ 0.5 ms** — *stability*, which is what actually matters:
   a bias you cannot measure precisely cannot be subtracted safely. Observed
   half-widths are ~0.095 ms, a ~5× margin.
3. **the bias is measured in the same session, on the same code, and is
   subtracted.** Never carried over from a previous run.

Q2 (spike recovers 20.0 ms within [18, 22]) and Q3 (precision half-width ≤ 5.0
ms) are unchanged.

## 4. Added safety — the correction must not decide the verdict

The endpoint reports the verdict **both corrected and uncorrected**. If the two
disagree on band, the result is **INDETERMINATE**.

This is the same discipline v4 applied to drift rejection, for the same reason:
a correction that is large enough to move a verdict across a threshold is a
correction doing too much work, and should force a non-answer rather than pick a
side. With a bias of ~0.1 ms against a 30.9 ms threshold this should never
trigger; if it ever does, that is the signal that something is wrong.

## 5. Everything else, unchanged from v4

Feature pre-pass; paired interleaved arms, seeded per-boundary order; slot
randomisation where the mode allows; 3 s clock preload; W = 5 discarded-but-
recorded warm-up boundaries; N = 16; R = 9 fresh processes; percentile bootstrap
(10 000, seed `20260816`); drift rejection at 15% arm-A departure with both
analyses required to agree; thresholds PROCEED ≤ 30.9 ms, STOP > 61.8 ms,
INDETERMINATE if the CI crosses one.

## 6. What v5 still cannot do

Unchanged from v4 §7: it cannot detect a multiplicative drift stable across all
nine runs. And it now carries a known unexplained systematic — corrected, bounded,
and disclosed, but not understood. If the mechanism is ever identified, removing
it is better than correcting it.
