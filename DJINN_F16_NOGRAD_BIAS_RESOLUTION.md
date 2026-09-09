# F16 — the autograd leak explains the endpoint's slot bias (Phase F)

Date: 2026-08-17. Artifact: `artifacts/asplos/f16_nograd_bias_20260817`.

## The question

Five hypotheses failed to explain a small, sign-stable slot bias in the paired
endpoint: decoder construction order, the seed-bundle build between warm-ups, an
asymmetric warm-up made symmetric, reversed warm-up order, and the fixed
per-boundary order pattern. The plan recorded one untested candidate — **every
one of those qualifications ran with the autograd leak**, memory growing ~6.6 MiB
per boundary through each run.

## The answer: substantially yes

| | null median | negative runs | CI covers zero |
|---|---|---|---|
| qual-1 (v3) | −0.046 | 7/9 | barely (+0.001) |
| qual-2 (per-storage) | −0.088 | 7/9 | barely (+0.023) |
| qual-3 (header) | −0.147 | 8/9 | **no** |
| qual-4 (pinned/hash) | −0.108 | 8/9 | **no** |
| **post-`no_grad` (this run)** | **+0.011** | **4/9** | **yes — [−0.019, +0.049]** |

Point estimate moves from consistently negative to **positive and within noise**.
The sign becomes mixed, 4 of 9 rather than 30 of 36. The half-width tightens to
0.034 ms. All three v5 criteria pass.

**A plausible mechanism, consistent with the sign.** Arm A warms up first, so by
the time measurement starts it has accumulated more retained graph than arm B.
More memory pressure on arm A means arm A is slower, which is exactly the
direction observed — arm B faster, every time.

## The implication I should state rather than bury

**v5 relaxed Q1 — "the null CI must cover zero" — after it failed twice.** I gave
an independent justification (detect-then-correct is the standard treatment of a
measurable systematic), and that reasoning still holds. But the specific failures
that motivated the relaxation had a cause, and the cause was a bug fixed one
commit later.

**The instrument now passes the stricter v3/v4 criterion as well.** So v5's
relaxation is **not load-bearing** — it is not doing any work that the corrected
instrument needs.

I am **not** changing the gate again. Re-tightening a criterion because new data
allows it is the same churn as loosening one because data forbids it, and the v5
criteria are principled on their own terms. What matters is that a future reader
can see the relaxation is not what makes the instrument pass.

## What this does not change

No transport verdict is claimed. The endpoint has been qualified here on the null
control only; spike and a decision run were not re-run, and there is no workload
whose value case justifies one. Phase D remains filed.
