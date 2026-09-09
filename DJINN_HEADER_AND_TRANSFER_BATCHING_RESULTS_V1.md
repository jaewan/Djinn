# Header recomputation and D2H batching — results

Date: 2026-08-16. Protocol: `experiments/djinn_header_and_transfer_batching_v1.md`,
frozen at `c35c3ef` **before any optimization was written**. Implementation
`f3c587e`. Artifact: `artifacts/asplos/header_transfer_endpoint_20260816_f3c587e`.

## Verdict: NONE — the null control failed, so no decision run is authorised

| criterion | required | measured | |
|---|---|---|---|
| `\|median\|` ≤ 2.0 ms | yes | 0.147 ms | pass |
| **CI covers 0** | **yes** | **[−0.176, −0.063]** | **FAIL** |
| CI half-width ≤ 3.0 ms | yes | 0.057 ms | pass |
| precision ≤ 5.0 ms | yes | 0.057 ms | pass |

The qualified endpoint's own rule is that no decision run counts until the null
control passes. It did not. **The timing numbers below are provisional and are
recorded as diagnostics, not as a verdict.** The optimization is almost certainly
fine; the *instrument* is what failed, and the protocol does not let me convert a
failed control into a result by observing that the number looks reasonable.

Provisional: `T = 27.164 ms`, CI [26.880, 28.030], 22.0% of idle. If authorised
that would be PROCEED, and the change set clearly worked. It is not authorised.

## Finding 1: the instrument has always been biased, and the criterion only just caught it

| qualification | null median | negative runs |
|---|---|---|
| v3 endpoint (`92a975f`) | −0.046 ms | 7 / 9 |
| per-storage (`166a18c`) | −0.088 ms | 7 / 9 |
| this run (`f3c587e`) | **−0.147 ms** | **8 / 9** |

**22 of 27 null runs are negative.** The first two qualifications passed only
because their CIs grazed zero (+0.001 and +0.023). This was never a clean zero;
it was a small systematic bias that stayed under the detection threshold twice.

Arm B — the treatment slot — is consistently ~0.15 ms faster than arm A when both
arms run identical code. The design randomises the *order within each pair*, which
removes ordering asymmetry, but nothing randomises the *slot*: arm A is always the
first-constructed and first-warmed decoder. That asymmetry is what the null is
measuring.

It is not caused by this change set. The null control runs two native decoders and
executes no continuation code inside the measured window, and the bias grew
between qualifications that changed nothing in that path.

**Consequence for the previous result, stated plainly.** The bias makes
`T = t_B − t_A` an *under*estimate. Bias-correcting the previous experiment's
PROCEED moves `T_hi` from 30.750 to ~30.838 against a 30.9 ms threshold — margin
0.06 ms rather than 0.15 ms. That PROCEED was even thinner than reported, and the
correct reading of it is "at the boundary", not "past it".

## Finding 2: pairing cancels additive drift, not multiplicative drift

Run 8 came in at 35.13 ms against a 27.0 ms median, and it is not an outlier to be
discarded — it is diagnostic:

| | typical run | run 8 | ratio |
|---|---|---|---|
| arm A median | 31.70 ms | 42.59 ms | **1.343** |
| paired difference | 27.0 ms | 35.13 ms | **1.293** |

The machine ran ~34% slower and the measured *difference* rose ~29%, almost
exactly proportionally. Mild drift is absorbed well — runs 3 and 5 had arm ratios
of 1.065 and 1.091 with difference ratios of 1.032 and 0.985 — but a severe
slowdown scales the difference too, because subtracting two quantities that have
both been multiplied by 1.34 leaves a difference multiplied by 1.34.

**A null control cannot detect this, ever.** Its true difference is zero, and zero
scales to zero under any multiplicative drift. The spread rose from 1.61 ms to
8.38 ms on this run and the null still reported a half-width of 0.057 ms. The
control that qualified the instrument is structurally blind to this failure mode.

## What the change set did (provisional, mechanism-confirmed)

Component measurements are not affected by the endpoint's bias, and they confirm
each item did what the diagnosis predicted:

| item | before | after |
|---|---|---|
| D: build-side device→host | 1.919 ms (146 copies) | **0.475 ms** (one cat + one transfer) |
| E: restore fill | 0.739 ms (140 copies) | **0.043 ms** (`_foreach_copy_`) |
| F: canonical header | 3 calls/boundary | **2 calls/boundary** |
| `materialize` stage | 5.419 ms | 4.073 ms |

The device-staging control is what identifies the mechanism for D: filling a
device buffer storage-by-storage and then doing one transfer measured 1.614 ms —
barely better than 1.919 — so the cost was the 146 launches, not the bus.

Trajectory across the three experiments: 33.99 → 30.07 → 27.16 ms provisional.
Monotone, and each step's mechanism was measured independently of the endpoint.

## Correctness gates — all hold

CPU suite 1058 passed (same 5 pre-existing failures); GPU suite 25 passed (same 1
pre-existing); F10 six axes in **all nine** runs; v3 gate summary digest
byte-identical at `9fdf5e36…`; Section 9 probe 4/4.

The protocol's added gate — that batching operations must not merge memory —
passes: `tests/test_storage_partition_preserved.py` checks directly that distinct
storage ids keep distinct allocations, that writes do not leak between them, that
deliberate sharing still shares, that zero-byte storages survive, and that
mixed-device bundles take the fallback. One of those tests was wrong when first
written and the *contract* was right: it expected a mixed-device bundle to flatten
to CPU silently, which the contract refuses without `allow_device_flattening`. The
test now asserts the refusal as well.

## What must happen next, and it must be frozen first

The endpoint needs a v4 before it can return another verdict:

1. **Correct for the slot bias rather than only detecting it.** The null control
   measures the instrument's systematic error; a measured systematic error should
   be subtracted, with its uncertainty propagated, not merely flagged. Freezing
   `T_corrected = T_measured − null_median` would make the control do useful work
   instead of only gating.
2. **Randomise the slot across runs.** Alternating which decoder is constructed
   and warmed first would remove the asymmetry at its source, which is better than
   correcting for it. This is available in the null and spike controls; in `djinn`
   mode arm B must be the Djinn path, so slot randomisation cannot be complete and
   correction is still needed.
3. **Add a drift rejection rule for multiplicative drift.** Record arm A's median
   per run and reject or flag runs whose arm A departs from the across-run median
   by more than a frozen fraction. Run 8 would have been flagged at any threshold
   below 34%. This must be frozen *before* it is applied, or it becomes
   outcome-informed outlier removal — which is exactly what it would look like
   here, since discarding run 8 tightens the result.

None of this changes the physical picture: transport is ~27 ms, roughly 22% of
idle, and the three optimization steps each did what their diagnosis predicted.
It changes what I am entitled to *claim*, which is currently nothing stronger than
"provisional".

## Standing authorization

- **This result: not authorised.** No verdict, no PROCEED, no update to any paper
  claim.
- **The previous PROCEED (30.07 ms): stands as recorded, but should be read with
  the bias correction** — margin ~0.06 ms, not 0.15 ms.
- **Endpoint v4: authorised to be designed and frozen**, per the three items
  above. No further transport verdict should be quoted until it exists.
