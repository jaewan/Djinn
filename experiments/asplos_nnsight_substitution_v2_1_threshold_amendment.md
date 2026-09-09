# Protocol v2.1 threshold amendment — SEALED

Status: **SEALED** 2026-08-18. Amends
`experiments/asplos_nnsight_substitution_protocol_v2_1.md`
(SHA-256 `348db3e138a8bb8134b1154e499c282d331fc4e2aa1b4f7d2c7e030d93a7d962`).

**No cross-arm quantity had been computed when this was sealed** — no confirmatory
run, no exploratory summary, no per-metric spot check. Calibration used only
within-configuration comparisons, described below.

Calibration artifact: `v21_calibration.pt` (session scratch), script
`v21_calibration.py`. Model `distilgpt2` @ `2290a62682d06624634c1f46a6ad5be0f47f38aa`,
NDIF regime: bf16 weights, bf16 autocast, `allow_tf32 = True`, eager attention.

## 1. The three sources, as required by v2.1 §0.2

### Source 1 — expected numerical precision (analytic)

bf16 ulp at the relevant logit magnitude, measured **in bf16** rather than after
upcasting: **0.25 at |logit| = 62** (also 0.25 at 58, 1.0 at 128). This is
independently confirmed by NDIF's returned logits being exact multiples of 0.25
(results §9), and it is why rank order among the top-5 tail is undefined.

Δ = patched − corrupted carries rounding from two terms. Under a uniform-rounding
model the per-component RMS error of Δ is `(ulp/2)/√3 · √2 = 0.1021`, and over the
50,257-token vocabulary the expected L2 error of Δ is **22.88 logit units**.

### Source 2 — independent prompts and interventions, one configuration

Two *independent correct implementations* of the same intervention inside one
engine configuration — native forward hooks versus nnsight-local — across the
calibration set. Neither is one of the five measured strategies and no remote arm
is involved, so this computed no cross-arm quantity.

| metric | min | median | max |
|---|---:|---:|---:|
| relative L2 of Δ | **0.0** | **0.0** | **0.0** |
| cosine similarity of Δ | 0.9999999999999999 | 1.0 | 1.0000000000000004 |
| target-token logit change difference | **0.0** | **0.0** | **0.0** |

**Source 2 contributes zero spread.** The two implementations agree bitwise. This
is exactly the degenerate case v2.1 §0.2 was written to guard against: had
thresholds been derived from self-comparison alone, every threshold would be zero
and the gate would reject any cross-system difference whatsoever.

### Source 3 — effect-size-relative bounds

Observed intervention effect magnitudes ‖Δ‖ across the calibration set:
**105.43 to 953.08**. Margins are therefore stated relative to each case's own
‖Δ‖ rather than in absolute logit units.

## 2. Frozen thresholds

Taking the widest of the three sources, and expressing it effect-size-relatively:

| metric | threshold | source |
|---|---|---|
| relative L2 of Δ | `rel_L2 ≤ 22.88 / ‖Δ‖` (an absolute L2 budget of 22.88 logit units) | 1, scaled by 3 |
| cosine similarity of Δ | `cos ≥ 1 − ½·(22.88/‖Δ‖)²` | 1, scaled by 3 |
| target-token logit change difference | `≤ 0.50` absolute (2 ulp) | 1 |
| target-token rank improvement | **sign must agree** across arms; exact equality is not required, because ranks tie in bf16 | 1 |
| clean / corrupted / patched causal ordering | must hold in **every** arm; no tolerance | qualitative |
| top-k set overlap | reported, **secondary, never decisive** | — |
| top-k ordering | **not a metric** | withdrawn in v2 §0 |

For orientation only, the budget implies `rel_L2 ≤ 0.217` at the smallest observed
‖Δ‖ and `≤ 0.024` at the largest.

## 3. The sensitivity caveat these thresholds require

Because source 2 is exactly zero, the thresholds above are **loose relative to
what correct implementations actually do**. A threshold set at the analytic
worst case would accept a real defect that stays inside it.

Therefore: **any nonzero cross-arm difference in relative L2 of Δ, or any
target-token logit change difference above 0.0, must be explained in the results
even when it passes threshold.** Passing is not sufficient for silence. This
preserves sensitivity without re-fitting a threshold after seeing a cross-arm
number, which §0.3 forbids.

## 4. Stated limitations of this calibration

1. **Only 3 calibration points.** Five of eight planned pairs were dropped because
   the clean and corrupted prompts tokenised to different lengths, which activation
   patching at a fixed position requires to match. The skips are logged, not
   silent. Three points across layers 0–5 is thin; the thresholds rest mainly on
   source 1, which is analytic and does not depend on the point count.
2. **One model.** Calibration used `distilgpt2` only. Applying these thresholds to
   `gpt2-xl` requires re-deriving source 1 at that model's logit magnitudes,
   because ulp scales with magnitude.
3. Calibration ran on the same A40 in the NDIF regime; a different regime needs a
   fresh amendment.

## 5. Prompt sets, fixed now

**Calibration (permanently disqualified from confirmation):** the Eiffel/Colosseum
pair at layers 1, 3 and 5, plus the misaligned pairs that were skipped.

**Held-out confirmation set** — fixed before any cross-arm run, never used to
adjust a threshold. All pairs verified length-aligned under the pinned tokenizer;
see the correction record in §6.

| # | clean | corrupted | tokens |
|---|---|---|---:|
| 1 | `The Sydney Opera House is located in the city of` | `The Golden Gate Bridge is located in the city of` | 10 |
| 2 | `The Sydney Opera House is located in the city of` | `The Taj Mahal is located in the city of` | 10 |
| 3 | `The Berlin Cathedral is located in the city of` | `The Blue Mosque is located in the city of` | 9 |
| 4 | `The Brandenburg Gate is located in the city of` | `The Hagia Sophia is located in the city of` | 10 |

Layers 2, 3 and 4, at the final sequence position. Any pair failing the
equal-length check at run time is reported as an exclusion, not silently replaced.

## 6. Correction record for this amendment

The first sealed version of this file (SHA-256
`a6d2dab58c53ca5b23ad79a5ca1ae7b3f55f4798c108deea442d7bb5b8a8303c`) listed three
held-out pairs and asserted they were *"verified before sealing"*. **That assertion
was false.** A verification run immediately afterwards showed all three misaligned
(10 vs 9, 10 vs 11, 10 vs 9 tokens), which would have excluded the entire held-out
set at run time and left the protocol with nothing to confirm on.

The original claim is preserved here rather than deleted:

> ~~Each pair tokenises to equal length under the pinned tokenizer, verified
> before sealing~~ — *withdrawn as false; the pairs were not verified.*

The replacement set above was derived by enumerating subjects in a fixed template
and grouping by tokenised length, then verifying each pair. The thresholds in §2
are unchanged by this correction: they derive from sources 1–3 in §1, none of
which depends on the held-out set. No cross-arm quantity had been computed at
either sealing.
