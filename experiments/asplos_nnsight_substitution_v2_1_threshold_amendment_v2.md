# Protocol v2.1 threshold amendment v2 — SEALED

Status: **SEALED** 2026-08-18. Supersedes amendment v1
(SHA-256 `53e2b6a2e479641760af0a4fe6c2ddc4693115ca2968840c2f1d10da213e397c`),
which is preserved unmodified. Amends protocol v2.1
(SHA-256 `348db3e138a8bb8134b1154e499c282d331fc4e2aa1b4f7d2c7e030d93a7d962`).

**No cross-arm quantity had been computed when this was sealed.** All figures below
come from within-configuration native runs in the NDIF regime.

## 1. Correction: the 22.88 L2 figure is withdrawn

Amendment v1 set an L2 budget of 22.88 logit units. **That derivation was
defective in two ways**, and the original is preserved rather than deleted:

> ~~over the 50,257-token vocabulary the expected L2 error of Δ is 22.88 logit
> units~~ — *withdrawn: single-ULP and single-arm.*

1. It applied **one ULP (0.25, taken at |logit| = 62) to all 50,257 coordinates.**
   ULP scales with magnitude; measured coordinate-wise, ULP ranges 0.25–0.5 for
   distilgpt2 and 7.6e-06–0.25 for gpt2-xl on the same prompts.
2. It accounted for the **two logits inside one arm's Δ but not for the second
   arm.** A cross-arm comparison is `(patched_A − corrupted_A) − (patched_B −
   corrupted_B)`: **four** quantised logits, not two.

"bf16 spacing is 0.25" does not by itself imply any vector-level bound. The error
model must be stated, and it is stated below.

## 2. Coordinate-wise measured ULP envelope

For each coordinate `i`, `u_i = max(ulp(corrupted_i), ulp(patched_i))` measured in
bf16 at that coordinate's own magnitude; half-ULP `h_i = u_i/2`.

- **Worst-case bound** (adversarial rounding of all four logits):
  `E_worst = ‖4·h‖₂`.
- **Statistical approximation** (four independent uniform roundings):
  `E_stat = ‖(h/√3)·√4‖₂`.

Both are reported; neither is presented as the other. Measured on the held-out
prompts at layer 3:

| model | ‖Δ‖ | E_worst | E_worst/‖Δ‖ | E_stat/‖Δ‖ |
|---|---:|---:|---:|---:|
| distilgpt2 | 204.56 | 224.13 | **1.096** | 0.316 |
| distilgpt2 | 166.55 | 223.75 | **1.343** | 0.388 |
| gpt2-xl | 10.09 | 17.79 | **1.764** | 0.509 |
| gpt2-xl | 6.45 | 12.75 | **1.978** | 0.571 |

## 3. Consequence: the full-vector metrics are dropped

The bf16 envelope over a 50,257-dimensional logit vector is **comparable to or
larger than the intervention effect itself** — worst-case relative envelope 1.10
to 1.98, statistical 0.32 to 0.57. Protocol v2.1 §0.2 is explicit about what
follows: a metric whose envelope is comparable to the difference it must
adjudicate is **dropped as uninformative**, never retained with a widened
tolerance.

**Dropped:** full-vector cosine similarity of Δ; relative L2 of Δ.

This is not a failure of either system. It is that summing quantisation error over
50k coordinates produces an envelope larger than the signal, so the quantity
cannot discriminate.

## 4. What survives, and one metric that does not survive on gpt2-xl

Single-coordinate and ordinal metrics do not accumulate error over the vocabulary:

| metric | distilgpt2 | gpt2-xl | verdict |
|---|---|---|---|
| target-token logit change vs its own coordinate envelope | effect 1.250 vs envelope 0.500 → ratio **2.5** | effect 0.062 and 0.000 vs envelope 0.125 → ratio **0.5** and **0.0** | **informative on distilgpt2 only** |
| target-token rank improvement | 3 → 0 | 1 → 0 | **retained** (ordinal) |
| clean/corrupted/patched causal ordering | holds | holds | **retained** (qualitative) |
| top-k **set** overlap | — | — | retained, secondary, never decisive |
| top-k ordering | — | — | withdrawn in v2 §0 |

**Finding that bears on the workload, not just the oracle.** On gpt2-xl at layer 3
the intervention's effect on the target token is **at or below the bf16 envelope**
(0.062 and 0.000 against 0.125). A 3-of-48-layer patch is a weak intervention on
that model. Under the incumbent's fixed bf16 regime, such an intervention cannot
be validated by any continuous logit metric at all.

## 5. Frozen thresholds

| metric | threshold |
|---|---|
| per-arm agreement with its backend-matched native reference (§2.1) | **bitwise**, and this is the primary correctness gate — it was achieved in calibration |
| target-token rank improvement | **sign must agree** across arms; exact rank equality not required |
| causal ordering clean/corrupted/patched | must hold in **every** arm; no tolerance |
| target-token logit change | `≤ 4·(u_target/2)` measured per case; **applies only to distilgpt2** |
| top-k set overlap | reported; secondary; never decisive |
| full-vector cosine, relative L2 | **dropped as uninformative** |

Any nonzero cross-arm difference must still be explained in the results even when
it passes threshold, per amendment v1 §3, which is retained.

## 6. Evaluated model, decided

**Primary evaluated model: `openai-community/gpt2-xl` @ `15ea56de…`.** The paper's
claim concerns movement and lifecycle of state, and gpt2-xl is where those
quantities are non-trivial: 2,970.9 MiB of weights against an 18.75 MiB cache at
128 tokens and 150.0 MiB at 1024. distilgpt2's 156 MiB weights make traffic and
memory effects too small to anchor a systems result.

**`distilgpt2` is retained as a correctness vehicle only**, and every claim derived
from it is explicitly narrowed to it. Thresholds are **not transferred**: §2's
table shows the two models' envelopes and effect magnitudes differ by a factor of
roughly 20 on ‖Δ‖.

**Outstanding dependency before any comparative result on gpt2-xl:** the
intervention layer must be re-selected so the effect exceeds the envelope. The
selection rule, fixed now: on the **calibration** prompts only, choose the
shallowest layer whose target-token effect is **≥ 10× that case's coordinate
envelope**, then freeze that layer. Selection may not use held-out prompts and may
not use any cross-arm quantity.

## 7. Prompt sets

Unchanged from amendment v1 §5: calibration set permanently disqualified from
confirmation; held-out set is the four verified length-aligned pairs.
