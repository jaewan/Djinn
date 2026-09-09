# Transport endpoint — frozen design v3

Status: **prospectively frozen**, 2026-08-16, committed before the harness was
written and before any v3 number was observed.

This replaces the *endpoint*, not the decision rule. Thresholds are carried over
from v1 unchanged. v2 established that the frozen thresholds were fine and the
**measurement feeding them was not**: six repeats under identical code spanned
13.6%–43.0% of the idle interval, crossing a decision boundary in both
directions.

## 1. What was wrong, mechanically

The v1/v2 endpoint was `median(rtt_ms) - median(native_ms)` where the two arms
ran as **separate sequential blocks** — all ten native boundaries, then all ten
RTT boundaries. Three defects follow from that shape:

1. **Unpaired.** Any machine drift between the two blocks enters the difference
   at full weight. The native arm alone ranged 33.9–52.0 ms across v2 repeats
   with no code change.
2. **No warm-up discipline.** Boundaries 1–2 are always inflated (run3 native:
   51.1, 55.0, then 35.5, 32.1, …) and were included in the median.
3. **Idle clocks.** The A40 reports 0 MHz SM clock at rest, so each run paid a
   different clock-ramp history.

A fourth defect is not noise at all and was missed by both earlier protocols:

4. **The paired difference trends upward within a run.** Reanalysing v2 run3
   boundary-by-boundary gives 24.2, 26.5, 27.7, 27.2, 28.3, 30.5, 30.2, 29.8 ms.
   The RNN-T hypothesis beam accumulates tokens, so the continuation grows and
   its transport cost grows with it. "The" per-boundary overhead is therefore
   **not a single number** — it is a function of session position, and any
   protocol that averages over an unstated window is reporting an artifact of
   that window.

## 2. Design

### E1. Feature pre-pass

The streaming feature extractor is run once over all available chunks, in order,
and every `(features, length)` pair is recorded. Both arms consume byte-identical
recorded features. No decoding happens in this pass. This exists so that neither
arm has to run first in order to produce the other's input, which is what forced
the block structure in v1.

### E2. Paired, interleaved, order-randomised arms

Both arms are alive simultaneously, each with its own independently constructed
decoder and its own state chain. At each boundary *i*, both arms execute
back-to-back over the same recorded features, and the **order within the pair is
randomised** by a frozen seed. The observation is the paired difference

    d_i = t_B,i - t_A,i

Pairing is what makes drift cancel: both arms see the same machine within a few
tens of milliseconds of each other. Order randomisation removes any systematic
advantage from always running second.

### E3. Clock preload

Before any measurement, a fixed GPU workload runs for **3.0 s** (repeated
4096×4096 fp32 matmuls) to bring clocks off idle. An attempt is made to lock SM
clocks with `nvidia-smi -lgc`; success or failure is **recorded either way** and
the run proceeds regardless, because the preload plus pairing is the primary
defence and the lock is a bonus that typically needs root.

### E4. Frozen window

- Chunks available from the pinned asset: **21**.
- **W = 5** warm-up boundaries, executed and discarded. Their timings are still
  recorded in the artifact — discarded, never deleted.
- **N = 16** measured boundaries (indices 5…20 zero-based).
- No cycling of the audio. When the chunks run out the run ends.

The endpoint is defined **on this window and only this window**. Because of
defect 4, any number reported here describes boundaries 6–21 of a session and
must not be presented as a session-independent constant.

### E5. Repeats

**R = 9** independent repeats, each a **fresh process**. Per-run statistic is the
median of that run's 16 paired differences. The reported endpoint is the median
of the 9 run-level values.

Uncertainty is a **percentile bootstrap** over the 9 run-level values: 10 000
resamples, seed `20260816`, 95% interval. The bootstrap is over runs, not over
boundaries, because runs are the independent unit — boundaries within a run share
a machine state and a session position.

### E6. Recorded per run

Boundary-level timings for both arms, the pair order actually used, SM clock /
memory clock / temperature / power at run start and end, the clock-lock outcome,
and the six-axis F10 comparison result.

## 3. Qualification — the instrument must be validated before it is trusted

**No decision run is authorised until all three criteria below pass.** This is
the step v1 and v2 both skipped: they froze thresholds without ever showing the
measurement could resolve them.

### Q1. Null control — can it measure zero?

Arm B is replaced by a **second native decoder**, independently constructed, with
its own state. Both arms then run identical code, so the true difference is
exactly **0 ms**. Everything else in the harness is unchanged.

Passes only if all three hold:

- `|median Δ| ≤ 2.0 ms` — no systematic bias between arm slots;
- the 95% bootstrap CI **covers 0**;
- CI half-width `≤ 3.0 ms`.

An estimator that cannot measure a known zero cannot measure an unknown 23 ms.

### Q2. Spike-in control — is it linear and unbiased?

Arm B is a second native decoder **plus a calibrated `S = 20.0 ms` delay** inside
the timed region. The true difference is exactly `S`.

Passes only if the recovered median is within **±10% relative and ±2.0 ms
absolute** of `S`, i.e. in `[18.0, 22.0] ms`.

This control is deliberately weak in one respect and it is stated rather than
glossed: a wall-clock sleep is trivially recoverable and tests linearity and
freedom from bias, **not** the harness's ability to resolve a difference in real
GPU work. It is a necessary condition, not a sufficient one.

### Q3. Precision — is it sharp enough to decide?

On the null control, the 95% CI half-width must be `≤ 5.0 ms`.

Rationale: both decision bands are 30.9 ms wide. A half-width of 5.0 ms is under
one sixth of a band, so any point estimate more than 5.0 ms from a threshold
receives an unambiguous verdict.

## 4. Decision rule — thresholds unchanged, margin added

Thresholds are exactly those frozen in v1. Let `I` = 123.6 ms, and let
`[T_lo, T_hi]` be the 95% bootstrap CI of the endpoint.

| Outcome | Condition |
|---|---|
| **PROCEED** | `T_hi ≤ 30.9 ms` (0.25·I) and compute+transport ≤ 128 ms |
| **AMBIGUOUS** | `[T_lo, T_hi] ⊂ (30.9, 61.8] ms` |
| **STOP** | `T_lo > 61.8 ms` (0.50·I), or any correctness gate fails |
| **INDETERMINATE** | the CI **crosses** any threshold |

The added INDETERMINATE branch is the substantive change. v2 returned a point
estimate of 18.7% on its luckiest-but-one draw, which under the old rule would
have read PROCEED. Under this rule a verdict is returned **only when the interval
supports it**, so residual noise produces an honest non-answer instead of a
confident wrong one.

## 5. Correctness gates — carried over unchanged

Both suites; F10 on all six axes **in every run**; the v3 gate summary digest
byte-identical to `9fdf5e36…`; Section 9 probe 4/4; alias falsifiers F1–F3
unchanged. Any failure voids the timing result.

## 6. What this still will not establish

Unchanged from v1 §8 and v2 §7. A qualified endpoint measures the cost
truthfully; it does not supply a benefit. Emformer must still show natural idle
in a real deployment rather than a synthetic chunk loop, HBM pressure that
reclaiming ~5 MiB relieves, and additional SLO-qualified work admitted by that
reclamation. The six pinned workloads remain development workloads.

Additionally, because of defect 4, a PROCEED on boundaries 6–21 says nothing
about boundary 600. Session-length scaling of continuation size is now a known
open question and is **not** measured here.

## 7. Frozen constants

```
W = 5              warm-up boundaries, discarded but recorded
N = 16             measured boundaries (0-based indices 5..20)
R = 9              independent process-level repeats
S = 20.0 ms        spike-in calibration delay
PRELOAD = 3.0 s    clock preload before each run
ORDER_SEED  = 20260816   per-boundary arm order
BOOTSTRAP_SEED = 20260816, 10000 resamples, 95%
IDLE = 123.6 ms    PROCEED <= 30.9 ms, STOP > 61.8 ms
Null:   |median| <= 2.0 ms, CI covers 0, half-width <= 3.0 ms
Spike:  median in [18.0, 22.0] ms
Precision: null CI half-width <= 5.0 ms
```
