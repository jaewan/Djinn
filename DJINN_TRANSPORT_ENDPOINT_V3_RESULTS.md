# Transport endpoint v3 — qualification and decision

Date: 2026-08-16. Design: `experiments/djinn_transport_endpoint_v3.md`, frozen at
`c8dab24` **before the harness was written**. Harness `92a975f`.
Artifact: `artifacts/asplos/transport_endpoint_v3_20260816_92a975f`.
Measured code: `942d67f`, unchanged since its correctness gates were run.

## Verdict: AMBIGUOUS — and this time it means something

**T = 33.99 ms, 95% CI [33.57, 34.12], = 27.5% of the 123.6 ms idle interval.**

The interval lies **wholly inside** the AMBIGUOUS band (30.9–61.8 ms). The
nearest threshold sits 2.7 ms below `T_lo`, about ten times the CI half-width, so
this is not a marginal call. All nine runs passed F10 on all six axes.

| run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| median paired Δ (ms) | 33.57 | 33.99 | 33.91 | 32.77 | 34.06 | 34.38 | 33.70 | 34.12 | 34.09 |

Total spread across nine independent processes: **1.61 ms**. The old endpoint's
spread was 36.3 ms.

## The instrument was qualified first — and that changed the answer

| Control | Truth | Recovered | 95% CI | Half-width | Criterion | Result |
|---|---|---|---|---|---|---|
| **Null** (arm B = second native decoder) | 0 ms | **−0.046 ms** | [−0.155, +0.001] | **0.078 ms** | ≤ 3.0 / covers 0 | **PASS** |
| **Spike** (arm B = native + 20.0 ms) | 20.0 ms | **19.991 ms** | [19.784, 20.132] | 0.174 ms | within [18, 22] | **PASS** |

Precision criterion was a CI half-width ≤ 5.0 ms. Achieved **0.078 ms — 64×
inside requirement**.

**This is the finding that matters.** v2's endpoint reported **18.7%** on its
first run, which under the old rule reads **PROCEED**. The qualified measurement
says the true value is **27.5% — AMBIGUOUS**. The noisy endpoint would have
produced a **false PROCEED** and sent the project into Ray baseline work on a
candidate that does not qualify. Qualification did not merely tighten an error
bar; it reversed a decision.

### Why pairing works, demonstrated rather than asserted

Null run 3 had arm medians of **41.63 and 39.22 ms** — by the old estimator's
standards a badly drifted run, since v2's whole 13.6–43.0% spread came from
exactly this kind of between-block drift. Its paired median was **−0.046 ms**.
The drift landed on both arms of each pair and cancelled. That is a mechanism
fix, not a variance reduction.

Warm-up discipline is likewise vindicated by the recorded (not deleted) discards:
boundary 1 costs **187 ms**, then 51.4, 51.1, 33.7, 31.5 against a steady state of
~33 ms. Including those in a ten-boundary median, as v1/v2 did, was a large part
of the damage.

## Correction: my own §1 defect 4 was wrong

The frozen design asserted a fourth defect — that the paired difference trends
upward within a run as the RNN-T beam accumulates tokens — citing v2 run3's
sequence 24.2 → 30.5 ms. **The qualified measurement does not reproduce it.**
Mean paired difference by boundary position across nine runs drifts **−1.26 ms**
from boundaries 6–9 to 18–21, and that is driven entirely by the first measured
boundary (39.5 ms) still carrying warm-up residue.

The v2 "trend" was almost certainly an artifact of the same unpaired design: index
*i* of the native block and index *i* of the RTT block were at different wall-clock
times, so a monotone machine drift reads as a monotone session-position effect.

I flagged this as a real dependence and it was not one. What survives is the
narrower, still-untested statement: this window is 16 boundaries ≈ 2.6 s of audio,
and growth over hundreds of boundaries remains unmeasured. The *concern* is open;
the *evidence* I offered for it was bad and is withdrawn.

## Consistency with the earlier numbers

v1 measured 41.06 ms on the pre-change-A code, single run. v3 measures 33.99 ms
on the post-change-A code. The 7.07 ms difference matches change A's predicted
saving of two SHA-256 passes (2 × 3.81 = 7.6 ms) to within a millisecond. v1's
single draw happened to be close to right; that was luck, not method, and the
agreement is offered as corroboration of **change A's magnitude**, not as
rehabilitation of the old endpoint.

## What this settles and what it does not

**Settled.** Continuation transport for Emformer costs 34.0 ± 0.3 ms per
boundary, 27.5% of the application-native idle window, on boundaries 6–21 of a
session, with the contract's correctness fully intact. That number is now
reproducible to ±0.3 ms across independent processes.

**Not settled, and the frozen rule is explicit.** AMBIGUOUS means *do not proceed
to Ray on this candidate; narrow, and re-examine whether any workload has a
larger idle-to-state ratio.* Ray stays gated — now on a measurement precise
enough that the gate is a real finding rather than an absence of evidence.

**Still not established, unchanged from v1 §8.** A cheap transport removes an
objection; it does not supply a benefit. Emformer must separately show natural
idle in a real deployment rather than a synthetic chunk loop, HBM pressure that
reclaiming ~5 MiB relieves, and additional SLO-qualified work admitted by that
reclamation.

## Where the remaining 34 ms is

From the sealed v2 attribution, per 5 MiB boundary: two SHA-256 passes at 3.81 ms
each (~7.6 ms), device/host transfers ~1.2 ms, bytes copies ~0.3 ms. The
remainder — roughly 20 ms — is **per-storage Python and allocator overhead across
124 storage groups**, not bulk data movement. The v2 scaling probe already showed
this shape: collapsing 144 storages to 1 at constant bytes cut the round trip only
1.57×.

That is the honest target for any future work, and it is a different problem from
the one v1 and v2 both attacked. Reducing it means reducing per-storage work
without merging storages, since merging would change the storage topology the
identity binds and the alias contract guarantees.

## Correctness gates

Verified at `942d67f`; no file under `djinn/` changed between that commit and this
measurement. CPU suite 964 passed (5 pre-existing failures, identical at the
frozen baseline `b7d8bef`); GPU suite 23 passed (1 pre-existing, unrelated);
Section 9 probe 4/4; v3 gate summary digest byte-identical at `9fdf5e36…`; alias
falsifiers F1–F3 unchanged. F10 six axes passed in **all nine** decision runs, and
both controls self-checked that their two arms produced identical transcripts.

## Standing authorization

- **Ray baseline: still gated.** AMBIGUOUS, now measured rather than inferred.
- **Endpoint: qualified and reusable.** Any future transport change should be
  evaluated on this harness. Re-run the null control alongside it — a control that
  passed last month is not a control that passes today.
- **Session-length scaling of continuation cost: open and unmeasured.** Needs
  audio longer than the pinned 3.4 s asset.
- **Paper claims: unchanged and frozen.** No performance claim is made here.
