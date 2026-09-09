# Pinned staging, redundant copy, hash parallelism — results

Date: 2026-08-16. Protocol: `experiments/djinn_pinned_and_hashing_v1.md` (frozen
`c3c2313`). Endpoint: `experiments/djinn_transport_endpoint_v4.md` (same commit).
Artifact: `artifacts/asplos/pinned_hashing_endpoint_20260816_c3c2313`.

> **RETRACTED — see `DJINN_STATE_GROWTH_MEASUREMENT.md`.** The growth claim in
> the section immediately below is wrong by roughly 150× at one hour. Measured to
> 1000 boundaries, the payload **saturates at ~5.2 MiB by boundary 25** and stays
> flat; growth from boundary 25 to 999 is −0.05 KiB/boundary. The 48.6
> KiB/boundary figure was measured over sixteen boundaries on the tail of a
> saturation curve and wrongly read as a linear trend. The beam width is fixed at
> 10 and the streaming caches are fixed shape, so no tensor here scales with
> session length. The *manifest* does grow, at 0.082 KiB/boundary, reaching ~1.9
> MiB in an hour. **The long-session value case this section claimed is
> therefore refuted, not supported.** Everything else in this memo stands.

## Headline: the most important number here is not a latency

**The Emformer continuation grows 48.6 KiB per boundary and never shrinks.**
Measured across the 16 boundaries of the real registered-transition path:
4.47 → 5.23 MiB. The RNN-T beam accumulates tokens, and nothing prunes them.

| session length | boundaries | continuation size |
|---|---|---|
| 1 minute | 375 | **22 MiB** |
| 10-minute call | 3 750 | **183 MiB** |
| 1 hour | 22 500 | **1.07 GiB** |

This cuts two ways and both matter.

**It partially rescues the value case.** My earlier arithmetic — 4.4 concurrent
streams × 5.28 MiB = 23 MiB on a 48 GB card, memory not binding by ~2000× — used
a *short-session* state size. At ten minutes per session the state is 183 MiB and
4.4 concurrent sessions hold ~800 MiB; at an hour it is 4.7 GiB. Memory becomes a
real resource for long-lived sessions. **The value experiment should therefore
target long sessions, not the 3.4 s clip these six workloads use.**

**It is also a design defect.** Unbounded per-session state growth is a problem
independent of Djinn: a continuation that grows without limit cannot be parked,
migrated, or bounded, and `MAX_PAYLOAD_BYTES` (4 GiB) would be reached in about
four hours. Beam pruning is an upstream Emformer concern, but the contract should
probably refuse or flag unbounded growth rather than carry it silently.

Neither reading is measured. Both are now specific enough to test.

## Verdict: NONE — the null control failed again

| criterion | required | measured | |
|---|---|---|---|
| `\|median\|` ≤ 2.0 ms | yes | 0.108 | pass |
| **CI covers 0** | **yes** | **[−0.199, −0.010]** | **FAIL** |
| half-width ≤ 3.0 ms | yes | 0.095 | pass |

Provisional, unauthorised: all-runs **26.639 ms** CI [24.357, 27.962];
drift-rejected **26.286 ms** CI [24.357, 27.239]. Both would read PROCEED and
they agree. Neither counts.

## v4 change 1 is refuted — I fixed the wrong asymmetry

Slot randomisation worked mechanically: 4 of 9 runs swapped which decoder
occupied slot A. **The bias survived in both groups** — swapped −0.076 ms,
unswapped −0.108 ms. So the bias is *not* caused by decoder construction order,
which was my hypothesis.

The diagnostic that identifies it:

| pair order | median (t_B − t_A) | n |
|---|---|---|
| A first | −0.085 ms | 72 |
| B first | −0.201 ms | 72 |

**Both negative.** If this were an ordering effect — "whichever arm runs second is
warmer" — the two rows would have opposite signs. They don't. Arm B is faster
regardless of order *and* regardless of which decoder object occupies it, so the
asymmetry is structural to the arm-B code path or to allocator state, not to
ordering and not to the slot.

That is now the third distinct hypothesis about this bias, and the first two were
wrong. I am not going to propose a fourth without measuring first.

## My own protocol contains a contradiction

v4 §3 subtracts the measured bias, with uncertainty propagated. v4 §5 keeps Q1's
requirement that the null CI **cover zero**. Those cannot both bind: Q1 demands
the bias be zero, which makes change 2 — machinery built specifically to handle a
non-zero bias — unreachable. I wrote a protocol whose qualification gate makes its
central change dead code.

I am **not** relaxing Q1 now. Doing so after two consecutive failures would be
exactly the outcome-informed protocol edit this project refuses. It has to be
fixed prospectively in v5, and the fix is to decide, in advance, whether the
instrument must be *unbiased* or merely *bias-corrected* — and if the latter, what
residual bias is tolerable relative to the decision resolution.

## Change 3 worked

Drift rejection caught run 9 at an arm-A ratio of **1.375** with a paired
difference of 34.59 ms against a 26.6 ms median — the exact failure mode v3 could
not see. Both analyses agreeing is what the rule requires, and they did.

## Component results, which are valid independent of the endpoint

| | before | after |
|---|---|---|
| per-storage digest, 4.16 MiB / 126 ranges | 3.253 ms | **1.080 ms (3.01×)** |
| `build_continuation` | 9.06 ms | **6.43 ms** |
| `validate_continuation` | 6.92 ms | **4.74 ms** |
| `join_continuation` | 8.71 ms | **6.74 ms** |
| `materialize_continuation` | 5.42 ms | **3.99 ms** |

Parallel digests are held byte-identical to a serial reference over the real size
distribution, ten edge shapes, a coverage check with distinct per-range content,
and a planted worker exception that must propagate rather than yield a short list.

## The gap I could not close, stated plainly

Components improved ~6.4 ms; the endpoint moved 27.16 → 26.64 ms. Instrumenting
the *real* registered-transition path resolves part of it:

```
61.46 ms/boundary total  (matches the endpoint's arm B of 57-63 ms)
  _build_with_header      7.97 ms
  join_continuation       7.85 ms   (of which check_manifest_bounds 0.90)
  split_continuation      0.00 ms   <- item F working: the header is threaded, not recomputed
  materialize            ~4    ms
  store CAS / registry / receipts   ~8.6 ms   <- now the largest unexamined item
```

Two contributors: the endpoint's payload is **4.47–5.23 MiB, not the 4.16 MiB the
component bench used**, so the real path does more work per boundary than the
bench; and this session's endpoint was far noisier than the last (spread 10.5 ms
against 1.6 ms, half-width 1.80 against 0.276), so the before/after intervals
overlap heavily.

That accounts for some of the gap, not all of it. **I do not have a complete
explanation and am not going to invent one.** What the instrumented run does
establish is that the next target is the ~8.6 ms of store, registry and receipt
work, which no protocol has yet examined.

## Correctness gates — all hold

CPU 1074 passed (same 5 pre-existing failures); GPU 26 passed (same 1
pre-existing); F10 six axes in all nine runs; v3 gate summary digest
byte-identical at `9fdf5e36…`; Section 9 4/4; storage-partition, manifest
equivalence, and parallel-digest suites pass.

## Standing authorization

- **This result: not authorised.** No verdict, no paper claim.
- **Endpoint v5 required** before any further transport verdict: resolve the Q1 /
  bias-correction contradiction prospectively, and diagnose the arm-B asymmetry
  before hypothesising a fourth cause.
- **The value experiment should target long sessions.** State growth of 48.6
  KiB/boundary makes the 3.4 s clip unrepresentative of the regime where parking
  could pay.
