# Per-storage overhead experiment — results

Date: 2026-08-16. Protocol: `experiments/djinn_per_storage_overhead_v1.md`,
frozen at `d988a52` **before any optimization was written**.
Endpoint: the qualified v3 endpoint, unchanged. Implementation `166a18c`.
Artifact: `artifacts/asplos/per_storage_endpoint_20260816_166a18c`.

## Verdict: PROCEED — by 0.15 ms

| | before | after |
|---|---|---|
| endpoint `T` | 33.994 ms | **30.072 ms** |
| 95% CI | [33.568, 34.121] | **[29.921, 30.750]** |
| % of 123.6 ms idle | 27.5% | **24.3%** |
| verdict | AMBIGUOUS | **PROCEED** |

The frozen rule is `PROCEED iff T_hi ≤ 30.9 ms and compute+transport ≤ 128 ms`.
`T_hi = 30.750` and compute+transport is 62.10 ms. Both hold, so the rule returns
PROCEED and that is the recorded outcome.

**The margin is 0.15 ms.** That is 0.12% of the idle window, smaller than the CI
half-width (0.414 ms), and **one of the nine runs (31.438 ms) individually
exceeds the threshold**. The rule is applied as frozen — moving a threshold or
bolting on a margin requirement after seeing the number is precisely the move
this project refuses — but a PROCEED this narrow should be treated as "the
transport is no longer clearly dominant", not as headroom. A longer session, a
different machine, or a slightly larger beam would plausibly move it back.

The before/after CIs do not overlap, so the **3.92 ms reduction is real**.

Null control re-run on the changed code: **−0.088 ms, CI [−0.257, 0.023], PASS**
on all four criteria. Required by the protocol because items A and B touch a code
path the harness itself executes.

## Most of the win was Djinn not charging itself for its own frontend

The protocol requires this be said plainly, so: **roughly two thirds of the
reduction is not the continuation contract getting cheaper.**

`import djinn.core.continuation_bundle` runs `djinn/core/__init__.py`, which
imports the frontend and monkeypatches `torch.empty` process-wide. The wrapper
ran **three `from … import …` statements inside every intercepted tensor
creation** — 22 290 `importlib` lookups per 7 430 calls, exactly three each — and
read its context through `getattr(local, name, default)`, which **raises and
catches an AttributeError on every miss**, the common case, while `_ensure_state`
*writes* the ContextVar the first time it sees None.

| | before | after |
|---|---|---|
| interception overhead, 442 calls/boundary | 3.956 ms (4.23×) | **1.459 ms (2.40×)** |
| `check_manifest_bounds`, 40 KB | 1.235 ms | **0.551 ms** |
| per-storage device alloc ×146 | 1.511 ms | 0.889 ms |
| per-tensor view rebuild ×150 | 1.810 ms | 1.169 ms |

## Three refuted premises, one of them about my own test

**1. My mechanism for item C was wrong.** The protocol proposed scanning
structural bytes with a compiled pattern. Measured: **1.357 ms against the byte
loop's 1.235 — slower.** A JSON manifest is dense with quotes and it allocated a
match object for 2 520 of them. What works is to stop reasoning about quoting per
byte at all: delete whole JSON strings in C, so nothing surviving can be inside a
string, then strip to brackets and loop over those.

**2. The obvious regex for that was also wrong.** `"(?:[^"\\]|\\.)*"` costs
1.360 ms for the substitution alone — the alternation makes the engine step per
character. The unrolled form `"[^"\\]*(?:\\.[^"\\]*)*"` matches the same language
at **0.529 ms**, 2.6× faster.

**3. My equivalence corpus was vacuous, and the non-vacuity test caught it.**
`check_manifest_bounds` is a security bound, so equivalence to the original —
kept verbatim as an oracle — is the acceptance criterion rather than speed. I
also added a planted-defect test asserting the corpus can distinguish a scanner
that ignores escapes. **It failed.** Every escape case was shallow, so both the
correct and the broken scanner merely returned "accepted" and matched. Escape
handling only changes an *outcome* when it changes whether the depth limit is
crossed, so the corpus now pairs each escape with enough brackets to cross it.

Without that check I would have shipped a rewrite of a security bound behind a
test suite that proved nothing, and reported it as verified. That is the third
consecutive experiment in which a frozen premise was refuted by measurement, and
the first in which the refuted premise was about my own verification.

## The prediction was optimistic

Pre-registered: A ~2.5, B ~1.5, C ~1.2, total ~5.2 ms, predicted **T ≈ 28.8 ms**.
Actual reduction **3.92 ms**, `T = 30.07 ms`. Overshot by 1.3 ms, and that 1.3 ms
is the difference between a comfortable PROCEED and a 0.15 ms one. The direction
was right and the magnitude was not.

## Architectural defect: recorded, not fixed

`tests/test_core_substrate_neutrality.py` adds two **`xfail(strict=True)`** tests:
that importing `djinn.core` pulls in no `djinn.frontend`, and the stronger
property that it does not monkeypatch `torch`. Both fail today. Closing either
will *fail the suite* and force this record to be updated in the same commit.

The existing frozen-API test checked `djinn.server`, `ray`, `vllm` and `sglang` —
the frontend was never on the list, and **nothing checked for side effects at
all**. A dependency rule that counts only module names cannot see a global
monkeypatch. Fixing it means making the package `__init__` lazy, which is a
structural change with real breakage risk and no place inside a performance
experiment.

## Correctness gates — all hold

CPU suite **1050 passed** (5 pre-existing failures, identical at baseline `b7d8bef`);
GPU suite 23 passed, 1 pre-existing; F10 six axes in **all nine** decision runs;
v3 gate summary digest byte-identical at `9fdf5e36…`; Section 9 probe 4/4;
alias falsifiers unchanged; 85 manifest-equivalence tests including the
planted-defect check.

## What this changes, and what it does not

**Changes.** Under the frozen rule, serialization is no longer the dominant
question for this candidate and placement becomes the open one. Ray baseline work
is no longer gated by the transport verdict.

**Does not change.** A cheap transport removes an objection; it does not supply a
benefit. Emformer must still show natural idle in a real deployment rather than a
synthetic chunk loop, HBM pressure that reclaiming ~5 MiB relieves, and additional
SLO-qualified work admitted by that reclamation. None of that is measured.

**My recommendation, which the rule does not dictate.** Given a 0.15 ms margin, I
would not treat this PROCEED as durable. Re-measure on a fresh holdout workload
and a longer session before committing significant effort to the Ray baseline; the
transport is right at the boundary, not past it.

## Where the remaining 30 ms is

Roughly: 6.5 ms hashing (two passes, already minimal), ~1.5 ms residual
interception, ~1.2 ms per-tensor view rebuild, ~0.9 ms per-storage allocation,
~1.7 ms canonical-header JSON across three calls per boundary, ~2.1 ms
per-storage D2H copies against 0.65 for one bulk copy, ~0.55 ms manifest bounds.
The remainder is store CAS/publish and the transition itself.

The two largest untouched items are the **canonical header being recomputed three
times per boundary** and the **146 separate D2H copies**. Neither was in this
protocol's allowed set. Both would need their own frozen protocol, and on the
evidence of the last three experiments, their own diagnosis first.
