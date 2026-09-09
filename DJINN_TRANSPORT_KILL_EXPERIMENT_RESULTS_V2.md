# Transport kill experiment v2 — results

Date: 2026-08-16. Protocol: `experiments/djinn_transport_kill_experiment_v2.md`,
frozen at `b7d8bef` **before any v2 optimization was written**.
Artifact: `artifacts/asplos/transport_kill_v2_20260816_942d67f`.
Implementation `90fc0c5`, final `942d67f`.

## Verdict: INDETERMINATE — the primary endpoint cannot decide the rule

Not PROCEED, not AMBIGUOUS, not STOP. **Six repeats of the frozen endpoint under
identical code span 13.6% to 43.0% of the idle interval**, crossing the
PROCEED/AMBIGUOUS boundary in both directions. The frozen rule is not decidable
on this measurement, so no band is claimed.

| repeat | RTT median | native median | overhead | % of 123.6 ms idle |
|---|---|---|---|---|
| run0 | 70.19 | 47.12 | 23.07 | **18.7%** (PROCEED) |
| run1 | 68.79 | 52.04 | 16.75 | **13.6%** (PROCEED) |
| run2 | 65.07 | 37.16 | 27.90 | **22.6%** (PROCEED) |
| run3 | 63.38 | 34.86 | 28.52 | **23.1%** (PROCEED) |
| run4 | 89.78 | 36.63 | 53.15 | **43.0%** (AMBIGUOUS) |
| run5 | 78.09 | 34.83 | 43.26 | **35.0%** (AMBIGUOUS) |

median 22.9%, mean 26.0%, range 29.4 points. F10 passed all six axes in all six
runs.

Had I run the endpoint once and stopped, as the protocol literally specifies, I
would have reported 18.7% and declared PROCEED. That number is real and it is
also the second-luckiest of six draws. Reporting it as the result would have
been an artifact of stopping early.

### Why the endpoint is unfit, mechanically

The endpoint is a **difference of two separately measured medians**, so any
machine drift between the RTT pass and the native pass enters the estimate at
full weight. The native arm — whose code did not change at all — ranged
**33.9 to 52.0 ms** across these runs. The noise is structured, not random:

- boundaries 1–2 are always warm-up (run3 native: 51.1, 55.0, then 35.5, 32.1…);
- runs 0–1 have an elevated *native* arm, which **deflates** the overhead;
- runs 4–5 have an elevated *RTT* arm, which **inflates** it.

Re-estimating from the same data does not rescue it. Using minima instead of
medians gives 14.3–35.9%; dropping the two warm-up boundaries gives 13.8–42.6%.
The spread is in the acquisition, not the statistic.

The A40 sits at 0 MHz SM clock when idle, so each run pays a different clock-ramp
history. The fix is not a better average over the same design — it is a different
design: interleave the two arms per boundary and take **paired** differences,
discard warm-up boundaries explicitly, lock clocks, and use far more boundaries.
That design must be frozen prospectively before it decides anything.

### This retroactively weakens the v1 verdict

v1 reported **33.2%, AMBIGUOUS**, from a single run. 33.2% sits inside the
13.6–43.0% band measured here. The v1 verdict is therefore **not separable from
noise either**, and its AMBIGUOUS label should be read as "undetermined" rather
than as a measured position in the band. The v1 memo's operational conclusion —
do not proceed to Ray on this candidate — still stands, but it stands on the
absence of evidence rather than on evidence of a specific overhead.

The profiler's own docstring warned about exactly this failure mode, citing a
native-arm median that moved 34.5→41.1 ms between runs with identical code. That
warning was written into the repository and then not applied to the endpoint the
decision rule was hung on.

## What *is* established (O)

The secondary endpoint is trustworthy — fixed shapes, 50 repeats, warm-up
discarded, IQR reported — and it moved decisively.

| stage | v1 after | v2 after | Δ |
|---|---|---|---|
| build | 18.04 | 12.25 | −5.79 |
| split | 0.39 | 0.47 | +0.08 |
| join | 16.65 | 10.12 | −6.53 |
| restore | 17.70 | 13.87 | −3.83 |
| **total** | **52.77** | **36.72** | **−16.05 (−30.4%)** |

IQR 0.04–1.49 ms, so this clears its spread by two orders of magnitude.

**Execution-path hash passes over the payload: 4.0 → 2.01**, counted by
instrumenting real calls through the digest primitive, not read off the source.
That is exactly what change A predicted.

A second effect was not anticipated in the protocol: v1 computed
`sha256(header + payload)`, and `header + payload` **materializes a fresh 5 MiB
concatenation** before hashing. Change A removed three such concatenations along
with three hash passes. Accounting: 3 passes × 3.81 ms + 3 copies × 0.34 ms ≈
12.4 ms of the observed 16.05 ms; the residual ~3.6 ms is within the build
stage's own variance (IQR 1.49) and is not claimed as explained.

### Primitive attribution on this machine (5 MiB)

| Operation | ms | Throughput |
|---|---|---|
| SHA-256 | 3.81 | 1.38 GB/s |
| **BLAKE2b-256** | **6.13** | **0.86 GB/s** |
| bytes copy | 0.34 | 15.6 GB/s |
| device → host | 0.70 | 7.5 GB/s |
| host → device | 0.52 | 10.1 GB/s |
| device → device | 0.03 | 180.8 GB/s |

## The second refuted premise (O)

**Protocol §4B was wrong. BLAKE2b-256 is 1.6× SLOWER than SHA-256 here, not 2×
faster.** CPython resolves `hashlib.sha256` to OpenSSL (`_hashlib.HASH`, using
the CPU's SHA extensions) but ships its own reference implementation for
`hashlib.blake2b` (`_blake2.blake2b`). The repository's existing use of blake2b
for weight digests was taken as evidence it was fast; it was only evidence it
was available.

The permitted change was therefore **declined**, and the per-storage field name
reverted with it. A frozen protocol sets a ceiling on what may change, never an
obligation to change it, so declining is always available and never
outcome-laundering — unlike widening, which is why the wider set had to be frozen
in advance in the first place. The realized change set is exactly
**{A: header-only bundle digest}**.

That is two refuted premises in two experiments: v1 blamed copies, v2 blamed the
hash function. Both times the frozen hypothesis was wrong and the measurement
said so. The protocol discipline is doing its job — it is what makes each of
these a finding rather than an embarrassment quietly edited away.

`test_f11_digest_primitive_is_sha256` pins the primitive so the permitted swap
cannot happen later on the strength of the same wrong assumption.

## The integrity model changed, and that is the real content of v2 (D)

The bundle digest now covers the canonical header alone. Because the header
records a digest for every storage, a payload change alters a storage digest,
alters the header, and alters the bundle digest — the payload is bound
**transitively**. This carries a precondition v1 did not have:

> the digest binds the payload only in conjunction with validation.

So validation moved from prudent to load-bearing. Public entry points
(`decode_continuation`, `restore_continuation`) validate unconditionally;
`materialize_continuation` stays private and is called only where validation has
just succeeded on the same bundle. Six **F11** falsifiers hold the model:

1. payload tampered while the bundle digest still verifies → refused by the
   per-storage digest (the transitive link itself);
2. storage digest repaired but bundle digest stale → refused;
3. fully resealed tamper → accepted, but with a **different identity**;
4. both public entry points refuse unvalidated bytes;
5. every payload byte belongs to exactly one verified storage;
6. the primitive is pinned.

Per the identity-coverage invariant, row 4 (Continuation) keeps its collision
oracle; what changed is the *construction*, and the planted tests were written
against the new construction in the same commit.

## Correctness gates — all five hold

1. CPU suite **964 passed**; 5 failures are byte-identical at the frozen baseline
   `b7d8bef`, verified in a scratch worktree, and are unrelated
   (`test_state_program_*_gpu` under `-m "not gpu"`).
2. GPU suite **23 passed**, 1 pre-existing failure
   (`test_asplos_m0_activation_patching_gpu`, a distilgpt2 subprocess harness
   returning 4) — also failing identically at baseline, and touching no
   continuation code. It passed during v1, so the environment regressed between
   then and now; that is worth a separate look and is **not** attributable here.
3. F10 all six axes, in all six runs.
4. v3 gate summary digest **byte-identical**:
   `9fdf5e369e911a02b14330011e533d7798aee455fdadc9edc56f67edec948a4c`. No
   workload verdict moved.
5. Section 9 probe **4/4 PASS**; alias falsifiers F1–F3 unchanged.

## Interpretation (I)

I1. **Change A is confirmed and worth keeping** on the strength of the secondary
endpoint and the pass count, independent of the primary endpoint's failure. The
transport is meaningfully cheaper and the contract is not weaker — it is
differently structured, with the precondition stated and tested.

I2. **The primary endpoint's failure is the more important result.** A decision
rule is only as good as the measurement it consumes, and this one was too noisy
to distinguish PROCEED from AMBIGUOUS. Freezing thresholds is necessary and was
not sufficient: the *estimator* needed freezing to a stated precision too. Every
future gate in this project should state the precision it requires and
demonstrate the endpoint achieves it before the rule is allowed to bind.

I3. **Ray remains gated**, now for a cleaner reason than v1's: not "the overhead
is in an ambiguous band" but "the overhead has not been measured to a precision
that could place it in any band."

I4. The reframe from v1 survives and sharpens. Transport is integrity-bound, not
memory-bound: hashing is still ~2 passes × 3.81 ms of irreducible bulk plus
per-storage Python overhead, while every copy in the path totals under 2 ms.

## Standing authorization

- **Ray baseline: still gated.** Unchanged.
- **Endpoint redesign (paired per-boundary arms, explicit warm-up discard, locked
  clocks, more boundaries): authorized to be designed and frozen.** It must be
  frozen prospectively, and it must demonstrate its own precision — a repeat
  spread narrow enough to resolve 25% from 50% — *before* any decision rule is
  attached to it. Until then no transport verdict should be quoted.
- **Paper claims: unchanged and frozen.** No performance claim is made here, and
  v1's 33.2% figure should not be quoted as a measured value.
