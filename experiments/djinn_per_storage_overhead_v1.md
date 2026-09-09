# Per-storage overhead experiment — frozen protocol v1

Status: **prospectively frozen**, 2026-08-16, committed after the diagnosis below
and **before any optimization was written**.

## 0. Process change, stated deliberately

v1 and v2 of the transport experiment each froze an allowed set against a
*guessed* bottleneck and were wrong both times — copies were ~2 ms of ~55, and
BLAKE2b turned out 1.6× slower than the SHA-256 it was to replace. The freeze
protected against outcome-informed *widening*, which is what it is for, but it
could not protect against aiming at the wrong thing.

So this protocol inverts the order: **diagnose first, freeze the allowed set
against the measurement.** Freezing still happens before any optimization is
written and before any post-optimization number exists, which is what stops the
set from being widened once results are seen. Evidence-informed targeting is not
the failure mode; outcome-informed widening is.

## 1. Diagnosis (O) — sealed with this protocol

Subject: the real Emformer continuation after five boundaries — **150 tensors
over 146 storages, 4.36 MB payload, 49 KB manifest, median storage 2048 bytes**,
20 zero-byte storages. Method: cProfile for call-site *ordering* only (its
per-call overhead inflates precisely the many-small-calls pattern under study),
plus micro-benchmarks at the real multiplicity for *magnitudes*.

Stage medians (no profiler attached): build 9.06, split 0.57, join 8.73,
validate 6.92, restore 13.35, materialize 6.36 ms.

Attributed components:

| item | ms | note |
|---|---|---|
| SHA-256, 2 passes | ~6.5 | already minimal after transport v2 |
| **factory-interception overhead on `torch.empty`** | **~4.0** | ~442 calls/boundary, 3.0 → 12.1 µs each |
| per-tensor view rebuild ×150 | 1.81 | mostly interception |
| per-storage device alloc ×146 | 1.51 | mostly interception |
| canonical header JSON ×3 | ~1.7 | 0.57 ms each |
| **`check_manifest_bounds` on 49 KB** | **~1.5** | 5× slower than parsing the JSON it guards |
| per-storage D2H copies ×146 | 2.07 | vs 0.64 for one bulk copy |
| metadata encode | 0.23 | |

### The finding

**A large part of what the v3 endpoint charges to continuation transport is not
the continuation contract at all.** `import djinn.core.continuation_bundle` runs
`djinn/core/__init__.py`, which imports the frontend and installs a global
monkeypatch over `torch.empty` and friends. The wrapper executes **three
`from … import …` statements inside every intercepted call** — 22 290
`importlib._bootstrap.parent` calls for 7 430 tensor creations, exactly 3 each —
plus `is_capturing()` twice and an `AsyncLocal`/`ContextVar` lookup. Measured:
**3.0 µs → 12.1 µs per `torch.empty`, 4.23×**, and a continuation boundary makes
roughly 442 such calls.

`check_manifest_bounds` is the second self-inflicted item: a byte-at-a-time
Python loop that bounds nesting depth before parsing. Bounding before parsing is
correct and must stay — a decoder that parses before it bounds has no bound — but
at **1.235 ms for 40 KB it is 5× the cost of `json.loads` on the same bytes.**

## 2. Allowed set — exactly three changes, all generic

**A. Hoist the per-call imports out of the interception hot path.** Resolve
`is_capturing` and `should_intercept` once and reuse the binding, instead of
re-executing import statements on every tensor creation. Same logic, same order,
same decisions.

**B. Short-circuit the interception decision for calls that cannot be
intercepted.** Preserve the exact predicate: interception happens iff the context
is CAPTURING, or a capture is active, or the device is `remote_accelerator` /
`privateuseone`. Any restructuring must return the identical boolean for every
input.

**C. Make `check_manifest_bounds` scan only structural characters,** using a
compiled pattern to locate braces, brackets, quotes and escapes rather than
looping over every byte in Python. **Every refusal it makes today it must still
make, and no input it accepts today may be refused** — this is a security bound,
and the tests that pin it are the acceptance criterion, not the speed.

**Forbidden, and the experiment is void if used:**

- any Emformer-specific fast path, shape assumption, or cached schedule;
- merging distinct storages (it would change the topology the identity binds);
- removing, skipping, weakening, or making conditional any bound, checksum,
  validation, or the alias contract;
- changing the digest construction again, or the wire shape;
- disabling interception globally, or making its installation conditional on
  something the caller controls — the predicate must be preserved exactly.

## 3. Architectural defect recorded, not fixed here

`djinn/core/__init__.py` imports `..frontend.semantic.semantic_metadata` and
calls `initialize_global_builder()`, so importing the substrate-neutral core has
the global side effect of monkeypatching `torch`. The existing frozen-API test
`test_core_modules_do_not_depend_on_the_server` checks for `djinn.server`, `ray`,
`vllm` and `sglang` — the frontend was simply never on that list.

Fixing it means making the whole `djinn` package `__init__` lazy, which is a
structural change with real breakage risk and **no place inside a performance
experiment**. Per the identity-coverage discipline, the gap is recorded as a
**`xfail(strict=True)` test** so that closing it later *fails the suite* and
forces this record to be updated in the same commit. It is not silently omitted
and it is not quietly fixed under cover of an optimization.

## 4. Endpoint and decision rule

The **qualified v3 endpoint**, unchanged: `experiments/djinn_transport_endpoint_v3.md`,
R = 9 fresh processes, W = 5, N = 16, paired interleaved arms, bootstrap CI.

Thresholds unchanged from transport v1, and the INDETERMINATE branch retained:

| Outcome | Condition |
|---|---|
| **PROCEED** | `T_hi ≤ 30.9 ms` and compute+transport ≤ 128 ms |
| **AMBIGUOUS** | `[T_lo, T_hi] ⊂ (30.9, 61.8]` |
| **STOP** | `T_lo > 61.8 ms`, or any correctness gate fails |
| **INDETERMINATE** | the CI crosses any threshold |

**The null control is re-run in the same session, on the changed code, and must
pass its original criteria.** A control that passed yesterday is not a control
that passes today, and item B touches a code path the harness itself executes.

## 5. Correctness gates — all must hold

Both suites (the frontend suites especially, since A and B touch frontend code);
F10 six axes in every run; v3 gate summary digest byte-identical to `9fdf5e36…`;
Section 9 probe 4/4; alias falsifiers F1–F3; the manifest-bound refusal tests.

## 6. Pre-registered prediction

Before state **T = 33.99 ms, CI [33.57, 34.12]**, AMBIGUOUS.

A recovers ~2.5 ms, B ~1.5 ms, C ~1.2 ms; predicted **T ≈ 28.8 ms**, which would
be **PROCEED**.

Recorded so it can be wrong, and flagged for what it is: **this change set is
predicted to flip the verdict across a threshold.** The prediction sits 2.1 ms
below the 30.9 ms boundary while the endpoint's half-width is ~0.3 ms, so the
CI should land clearly on one side. If it straddles, the answer is INDETERMINATE
and no flip is claimed.

## 7. What a PROCEED would still not establish

Unchanged. A cheap transport removes an objection; it does not supply a benefit.
And it should be stated plainly in any write-up that a large part of this
reduction is **Djinn ceasing to charge itself for its own frontend**, not the
continuation contract becoming cheaper.
