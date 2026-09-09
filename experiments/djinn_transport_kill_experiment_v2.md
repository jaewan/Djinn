# Transport kill experiment — frozen protocol v2

Status: **prospectively frozen**, 2026-08-16, committed before any v2
optimization was written and before any v2 outcome was observed.

Supersedes only §4 (the allowed set) of
`experiments/djinn_transport_kill_experiment_v1.md`. **Every threshold, endpoint
and correctness gate is carried over unchanged.** Moving a threshold after
seeing a result land in the AMBIGUOUS band would defeat the purpose of having
frozen one.

## 1. Why a v2 exists

v1 named six full-copy sites as the target. Attribution refuted that: copies
account for ~2 ms of the bulk cost while SHA-256 accounts for ~70%, and the
payload is hashed four times per boundary. The permitted copy work measured as
noise in the synthetic profiler; the end-to-end gain came from the one permitted
item that removed hash passes.

The remaining cost is therefore integrity work, and reducing it changes the
digest construction — which v1 did not permit. Rather than widen v1 after seeing
its outcome, the wider set is frozen here, prospectively, with the decision rule
untouched.

## 2. Carried over unchanged from v1

- **SLO anchor:** 160.0 ms of audio per boundary, 36.4 ms native compute,
  **123.6 ms idle interval**.
- **Primary endpoint:** F10 per-boundary transport overhead, median over ten
  boundaries, as a fraction of the idle interval.
- **Secondary endpoint:** synthetic round trip, 5.0 MiB / 144 storages, 50
  repeats, with IQR.
- **Decision rule:**

| Outcome | Condition |
|---|---|
| **PROCEED** | `T ≤ 30.9 ms` (25% of idle) and compute+transport ≤ 128 ms |
| **AMBIGUOUS** | `30.9 < T ≤ 61.8 ms` |
| **STOP** | `T > 61.8 ms` or any correctness gate fails |

- **Correctness gates:** both suites; F10 on all six axes; the v3 gate summary
  digest byte-identical to `9fdf5e36…`; Section 9 probe 4/4; alias falsifiers
  unchanged. Any failure voids the timing result.

## 3. Frozen before-state for v2

Commit `48c0657`. Per-boundary transport overhead **41.06 ms = 33.2% of idle**
(sealed: `artifacts/asplos/transport_kill_experiment_20260816_0916014`).
Synthetic round trip 52.77 ms. Four hash passes per boundary in the execution
path.

## 4. The wider allowed set — exactly two changes

**A. Bind the payload transitively rather than directly.**
Today `digest = H(header ‖ payload)`, while `header` already contains a
per-storage checksum for every storage. Change to `digest = H(header)`. Any
payload change alters a per-storage checksum, alters the header, and alters the
digest — provided the per-storage checksums are verified. They are, in
`validate_continuation`, on every decode path.

*This is a real semantic narrowing and is recorded as such:* after the change,
the digest binds the payload **only in conjunction with validation**, where
before it bound the payload standalone. The contract must therefore state that
validation is mandatory on every path that accepts a bundle from outside the
process, and the one non-validating path (`materialize_continuation`) must stay
private and used only immediately after a validation.

**B. Change the digest primitive to `blake2b(digest_size=32)`.**
Already used in this repository for weight digests, so it is existing practice
rather than a new dependency. Cryptographic strength at 256 bits is unchanged;
this is a speed change, not a weakening.

Both require `CONTINUATION_SCHEMA` to bump **v1 → v2**, and
`tests/test_continuation_api_frozen.py` to be updated in the same commit, per the
frozen API change procedure.

**Forbidden, and the experiment is void if used:**

- any Emformer-specific fast path, shape assumption, or cached schedule;
- merging distinct storages into one allocation;
- removing, skipping, or making optional any per-storage checksum;
- making validation optional on any public entry point;
- weakening bounds, the alias contract, or fail-closed behaviour;
- any further change to the copy path — v1 already established it is not the
  bottleneck, and re-touching it would confound this measurement.

## 5. Additional pre-registered diagnostic

Measure `blake2b` against `sha256` on this machine for a 5 MiB buffer, and
record the hash-pass count per boundary before and after. This is attribution,
not an endpoint, and does not affect the decision rule.

## 6. Pre-registered prediction

Removing two of four passes saves ~7.6 ms; halving the cost of the remaining two
saves ~3.8 ms; predicted `T ≈ 29.7 ms`, i.e. **24.0% of idle — just inside
PROCEED**.

This is recorded as a prediction so that it can be wrong. It sits ~1 ms from the
threshold, so a PROCEED obtained here is a *narrow* PROCEED and must be reported
as such rather than as comfortable headroom.

## 7. What a PROCEED still would not establish

Unchanged from v1 §8. A fast transport removes an objection; it does not supply a
benefit. Emformer must still show natural idle in a real deployment rather than a
synthetic chunk loop, HBM pressure that reclaiming ~5 MiB relieves, and
additional SLO-qualified work admitted by that reclamation. The six pinned
workloads remain development workloads; confirmation needs a fresh holdout.
