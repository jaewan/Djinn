# Header recomputation and D2H batching — frozen protocol v1

Status: **prospectively frozen**, 2026-08-16, committed after the diagnosis below
and **before any optimization was written**. Same order as the per-storage
protocol: diagnose, freeze against the measurement, then implement.

## 1. Diagnosis (O)

Real Emformer continuation: 150 tensors, 146 storages, 4.36 MB payload, 49 KB
manifest, median storage 2048 bytes, 20 zero-byte storages.

**Canonical header call count, instrumented rather than read off the source:**
build 1, split 1, join (via validate) 1 — **3 per boundary**, at 0.42–0.57 ms
each. Making the serialisation itself cheaper is not available: `sort_keys=False`
saves only 0.058 ms and the canonical form requires deterministic key order. The
only saving is calling it fewer times.

**Device→host transfer on the build path**, 146 storages, measured three ways:

| approach | ms |
|---|---|
| per-storage D2H (current) | 1.919 |
| device buffer + per-storage D2D + one D2H | 1.614 |
| **one `torch.cat` + one D2H** | **0.475** |

The middle option barely helps: the 146 launches are the cost, not the transfer,
so moving them device-side keeps most of it. `torch.cat` replaces 146 launches
with one.

**Restore fill.** Already staged — one H2D of the whole payload, then per-storage
D2D — from transport v1. What remains is 140 non-empty D2D launches:

| approach | ms |
|---|---|
| per-storage D2D (current) | 0.739 |
| **`torch._foreach_copy_`** | **0.043** |

17×, and each storage keeps its own allocation; only the copies are batched.

## 2. Allowed set — exactly three changes, all generic

**D. One `torch.cat` staging buffer, then a single device→host transfer** on the
build path, replacing 146 separate D2H copies. Storages remain **distinct
allocations**; only the transfer is batched. Must handle zero-byte storages and
mixed CPU/CUDA storages, falling back where a single transfer is not applicable.

**E. `torch._foreach_copy_` for the restore fill**, replacing 140+ separate D2D
copies. Each storage keeps its own allocation — the batching is of the copy
calls, not of the memory.

**F. Compute the canonical header once per boundary on the write path.**
`build_continuation` already produces those exact bytes to derive the digest;
thread them to `split_continuation` instead of recomputing them. Implemented by a
private builder variant and an optional argument, so the public API and the
`ContinuationBundle` dataclass are untouched.

**`validate_continuation` must keep recomputing the header, unconditionally.**
Under the v2 integrity model the bundle digest covers the header alone, so
recomputing it from the fields *is* the binding between fields and digest. A
cached header there would verify nothing. This is the one place where the
duplicated work is the point.

Caching the header on the bundle was considered and rejected: `storages` is a
tuple of *mutable* dicts, so a cache could go stale, and today a post-build
mutation is caught by validate's recomputation while with a cache it would be
silently dropped. Threading the value through has no such hazard because it is
used immediately.

**Forbidden, and the experiment is void if used:**

- giving distinct storages a shared backing allocation — `torch.cat` and
  `_foreach_copy_` must batch *operations*, never merge *storages*;
- any Emformer-specific fast path, shape assumption, or cached schedule;
- a cached or skipped header in `validate_continuation`;
- removing, weakening, or making conditional any bound, checksum, validation, or
  the alias contract;
- changing the digest construction or the wire shape.

## 3. Endpoint, decision rule, and controls

The **qualified v3 endpoint**, unchanged. R = 9 fresh processes, W = 5, N = 16,
paired interleaved arms, bootstrap CI. Thresholds unchanged from transport v1,
INDETERMINATE branch retained. **The null control is re-run on the changed code
and must pass its original criteria.**

## 4. Correctness gates

Both suites; F10 six axes in every run; v3 gate summary digest byte-identical to
`9fdf5e36…`; Section 9 probe 4/4; alias falsifiers F1–F3; manifest-equivalence
suite including its planted-defect check.

**One gate is added, because D and E are exactly the changes that could merge
storages by accident:** a falsifier asserting that after a restore the storage
partition is unchanged — distinct `storage_id`s keep distinct backing
allocations, and the deliberate sharing groups keep sharing. F10's alias axis
already compares arms; this checks the property directly rather than relying on
two arms being wrong in the same way.

## 5. Pre-registered prediction

Before state **T = 30.072 ms, CI [29.921, 30.750]**, PROCEED by 0.15 ms.

D recovers ~1.44 ms, E ~0.70, F ~0.5; predicted **T ≈ 27.5 ms**, 22.2% of idle.

The verdict is predicted **not to change** — it is already PROCEED. What this
experiment is actually for is turning a **0.15 ms margin into roughly 3.4 ms**,
so that the PROCEED is robust to a longer session, a different machine, or a
larger beam rather than being one bad run from AMBIGUOUS. A result that lands
back above 30.9 ms would say the previous PROCEED was not reproducible, which is
worth knowing on its own.

## 6. What this still will not establish

Unchanged. A cheap transport removes an objection; it does not supply a benefit.
Emformer must still show natural idle in a real deployment, HBM pressure that
reclaiming ~5 MiB relieves, and additional SLO-qualified work admitted by that
reclamation. None of that is measured here.
