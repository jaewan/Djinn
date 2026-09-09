# Pinned staging, redundant copy, and hash parallelism — frozen protocol v1

Status: **prospectively frozen**, 2026-08-16, committed after the diagnosis below
and **before any optimization was written**. Same order as the last two
protocols: diagnose, freeze against the measurement, implement, measure.

Endpoint: `experiments/djinn_transport_endpoint_v4.md`. **v4 must pass its
qualification before this experiment's decision run counts.**

## 1. Diagnosis (O)

All measured on this A40 with the real Emformer continuation (4.16 MiB payload,
146 storages, 126 non-empty).

**Storage size distribution, which turns out to matter:**

| size | count | share of bytes |
|---|---|---|
| 102400 B | 40 | 3.91 MiB |
| 40960 B | 3 | |
| 2048 B | 60 | |
| 4096 B | 2 | |
| 4 B | 20 | |
| 0 B | 20 | — |

**44 storages above 4 KB hold 4.03 MiB (97%); 82 storages at or below 4 KB hold
0.13 MiB (3%).** The work is concentrated, which is what makes byte-balanced
partitioning effective.

**Transfers:**

| operation | pageable | pinned |
|---|---|---|
| D2H, 4.16 MiB | 0.746 ms (7.25 GB/s) | **0.181 ms (24.1 GB/s)** |
| H2D, 4.16 MiB | 0.468 ms | 0.188 ms |

**Redundant copy:** `memoryview.tobytes()` on the assembled staging buffer costs
**0.311 ms** and copies 4.16 MiB the process already exclusively owns.

**Hashing, the largest item:**

| | ms | note |
|---|---|---|
| serial, 126 storages | **3.901** | 1.12 GB/s |
| one hash over the whole payload | 3.801 | so per-call overhead is only 0.10 ms |
| 4 threads / 4 tasks | 1.641 | 2.38× |
| **8 threads / 8 tasks** | **1.562** | **2.50×** |
| 16 threads / 15 tasks | 2.258 | 1.73× — worse |

Hashing is compute-bound, not call-overhead-bound, and scales to about 2.5× and
no further. Scaling is far below 8× because the Python level — memoryview
slicing, object construction, `hexdigest()` — holds the GIL between the segments
where `hashlib` releases it. **8 threads is the measured optimum on this host and
is frozen as such**; 16 is measurably worse.

The execution path hashes the payload **twice** per boundary (build, and
join→validate), so the available saving is ~2 × 2.34 ms.

Hashing on the GPU was considered and is refuted, not merely declined: SHA-256 is
Merkle–Damgård, so one digest is one sequential 64-byte chain occupying one of
10752 lanes with no hardware SHA instruction. An independent measurement puts a
single 4 MiB digest on this A40 at **129 ms, 42× slower than one CPU core**.

## 2. Allowed set — exactly three changes, all generic

**G. A pinned, size-keyed, reused staging buffer for the build-side assembly.**
The buffer must be **cached and reused across boundaries**, never allocated per
boundary. Cold pinned allocation costs ~110 ms; PyTorch's caching host allocator
makes warm reuse ~0.02 ms, and it **never returns pinned memory to the OS**, so
the pool must be bounded and keyed by exact size (the allocator segments, and
near-miss sizes waste reserved memory).

**H. Remove the redundant `tobytes()`** on the assembled buffer. The payload must
remain `bytes` on the `ContinuationBundle` — that is the frozen wire contract —
so this is permitted only where the copy is genuinely redundant, not by changing
the payload type.

**I. Parallelise the per-storage digest loop** in `build_continuation` and
`validate_continuation` across a bounded thread pool, partitioning the storages
into byte-balanced **contiguous runs**. Frozen: **8 workers**, engaged only when
the payload exceeds **256 KiB** (below which pool overhead dominates). Digest
values and their order must be identical to the serial computation.

**Forbidden, and the experiment is void if used:**

- changing the digest algorithm, the digest construction, or the wire shape;
- reducing the number of hash passes by making any validation conditional,
  skipped, or cached — under the v2 integrity model that recomputation *is* the
  binding between fields and digest;
- any Emformer-specific fast path, shape assumption, or cached schedule;
- merging distinct storages, or giving them a shared backing allocation;
- unbounded thread or pinned-memory growth;
- `cudaHostRegister` on memory this process did not allocate — it snapshots the
  VA→PA translation with no MMU notifier and silently serves stale pages if the
  backing changes.

## 3. Correctness gates

Both suites; F10 six axes in every run; v3 gate summary digest byte-identical to
`9fdf5e36…`; Section 9 probe 4/4; alias falsifiers F1–F3; the storage-partition
suite; the manifest-equivalence suite with its planted-defect check.

**Added for item I, because a parallel hash is exactly the change that could
silently reorder or drop a digest:** a falsifier asserting that the parallel path
produces digests **byte-identical to the serial path**, over the real size
distribution including the 4-byte and 0-byte storages, and that an exception
raised inside a worker propagates rather than being swallowed.

## 4. Pre-registered prediction

Before state: **provisional `T = 27.164 ms`** (the v3 measurement, unauthorised
because its null control failed — v4 exists to replace it, so the true before
state will be re-measured under v4 in this same session).

G recovers ~0.57 ms, H ~0.31 ms, I ~4.7 ms; predicted **T ≈ 21.6 ms**, 17.5% of
idle, comfortably PROCEED.

Recorded so it can be wrong. Note that the prediction for I is larger than G and
H combined by a factor of five: **if this experiment matters, it is a hashing
experiment**, and the two copy items are rounding on top of it.

## 5. What a PROCEED still would not establish

Unchanged, and by now well established: a cheap transport removes an objection, it
does not supply a benefit. On this project's own arithmetic — 36.4 ms compute per
160 ms boundary caps the GPU at ~4.4 concurrent real-time streams, whose combined
continuation state is ~23 MiB on a 48 GB card — memory is not the binding
resource for this workload by roughly three orders of magnitude. No transport
speed changes that.
