# Djinn continuation path — systems architecture review

Date: 2026-08-17. Status: **review of the implementation as it stands**, from
tracing the code path rather than from the benchmark numbers. No change is
proposed here; the plan is `DJINN_IMPROVEMENT_PLAN.md`.

## Summary

The correctness engineering is stronger than the systems engineering by a wide
margin. The data path has a **layering defect that puts it roughly 30× above the
hardware floor**, and all six transport experiments in this project optimised
*on top of* that defect rather than fixing it. None of that mattered for the
value case, which is separately dead — but it is worth recording precisely,
because it decides what to do first if a workload ever passes the screen.

## Finding 1 — the payload crosses PCIe four times to go from GPU to GPU

The store lives on `cuda:0`. The state lives on `cuda:0`. Per boundary, in
`execute_registered_transition`:

| # | step | movement |
|---|---|---|
| 1 | `_state_tensor_to_bytes(borrowed[payload])` → `.to("cpu")` | **D2H** (pageable) |
| 2 | `join_continuation` → validate → hash on CPU | — |
| 3 | `materialize_continuation` → `host.to(device, non_blocking=False)` | **H2D** |
| 4 | 146 per-storage device copies | D2D |
| 5 | transition runs | — |
| 6 | `_build_with_header` → `cat` → `assembled.copy_(staged)` | **D2H** (pinned) |
| 7 | `bytes(buffer)` | host copy |
| 8 | `_bytes_to_state_tensor` → pinned copy → `.to(device)` | **H2D** |
| 9 | store `_copy_to_device` → `clone().contiguous()` | D2D |

**Four bus crossings and four full host-side copies of ~5 MiB, to move GPU
memory to GPU memory.**

This is not sloppiness. It is forced by the integrity model: the contract
mandates validation on every join, validation means hashing, and hashing is a
CPU operation. **The trust model is not parameterized by domain.** A
same-process, same-device store is not an untrusted transport, but it pays the
untrusted-transport price on every boundary.

That is the single most consequential structural observation in this review.

## Finding 2 — this was never a transport problem

Measured on this A40 for a 5 MiB payload: D2H pinned 0.181 ms, H2D pinned
0.188 ms, host `memcpy` ~0.3 ms.

**Physics floor for the path above: well under 1 ms. Measured: ~27 ms.**

So ~97% of what this project has called "transport" is not data movement. It is
Python object churn, JSON, hashing and allocator traffic. The optimisation
history confirms it — the wins came from removing `import` statements from a
per-call path, parallelising `hashlib`, deleting a redundant `tobytes()`, and
threading a header through instead of recomputing it. Those are
serialization-runtime fixes, not transport fixes.

The label was wrong for six consecutive experiments and it shaped what was
looked at.

## Finding 3 — async infrastructure exists and is used with zero overlap

`PersistentStateStore` does this properly. `_copy_to_host` and `_copy_to_device`
allocate pinned host memory, run the copy on a dedicated `_copy_stream`, and
record an event. That side stream is real and it correctly prevents the copy from
queuing behind unrelated work on the default stream.

Then every use ends with `completed.synchronize()`.

So the pipelining machinery is present and **immediately awaited**. Meanwhile the
layer above bypasses it entirely: `_state_tensor_to_bytes` hand-rolls a pageable
`.to("cpu")`, and `continuation_bundle.py` stages with an explicit
`non_blocking=False`.

The consequence is the sharpest one in the review. **There is a 123.6 ms idle
window per boundary, and ~27 ms of blocking work is done inside it.** A park that
ran asynchronously on the side stream, overlapped with the next boundary's
compute, would cost approximately nothing in wall-clock terms regardless of how
many milliseconds of work it contains.

And the measurement methodology enforced the blocking design: the paired endpoint
synchronises around each arm, so it can only ever measure synchronous latency.
**The instrument shaped the system.** Six experiments optimised latency when the
actual requirement was occupancy — "does it fit in the window", not "how few
milliseconds is it".

## Finding 4 — a document format on the hot path

The manifest is ~49 KB of JSON per boundary: canonical serialisation with
`sort_keys` (~0.57 ms, twice per boundary), `json.loads`, and a bracket-depth
pre-scan. That is ~2–3 ms per boundary spent on a format chosen for
debuggability.

The storage table is 146 records of `(id, nbytes, offset, digest)` — a packed
fixed-size array, not a document. The manifest also grows without bound with
token count (0.082 KiB/boundary, ~1.9 MiB in an hour), which makes every one of
those costs a function of session length.

## Finding 5 — the granularity cost is inherent, not a defect

146 storages for 5 MiB is a 36 KB average, and each one costs roughly six
interpreter-level operations across build, hash, allocate, copy and view rebuild
— about 900 Python operations per boundary. That is where the time goes.

**This is the price of the contract's central feature.** Alias preservation
*requires* per-storage handling; merging storages is explicitly forbidden because
it destroys the topology the identity binds, and the storage-partition tests exist
to enforce exactly that. The thing that makes this contract interesting is the
thing that makes it slow in Python.

The correct conclusion is not that the design is wrong. It is that **a reference
implementation in Python has a floor here**, and that floor should be stated
rather than optimised against indefinitely.

## Finding 6 — resource hygiene

- **Pinned memory scales with thread count.** `_pinned_staging` is thread-local
  with four buckets, and PyTorch's caching host allocator never returns pinned
  memory to the OS. At N worker threads that is N × 4 × ~5 MiB permanently
  pinned. Pinned memory is a global, unswappable, fragmentation-inducing
  resource; it should be bounded globally, not per-thread.
- **Thread oversubscription.** The 8-worker digest pool coexists with PyTorch's
  intra-op thread pool, which defaults to core count. On a loaded host these
  compete.

## What is good, and should not be traded away

I would sign off on the correctness work without reservation.

- **Bounds before parse.** Refusing manifest nesting depth *before* `json.loads`
  is the right instinct and is rarely done.
- **Fail-closed by default**, including refusing to flatten device classes
  without an explicit opt-in — a rule my own test got wrong before the code did.
- **The alias axis earns its place.** It caught a `.clone()` that left every
  value bit-identical and destroyed the storage topology. A five-axis oracle
  would have reported a clean admission for a broken continuation.
- **Identity coverage with planted collision tests**, and non-vacuity checks on
  the differential suites. A test suite that tests whether it can fail is rare.

## Ranked, if a workload ever passes the screen

1. **Parameterize the integrity model by trust domain.** Hash at the boundary
   that needs it, not on every local join. Deletes four bus crossings and two
   host copies.
2. **Park asynchronously on the existing copy stream**, overlapped with compute.
   Changes the metric from latency to occupancy, which is the real requirement.
3. **Binary manifest.** Fixed-size records for the storage and view tables.
4. **Only then** touch anything at the Python level.

Expected result: ~1–3 ms, mostly overlapped, effectively free.

**Do none of this yet.** Memory at capacity is 0.78% of the device and the value
case is dead by ~1400× for the tested workload. A perfect transport at zero cost
moves no decision. This review exists so that the *order* is right when there is
finally a reason to act on it — architecture first, Python last, which is the
exact reverse of what this project did.
