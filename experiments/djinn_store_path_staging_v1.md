# Store-path staging — frozen protocol v1

Status: **prospectively frozen**, 2026-08-16, after the diagnosis below and
before the change was written.

**Acceptance is component-level, and that is a deliberate downgrade.** The v4
endpoint failed its null control, so no end-to-end verdict is available and none
is claimed here. This protocol therefore accepts on isolated measurement plus
correctness gates only, and the result must not be quoted as a transport verdict.

## 1. Diagnosis (O)

Profiling the real registered-transition path attributed ~8.6 ms per boundary to
store, registry and receipt work that no previous protocol examined. Within it:

| candidate | measured | note |
|---|---|---|
| **`_bytes_to_state_tensor`, 5.2 MB** | **1.146 ms** | called per boundary for the payload |
| ↳ `bytearray(blob)` copy | 0.259 ms | required today: `frombuffer` needs a writable buffer |
| ↳ `.to(cuda)` from pageable | 0.529 ms | |
| ↳ **via pinned staging** | **0.323 ms** | the whole operation, replacing both |
| `_decode_metadata` | 0.420 ms | small |
| `_encode_metadata` | 0.441 ms | small |
| factory interception, ~440 continuation calls | ~1.45 ms | see §3 |

The store keeps its values on the store's device, so a continuation built from
CUDA tensors is assembled on the host and then pushed back to the device. The
device→host leg is unavoidable (SHA-256 runs on the CPU); this protocol targets
only the host→device leg, which currently goes through a fresh `bytearray` and a
pageable transfer.

## 2. Allowed set — one change

**M. Stage the host→device conversion in a pinned, size-keyed, reused buffer**,
reusing the existing `_pinned_staging` helper, replacing the `bytearray` copy plus
pageable transfer. Same thread-local, bounded, degrade-to-pageable semantics as
item G — a shared buffer would let concurrent conversions corrupt each other.

Measured 1.146 → 0.323 ms, so the predicted saving is **~0.82 ms per boundary**.

**Forbidden:** changing what is stored or its layout; making any validation
conditional; unbounded pinned growth; sharing a staging buffer across threads.

## 3. Explicitly declined, with the reason

**The remaining factory-interception overhead (~1.45 ms) is left alone.** A
module-level "no capture or context is active anywhere" flag would let
`should_intercept` short-circuit to a single integer test, worth perhaps 0.8 ms.
It is declined because maintaining that flag correctly requires hooking every
place a capture starts or an interception context is set, and a stale flag would
silently disable interception for the lazy-tensor frontend — a correctness
failure in a subsystem unrelated to continuations, in exchange for 0.8 ms on a
path whose end-to-end effect currently cannot be measured at all.

That trade is not worth taking now. If the endpoint is ever repaired and the
value case established, it can be revisited with its own protocol.

## 4. Correctness gates

Both suites; F10 six axes; v3 gate summary digest byte-identical to `9fdf5e36…`;
Section 9 4/4; the storage-partition, manifest-equivalence and parallel-digest
suites. Plus a falsifier that a round trip through the staged conversion is
**byte-identical** to the unstaged one, including for buffers larger than the
staging cache bound and for concurrent use from multiple threads.

## 5. What this does not establish

No transport verdict. The endpoint is unqualified, and on this project's own
analysis the value case for the whole line of work is unestablished and the
candidate workload is compute-bound with state that is negligible at short
session lengths. This is engineering hygiene on a path already shown to work, not
evidence for a claim.
