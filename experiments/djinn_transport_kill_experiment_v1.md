# Transport kill experiment — frozen protocol v1

Status: **prospectively frozen**, 2026-08-16, committed before any optimization
was written and before any optimized outcome was observed.

Purpose: decide whether continuation transport can be made cheap enough that
**placement, not serialization, becomes the dominant remaining question** — or
whether it cannot, in which case the performance thesis stops here.

This is a bounded diagnostic with a stop rule, not an optimization project.

## 1. The SLO anchor, derived not chosen

The candidate workload is `emformer_online_asr`, the only admitted-oracle
workload with both structural opportunity and a genuine application-native idle.
Its boundary is one streaming audio chunk. From the pinned bundle:

```
segment_length 16 frames x hop_length 160 samples = 2560 samples
2560 samples / 16000 Hz = 160.0 ms of audio per boundary
```

So each boundary has a **160.0 ms real-time budget**. Measured native compute is
**36.4 ms** (median, sealed v3 record), leaving an **idle interval of 123.6 ms**
per boundary. That idle window is the entire resource Djinn placement would
exploit: state can only be parked and restored inside it.

Every threshold below is expressed against that 123.6 ms, because a transport
cost is only meaningful relative to the window it is supposed to create value
in. This anchor is derived from the pinned bundle and the sealed record, not
selected to make a result come out.

## 2. Frozen before-state

- Implementation: commit `99168ec`.
- Sealed before-profile:
  `artifacts/asplos/continuation_transport_profile_20260816_71ed2ea`
  (5.0 MiB over 144 storages, 50 repeats) — build 19.93 ms, split 0.39,
  join 16.61, restore 17.64, **total median 54.57 ms**.
- Sealed end-to-end before-state: F10 at
  `artifacts/asplos/emformer_rtt_f10_20260815_1b52591`, per-boundary RTT
  median ~120 ms against native ~36 ms, i.e. **~84 ms transport overhead**,
  which is **68% of the 123.6 ms idle interval**.

## 3. Exact copy inventory (the target)

Six full-copy sites, all generic:

| Site | Operation |
|---|---|
| `continuation_bundle.py:_storage_bytes` | device → CPU tensor → numpy → `bytes` → `bytes()` |
| `continuation_bundle.py` build | per-storage `bytearray.extend` into a growing payload |
| `continuation_bundle.py` restore | payload slice → `bytearray` → `frombuffer` → per-storage H2D |
| `registered_transition.py:_bytes_to_state_tensor` | `bytearray` copy + H2D |
| `registered_transition.py:_state_tensor_to_bytes` | device → CPU → numpy → `bytes` → `bytes()` |
| `execute_registered_transition` | `validate_continuation` runs **twice** per boundary (join, then restore) |

## 4. Allowed optimizations — generic only

Permitted:

1. remove redundant immutable re-wrapping (`bytes(x.tobytes())`);
2. read storage bytes through a `memoryview` rather than numpy materialization;
3. preallocate the payload buffer instead of repeated `extend`;
4. one host→device staging transfer per bundle, then device-to-device slices;
5. one device→host transfer per bundle where the source is contiguous;
6. eliminate the duplicated validation by materializing through a private path
   at the single call site where validation has just happened, leaving the
   public `restore_continuation` validating unconditionally.

**Forbidden**, and the experiment is void if used:

- any Emformer-specific fast path, shape assumption, or cached schedule;
- weakening validation, checksums, bounds, or the alias contract;
- merging distinct storages into one allocation (it would change the storage
  topology the identity binds);
- trading correctness for speed anywhere.

## 5. Correctness gates — all must hold after optimization

1. full CPU and GPU suites pass, including the frozen-API and identity-coverage
   suites;
2. F10 passes all six axes with independently constructed decoders;
3. the v3 gate republished summary digest is **byte-identical** to
   `9fdf5e369e911a02b14330011e533d7798aee455fdadc9edc56f67edec948a4c`;
4. `scripts/djinn_section9_blocker_probe.py` reports 4/4 PASS;
5. alias topology tests (F1, F2, F3) unchanged.

Any failure voids the performance result regardless of the timing.

## 6. Endpoint and trial design

- **Primary endpoint:** F10 per-boundary transport overhead, median over the ten
  boundaries, expressed as a percentage of the 123.6 ms idle interval.
- **Secondary endpoint:** synthetic round-trip median at 5.0 MiB / 144 storages,
  50 repeats, with IQR, from the committed profiler.
- Both arms run on the same idle A40, same interpreter, same bundle sizes.
- A change counts only when it clears both the observed spread and a 2%
  relative floor, per the profiler's existing rule.

## 7. Decision rule — frozen

Let `T` be the optimized per-boundary transport overhead and `I` = 123.6 ms.

| Outcome | Condition | Action |
|---|---|---|
| **PROCEED** | `T ≤ 0.25·I` (≤ 30.9 ms) **and** compute+transport ≤ 0.80 × 160 ms | serialization is no longer dominant; placement becomes the open question |
| **AMBIGUOUS** | `0.25·I < T ≤ 0.50·I` (30.9–61.8 ms) | do not proceed to Ray on this candidate; narrow, and re-examine whether any workload has a larger idle-to-state ratio |
| **STOP** | `T > 0.50·I` (> 61.8 ms) **or** any correctness gate fails | stop the performance thesis; transport still dominates the window it exists to create value in |

## 8. What a PROCEED does not establish

Even a near-zero transport cost does not establish value. Emformer must still
show, separately and prospectively: natural idle periods in a real deployment
rather than a synthetic chunk loop; HBM pressure that reclaiming 5 MiB actually
relieves; and additional SLO-qualified work admitted by that reclamation. A fast
transport removes an objection; it does not supply a benefit.

The six pinned workloads are development workloads from here on. Any confirmatory
claim needs a fresh holdout.
