# Bounded deferred placement evidence: one A40 diagnostic

Acquired runtime/observer source: `7fdfe7b`. No production runtime changes.
One fresh profile, one warmup cycle and two measured cycles for each of two
8K sessions. No pressure, competitor or repeated performance campaign.

## Result

The corrected reader passes 23 base checks, four full native-output vector
comparisons among those checks, placement/close checks, and deferred-stream
validation. All 32 copy markers were preserved in order (11,735 payload bytes,
limits 2 MiB and 1,024 records). File and directory durability completed about
51.8 ms after the worker body completed. This endpoint includes cleanup; it is
not the last service response. Pre-flush crash durability is deliberately absent.
Python/container overhead is additional to the payload-byte bound.

| Warmed inclusive interval | Range (ms) |
|---|---:|
| Server IO_WAIT handler | 38.01–40.11 |
| Server COMPUTE handler | 25.25–28.38 |
| Client phase call, including its journal | 66.76–83.37 |
| Separate physical observation | 75.15–98.12 |
| Existing park completion fence | 29.33–33.82 |
| Existing restore completion fence | 14.03–19.05 |

The earlier observer's warmed server range was 115–167 ms. This is a descriptive
cross-capture contrast, not a paired speedup estimate. No spans are subtracted
to manufacture corrected historical latency. Once synchronous marker writes no
longer occupy the copy interval, the existing fences wait appreciably longer:
the old tiny fence duration never established tiny DMA cost. Cold observations
remain in the capture (first server park about 398 ms).

## Reader defect and correction

The original reader failed with `KeyError('session_id')`: copy returns identify
their begin by `(pid, index)`, rather than repeating its session ID. The failed
audit is preserved. Additive `read_deferred_profile_v2.py` pairs these records,
requires successful returns inside the same unique successful phase handler,
and checks direction/phase correspondence. It leaves the original reader,
captured sources and raw evidence unchanged. Eight negative mutations and the
valid actual-schema case test this correction. The focused suite totals 40
passes; no full-repository pass is claimed.

## Evidence

- Capture: `artifacts/idle_signal_20260910/deferred_profile_v1`
- Capture manifest SHA256: `6837966606e881cfe6b5cfc4bc480f91415630410f6d750b6aa1192fdf4f8785`
- Failed original reader: `artifacts/idle_signal_20260910/audit_deferred_profile_v1`
- Corrected reader: `artifacts/idle_signal_20260910/audit_deferred_profile_v2`
- Corrected reader SHA256: `f77981cca27fe280fc83e32b4a16728f3ee7a203de93d55d2b92018f08e7f933`

Source equality passed before this documentation update. The reader deliberately
compares live originals as well as captured source hashes; subsequent plan edits
invalidate live-source admission, not the preserved historical audit. The
capture contains the executed source. Owned-process cleanup and final GPU census
passed. This is not full shutdown-ownership or pressure qualification.

## Next bounded step

Return to the idle-information question, not another broad optimization sweep.
Prepare a schedule with both immediate continuation and tool waits; pure
tool-after-every-request histories make signal and boundary policies identical.
Before a pressure pilot, specify the capable demand-eviction/recompute comparator
and useful-ready-work endpoint. Current signals-off resident mode does not meet
that comparator contract. Preserve batching opportunities for external baselines.

Use this observer for separate physical qualification. Timing a controller that
awaits fsynced client journals and physical sampling on every transition still
measures that instrumentation; do not present it as an uninstrumented scheduler.
Tool intervals must be trace-derived or explicitly synthetic, not selected after
these timings to guarantee a win. No comparative C2/C3 benefit is established.
