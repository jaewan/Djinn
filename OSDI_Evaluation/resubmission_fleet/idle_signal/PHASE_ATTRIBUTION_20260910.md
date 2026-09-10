# Phase attribution: critical-path evidence persistence

Two bounded A40 attribution acquisitions and a CPU-only writer probe completed.
No production runtime optimization or fence removal was made. This investigation
identifies a harness cost; it does not establish a new service-performance result.

The first run (`33ff9fe`) separated client, server, manager and pool inclusive CPU
spans. It left 127–159 ms outside the warmed pool routine but inside the manager.
The second run (`db7f650`) added timing around existing fences, owned-thread joins
and guard acquisition to distinguish completion waits from other work. It was
an explicitly expanded diagnostic, not a retry to improve a headline. Both
readers accepted numerical, wire, physical placement and final absence checks,
plus the selected attribution inventory. Each run had one warmup and two fixed
measured cycles per session. All owned GPU contexts exited.

## Second-run warmed observations

Eight phase operations, each moving the selected 469,819,392-byte KV state:

| Inclusive interval | Observed range |
|---|---:|
| Client phase ACK, including client journaling | 158–225 ms |
| Server phase handler | 115–167 ms |
| Host swap pool routine | 2.3–3.8 ms |
| Existing completion fence | 0.034–0.096 ms |
| Guard acquisition, per phase total | 0.209–0.523 ms |
| Subsequent physical observation | 75–159 ms |

Do not add nested spans. The pool enqueues asynchronous copies; its duration is
not DMA duration. A short eventual fence also does not prove a short transfer:
GPU work can finish while the host performs intervening diagnostic I/O.

## Mechanistic finding

`public_resource_gate/shutdown.py::ShutdownGate.bind` wraps each pool copy with
`copy_begin` and `copy_return` markers and storage observations. `_mark` fsyncs
the local event file and then calls `emit_child_event`, which fsyncs another
file. Thus **four fsync calls occur around every placement copy**, inside the
manager's completion interval. The profile's pool wrapper is inside this older
observer, explaining why those costs appear outside the production pool span.
This is evaluation code, not a requirement of Djinn's phase abstraction.

`mark_probe.py` invoked the actual marker and actual child emitter eight times
on CPU, preserving every fsync. Seven samples were 66.67–66.78 ms per marker;
the first was 70.54 ms. Two fsync calls accounted for nearly all each interval.
The roughly 133-ms cost of two markers is consistent with the GPU profile's
large gap. It is not an exact retrospective subtraction from those GPU samples:
filesystem latency, overlap and storage watching can vary.

Consequently the earlier observation that 250-ms synthetic tools expired before
park-plus-observation returned remains a true statement about that instrumented
run. **It is not a defensible runtime break-even or negative application finding.**
The independent pure-tool equivalence result still stands: signal and request-
boundary policies have the same relevant information on that workload.

## Selected next repair

Move evidence persistence, not correctness work, off the measured serving path.
Reuse the bounded immutable evidence-sink design where applicable. Preserve
event timestamps, ordering/identity and physical storage observations; bound
RAM and make overflow fail closed. Flush before evidence-durable completion and
before releasing final capture custody. Keep service-complete and evidence-
durable endpoints separate. Failure captures may be incomplete and must fail
qualification; do not claim crash durability before the flush.

Keep the existing fences, lifetime guards and authoritative ownership checks.
Use a separately versioned observer and reader; historical qualification is not
inherited by making fsync optional. First CPU-test byte/event equivalence and
failure handling, then one fresh warmed phase check. Only measured results can
establish the new interval; do not subtract logging cost or promise a speedup.
After that, proceed to the selected competing-work pressure comparison without
handicapping baseline batching or substituting resident-only for demand eviction.

## Tests and custody

Initial focused selection: 31 passed. Expanded span controls: 13 passed; final
reader selection: 12 passed, including fence inventory/context/nesting mutations.
These overlap and are not summed. No full repository test run is claimed.
The CPU marker probe preserved source and produced eight real observations.

Artifacts are local under `artifacts/idle_signal_20260910/`; sources are copied
inside each acquisition. Readers ran before documentation updates; strict
live-source admission is not transferable to a subsequently edited checkout.

| Capture | Manifest SHA256 |
|---|---|
| `phase_profile_v1` | `6b318e4c46b0ed79ea21f1cf5d71d98b424d4d65afcf59afe245ae44a02f4f6e` |
| `audit_phase_profile_v1` | `88af6e7ee04b7a488ee0fb1dbfa7eda5efb12801eb2745301f372bf22c1c7250` |
| `phase_profile_v2` | `33a4d138cd8263a82a5633e08e0dfb548361cbbc0af6b0efa4d80c2b85e688e6` |
| `audit_phase_profile_v2` | `a1a3fbcd5ed4edb10e89b6ab51926b3c2393787119b00d4bee7e19e8319fa44d` |
| `mark_probe_v1` | `82bcdcb90914045ab763c8b334c720f3d7050a8d6a6504e58bd0dacac8b12450` |
