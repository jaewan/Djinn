# Guarded-capsule binary transport protocol v1.1

Date frozen: 2026-08-21. Status: **PROSPECTIVE CORRECTIVE AMENDMENT**.

This document supersedes only the ambiguous measurement clauses of v1. No
comparative transport result existed when it was written. The v1 correctness
contract and plants remain unchanged.

## 1. Receipt and replay treatment

The throughput microbenchmark uses a bounded, synchronous, read-only echo
capsule with no persistent state and no retained output receipts. Every measured
transfer has a fresh request ID. It therefore measures the transport codec and
materialization path, not receipt replay. The production capsule's retry and
bounded-replay semantics remain covered by the v1 correctness plants and are
not timed. Reusing one request ID is forbidden because that would time replay;
retaining 20 independent 64 MiB outputs is forbidden because it would exceed
the production replay budget and measure retention pressure instead of codec
cost.

The echo capsule must return the identical tensor graph it received, including
values, dtype, shape, strides, offsets and alias partition. Both transports use
the same capsule implementation and payload digests.

## 2. Wire denominators

Wire expansion is reported separately for request and reply and then combined.
For a direction `d`,

`denominator_d = raw_tensor_payload_d + canonical_continuation_manifest_d`.

`framed_d` is every application byte actually sent in that direction, including
the binary prefix, control tree, request/receipt metadata and, for the reply
direction, the READY frame where applicable. The combined ratio is

`(framed_request + framed_reply) / (denominator_request + denominator_reply)`.

No one-way denominator may be used for a two-way numerator. TCP/IP, TLS,
retransmission and kernel-stack bytes remain outside this application-framing
endpoint. Report them as unavailable rather than estimating them.

## 3. CPU, latency and replication

Client and server are separate fresh processes. One paired process run is the
replication unit. After construction and warm-up, each endpoint records its own
`process_time_ns` around the complete measured block. The primary CPU endpoint
is the sum of client and server CPU time. It includes client encoding and
rebuild, server parsing, validation, CPU materialization/snapshot, and all
transport implementation work. Process construction and warm-up are excluded
symmetrically.

Wall latency is recorded separately per transfer and includes the binary READY
round trip. It is never inferred from CPU time. Five paired process runs per
arm and size, at least twenty fresh-ID measured transfers after warm-up, and
alternating arm order remain mandatory. Process medians—not pooled request
samples—enter the decision.

Internal phases not directly instrumented in both arms are `UNAVAILABLE`; an
aggregate timer must not be relabeled as encode, parse, H2D or D2H. Peak RSS is
sampled per endpoint. Pinned/CUDA metrics are zero only for an explicitly CPU
codec run; otherwise they must be measured or marked unavailable.

## 4. Interpretation

The v1 thresholds apply using the definitions above. Passing establishes only
a loopback codec result. The production retry cache, physical networking,
security, GPU transfer overlap and application benefit remain separate gates.

