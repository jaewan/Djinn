# Guarded-capsule binary transport protocol v1

Date frozen: 2026-08-21. Status: **PROSPECTIVE ENGINEERING EXPERIMENT**.

The JSON/base64 guarded-capsule RPC remains the correctness control. This
protocol evaluates a separate binary bulk path; it does not amend the prior
process result or authorize a physical-network/disaggregation claim.

## 1. Hypothesis

For tensor payloads of at least 1 MiB, a bounded two-plane TCP protocol—small
canonical control header followed by raw continuation bytes—will preserve the
v1 typed/alias/integrity contract while reducing wire expansion to at most 5%
above raw payload plus its canonical manifest and reducing endpoint CPU time by
at least 25% relative to JSON/base64.

Application latency is a separate endpoint. Failure of an application-latency
threshold does not invalidate a codec improvement and must not be hidden.

## 2. Frozen wire contract

Each direction carries:

1. a fixed magic/version prefix;
2. bounded canonical-JSON control-header length;
3. bounded raw-payload length;
4. the canonical JSON header, containing request/result metadata and the
   continuation manifest but no tensor bytes; and
5. exactly the declared raw continuation payload.

The receiver validates magic/version and both lengths before allocating or
parsing. On the server, the manifest-declared storage total must equal the raw
length, whole-storage consent is checked, and global in-flight capacity is
reserved before the raw payload is received. The receiver then validates the
continuation digest before device materialization.

Callable code and pickle remain forbidden. Request IDs remain non-empty and
retry-stable. Connection, deadline, in-flight, replay, and disclosure bounds
from safety protocol v1 remain mandatory.

## 3. Required correctness plants

1. CPU scalar/tensor tree round trip.
2. Base/view alias partition, stride and offset round trip.
3. Empty request ID refusal before body execution.
4. Same request and content replays; changed content refuses.
5. Unknown capsule refuses.
6. Partial storage upload refuses without explicit consent and succeeds with it.
7. Bad magic/version, oversized header, oversized payload, truncated header,
   truncated payload, malformed JSON, payload-length mismatch and corrupted
   storage digest all refuse without execution.
8. Zero in-flight quota refuses before raw payload reception/materialization.
9. Disconnect after commit followed by identical retry produces one execution
   and one publication within the bounded replay window.

## 4. Measurement design

Compare binary v1 against the existing JSON/base64 RPC with identical payloads,
process placement, persistent-connection policy and correctness oracle.

Payload sizes: 1 KiB, 1 MiB, 16 MiB and 64 MiB. Use at least five independent
process runs per size and at least twenty measured transfers after warm-up per
run. Alternate arm order. The run/process—not individual request—is the
replication unit.

Record raw payload, manifest, control header, application-framed bytes, encode,
send, receive, parse, validation, H2D/D2D, execution, output snapshot, D2H and
client rebuild time; process CPU time; peak RSS; pinned bytes; CUDA
allocated/reserved peaks; and exact correctness outcome. Retain raw samples.

Run loopback first, then a physical two-host campaign under a separate network
record. Loopback numbers may not be called network performance.

## 5. Decision rules

The binary mechanism passes only if every correctness plant fires and, for each
payload size at or above 1 MiB:

- framed bytes are no more than `1.05 * (raw payload + canonical manifest)`;
- median process-run CPU time is at least 25% below JSON/base64, with all five
  process medians favoring binary; and
- pinned memory, RSS, connections, threads, and in-flight bytes stay within
  configured bounds after success, refusal, timeout and disconnect.

If wire and CPU thresholds pass but end-to-end application latency is unchanged,
record `CODEC_ONLY`: stop socket micro-optimization and prioritize resident
handles/projections. If correctness or bounds fail, reject the binary path. If
process variability prevents the rule from being read, report indeterminate;
do not pool request samples into a falsely narrow interval.

## 6. Explicit non-claims

V1 does not claim zero-copy, asynchronous transfer overlap, GPUDirect/RDMA,
TLS/authentication, crash durability, multiplexing, physical-network benefit,
or superiority to Ray/gRPC. A later pinned-buffer/stream protocol may remove
the remaining payload-ownership and pageable-H2D copies only after this binary
baseline establishes where time remains.
