# A40 explicit-state evidence repair protocol v3

Status: prospectively frozen before the v3 accounting normalization or any v3
A40 trial. This is a record-repair amendment, not a new workload, mechanism,
transactional-continuation, or value study.

## Lineage and exclusions

This protocol retains every v1 fixture, arm, seed, randomized order, trial
unit, correctness oracle, cleanup checkpoint, timeout, endpoint, artifact rule,
decision label, and explicit exclusion from
`experiments/asplos_a40_state_evidence_repair_protocol_v1.md`. It also retains
v2's requirement that every application frame, including capability
negotiation, have nonzero paired endpoint evidence.

The following sealed failures remain immutable negative evidence and are not v3
samples. No path, result, latency, receipt, or denominator from either is
reused:

- `artifacts/asplos/a40_state_evidence_repair_v1_20260815_6339615_b2026081301_01_client_offload/`;
- `artifacts/asplos/a40_state_evidence_repair_v2_20260815_040f176_b2026081301_01_client_offload/`.

V1 stopped after its first trial because capability-control frames were absent
from the client receipt stream. V2 stopped after its first trial because frame
counts and serialized bytes reconciled but logical payload did not. In the v2
raw-subgraph request, the client transmitted only a worker-state reference while
the server's decoded-message walk counted the resolved worker-resident tensor as
if it had crossed the application boundary. This is serializer/decoder-internal
state, not an application tensor field in that request. Capability negotiation
can expose the same class of internal objects, so the v3 rule covers every
control message rather than special-casing one observed message type.

## Frozen logical-payload normalization

Logical tensor payload is an application-semantic quantity, distinct from the
serialized frame bytes actually passed to transport. Every frame remains fully
charged for its exact serialized `[type][length][payload]` bytes.

For both client and server endpoints:

1. Every message classified as `control`, including capability negotiation,
   phase signaling, cache/control requests, and a raw-subgraph request carrying
   worker-state references, has logical tensor payload exactly zero regardless
   of tensors or tensor-like objects created or exposed by serialization,
   decoding, reference resolution, metadata, or internal bookkeeping.
2. Only actual application tensor fields in persistent-state requests and
   responses contribute `state_management` logical tensor payload.
3. Only the actual materialized tensor in a raw-subgraph result contributes
   `returned_result` logical tensor payload. A state reference resolved locally
   for that computation contributes zero request payload.
4. Serialized application-frame bytes are never normalized, estimated, or
   reduced. They continue to exclude TCP/IP headers, retransmissions, TLS
   records, and kernel copies and must not be called NIC wire bytes.

The normalization is applied at the shared receipt seam after stable message
classification. It must not change serialization, transport, state resolution,
execution, output materialization, or fixture semantics.

## Reconciliation and failure rule

For every trial, each `client_send/server_receive` and
`server_send/client_receive` pair must contain at least one receipt and match
exactly in:

- frame count;
- total serialized application-frame bytes;
- total logical tensor payload bytes; and
- the complete per-category breakdown of frame count, serialized bytes, and
  logical payload.

A duplicate receipt record is two byte-identical canonical JSON receipts,
including its monotonic timestamp, within one endpoint receipt stream. Such a
duplicate is invalid rather than interpreted as a second frame. Repeated real
operations remain distinct because each observation has its own monotonic
timestamp. Missing or zero paired evidence, a duplicate record, malformed
evidence, or any mismatch is `R3_record_not_repaired` and stops the entire v3
campaign immediately.

Unit coverage must reproduce the v2 class of mismatch: a control request whose
decoded/internal object graph contains a tensor must record zero logical
payload, while an otherwise identical state-management application tensor field
must retain its full logical bytes. Reconciliation tests must also prove that a
category mismatch or duplicate receipt fails.

## Unchanged fixture, arms, and execution order

The fixture remains one contiguous 64 MiB `torch.float32` tensor with 16,777,216
elements initialized to exactly `3.0`; five rounds; a two-second declared idle
interval; static/read-only state; complete `state * 2` result equal to `6.0`;
complete final state equal to the original seed; and exact full-tensor SHA-256,
metadata, ownership, and cleanup receipts.

The four semantically matched arms remain `resident`, `djinn_park`,
`client_offload`, and `server_local_pinned_host`. One trial remains one selected
arm in one fresh worker generation. The five block seeds and orders remain:

| block seed | arm order |
|---:|---|
| 2026081301 | client_offload, resident, server_local_pinned_host, djinn_park |
| 2026081302 | server_local_pinned_host, resident, djinn_park, client_offload |
| 2026081303 | resident, client_offload, djinn_park, server_local_pinned_host |
| 2026081304 | server_local_pinned_host, resident, client_offload, djinn_park |
| 2026081305 | djinn_park, resident, server_local_pinned_host, client_offload |

The first v3 trial is therefore block `2026081301`, ordinal 01,
`client_offload`. It uses a wholly new `a40_state_evidence_repair_v3` artifact
prefix and exactly one outer `scripts/asplos_record_command.py`. If any primary
checkpoint or reconciliation condition fails, retain and verify that artifact,
label the campaign `R3_record_not_repaired`, and run no later arm selectively.

Only after focused tests, the complete non-GPU suite, and
`pytest -q tests/state_census` pass may v3 use the A40. A successful first trial
authorizes the remaining frozen arm order; it does not authorize changed sizes,
rounds, idle times, seeds, thresholds, or exclusions.

## Decisions and non-claims

The v1 labels remain exact:

- `R1_complete_repair`: every primary checkpoint passes in all 20 v3 trials;
- `R2_correct_but_no_differentiated_advantage`: the record is complete and the
  matched server-local actor is descriptively comparable to Djinn; and
- `R3_record_not_repaired`: any correctness, semantic-parity, traffic,
  receipt, timeout, crash, ownership, or cleanup condition fails.

No outcome authorizes claims of transactional continuations, recurrent state,
streaming state, CAS/COW, durability, automatic lifecycle, schedulable HBM,
capacity, density, GPU-hours, or economic/natural-workload value.
