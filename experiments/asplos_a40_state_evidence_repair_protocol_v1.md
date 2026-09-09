# A40 explicit-state evidence repair protocol v1

Status: prospectively frozen before any repair measurement.  This protocol
repairs the evidence record for the existing static explicit-state fixture; it
does not test transactional continuations, economic value, recurrent state, or
natural-workload value.

## Question and scope

Can semantically matched implementations of the existing static tensor fixture
produce complete result/state correctness evidence and reconciled
application-framing traffic?  The only permitted conclusions are `R1_complete_repair`,
`R2_correct_but_no_differentiated_advantage`, or `R3_record_not_repaired` as
defined below.  No outcome authorizes claims of transactional continuation,
streaming state, schedulable HBM, capacity, or economic advantage.

## Fixed fixture

Each arm creates one contiguous `torch.float32` tensor of exactly 16,777,216
elements (64 MiB), every element initialized to exactly `3.0`.  It executes five
rounds, with a declared two-second idle interval before each resume.  Each round
materializes the complete result of `state * 2`; every element must be exactly
`6.0`.  The state is read-only/static: the original seed remains the persistent
state and a returned result is never installed as the next state.

The native reference is constructed independently for the same shape, dtype,
layout, and operation.  Its canonical digest is SHA-256 over contiguous CPU
bytes.  The expected result is contiguous `(16777216,)`, `torch.float32`,
16,777,216 elements, and digest
`18aff41dfd20aa3334d457ccf3b3ff5356e65aeb1bccd2756dff69e2b84928d7`.

## Arms and semantic parity

Every arm pays for the initial state, uses the same operation and idle interval,
materializes and returns the full result each round, performs the same final
full-state check, and closes all state/handles/results.

1. `resident`: worker state remains device-resident during idle.
2. `djinn_park`: the public phase path parks the state during `IO_WAIT` and
   restores it on `COMPUTE`.
3. `client_offload`: the client reads the complete seed state during idle,
   closes it, and re-persists the same seed before the round.
4. `server_local_pinned_host`: a fixed-function server-local actor keeps the
   same seed in pinned host memory during idle and restores it on the worker;
   it receives the same phase information and returns the same full result.

The fourth arm is a required competent baseline.  If it cannot be implemented
without a material runtime redesign, the experiment stops as `R3` rather than
substituting a weaker baseline.

## Blocks, order, and trial unit

One trial is one fresh worker generation executing one complete arm.  Five
paired blocks are run.  Each block uses the listed seed and its frozen arm order:

| block seed | arm order |
|---:|---|
| 2026081301 | client_offload, resident, server_local_pinned_host, djinn_park |
| 2026081302 | server_local_pinned_host, resident, djinn_park, client_offload |
| 2026081303 | resident, client_offload, djinn_park, server_local_pinned_host |
| 2026081304 | server_local_pinned_host, resident, client_offload, djinn_park |
| 2026081305 | djinn_park, resident, server_local_pinned_host, client_offload |

No size, round count, idle time, arm, seed, order, timeout, exclusion, or
decision criterion may be changed after the first result is inspected.  Results
are paired by block; neither rounds nor tensor elements are independent trials.

## Correctness and cleanup checkpoint

For every round and arm, the receipt must include all of:

- `torch.equal` of the complete returned tensor against the full native
  reference;
- SHA-256 of canonical contiguous CPU bytes, shape, dtype, stride/layout,
  element count, and expected digest;
- complete persistent-state identity/value evidence proving the seed is still
  the declared all-`3.0` state;
- session/handle ownership and phase receipts; and
- post-close evidence of no live state, handles, reservations, or
  worker-owned results.

Absent, sampled, malformed, partial, truncated, or unreconciled evidence fails
the trial.  A deliberately corrupted element at an index at least 1,024 must
make the oracle fail in automated tests.  Exact equality is required; no
tolerance is authorized.

## Traffic accounting

Instrumentation is placed at the application serialization/transport boundary
on both client and server.  Every message receipt records: direction
(`client_to_server` or `server_to_client`), operation/message type, category
(`state_management`, `returned_result`, `control`, `retry_replay`, or
`failed_attempt`), logical tensor payload bytes, serialized frame bytes passed
to transport, stable request/attempt ID, and endpoint role.

For every successful trial, client-sent equals server-received and server-sent
equals client-received by frame bytes and by logical payload/category after
documented framing normalization.  The reconciliation identity and every
normalization must be emitted in the receipt.  One buffer may be counted only
at this boundary, never again at an internal CUDA/host-copy layer.  The legacy
`client_state_bytes` field is retained only as `state_management_payload_bytes`.

These are serialized application-frame measurements, not NIC wire bytes: they
exclude TCP/IP headers, retransmissions, TLS record overhead, and kernel copies
unless independently measured by another protocol.

## Endpoints, failures, and analysis

The primary endpoint is all complete correctness, ownership, traffic
reconciliation, and cleanup checkpoints passing in all 20 crash-inclusive
trials.  Failure, timeout, retry, crash, incomplete receipt, or cleanup failure
stays in its arm/block denominator.  A trial times out at 300 seconds from
client start; an infrastructure invalidation is allowed only for a pre-recorded
host/GPU/port-lock failure before client launch, and the retained artifact must
show that reason.

Secondary descriptive endpoints are state-management payload; total serialized
application traffic by direction/category; park, restore, result, and full-cycle
latencies; logical state bytes; allocated/reserved HBM; host/pinned bytes; and
observable old/new/staging overlap.  Report per-trial values and the median of
the five block-level values for each arm.  With five blocks, report no p99 or
population confidence claim.

`R1_complete_repair` requires every primary checkpoint and all 20 trial
receipts.  `R2_correct_but_no_differentiated_advantage` additionally records
that the semantically matched server-local actor is descriptively comparable to
Djinn under this fixed comparison.  `R3_record_not_repaired` applies to any
correctness, parity, traffic-reconciliation, receipt, timeout, or cleanup
failure.  A lack of differentiated advantage is a valid result and does not
permit arm redesign.

## Execution and artifacts

Use `../.venv-a40-py311/bin/python` for the server and
`../.venv-a40-cpu-client-py311/bin/python` for CPU-only clients.  Each trial
uses a fresh exclusive artifact directory created through exactly one outer
`scripts/asplos_record_command.py`; nested recorders are forbidden.  Before and
after each run record Git/index/dirty-tree facts, GPU/port/process census,
environment, command, seeds/order, A40 UUID/memory/driver, clocks/power/thermal
state, PIDs/ports/locks/timestamps, stdout/stderr, receipts, and cleanup while
locks remain held.  Seal each complete artifact with an exact file-set SHA-256
manifest and independently run `scripts/asplos_verify_artifact.py` before
analysis.  Failed artifacts are retained and never reused.

## Explicit exclusions

This protocol authorizes no state evolution, CAS, copy-on-write, retry repair,
durable recovery, multi-state transaction, natural workload, Ray/NNsight
installation, A100 campaign, or post-hoc workload/threshold selection.
