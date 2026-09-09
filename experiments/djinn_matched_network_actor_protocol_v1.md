# Djinn matched network-actor protocol v1

Status: v1 prospectively frozen after completion of the batch-arrival
sensitivity campaign and before implementation diagnostics or comparative
measurements. Amended prospectively to v1.1 on 2026-08-15 UTC before any
repaired measurement. The first 30-trial directory,
`artifacts/asplos/real_state_actor_frozen_20260815_0d8ef6a`, is sealed invalid
evidence: the actor unnecessarily uploaded CG's transition-unused `target`
tensor. None of its outcomes may be reused.

## Question

Protocol v5 showed that resident-continuation batches outperform
client-publish and client-checkpoint. It did not compare Djinn with an
application-specific network actor receiving the same batches. This protocol
asks whether Djinn retains a differentiated advantage once that strongest
conventional alternative receives semantic, transport, and batching parity.

## Frozen fixture and arms

Retain the v5 canonical A40 initial states, workload generator, dimensions,
step counts, workload seed `2026081501`, block seeds `2026081511` through
`2026081515`, deterministic numeric contract, three 250 ms quarter-boundary
waits, CPU-only client, fresh worker generation per trial, and complete-cycle
timing scope.

Measure exactly two arms:

1. `djinn_state_program_batch`, unchanged from protocol v5: four
   quarter-aligned batches, including 32 GRU, 64 Kalman, and 6 CG transitions
   per batch;
2. `matched_network_actor_batch`, an application-specific actor executing the
   same four batches on worker-resident state.

For each workload/block pair, order the two arms with a deterministic shuffle
derived from the frozen block seed and a domain-separated workload digest.
This produces 30 independent fresh-worker trials and 15 paired comparisons.

## Required actor parity

The actor is an evaluation baseline, not Djinn production code. It must:

- run in a separate worker process on the same A40 and communicate over
  loopback TCP;
- use one persistent serialized connection with the same 1-byte message type,
  8-byte big-endian payload length, and `SecureSerializer` tensor encoding;
- upload the same evolving initial state and exactly the immutable constants
  referenced by the transition after `complete_cycle_ns` starts;
- receive exactly the same ordinary input tensors in the same four
  quarter-aligned batches;
- execute the same fixed workload transition functions with deterministic
  PyTorch settings and synchronize at the same publication points;
- maintain per-state versions, invocation IDs, input-bound digests, ordered
  transition-chain receipts, replay detection, changed-input collision
  rejection, and atomic per-step publication;
- validate an entire batch before its first publication and permit only a
  valid committed prefix after a mid-batch execution failure;
- return no per-step result tensors;
- charge an identical first-batch replay and changed-input collision probe;
- return the final evolving state once, release all worker state, and prove
  cleanup; and
- expose no workload result or future input to the client before the same
  logical point as Djinn.

The actor may use a pre-registered, fixed workload implementation and therefore
need not transmit Djinn's declarative operation graph. That is intentional: it
is the strongest application-specific conventional baseline. It may not omit
or weaken the transaction and correctness contract to gain speed.

The transition-resident tensor set is defined by the frozen state-program
specification. In particular, CG `target` is used client-side to construct the
canonical initial residual but is not a transition input and must not be sent
to either remote arm. The initial chain still binds the complete frozen fixture
and its derivation; this residency rule changes no state, input, or output.

## Traffic and correctness

Both endpoints must record every application frame with exact serialized frame
bytes, logical tensor payload bytes, direction, category, request identity,
status, and payload SHA-256. Reconcile client-sent with server-received and
server-sent with client-received without tolerance. This remains an
application-frame boundary and excludes NIC/TCP/TLS/kernel bytes.

Every trial must retain exact full-tensor equality and canonical SHA-256
receipts, all-finite checks, the complete transition chain, version and
constant-state contracts, replay and collision evidence, resource receipts,
fresh-worker identity, and cleanup. The actor and Djinn must match the same
independently generated CUDA reference artifact.

## Acceptance and decision

Before the frozen campaign, focused serializer/actor tests, the full
CUDA-hidden suite, State Census, targeted A40 state tests, and a six-trial
full-size one-block gate must pass. A missing trial, duplicate identity, failed
oracle, traffic mismatch, crash, timeout, cleanup leak, or excluded/replaced
attempt yields `A3_incorrect_or_incomplete`; all 30 attempts are retained.

For every workload and block, compare Djinn with the actor on:

- `complete_cycle_ns`;
- total logical client tensor bytes; and
- total serialized application-frame bytes, reported descriptively.

`A1_djinn_differentiated_advantage` requires Djinn to strictly improve both
complete-cycle time and logical client tensor bytes in all 15 paired
comparisons. A complete correct campaign that fails any comparison is
`A2_correct_no_djinn_differentiated_advantage`. Medians cannot override the
universal decision. Also report all paired ratios and per-arm component times.

## Claim limits and stop conditions

An A1 result would apply only to these deterministic fixtures, one A40, and
loopback. An A2 result narrows the contribution toward semantics, integration,
or generality rather than performance over a fixed actor. Neither result is a
natural-application, real-network, multi-tenant, durability, automatic
lifecycle, or economic result.

Stop rather than weaken parity if the actor cannot support the transactional
contract, complete oracle, identical batch boundaries, or reconciled traffic.
Do not modify the paper or sealed v5/sensitivity artifacts.
