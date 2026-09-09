# Djinn real state-workload protocol v1

Status: prospectively frozen before implementation or comparative outcomes.
Date: 2026-08-15 UTC.

## Research question and evidence boundary

Can Djinn execute naturally state-evolving tensor workloads with results that
match local PyTorch exactly, preserve ownership/close guarantees under the same
execution, and reduce end-to-end time or application-frame state traffic versus
semantically matched alternatives?

This protocol tests the current explicit-state API after the close, traffic,
serializer, and executor remediations. It does not assume that Djinn has
server-local atomic state publication. Any client-visible result/read/write
round trip required by the API is part of Djinn's measured cost. A negative
result is a design result, not authorization to remove that cost from the arm.

The exploratory one-operation executor timing used during implementation is a
diagnostic and is not admissible evidence under this protocol.

## Prospectively selected workloads

The workload list is selected by state semantics, before measurements:

1. **Streaming GRU inference:** one `torch.nn.GRUCell` with batch 16, input
   width 256, hidden width 512, 128 timesteps, inference mode. The hidden tensor
   is the evolving state. Weights and the complete input sequence are generated
   once from the frozen seed and are identical across arms.
2. **Kalman tracking:** a batched constant-velocity linear Kalman filter with
   256 independent tracks, four-dimensional state, 4x4 covariance, and 256
   predict/update steps. State and covariance are both authoritative evolving
   state and must be published together or the trial is invalid.
3. **Conjugate-gradient solve:** 128 iterations over a fixed symmetric positive
   definite 2048x2048 linear operator represented by a prospectively generated
   diagonal-plus-low-rank form. The evolving `x`, residual, direction, and
   scalar recurrence values form one logical state transition.

These three families cover learned recurrent state, multi-tensor estimation
state, and iterative scientific state. None may be dropped or resized after an
outcome is observed. If the current API cannot express atomic multi-tensor
publication, Kalman and conjugate gradient receive the typed label
`W3_contract_not_expressible`; they are not weakened to independent writes.

## Frozen seeds and numeric oracle

- Workload seed: `2026081501`.
- Trial-order seeds: `2026081511`, `2026081512`, `2026081513`,
  `2026081514`, and `2026081515`.
- Dtype: `torch.float32` for every state, input, and parameter.
- Deterministic algorithms are enabled. TF32 is disabled.
- The reference is local eager PyTorch on the same A40 and software revision.
- Every final tensor is checked over its complete contents using `torch.equal`,
  canonical CPU-byte SHA-256, shape, dtype, stride, layout, and element count.
- Every intermediate state publication is checked by a transition digest chain:
  `H(step, prior_digest, input_digest, complete_new_state_bytes)`.
- No sampled prefix, post-hoc tolerance, or task-level accuracy proxy may replace
  the tensor oracle. If an operation is not bit-exact across a semantically
  identical arm, stop and prospectively revise a later protocol version.

## Arms and parity

Each workload is run in five paired blocks. Within a block, arm order is the
deterministic shuffle from that block's seed and each arm uses a fresh worker
generation.

1. `local_resident`: local eager PyTorch; no RPC.
2. `server_local_actor`: a fixed-function server-local implementation with the
   same state, input, transition, result materialization, and phase boundaries.
3. `djinn_resident`: explicit Djinn state kept resident; all API-required
   publications and returned results are counted.
4. `djinn_park`: the same Djinn execution, with a 250 ms declared IO_WAIT after
   steps 32, 64, and 96 (or after the corresponding quarter points for Kalman).
5. `client_checkpoint`: complete authoritative state is returned to and held by
   the client at the same boundaries, then uploaded before continuation.

An arm must execute the same mathematical transition count and return the same
declared outputs. The actor may not fuse away a required output or correctness
checkpoint. Djinn may not use an unmeasured side channel or relabel worker-local
bytes as client traffic.

## Transaction and failure semantics

A logical state transition has one invocation ID, expected state version,
input digest, output digest, and committed version. A retry with the same ID and
same digest must return the same receipt without re-execution; the same ID with
a different digest must fail with a typed conflict. Publication is successful
only after all state tensors are complete and visible at one version. Close must
wait for live execution and queued CUDA uses, then make subsequent reads,
writes, borrows, and retries fail closed according to their typed contract.

If an arm cannot provide these semantics, record the limitation. Do not emulate
atomic publication with sequential independent writes and call it transactional.

## Traffic, timing, and resource endpoints

Traffic receipts are mandatory at both endpoints. Every application frame must
have a unique attempt ID and a SHA-256 digest of its exact serialized payload.
Reconciliation is a per-direction multiset equality over attempt ID, message
type, category, frame bytes, logical tensor bytes, payload digest, and
multiplicity. Aggregate equality alone is insufficient. Missing, duplicate,
unpaired, malformed, or digest-mismatched frames invalidate the trial.

Primary endpoint: all workload, transition-chain, ownership, version,
retry/conflict, and cleanup oracles pass in every attempted trial.

Secondary descriptive endpoints:

- complete-cycle wall time and per-transition latency;
- application-frame bytes by direction and category;
- state bytes crossing the client boundary;
- server execution, serialization, park, and restore time;
- completed D2H/H2D bytes and effective bandwidth; and
- allocated/reserved HBM and pinned-host high-water marks.

Use `time.perf_counter_ns` on each host and CUDA events for GPU intervals. The
trial, not a timestep or tensor element, is the independent unit. Report all
five block values, paired differences, median and range. Five blocks do not
support p99 or population claims.

## Invalidations and decision labels

A timeout, crash, retry, resource refusal, cleanup failure, incomplete receipt,
or oracle failure remains in the denominator. Trial paths are immutable and
never reused.

- `W1_correct_and_differentiated`: every primary oracle passes and Djinn has a
  consistent paired advantage over both actor and client-checkpoint arms in at
  least one preregistered secondary endpoint without regression in another
  claimed endpoint.
- `W2_correct_no_differentiated_advantage`: all primary oracles pass but the
  preregistered comparison does not support a differentiated advantage.
- `W3_contract_not_expressible`: the public/runtime contract cannot express the
  required atomic state evolution without changing workload semantics.
- `W4_incorrect_or_incomplete`: any correctness, transaction, traffic, cleanup,
  or evidence-completeness condition fails.

Only `W1` or `W2` establishes correctness for these exact workloads and sizes.
Neither establishes general PyTorch transparency, durable recovery, exactly-once
external effects, capacity, economics, or application-level quality.

## Execution gate

Before comparative trials: commit the implementation, pass focused CPU and A40
tests, pass the full available non-GPU suite and State Census suite, verify the
frozen-source inventory, record a clean staged index, inspect GPU processes and
ports, and use the canonical recorder with fresh immutable artifact paths. Paper
updates occur only after design and implementation upgrades and this protocol's
results are complete.
