# Djinn real state-workload protocol v2

Status: prospectively frozen before implementation of server-side state programs
or any v2 comparative outcome.
Date: 2026-08-15 UTC.

## Why v2 exists

Protocol v1 remains immutable. Its reduced diagnostic runner demonstrated that
the versioned client-publication contract is expressible and bit-exact for GRU,
Kalman, and conjugate gradient, but also exposed the expected architectural
cost: every logical transition reads complete authoritative state to the client
and uploads complete replacement state. Those smoke timings are diagnostic and
are not admissible comparative evidence.

V2 asks whether a declarative server-side compute-and-publish primitive can
remove those state round trips while retaining the v1 transaction, ownership,
retry, close, traffic, and tensor guarantees. No v1 trial may be relabeled as a
v2 result.

## Frozen workloads and numeric oracle

The workload families, sizes, seed `2026081501`, five trial-order seeds, dtype,
determinism settings, TF32 prohibition, complete-content tensor oracle, and
transition digest chain are identical to protocol v1. They may not be resized,
dropped, or weakened after a result is observed.

The v2 implementation must use the same workload preparation and evidence code
as v1. A runner change that affects generated tensors or the reference digest
requires a prospectively frozen v3.

## Declarative state-program contract

A state program is data, never executable client code. Its canonical request
contains:

- a protocol/schema version and bounded declarative operation DAG;
- session ID and mandatory epoch;
- invocation/transition ID;
- evolving and resident read-only state input IDs and their expected versions;
- ordinary input tensors and their complete canonical digest;
- state-output bindings from named DAG results to the evolving-state subset;
- requested client-visible result bindings, if any; and
- a canonical program/request digest covering every field and input byte.

The worker accepts only the existing declarative tensor-operation vocabulary.
It must not accept pickle, Python source, import names, arbitrary callables,
filesystem paths, or dynamically loaded modules. It validates operation count,
dependency order, literal types, tensor sizes, output bindings, session
ownership, and version coverage before execution.

All evolving state and resident read-only parameters are captured as one
version-checked snapshot. Computation may
run without holding publication locks, but the backing allocations remain
pinned. Publication uses compare-and-swap against the captured versions and the
commit-time epoch guard. A concurrent winner causes a typed conflict and makes
none of the computed outputs authoritative. Read-only parameters are checked
again at commit but are neither copied nor version-incremented. Every output tensor is completely
materialized on the worker before the one atomic publication point.

The success receipt includes the request digest, complete output digest,
committed versions, execution timing, publication timing, and replay status.
An identical retry returns the retained receipt without re-execution. Reusing
the invocation ID with a different request digest raises the public typed
transition-collision error. Output bytes cross to the client only for explicitly
declared results and final/checkpoint oracles.

Close fences new snapshots, drains live state-program borrows and their CUDA
events, waits for an in-progress publication decision, deletes all session
state, and then acknowledges. Later execution or retry fails closed under the
documented typed contract.

## Arms and paired blocks

Each workload is run in five paired blocks. A deterministic shuffle from the
block seed orders these six arms; each arm receives a fresh worker generation.

1. `local_resident`: unchanged local eager PyTorch.
2. `server_local_actor`: unchanged fixed-function server-local baseline.
3. `djinn_client_publish`: the v1 public read/compute/CAS path, retained as the
   direct before-design baseline.
4. `djinn_state_program`: declarative compute and atomic publication with state
   resident on the worker.
5. `djinn_state_program_park`: the same state program, with declared 250 ms
   IO_WAIT boundaries after the same quarter points.
6. `client_checkpoint`: complete authoritative client checkpoint at those same
   boundaries.

Every arm executes the same transition count and observes the same three idle
intervals. The actor may not fuse away required transition-chain checkpoints.
The state-program arms may keep intermediate state and results worker-local,
because eliminating unrequested boundary traffic is the mechanism under test;
they must still produce complete worker-side digest-chain evidence and return
the final tensors for the independent client oracle.

## Primary validity endpoint

Every attempted trial must pass all of the following:

- complete final tensor equality and metadata/digest identity;
- equality of every transition-chain link;
- atomic multi-state version progression;
- identical retry without re-execution;
- typed collision and stale-version conflict with no effect;
- epoch fence before publication with no stale publish;
- per-frame endpoint traffic reconciliation;
- close/lease drain and zero residual state/resources; and
- complete immutable evidence with the attempt retained in the denominator.

Any missing oracle, malformed receipt, crash, timeout, retry outside the
declared retry test, resource refusal, or cleanup failure invalidates the trial.

## Secondary endpoints

The endpoints and measurement rules from v1 remain. Additionally record:

- client-to-worker state bytes per logical transition;
- worker-local state-program execution and publication time;
- discarded compute time for version conflicts;
- number of server program executions versus invocation receipts; and
- scheduler/event-loop delay while H2D staging or publication is active.

The trial is the independent unit. Report all five values, paired differences,
median, and range. Do not report p99 or population confidence claims from five
blocks.

## Decision labels

- `V2_W1_correct_and_differentiated`: every primary oracle passes and
  `djinn_state_program` has a consistent paired advantage over
  `djinn_client_publish` and `client_checkpoint` in complete-cycle time or
  client-boundary state bytes, with no regression in another claimed endpoint;
  actor comparisons are reported but need not be won.
- `V2_W2_correct_no_differentiated_advantage`: all primary oracles pass but the
  paired comparisons do not support that advantage.
- `V2_W3_contract_not_implemented`: the frozen declarative program and atomic
  publication contract cannot be implemented without changing workload or
  safety semantics.
- `V2_W4_incorrect_or_incomplete`: any primary or evidence condition fails.

Only a complete v2 campaign can receive V2_W1 or V2_W2. A reduced smoke always
remains diagnostic and is labeled incomplete. No paper claim is updated until
the implementation, regression gates, complete campaign, and red-team review
are finished.
