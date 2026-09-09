# CPU transactional-counterexample characterization protocol v1

Status: prospectively frozen characterization of the current API, not a Tier 1
implementation or correctness certification.

## Purpose and outcome labels

This study seeks the smallest deterministic CPU histories that distinguish the
current API from the desired generation-scoped, single-state, linearizable Tier
1 contract.  A reproduced unsafe history is reported as
`counterexample_reproduced`; it is never a green transactional test.  An
invariant may be `invariant_satisfied` only when the executable reference model
accepts the recorded complete history.

Every event has a monotonic timestamp, stable session/execution/state ID,
history index, operation kind, request digest, admission/computation/publication
phase, response, and cleanup observation.  Barriers/events, not sleeps, control
the schedule.  Histories are retained even when the expected counterexample is
not reproduced.

## Desired reference contract

One transition accepts `(session, generation, mandatory_epoch, state_id,
expected_version, operation_digest, execution_id, immutable input)` and either
commits exactly one fresh non-aliasing state version plus a digest-bound receipt,
or produces no state/output change.  A fence is checked at publication, a close
drains admitted borrows before release, and retained receipts/tombstones prevent
old retries from becoming new execution after identity reuse.  Worker loss is a
typed generation-loss result, not durable recovery.

## Fixed CPU schedules

1. **Lost update:** two barrier-held clients read the same value, independently
   compute incremented candidates, then publish in the order B/A.  A final value
   of one increment is a counterexample requiring version/CAS.
2. **Retry collision:** submit two async requests with equal `(session_id,
   execution_id)` and different canonical request digests.  Replay/alias of the
   first rather than a typed conflict is a counterexample requiring digest-bound
   receipts.
3. **Read mutates identity:** send unknown `QUERY_RESULT` with an epoch-bearing
   session ID.  Creation, renewal, resurrection, or epoch advance is a
   counterexample; record the present behavior even if it is refusal.
4. **Epochless gap:** submit a state-affecting request without epoch.  Acceptance
   records that compatibility behavior is not a strict transaction; refusal is
   recorded without calling it a broader proof.
5. **Admission-only fence:** barrier-pause an admitted operation after admission,
   advance its epoch/fence, release compute, and inspect publication.  Old-epoch
   publication is a counterexample requiring commit-time epoch checking.
6. **Close/lease versus borrow:** pause a live borrow, invoke close/expiry,
   release the borrow, and inspect use/release.  cleanup while live use remains
   is a counterexample requiring operation pin/drain.
7. **Receipt expiry and ID reuse:** execute, wait past the frozen test retention,
   then retry the same ID; a second execution is a counterexample requiring a
   tombstone (the timing only advances a controlled test clock/event).
8. **Generation loss:** separately record reply loss while the generation lives
   and worker loss after admission.  Any response claimed as recovered durable
   state/receipt is a classification error; expected result is either a live
   receipt or typed generation loss.

## Reporting and limits

The harness emits JSON histories and a blocker matrix mapping failures to:
version/CAS, digest-bound receipt, no-query-mutation rule, mandatory epoch,
commit-time epoch check, operation pin/drain, tombstone, or typed generation
loss.  CPU results do not establish CUDA completion ordering.  The only future
GPU diagnostic permitted is a separately frozen CUDA completion-versus-
publication race after these histories are stable.
