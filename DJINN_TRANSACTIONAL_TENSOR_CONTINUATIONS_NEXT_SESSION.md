# Next session: repair state evidence and gate transactional tensor continuations

Paste this entire document as the first message of a fresh session.

## Role and operating posture

You are taking over the Djinn ASPLOS worktree at:

```text
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos
```

Work as a skeptical systems researcher and implementation owner.  Your job is
to produce evidence that can survive hostile review, including a clean negative
result.  Do not optimize for a positive transactional-continuation claim.

Use parallel subagents for independent read-only audits, protocol review, and
artifact verification when useful.  Give each editor exclusive ownership of
its files, remember that all agents share one worktree, and personally inspect
all changes before committing them.

## Mission

Execute the next scientifically authorized work in this order:

1. repair the existing explicit-state evidence with complete correctness and
   honest traffic accounting;
2. characterize, but do not silently repair, the current API's transactional
   counterexamples with a CPU-first hostile-schedule study;
3. establish whether an A40 state-movement curve and the State Census Gate 0A
   are ready for separately frozen execution; and
4. stop before Tier 1 CAS/COW implementation or a natural-workload value claim
   unless the prerequisite gates explicitly authorize them.

The immediate deliverable is a defensible record-repair result and a precise
go/no-go ledger for the successor transactional tensor-continuation program.
It is not a general Tensor Process, transactional recovery, automatic
lifecycle, or economic-value result.

## Current ground truth and evidence precedence

At prompt creation, the branch is `paper/asplos-runtime` and the documentation
HEAD is `97687ee7a071af92c4c7852f461955406c2b1eb6`.  Recheck both; do not assume
they remain current.  The implementation/evidence revision for the completed
automatic-lifecycle study is `a2ce67d`.

When sources disagree, use this precedence:

1. sealed artifact contents and exact file-set/SHA-256 verification;
2. prospectively frozen protocol at the artifact's recorded commit;
3. the newest committed result ledger and continuation handoff;
4. scientific review/decision memos;
5. older plans, prompts, prose, or historical artifacts.

`DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md`
has an evidence cutoff at `31cb1f0`.  It is a research decision memo, not a
frozen protocol.  Reconcile it with the terminal `a2ce67d` result:

- the public automatic-lifecycle mechanism is disabled and reclaims/reuses
  zero bytes;
- the authoritative realistic MLP denominator is 452,984,832 bytes (432 MiB)
  of graph-local candidates, all Unknown and zero proven;
- 465,567,744 bytes (444 MiB) is a different quantity: unique call-produced
  storage excluding the input but still including the 12 MiB output escape
  root; and
- the historical `5b6dedc` reclaim/reuse artifact is a rejected exact-graph
  diagnostic, not a sound admitted-program result.

Preserve the review's evidence labels in all reasoning and reports:

- **O:** observed directly;
- **D:** derived from stated observations and assumptions;
- **I:** interpretation;
- **H:** prospective hypothesis;
- **A:** planning assumption; and
- **F:** falsifier.

Never turn a derivation, planning projection, unit test, failure-closed result,
or synthetic mechanism demonstration into an application or economic claim.

## Required reading

Read every file below completely before editing or running an experiment:

1. `DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_NEXT_SESSION.md` (this file);
2. `DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md`;
3. `ASPLOS_A40_CONTINUATION_20260813.md`;
4. `ASPLOS_A40_AUTOMATIC_LIFECYCLE_RESULTS.md`;
5. `ASPLOS_A40_CLAIM_EVIDENCE_LEDGER.md`, if still present;
6. `../ASPLOS_A40_NEXT_SESSION.md`;
7. `../DJINN_DESIGN_AND_RESEARCH_PLAN.md` and the repository-local copy, if
   both exist; report any difference rather than choosing silently;
8. `docs/STATE_CENSUS_RESEARCH_PLAN.md`;
9. `state_census/audit/DECISION_MEMO.md`;
10. `RUNTIME_INTERFACE.md` and `DIRECTION_MEMO.md`;
11. `ASPLOS_A40_JOB5_RESULTS.md` and `ASPLOS_A40_JOB6_RESULTS.md`;
12. `scripts/asplos_state_baselines.py`;
13. `djinn/server/persistent_state_store.py`;
14. the epoch, async-result, session, lease, and supervisor paths in
    `djinn/server/server.py`, `djinn/server/session_manager.py`, and their tests;
15. the canonical artifact recorder and verifier; and
16. the exact sealed state-baseline and final automatic-lifecycle artifacts
    cited by the result ledgers.

If a file is absent, report that fact.  Do not substitute a similarly named
file without checking its provenance.

## Non-negotiable preservation rules

The worktree contains a large historical dirty and untracked forest.  Existing
changes belong to the user unless proven otherwise.

- Never clean, reset, stash, bulk-add, rewrite history, or remove/relocate old
  files.
- Never rewrite or add files inside a sealed artifact.
- Never reuse an artifact path, even after failure.
- Never complete, rename, delete, or cite the retained invalid nested-recorder
  `.reserved`/`.inprogress` paths as evidence.
- Do not stage or modify these historically protected tracked files:
  - `ASPLOS_NEXT_SESSION.md`;
  - `artifacts/asplos/kv_park_probe_positive.json`.
- Preserve all pre-existing dirty paper files, figures, prompts, review memos,
  and untracked artifacts.  If a required claim ledger is already untracked or
  dirty, do not stage it without proving ownership; publish a new result ledger
  and describe the needed correction instead.
- Stage only explicit paths and inspect both `git diff --cached --stat` and
  `git diff --cached` before every commit.
- Commit protocols separately from implementation and results.

Record the protected files' SHA-256 hashes and staged status at takeover and at
handoff.  An empty cached index is required before starting each commit.

## Explicit non-goals

Do not do any of the following in this session:

- implement Tier 1 versioned CAS, transactional publication, COW fork,
  durable recovery, multi-state transactions, or authenticated capabilities;
- revive arbitrary-`nn.Module` automatic lifecycle or admit programs by strict
  `torch.export` alone;
- claim that an observation-only census, SRG result, allocator byte release,
  or synthetic graph is automatic management or schedulable HBM;
- resume old A100/high-concurrency campaigns or reuse their paths, thresholds,
  or samples;
- claim general PyTorch transparency, process continuation/fork, exactly-once
  external effects, session survival across worker restart, capacity, density,
  or GPU economics;
- install Ray or NNsight into either existing environment; a future baseline
  must use a fresh, pinned environment and a separate protocol; or
- select a hero workload after observing favorable state measurements.

The old static `state * 2` workload is a record-repair and mechanism fixture. It
cannot count as recurrent state evolution or a natural transactional workload.

## Phase 0: takeover audit

Before changing anything, inspect and report:

```bash
git branch --show-current
git rev-parse HEAD
git log --oneline -20
git status --short --untracked-files=all
git diff --cached --name-only
sha256sum ASPLOS_NEXT_SESSION.md \
  artifacts/asplos/kv_park_probe_positive.json
nvidia-smi -L
nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version,pci.bus_id \
  --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
  --format=csv,noheader,nounits
ss -ltnp
df -h .
```

Then trace, from source rather than names or comments:

- the state create/read/borrow/write/park/restore/close paths;
- where CUDA copies complete and where accounting changes;
- the exact serialization and TCP write/read boundaries;
- async admission, execution, publication, query, expiry, and deduplication;
- epoch admission, fence acknowledgement, close/lease cleanup, and session-ID
  recreation; and
- every existing test that covers those paths.

Explicitly distinguish:

1. behavior already established by sealed evidence;
2. a source-derived counterexample that has not been run;
3. a new diagnostic measurement;
4. a correctness contract; and
5. an end-to-end value hypothesis.

Re-run the full current non-GPU suite and `pytest -q tests/state_census`, but do
not interpret green unit tests as Gate 0A.  Capture the exact baseline counts.

Before Phase 1, give the user a concise audit update containing:

- current HEAD and preceding-session commits;
- protected-file/index status;
- existing full-output and traffic instrumentation, if any;
- which hostile schedules already have tests;
- whether Ray/NNsight are present in any declared environment; and
- the exact files you intend to create or edit.

## Phase 1: prospectively freeze the state-evidence repair

Before editing the harness or inspecting new comparative outcomes, create and
commit a protocol such as:

```text
experiments/asplos_a40_state_evidence_repair_protocol_v1.md
```

The protocol must freeze every item below.

### Research question

Can the existing static explicit-state experiment establish complete output
and state correctness and honest application-framing traffic for semantically
matched arms, and what narrow claims survive the repaired oracle?

This is record repair, not a test of transactional continuations or economic
value.

### Frozen fixture

Unless the takeover audit finds that reproducing the original semantics is
impossible, use:

- one 64 MiB contiguous float32 tensor (16,777,216 elements), initialized to
  exactly `3.0`;
- five rounds per arm;
- the existing two-second declared idle interval;
- result operation `state * 2`, expecting every element to equal `6.0`;
- state semantics explicitly frozen as read-only/static: the persistent seed
  remains `3.0` and the returned result does not become the next state; and
- five paired blocks, each using fresh worker generations and one prospective
  seed block.  Freeze the complete seed list and deterministic randomized arm
  order before the first result.

If any value changes, justify and freeze it before measurements.  Never tune
sizes, rounds, idle times, arms, or thresholds after seeing outcomes.

### Arms and semantic parity

Freeze these arms:

1. resident worker state;
2. Djinn phase-directed park/restore;
3. explicit client offload/re-upload; and
4. a competent server-local pinned-host actor/offload baseline.

The fourth arm must implement the same application semantics, phase
information, state size, operation, output materialization, and correctness
checks.  It may be a small fixed-function server-side baseline; do not weaken
it to make Djinn look favorable.  If it cannot be implemented without a
material runtime redesign, stop and report the blocker rather than substituting
client offload as the strongest baseline.

All arms must pay for the same initial state and return the same complete result
on every round.  Add the same final full-state check to every arm or none.

### Primary correctness oracle

For every round and arm, record:

- exact `torch.equal` against the complete native reference;
- SHA-256 of canonical contiguous CPU bytes for the complete result;
- shape, dtype, stride/layout, element count, and expected digest;
- complete state identity/value check under the declared static semantics;
- all required handle/session ownership and phase receipts; and
- cleanup with no live state, handles, reservations, or worker-owned results.

Missing, partial, sampled, truncated, or malformed output/state evidence is a
failed checkpoint.  The old `result[:1024]` check is not sufficient.  If exact
equality is impossible, stop before measurements and prospectively justify a
full-tensor tolerance oracle; do not choose tolerances from errors.

### Traffic accounting

Instrument the application serialization/transport boundary in both
directions.  Freeze a schema that separates at least:

- logical tensor payload bytes;
- serialized message/frame bytes actually passed to the transport;
- request versus response direction;
- message/operation type;
- state-management traffic versus returned-result traffic; and
- retry/replay/failed-attempt traffic.

Reconcile client-sent with server-received and server-sent with client-received
bytes for every successful trial.  A mismatch outside explicitly documented
transport framing is a measurement failure.  Do not call application-level
serialized bytes NIC wire bytes or claim they include TCP/IP headers,
retransmissions, TLS, or kernel copies unless independently measured.  Do not
double-count one buffer at multiple layers.

The old `client_state_bytes` may remain for lineage but must be relabeled
state-management payload.  It is not total traffic.

### Endpoints, statistics, and failures

Primary endpoint: all complete correctness/ownership/cleanup checkpoints pass
in every crash-inclusive trial.

Secondary descriptive endpoints:

- per-arm state-management payload;
- total serialized application traffic by direction and category;
- park, restore, result, and complete-cycle latency;
- allocated/reserved HBM, logical state bytes, host/pinned bytes, and cleanup;
- old/new/staging overlap where observable.

Freeze the trial unit as one fresh worker generation plus one complete arm
execution.  Preserve pairing by block; do not treat rounds or tensor elements
as independent trials.  Report all failures, timeouts, retries, crashes, and
cleanup failures in the denominator.  Freeze timeout, invalidation, and
confidence procedures before the run.  With five blocks, avoid population or
p99 claims that the design cannot support.

No material-benefit threshold is required because this is a record repair.  A
failure to beat the server-local actor is scientifically valid and must not
trigger arm redesign.

### Required protocol decision labels

- `R1_complete_repair`: all required evidence is complete and exact;
- `R2_correct_but_no_differentiated_advantage`: correctness is repaired, but
  the competent actor matches Djinn within the frozen descriptive comparison;
- `R3_record_not_repaired`: any full-output/state, traffic reconciliation,
  semantic parity, or cleanup condition fails.

None authorizes “transactional continuation,” “streaming state,” or economic
claims.

## Phase 2: implement only the repair instrumentation

After the protocol commit:

1. add full-result and full-state oracles without changing the application
   semantics;
2. add traffic counters at the traced framing/transport boundary;
3. add the fixed server-local pinned-host baseline with semantic parity;
4. add unit/property tests for byte-counter reconciliation, no double-counting,
   full-tensor corruption detection outside the first 1,024 elements, missing
   checkpoint failure, and cleanup; and
5. ensure any corrupt element in the former unchecked suffix fails the trial.

Do not add transactional state evolution in order to improve this experiment.
Do not use host process RSS, PyTorch allocated bytes, or NVML as a substitute
for transport accounting.  Do not add a server-side reduction that changes the
old full-result semantics.

If source changes touch a frozen-source inventory, follow its exact authorized
deviation process: preserve the original audited digest, append one coherent
reason to the existing path entry, recompute the current digest only after the
source is final, and run the corresponding audit-decision tests.

Run focused tests, the full non-GPU suite, and the State Census suite before
any A40 trial.  Commit implementation separately from the protocol.

## Phase 3: freeze and run CPU-first transactional counterexamples

In parallel with repair implementation, a read-only owner may trace the
current transactional behavior.  Before executing or publishing new
counterexamples, freeze a diagnostic protocol and reason-code schema.

This is a characterization of the current non-transactional contract.  A
successful diagnostic reproduces an expected counterexample; it does not mean
the transactional invariant passed.  Do not encode unsafe behavior as an
ordinary green correctness test without explicit diagnostic labeling.  Use a
standalone report harness or strict expected-failure tests whose output clearly
distinguishes `counterexample_reproduced` from `invariant_satisfied`.

At minimum, test:

1. **Lost update:** two clients compute from the same value; later arrival
   overwrites the other because `write` has no expected version/CAS.
2. **Retry collision:** same `(session_id, execution_id)` and different request
   payload/digest returns or aliases the first execution rather than a typed
   conflict.
3. **Read mutates identity:** an unknown `QUERY_RESULT` carrying an epoch must
   not create, renew, resurrect, or advance a session; record current behavior.
4. **Epochless strict-mode gap:** current epochless compatibility is observed;
   do not call it a strict transactional request.
5. **Admission-only fence:** pause an admitted operation, advance the epoch,
   release it, and determine whether the old operation can publish afterward.
6. **Close/lease versus borrow:** determine whether release/expiry can race a
   live borrowed tensor without an operation pin/drain barrier.
7. **Receipt expiry and ID reuse:** after retention expiry, determine whether a
   delayed retry can execute again without a tombstone.
8. **Generation loss:** distinguish live-generation reply loss from worker
   loss; never claim durable receipt/state recovery.

For CPU histories, use deterministic barriers rather than timing sleeps.  Log
invocation, admission, compute-start/finish, fence/close, publication, query,
and cleanup events with monotonic timestamps and stable IDs.  Record the exact
history and compare it to an executable reference specification of the desired
Tier 1 contract.  If the current history is non-linearizable, retain the
smallest counterexample.

Only the genuine CUDA completion-versus-publication race may use the A40, and
only under its own prospective protocol after CPU characterization is stable.
Do not fix Tier 1 semantics in this phase.  Produce a blocker matrix mapping
each failed invariant to the minimal future mechanism: version/CAS,
commit-time epoch check, digest-bound receipt, tombstone, operation pin/drain,
or typed generation loss.

## Phase 4: run the repaired A40 comparison

Use these environments unless the audit finds a newer committed instruction:

```text
CUDA/server: ../.venv-a40-py311/bin/python
CPU client:  ../.venv-a40-cpu-client-py311/bin/python
```

Before every GPU run inspect Git status/index, GPU processes, ports 15000-15999,
and disk.  Never kill an unidentified process.  Use the canonical host/GPU
locks through exactly one outer `scripts/asplos_record_command.py`; never nest
the recorder.

Each trial must use a fresh, exclusive, immutable artifact directory and record:

- exact commit/index and full dirty-tree baseline hashes;
- command, environment, model/assets, seeds, randomized arm order, and timeout;
- A40 UUID/memory, driver/CUDA, clocks/power/thermal/throttle state;
- worker generation, PIDs, ports, lock ownership, timestamps, stdout/stderr;
- all output/state/traffic/resource receipts;
- crash-inclusive status and reason codes;
- preflight and cleanup while locks remain held; and
- an exact file-set SHA-256 manifest followed by read-only sealing.

Retain every failed trial.  Do not reuse paths after a harness or environment
failure.  Verify every artifact independently before analysis.

After the run, publish a result ledger that reports the exact decision label,
all trial/block denominators, full oracles, traffic reconciliation, strongest
baseline result, limitations, and corrected paper language.  Do not silently
rewrite pre-existing dirty claim ledgers.

## Phase 5: optional A40 movement curve, separately gated

Do this only after the record-repair result is complete and only after a new
protocol is committed.  It is a feasibility calibration, not application
value.

At minimum consider 1, 8, 32, 64, 256, 512, and 1024 MiB; one tensor versus a
prospectively fixed many-tensor layout; D2H park and H2D restore separately;
cold and warm allocation; isolated and declared contended conditions; and
multiple fresh-worker blocks.  Freeze warm-up, repetitions, sampler cadence,
timeouts, outlier/failure treatment, and which tail quantiles the sample size
can support.

Record actual completed bytes, staging and old/new overlap, allocated/reserved
HBM, pinned/host capacity, effective directional throughput, and cleanup.  Do
not fit or claim a zero-intercept bandwidth model unless it survives residual
checks.  Do not infer that a size is economically parkable without a natural
same-workload state/wait/SLO trace.

Stop this phase if 1 GiB or many-tensor cells risk host/GPU capacity, link
interference, or impractical runtime under the frozen safety budget.  A
structured capacity result is preferable to changing the grid after outcomes.

## Phase 6: State Census readiness, not a hero-workload search

The existing State Census suite passing 326 tests is useful unit evidence but
is not Gate 0A.  `docs/STATE_CENSUS_RESEARCH_PLAN.md` is draft version 0.4 and
authorizes only F0, F1, Gate 0A, and the 8-10 application pilot before a written
Gate 0B expansion decision.

Audit the gap to Gate 0A and, if tractable, prepare the missing frozen F0/F1
artifacts and independent property harness.  Gate 0A requires, among other
things:

- an approved supported observation contract and frozen record schemas;
- independent fixture truth for storage bytes, aliases, offsets, shapes,
  strides, and layouts;
- at least 100 seeded cases per fixture family;
- planted mutation detection at tensor, 64 KiB, and whole-storage granularity;
- allocator address reuse never merging storage lifetimes;
- detected Unknown/unsupported results for opaque/native/hidden cases;
- normalized deterministic repeatability;
- zero state/output divergence under instrumentation; and
- an operational matched uninstrumented timing path.

Do not declare Gate 0A passed from unit-test counts.  Do not run or select the
8-10 application pilot until the application list, natural boundaries,
adapters, budgets, and Gate 0B thresholds are frozen without state outcomes.
Do not implement CAS/COW from census observations.  Gate 0B must explicitly
authorize later corpus work, and Gate 1B must precede a transactional prototype.

## Future Tier 1 design target -- context only

If a later, separately authorized session implements Tier 1, the smallest
sound tensor-specific transition is a worker-owned registered operation:

```text
(immutable state_v, immutable delta)
  -> aten.add.Tensor
  -> fresh non-aliasing state_v+1 + commit receipt
```

It must not admit arbitrary source Python or deserialize an untrusted exported
program.  Initially use a canonical worker-owned program/IR, exact audited
fresh-output operators, storage-identity alias checks, immutable old roots,
CUDA-event-safe publication, expected-version CAS, mandatory epochs,
digest-bound operation IDs, queryable receipts, tombstones, drain barriers,
and typed generation loss.

This paragraph is not authorization to build it now.  It prevents a future
session from solving the Python-effects problem by merely calling
`torch.export` again.

## Stop conditions

Stop the affected phase and publish the blocker if any of these occur:

- a protocol would be written after observing its comparative outcomes;
- the strongest baseline cannot receive semantic parity;
- full-output/state evidence cannot be recorded for every round;
- traffic counters cannot be reconciled without double-counting or changing
  semantics;
- an unsafe or silent state/output/ownership/cleanup divergence occurs;
- a source edit would require broad transactional machinery merely to repair
  the old experiment;
- a GPU mechanism cannot be shown on the actual execution path;
- the work would require modifying or staging protected/pre-existing files;
- Gate 0A/0B conditions are being weakened after outcomes;
- the only prospective workload is constructed around the mechanism;
- the current result is already answered by sealed evidence; or
- an old A100 threshold/artifact would need to be reused.

Never respond to a stop by deleting the failure, choosing a more favorable
denominator, weakening the baseline, adding post-hoc trials, or broadening the
claim.

## Commit structure

Use small, reviewable commits in this order when applicable:

1. `protocol(...): freeze state evidence repair`;
2. `test(...): characterize transactional counterexamples` or a separate
   diagnostic-protocol commit followed by its harness;
3. `fix(experiment): add complete state oracle and traffic accounting`;
4. `feat(experiment): add semantically matched server-local baseline`;
5. acceptance fixes required by independent review;
6. `docs(results): publish state evidence repair decision`; and
7. `docs(handoff): record next gated work`.

Do not combine protocol, mechanism, results, and paper-language changes in one
commit.  Never stage sealed artifacts merely because they are untracked.

## Definition of done

The session is complete only when it provides all of the following or reports a
specific stop-condition blocker:

- current branch/HEAD and preceding-session audit;
- protected-file hashes and proof they stayed unstaged;
- protocol commit(s) preceding all comparative measurements;
- exact source commits;
- full non-GPU and State Census test results;
- authoritative immutable artifact paths and verification results;
- complete trial/block/failure denominators and seeds;
- full output/state equality and digest evidence for every round;
- traffic accounting by direction, category, payload, and serialized frame,
  with reconciliation and limitations;
- semantically matched server-local baseline evidence;
- CPU hostile-schedule histories and minimal counterexamples;
- a blocker matrix for future Tier 1 semantics;
- the exact `R1`, `R2`, or `R3` state-evidence decision;
- whether an A40 movement curve was authorized and what it establishes;
- a Gate 0A readiness/pass/failure ledger without overstating unit tests;
- corrected claim language and explicit forbidden claims;
- scientific interpretation of what changed and what did not;
- whether any result strengthens the present ASPLOS paper (default assumption:
  no until evidence says otherwise); and
- the next remaining plan items, with CAS/COW and natural-workload value still
  gated.

The final response must be self-contained.  Lead with the outcome, then list
commits, artifacts, exact tests, counterexamples, limitations, protected-file
status, and next jobs.  A negative or inactive result is complete work when the
protocol's falsifier has been established cleanly.

---

## 2026-08-15 continuation addendum -- current takeover point

This addendum is newer than the preceding prompt.  It records work completed
after the original handoff and controls the immediate next action.  Do not
repeat its protocol freezes, implementation, or failed trials.

### Current revision and protected state

- Branch: `paper/asplos-runtime`.
- Current HEAD: `040f176a` (`fix(experiment): account for capability control
  frames`; obtain the exact 40-character hash with `git rev-parse HEAD`).
- Protected files remain modified but unstaged and unchanged from takeover:
  - `ASPLOS_NEXT_SESSION.md` SHA-256
    `de6ae5d4ff52e4d5457aaa807f86f3ccfa0ae61e621459b23f9915e1559c717f`;
  - `artifacts/asplos/kv_park_probe_positive.json` SHA-256
    `69d74b6ecc42c0b8a427347ed34d75997d79dc154714dcaac1d6cdcef4f507ae`.
- This handoff is intentionally untracked/user-owned.  Update it when needed,
  but do not stage it unless the user explicitly requests that action.

### Completed prospective commits

These commits are separate and must not be recreated:

1. `d0b1150` `protocol(experiment): freeze state evidence repair`;
2. `e537e11` `protocol(test): freeze transactional counterexamples`;
3. `54a2f45` `fix(experiment): add complete state oracle`;
4. `0d3f62b` `fix(experiment): add application traffic accounting`;
5. `d92d69f` `feat(experiment): add matched pinned-host baseline`;
6. `fb6a304` `test(census): authorize traffic receipt seam`;
7. `fde936b` `fix(experiment): isolate state-baseline trial generations`;
8. `e45ceb0` `fix(experiment): account for phase control frames`;
9. `6339615` `fix(experiment): use declared CPU client interpreter`;
10. `3967908` `protocol(experiment): amend control-frame accounting`;
11. `040f176` `fix(experiment): account for capability control frames`.

The harness now uses a 64 MiB default, exact full-tensor equality and canonical
SHA-256 receipts, shape/dtype/stride/layout metadata, an exact final static
state check, a fixed-function server-local pinned-host actor, and one selected
arm per fresh worker generation.  It has application-frame accounting at the
client/server secure-state and raw-subgraph boundaries.  It uses
`--client-python ../.venv-a40-cpu-client-py311/bin/python` for the client.

`djinn/server/server.py` is census-frozen.  Its existing authorized-deviation
entry in `state_census/audit/inventory.py` was updated at `fb6a304`; preserve
the original audited digest and update its reviewed current digest only after
any future final `server.py` edit.

### Verified CPU state

- Full non-GPU suite at `6339615` and again at `040f176`:
  **655 passed, 22 deselected, 2 warnings**.
- State Census suite: **326 passed, 1 warning** (before the v2 rerun; no
  Census-relevant code changed after its previous green run).
- Focused full-oracle/traffic/epoch/parking tests passed during implementation.
- The complete-oracle test deliberately corrupts element 1,024, outside the
  old sampled prefix, and requires failure.

### Retained sealed A40 failures -- do not reuse

Both artifacts verify with `scripts/asplos_verify_artifact.py`.  They are
negative evidence and **not** trial samples for a repaired comparison.

1. v1, `R3_record_not_repaired`:
   `artifacts/asplos/a40_state_evidence_repair_v1_20260815_6339615_b2026081301_01_client_offload/`.
   Full result and final state were exact, but client accounting omitted two
   capability-negotiation control frames: 23 client frames versus 25 server
   frames in each direction.  The frozen v1 campaign stopped after this first
   trial; no other v1 trial was run.
2. v2, still `R3_record_not_repaired`:
   `artifacts/asplos/a40_state_evidence_repair_v2_20260815_040f176_b2026081301_01_client_offload/`.
   Frame counts reconcile (25 in each endpoint/direction) and server-to-client
   bytes/payload reconcile.  Client-to-server reconciliation remains false:
   client generic control accounting records zero logical tensor payload while
   the server generic decoded-message accounting includes serializer-internal
   tensor payload for capability negotiation.  `application_pass` is false.
   No further v2 trial was run.

Do not rerun, modify, or cite either artifact as a positive result.  Never use
their paths again.

### Immediate next job: prospective v3 record-repair amendment

Before editing source or running any more A40 trials, commit
`experiments/asplos_a40_state_evidence_repair_protocol_v3.md`.  It must retain
all v1/v2 fixture, arms, seeds, order, timeout, and endpoint rules, explicitly
exclude both retained failed artifacts, and freeze the normalization below:

- every control message, including capability negotiation, has logical tensor
  payload **zero** on both endpoints, regardless of serializer-internal
  metadata/objects;
- only actual application tensor fields in state requests/responses and raw
  subgraph result payloads contribute logical tensor payload;
- each `client_send/server_receive` and `server_send/client_receive` pair must
  match in frame count, serialized frame bytes, logical payload, and category;
- missing/zero paired evidence, duplicate records, or a mismatch is `R3` and
  stops that campaign.

Then implement the smallest client/server accounting normalization, add a unit
test reproducing the v2 capability-control mismatch and proving it reconciles
only under the frozen v3 rule, follow the frozen-source deviation process if
`server.py` changes, and run focused tests, the full non-GPU suite, and
`pytest -q tests/state_census` before GPU use.

Only after all gates pass may a v3 campaign begin.  Use a wholly new artifact
prefix, one outer `scripts/asplos_record_command.py` per trial, one fresh worker
per selected arm, frozen five blocks/seeds/orders from v1, and exact manifest
verification.  Start with the frozen first arm (block `2026081301`,
`client_offload`) and stop immediately if its v3 reconciliation fails; do not
continue selectively.

### Still gated work

The CPU transactional-counterexample protocol is committed but its diagnostic
harness/histories have not been run.  No CAS, COW, durable recovery, natural
workload, State Census Gate 0A pass claim, movement curve, or economic/value
claim is authorized.  Do not start these until the record-repair result is
either cleanly complete or stopped and documented under its own protocol.

---

## 2026-08-15 completion addendum -- supersedes the takeover action above

The v3 repair, CPU counterexample characterization, and readiness audit are now
complete.  Do not repeat them.

### Current revision and protected state

- Branch: `paper/asplos-runtime`.
- Current HEAD: `9acf7d447c20094d45f268b90995020ed57f142c`.
- Protected files remain modified, unstaged, and byte-identical to takeover:
  - `ASPLOS_NEXT_SESSION.md` SHA-256
    `de6ae5d4ff52e4d5457aaa807f86f3ccfa0ae61e621459b23f9915e1559c717f`;
  - `artifacts/asplos/kv_park_probe_positive.json` SHA-256
    `69d74b6ecc42c0b8a427347ed34d75997d79dc154714dcaac1d6cdcef4f507ae`.
- This handoff remains untracked/user-owned and was not staged.

### New commits

1. `5eb7de5` `protocol(experiment): freeze v3 traffic normalization`;
2. `c95822f` `fix(experiment): normalize control-frame payload accounting`;
3. `3e7a63b` `docs(results): publish v3 state evidence decision`;
4. `e7add58` `test(transaction): characterize current counterexamples`;
5. `5184b7e` `docs(transaction): publish counterexample blockers`;
6. `9acf7d4` `docs(census): record Gate 0A readiness`.

### V3 A40 decision

`ASPLOS_A40_STATE_EVIDENCE_REPAIR_RESULTS_V3.md` is authoritative.  The exact
decision is **`R2_correct_but_no_differentiated_advantage`**: 20/20 fresh-worker
trials, 100/100 complete result checks, 20/20 final-state checks, all traffic
reconciliations, manifests, and cleanup checks passed.  There were zero retries,
invalidations, crashes, timeouts, or exclusions.  All control frames have zero
logical tensor payload while exact serialized bytes remain charged.

The authoritative artifacts are the 20 read-only directories under:

```text
artifacts/asplos/a40_state_evidence_repair_v3_20260815_c95822f_b*/
```

Each contains eight exact manifest-covered files and independently verifies.
The v1/v2 failures remain negative evidence and excluded.  The server-local
pinned-host actor was descriptively faster than Djinn park/restore, so this
repairs the static 64 MiB fixture record but supplies no differentiated Djinn
advantage and does not strengthen the ASPLOS systems thesis.

### CPU transactional evidence

`DJINN_TRANSACTIONAL_COUNTEREXAMPLES_RESULTS_V1.md` is authoritative.  The
sealed artifact is:

```text
artifacts/asplos/cpu_transactional_counterexamples_v1_20260815_e7add58/
```

It has six exact manifest-covered files and verifies with zero missing, extra,
or mismatched files.  Eight deterministic histories were retained: seven
`counterexample_reproduced` failures (lost update, retry/digest collision,
read-created identity, epochless acceptance, admission-only fencing,
close-versus-live-borrow, and receipt-expiry ID reuse) and one
`invariant_satisfied` supervised generation-loss boundary.  Required future
mechanisms are version/CAS, digest-bound receipts, a no-query-mutation rule,
mandatory epochs, commit-time epoch checks, operation pin/drain, and tombstones.
No Tier 1 mechanism was implemented.

### Tests

After the diagnostic harness:

- focused transactional/runtime suite: **40 passed, 1 warning**;
- full non-GPU suite: **659 passed, 22 deselected, 2 warnings**;
- State Census suite: **326 passed, 1 warning**.

### Readiness decisions and next gates

`STATE_CENSUS_GATE0A_READINESS_20260815.md` is authoritative.

- Gate 0A is **not ready to run and not passed**.  F0/F1 remain draft; only the
  alias fixture family has 100 seeds; actual reuse, complete mutation-family,
  normalized repeatability, matched divergence, and uninstrumented timing
  campaign evidence are absent.  The research plan also declares two A100s,
  not this single A40.  Research-lead approval of corrected frozen F0/F1 must
  precede an integrated Gate 0A harness or run.
- The A40 movement curve was **not authorized or run** because no new committed
  movement-curve protocol exists.  Protocol drafting is now permissible, but
  any eventual curve establishes feasibility only, not natural-workload or H3
  value.  Retain the server-local actor as the strong baseline.
- Do not select the application pilot, implement CAS/COW, run a CUDA
  publication-race diagnostic, or make natural-workload/economic claims without
  their separately frozen authorization and protocol.
