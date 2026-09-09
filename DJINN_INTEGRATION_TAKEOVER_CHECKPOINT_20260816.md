# Integration takeover checkpoint and Section 9 reconciliation

Date: 2026-08-16. Produced for
`DJINN_INFRASTRUCTURE_INTEGRATION_DECISION_20260816.md` §18 (checkpoint), §19
(takeover ledger and phase selection).

**Identity note.** That memo's creation-time snapshot records HEAD
`7f26c811e371c377a225f6e4494caa92b643a9e3`. That commit is *this* session's
("Make the audited oracle defects inexpressible"), so the "parallel
implementation session" the memo asks to be checkpointed is this one. This
document is therefore a self-report, and every line of it is verified against
git, code, tests and sealed artifacts rather than asserted. Where the memo's
creation-time description differs from live code, the code is recorded as
authoritative and the difference is stated.

---

## 1. Section 18 checkpoint

```text
PARALLEL SESSION CHECKPOINT

Repository/worktree: /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos
                     (single worktree; no others registered)
Branch:              paper/asplos-runtime
Base HEAD:           7f26c811e371c377a225f6e4494caa92b643a9e3  (memo snapshot)
Current HEAD:        098da6cf7d56ff64862ed5ba903e8e6b88b5ff06  (+11 commits, fast-forward)
Dirty tracked files: ASPLOS_C1_BOUNDARY_ARGUMENT.md, ASPLOS_NEXT_SESSION.md,
                     ASPLOS_PAPER_SKELETON.md, ASPLOS_TABLE1_POSITIONING.md,
                     artifacts/asplos/kv_park_probe_positive.json,
                     docs/asplos/figures/fig2_stack_cutpoints.svg
                     — all pre-existing, none touched or staged by this session.
Untracked created:   experiments/…oracle_protocol_v3.md (committed),
                     scripts/djinn_natural_workloads_v3.py (committed),
                     scripts/run_natural_gate_v3.sh (committed),
                     scripts/djinn_continuation_roundtrip_profile.py (committed),
                     tests/test_natural_gate_oracle.py (committed),
                     this file. Plus sealed artifact directories listed below.

Objective actually pursued:
  Natural-workload oracle correctness and the continuation-contract prototype.
  NOT infrastructure integration. No Ray, vLLM or SGLang work was attempted.

Implemented mechanisms:
  - djinn.core.continuation_bundle: typed non-pickle continuation bundle with a
    unique-storage graph, alias/view reconstruction, closed metadata type system,
    decode-time resource bounds, non-finite metadata rejection, device-placement
    rules.
  - djinn.core.transition_registry: content-addressed transition identity derived
    from the marshalled code object, defining module file bytes and qualname,
    declared dependencies resolved to RECORD content hashes, and declared binds.
  - djinn.server.registered_transition: admission, version-consistent snapshot,
    execution, atomic manifest+payload publication through the existing
    compare_and_swap_many.
  - Natural-workload harness: mandatory non-bypassable oracle, per-boundary
    inventories, v3 adapters for DQN, Emformer and TGN.

Public API or wire changes:
  NONE. No wire opcode, no MessageType, no change to RUNTIME_INTERFACE.md. The
  new modules are library-level and are not reachable from the server dispatch
  path. `djinn/server/server.py` does not import them.

Guarantees now supported:
  - alias/view topology and exact layout survive a bundle round trip;
  - caller isolation preserved simultaneously with intra-continuation aliasing;
  - unique storage charged once;
  - transition identity cannot be asserted by a caller;
  - a declared-generator transition never registers or executes;
  - CAS publication, version conflict and receipt replay behave as the store's
    existing tests require.

Explicitly unsupported behavior:
  - RNG is not carried (declare-and-refuse);
  - no durability across worker-process loss;
  - no Ray/vLLM/SGLang adapter of any kind;
  - no multi-host, cluster placement, or distributed Fabric;
  - registered transitions are not reachable over the wire.

Tests run (exact commands and outcomes):
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python -m pytest -m "not gpu" -q -p no:cacheprovider
    -> 865 passed, 11 skipped, 25 deselected
  PYTHONPATH=. python -m pytest -m "gpu" -q -p no:cacheprovider
    -> 24 passed, 1 skipped, 876 deselected
  (interpreter: .venv-a40-py311; study runs use .venv-six-natural-v2-40e42b9)

GPU/host resources used:
  One NVIDIA A40 (GPU-889f95d1-…), exclusive; no other compute process observed
  at any run.

Artifacts produced (authority status):
  artifacts/asplos/natural_gate_v3_20260816_e9401e8   CONFIRMATORY-CANDIDATE for
      the natural-workload oracle question only; reducer-accepted, manifest
      verified 39/39, seed 2026081531. NOT integration evidence.
  artifacts/asplos/natural_gate_v3_20260816_d721f7f   superseded by the above.
  artifacts/asplos/six_natural_gate_v2_20260816_c9c1d86  superseded (v2 oracle).
  artifacts/asplos/six_natural_gate_v2_20260815_5ca5de7  REJECTED / non-authoritative
      (marker file alongside it).
  artifacts/asplos/six_natural_gate_v2_20260815_0275824  REJECTED.
  artifacts/asplos/emformer_rtt_f10_20260815_{74c0c7a,0fa5569,1b52591}  the first
      two REJECTED, `…_1b52591` current for the F10 question.
  artifacts/asplos/.six_natural_gate_v2_20260816_7f26c81.inprogress  and
  artifacts/asplos/.natural_gate_v3_20260816_084d4b5.inprogress  REJECTED
      staging paths, retained unreused per protocol.

Known failures or counterexamples:
  Four Section 9 blockers reproduce on live code. See §2. They are release
  blockers, reproduced deliberately, and none is repaired yet.

Scientific protocol deviations:
  None knowingly outstanding. Three self-corrections were made and recorded:
  the v2 complete-oracle count was retracted 4 -> 2; the transition-identity
  claim was retracted and the scheme replaced; an F3 falsifier was corrected
  after it proved mis-specified.

Claims invalidated or narrowed:
  - "four complete native oracles" under v2: RETRACTED (artifact reclassified).
  - "distinct content can never share a transition digest": RETRACTED.
  - "pyg_tgn reproduction_failed / asset unavailable": RETRACTED — the asset is
    served fine; the failure was two defects of mine.
  - "the bundle hardening caused a timing regression": RETRACTED — noise.

Files that must not be overwritten:
  The six dirty tracked files above; every sealed artifact directory and its
  MANIFEST.sha256; ASPLOS_NEXT_SESSION.md and
  artifacts/asplos/kv_park_probe_positive.json (protected, hashes reverified
  unchanged at de6ae5d4…c717f and 69d74b6e…f507ae).

Earliest unresolved dependency:
  Section 9 blocker 1 — receipt replay does not bind the complete request.
  Reproduced: same session and operation ID with a different input silently
  returned the first outcome.

Recommended next command or experiment:
  Bind a canonical full-request digest into the replay key and turn the four
  reproductions in §2 into permanent regression tests before any Ray work.
```

### 1.1 Divergences from the memo's creation-time snapshot

| Memo statement (2026-08-16 creation) | Live status now | Class |
|---|---|---|
| receipt replay does not bind the complete invocation | still true; reproduced here | **still open** |
| manifest/payload binding and deployed transition identity have gaps | transition identity **repaired** (derived, not asserted); manifest/session binding **still open** | mixed |
| no Ray or vLLM/SGLang adapter under `djinn/` | unchanged, still none | still open |
| most recent six-workload campaign was `.inprogress`/rejected | superseded: two later gates published, reducer-accepted | **implemented and verified** (workload question only) |
| a typed continuation bundle and registered transition path exist | still true, and hardened since | implemented but **unverified for integration** |

---

## 2. Section 9 reconciliation ledger

Each row carries direct evidence. Probe:
`scripts/djinn_section9_blocker_probe.py` (committed with this file).

| # | Blocker | Outcome | Evidence |
|---|---|---|---|
| 1 | Receipt replay must bind the canonical complete request | **FAIL** | Same `session_id` + `transition_id` with `delta=999.0` returned the receipt for `delta=1.0`: `replayed=true`, `outputs={applied: 1.0}`, state unchanged at 1.0. The second request never executed and the caller saw success. `execute_registered_transition` keys replay on `spec.digest` (transition identity), not on the request. |
| 2 | Manifest/payload storage bound to whole digest and to request/session/continuation identity | **FAIL** | A bundle declaring `session_id="ATTACKER"`, `continuation_id="OTHER"` written into sess-1's state IDs was accepted and executed as sess-1. `join_continuation` validates the bundle's internal digest but nothing compares `bundle.session_id` to the request. |
| 3 | Transition identity binds deployed behaviour and measured dependencies | **PASS** (residual recorded) | Identity is derived from the marshalled code object, module file bytes + qualname, declared dependencies resolved to RECORD *contents*, and declared binds; `source=` is gone; closures/lambdas/builtins refused. 32 tests. **Residual:** behaviour depending on *undeclared* mutable module globals is still uncaptured; declaring via `binds` is the caller's obligation. |
| 4 | Roots and mandatory oracles mechanically derived from one declared inventory | **PASS** for the natural-workload harness | `run_oracle` takes the same roots mapping the boundary inventory is built from; the verdict is computed by the harness; every axis is reported. 10 tests. Scope: this governs the *workload oracle*, not the runtime path, which has no oracle. |
| 5 | Arm separation strengthened where nested mutable state can be shared | **FAIL** | Two distinct root objects sharing one nested child module gave `arm_independence: "match"` and `passed: true`. The identity check is top-level only, exactly the gap this blocker names. |
| 6 | Fence, close, lease expiry, migration, receipt publication, CUDA completion refine one frozen state machine | **NOT TESTED** | No frozen state machine exists. The store's individual paths are tested, but nothing declares or refines a single model. |
| 7 | Histories recorded for an executable reference checker / formal refinement | **NOT TESTED** | No history recorder exists. Receipts are per-transition, not an ordered history suitable for refinement checking. |
| 8 | Resource bounds applied before hostile parsing/allocation | **FAIL** | `join_continuation` calls `json.loads` before `validate_continuation`; a 400 KB deeply nested manifest produced a `RecursionError` from the parser rather than a bounded refusal. Bounds are enforced *during* validation only, which is what the blocker distinguishes. |
| 9 | Cross-worker durability claimed only for state outside the failed generation | **PASS** (by non-claim) | No durability claim is made anywhere in this session's work; `RUNTIME_INTERFACE.md` states state is process-local and does not survive restart. Nothing to retract. |

**Tally: 4 FAIL, 2 NOT TESTED, 3 PASS.**

Blockers 1, 2 and 5 are the same failure mode in three places — *an identity
that does not cover the thing it identifies*. This session already fixed two
prior instances (model-weight fingerprint aliasing; transition `source=`
collision). That it recurs is a reason to treat it as a systematic design
hazard rather than three separate bugs.

---

## 3. Section 19 phase selection

> **Selected phase: PHASE A — correctness repair.**

§19 says to remain in Phase A if any complete-request identity, bundle/session
binding, transition identity, publication/fencing, hostile-bound, or
history/refinement requirement is `FAIL` or `NOT TESTED`. Four are `FAIL` and
two are `NOT TESTED`, so Phase A is not merely the earliest eligible phase; it
is the only eligible one. Phases B–F are explicitly gated behind it.

No Ray, vLLM or SGLang work is authorized, and none was done.

### Phase A execution record (§19 required fields)

- **Falsification oracle.** Phase A completes only when, on live code:
  1. a second request with the same session and operation ID but a different
     canonical request digest is *refused as a collision*, never replayed;
  2. a stored continuation whose declared session/continuation identity differs
     from the request is *refused before execution*;
  3. two arms sharing any mutable object at any depth fail `arm_independence`;
  4. a hostile manifest is refused by a bound before it is parsed;
  and each is pinned by a regression test derived from the reproduction in §2.
  Blockers 6 and 7 additionally require a declared state machine and a recorded
  history; those may be scoped into a separate frozen sub-plan, but Phase A
  cannot be declared complete while they are `NOT TESTED`.

- **Owned files for Phase A.** `djinn/core/continuation_bundle.py`,
  `djinn/core/transition_registry.py`, `djinn/server/registered_transition.py`,
  `tests/test_continuation_bundle.py`, `tests/test_transition_registry.py`,
  `tests/test_registered_transition.py`, `scripts/djinn_section9_blocker_probe.py`,
  and this file. **Not owned:** every canonical plan, `RUNTIME_INTERFACE.md`,
  the integration memo, the six dirty tracked files, and every sealed artifact.

- **Exact test command.**
  `CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python -m pytest -m "not gpu" -q -p no:cacheprovider`
  then `PYTHONPATH=. python -m pytest -m "gpu" -q -p no:cacheprovider`
  (baseline at this checkpoint: 865 / 24 passed).

- **Stop condition.** Stop and re-checkpoint if repairing request identity
  requires a wire or public-API change, because that crosses the frozen v1/v2
  boundary in `RUNTIME_INTERFACE.md` and needs a negotiated successor rather
  than a silent mutation. Also stop if a repair would weaken the store's
  existing publication guarantees, which are the one part of the stack with real
  hostile-schedule coverage.

---

## 4. Defect introduced by this session, recorded rather than hidden

Three sealed artifacts embed the JODIE dataset: three byte-identical copies of a
559,937,473-byte CSV plus a 113,383,833-byte processed tensor. Git deduplicates
the identical blobs and the text compresses ~19×, so total repository objects are
~49 MiB; the **working tree** nonetheless carries 2.2 GB of redundant asset
copies.

History is **not** rewritten — the takeover protocol forbids it and these are
sealed artifacts. The recurrence fix is to keep downloaded assets outside the
staged artifact directory and seal only the acquisition receipt (URL, byte
count, SHA-256), which the records already contain. That change belongs to the
gate scripts and is listed as Phase A cleanup, not as an evidence change.

---

## 5. What this checkpoint does not do

- No paper claim is added, altered, or prepared. Paper prose stays frozen.
- No canonical plan, `RUNTIME_INTERFACE.md`, or the integration memo is edited;
  §14's reconciliation order remains untouched and unstarted.
- No dirty tracked file is modified or staged.
- Nothing in this session's natural-workload work is promoted to integration
  evidence. The v3 gate answers an oracle question about six pinned workloads on
  one A40; it says nothing about Ray, vLLM, SGLang, multi-host behaviour, or
  cluster placement, and the memo's §16 non-claims all still hold.

---

## 6. Phase A progress, 2026-08-16 (appended; §2 ledger left as the record of what was found)

Repairs at `e37801e`. Reproductions rerun with
`scripts/djinn_section9_blocker_probe.py`; each now reports `PASS`, and each is
pinned by a regression test so a silent recurrence fails the suite.

| # | Blocker | Was | Now | How |
|---|---|---|---|---|
| 1 | complete-request identity | FAIL | **PASS** | `canonical_request_digest` covers session, continuation, operation, transition identity, schema version, state map, expected versions, declared generators, and every input by exact bytes. A differing request raises `StateTransitionCollision`; an identical resubmission still replays. |
| 2 | bundle/session binding | FAIL | **PASS** | Requests must name their continuation; the stored bundle's declared session and continuation id are compared before execution. |
| 5 | nested arm sharing | FAIL | **PASS** | Independence now walks both arms' reachable mutable objects and reports colliding paths, not just top-level roots. |
| 8 | bounds before parsing | FAIL | **PASS** | One pass over the manifest bytes bounds size and nesting depth before `json.loads`, ignoring brackets inside strings. |
| 3, 4, 9 | — | PASS | PASS | unchanged |
| 6 | one frozen state machine | NOT TESTED | NOT TESTED | still open |
| 7 | histories for a reference checker | NOT TESTED | NOT TESTED | still open |

**Tally: 7 PASS, 2 NOT TESTED, 0 FAIL.**

The stop condition did not fire: no wire opcode, `MessageType`, or public API
changed, and `RUNTIME_INTERFACE.md` is untouched. The registered-transition path
remains library-level and unreachable from server dispatch, which is why a
request-shape change was available without a negotiated successor contract.

Evidence that the repairs cost nothing elsewhere:

- suites 871 CPU / 24 GPU pass (was 865 / 24; +6 regression tests);
- F10 still passes all six axes;
- the v3 gate republished at `natural_gate_v3_20260816_e37801e` with a summary
  digest **byte-identical** to the run before the repairs, so no workload verdict
  moved;
- the stricter deep independence check produced **no false positives** — all four
  oracle-passing workloads still pass.

Two corrections made during the repair, recorded rather than smoothed over:

- the probe judged blocker 8 by *source order* rather than behaviour, which would
  have reported success for the wrong reason; it now asserts outcomes, and the
  blocker-2 refusal must be about identity rather than an unrelated missing field;
- the receipt metadata initially reused `transition_digest`, a field the store
  owns, so publication failed until the code identity was moved to its own key.

**Phase A is not complete.** §19 requires no `NOT TESTED` in the
history/refinement requirement, so blockers 6 and 7 remain. 7 is the prerequisite
— a model cannot be refined against histories that are not recorded — so it is
the next item.

---

## 7. Phase A continued: blocker 7 closed, blocker 6 advanced but still open

`djinn/core/history.py` adds an append-only event history and an **executable
reference model** that consumes only that history, so it can disagree with the
implementation. Recording is an observer that is **off by default** — the store
calls it only when a recorder is attached, because a checker that changes what it
observes is not a checker. Client-safe: importing it pulls in no `djinn.server`.

Instrumented: persist, write, borrow begin/end, borrow-time and
publication-time version conflict, CAS publication, replay, release.

The model enforces version monotonicity, no publication or borrow after release,
drain-before-release, balanced borrows, conflict-is-effect-free, one operation ID
publishing exactly one request digest, and replay only of a published operation
under the same digest.

Tests are two-sided, because a checker that accepts everything is worthless:
real histories from the actual code — including a concurrent two-writer race and
a replay — are accepted, and eight deliberately corrupted histories are each
rejected with the specific rule they break. Notably the model catches the
blocker-1 failure mode *from the history alone*: one operation ID publishing two
different request digests.

Instrumenting exposed a gap in my own first cut: a stale-snapshot conflict is
refused at **borrow** time, before CAS is reached, so the only conflict event I
had hooked never fired for the commonest case. `borrow_conflict` is now recorded.

| # | Blocker | Now | Basis |
|---|---|---|---|
| 7 | histories for a reference checker | **PASS** | histories recorded and consumed by an executable model; 14 tests |
| 6 | one frozen state machine | **NOT TESTED** | publication, borrow, conflict, replay and release now refine one declared model, but **fence, close, lease expiry, migration and CUDA completion are not instrumented**. `ReferenceModel.COVERAGE` states this, and a test asserts the exclusion is declared so the model cannot be cited beyond its reach. |

**Tally: 8 PASS, 1 NOT TESTED, 0 FAIL.** Suites 885 CPU / 24 GPU.

Phase A remains open on blocker 6 alone. The remaining work is instrumenting the
fence/close/lease-expiry/migration paths and extending the model to them, then
freezing it. Ray work stays gated until that is done.

---

## 8. Phase A complete: 9 PASS, 0 NOT TESTED, 0 FAIL

Blocker 6 closes. The remaining paths it names are now instrumented and share
**one** recorder, because a fence recorded in one log and the publication it
guards recorded in another cannot be checked against each other —
`store.attach_history(recorder)` attaches to the store and its session manager
together.

Newly instrumented: epoch accept/reject, publication fence hold/reject, session
kill, session close, lease renewal and expiry, export prepare/commit/abort,
import commit, park/restore, and the CUDA completion barrier.

Rules added to the frozen model (`ReferenceModel.MODEL_VERSION = 1`):

| Rule | Catches |
|---|---|
| `epoch-monotonicity` | an accepted epoch below the current one |
| `epoch-rejection-is-justified` | refusing an epoch that is not actually stale |
| `stale-epoch-never-publishes` | publication on a thread whose fence was refused |
| `no-publish-after-close` | publication after session close or kill |
| `no-publish-after-lease-expiry` | publication after expiry without renewal |
| `export-freezes-state` | mutation between export prepare and commit/abort |
| `commit-is-idempotent` | a second export commit that is not a replay |
| `cuda-completion-precedes-publication` | publication before the barrier it recorded |

Each has a rejecting test **and** an accepting counterpart — a held fence, a
renewed lease, an aborted export, an idempotent second commit, a barrier in the
right order, and a publication with no barrier recorded at all (a CPU-sourced
staging path is already synchronous, so absence is not a fault). A real
park/restore/close history from the live code is also accepted.

### Final Section 9 ledger

| # | Blocker | Outcome |
|---|---|---|
| 1 | complete-request identity | **PASS** |
| 2 | bundle/session binding | **PASS** |
| 3 | deployed transition identity | **PASS** (residual: undeclared mutable globals) |
| 4 | oracles derived from one inventory | **PASS** |
| 5 | nested arm sharing | **PASS** |
| 6 | one frozen state machine | **PASS** (limits declared, see below) |
| 7 | histories for a reference checker | **PASS** |
| 8 | bounds before hostile parsing | **PASS** |
| 9 | durability only for state outside the failed generation | **PASS** (by non-claim) |

Suites 900 CPU / 24 GPU. The recorder remains off by default, so the
concurrency core behaves identically when nothing is watching.

### Residual risk, stated rather than implied

- Refinement is evidenced by **exercised** histories, including a concurrent
  two-writer race, not by exhaustive schedule exploration. The model admits
  histories it has never seen.
- The CUDA rule checks that a recorded barrier **precedes** what it guards; it
  does not prove a barrier was *required*, because the store does not record
  whether a given staging path was already synchronous.
- Cross-worker behaviour is unobserved: nothing here watches a second process,
  which is why blocker 9 passes by non-claim rather than by evidence.

## 9. Next phase is NOT yet Phase B

§19 admits Phase B only when "the declared local continuation contract is
frozen, its adversarial suite passes, and no known silent divergence remains."
Two of three now hold: the adversarial suite passes and no known silent
divergence remains. The **continuation contract is not frozen** —
`DJINN_CONTINUATION_CONTRACT_DDR_V1.md` is still marked *proposed*, and §13's
sequence puts "freeze continuation API and formal state machine" between the
repair and the Ray baseline. The state machine is now frozen at version 1; the
API is not.

So the next step is to freeze the continuation API, not to start Ray work. Doing
otherwise would enter Phase B on two of its three conditions, which is the exact
shortcut §19 warns against.

---

# 10. COMPLETE Section 18 checkpoint (verified 2026-08-16, supersedes §1)

§1 was accurate when written but predates six commits. This section is the
complete checkpoint, with every fact re-derived from git, code, tests and sealed
artifacts at `71ed2ea`. It carries the additional facts required before any
canonical document is updated.

## 10.0 Accepted scientific qualifications to the engineering review

Four corrections are accepted and applied throughout this section:

1. **"Genuinely novel" is withdrawn.** The manifest-plus-payload representation
   is *potentially distinctive* pending a focused prior-art review. No novelty
   claim is made.
2. **0/6 admission is scoped.** It establishes failure of *the frozen contract*
   on *these six pinned workloads*, not universal failure of tensor
   continuations.
3. **"For free" is withdrawn** and is contradicted by my own profile. The
   representation avoids modifying the store, but reconstruction, validation,
   hashing and transport copies remain and cost ~54.6 ms per 5 MiB round trip.
4. **The negative expressiveness result is not publishable** without
   workload-selection validity and representativeness, which this study does not
   establish — six purposively selected workloads support no prevalence claim.

## 10.1 Section 18 template, current

```text
PARALLEL SESSION CHECKPOINT

Repository/worktree: /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos
                     single worktree; none other registered
Branch:              paper/asplos-runtime
Base HEAD:           7f26c811e371c377a225f6e4494caa92b643a9e3   (memo snapshot)
Current HEAD:        71ed2ea21b9b51a2819380ed0b689331e0b62395   (+17, fast-forward)

Dirty tracked files (6, all pre-existing, none touched or staged):
  ASPLOS_C1_BOUNDARY_ARGUMENT.md, ASPLOS_NEXT_SESSION.md,
  ASPLOS_PAPER_SKELETON.md, ASPLOS_TABLE1_POSITIONING.md,
  artifacts/asplos/kv_park_probe_positive.json,
  docs/asplos/figures/fig2_stack_cutpoints.svg

Objective actually pursued: natural-workload oracle correctness, the
  continuation-contract prototype, and Section 9 correctness repair.
  NOT infrastructure integration. No Ray/vLLM/SGLang work exists or was attempted.

Public API or wire changes: NONE. No opcode, no MessageType, RUNTIME_INTERFACE.md
  untouched. djinn/server/server.py does not import the continuation modules.

Explicitly unsupported: RNG carriage; durability across worker loss; any Ray,
  vLLM or SGLang adapter; multi-host or cluster placement; wire reachability.
```

## 10.2 Commits since the snapshot (17)

`eeb01ef` gate-exposed defect fixes · `c9c1d86` non-numeric output comparison ·
`af98ba9` mechanically derived gate · `7c39352` memo staleness ·
`2463c6e` **freeze oracle protocol v3** · `084d4b5` rebuild DQN/Emformer ·
`d721f7f` v3 seed to reducer · `1d07ea5` v3 gate published ·
`e9401e8` TGN/SD1.5 resolved · `35bb882` resolved v3 gate ·
`098da6c` label fix · `0d74e32` **takeover checkpoint, Phase A selected** ·
`e37801e` **Phase A: four blockers repaired** · `ae389de` Phase A progress ·
`242ff35` **history + reference model** · `64748f7` **Phase A complete** ·
`71ed2ea` **continuation API frozen v1**

## 10.3 Files modified (23 non-artifact, all owned by this session)

Code: `djinn/core/history.py` (new), `djinn/core/transition_registry.py`,
`djinn/server/persistent_state_store.py`, `djinn/server/registered_transition.py`,
`djinn/server/session_manager.py`.

Scripts: `analyze_six_natural_gate_v2.py`, `djinn_emformer_rtt_gate.py`,
`djinn_natural_workloads_v3.py`, `djinn_section9_blocker_probe.py`,
`djinn_six_natural_workloads_v2.py`, `djinn_continuation_roundtrip_profile.py`,
`run_natural_gate_v3.sh`, `run_six_natural_gate_v2.sh`.

Tests: `test_analyze_six_natural_gate_v2.py`, `test_continuation_api_frozen.py`,
`test_history_reference_model.py`, `test_natural_gate_oracle.py`,
`test_registered_transition.py`, `test_continuation_bundle.py`,
`test_transition_registry.py`.

Docs: `DJINN_CONTINUATION_API_FROZEN_V1.md`, this file,
`DJINN_NATURAL_WORKLOAD_ORACLE_RESULTS_V3.md`,
`DJINN_SIX_NATURAL_WORKLOADS_RESULTS_V2.md`,
`DJINN_STRONG_SCIENCE_LEDGER_20260815.md`,
`experiments/djinn_natural_workload_oracle_protocol_v3.md`.

**Not touched:** every canonical plan, `RUNTIME_INTERFACE.md`, the integration
memo (append-only addendum excepted), and both protected files —
`ASPLOS_NEXT_SESSION.md` at `de6ae5d4…c717f` and
`artifacts/asplos/kv_park_probe_positive.json` at `69d74b6e…f507ae`, both
reverified unchanged.

## 10.4 Test commands and outcomes

```
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python -m pytest -m "not gpu" -q -p no:cacheprovider
  -> 916 passed, 11 skipped, 25 deselected
PYTHONPATH=. python -m pytest -m "gpu" -q -p no:cacheprovider
  -> 24 passed, 1 skipped, 927 deselected
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/djinn_section9_blocker_probe.py
  -> 4/4 PASS
```
Interpreter `.venv-a40-py311`; workload runs use `.venv-six-natural-v2-40e42b9`.
GPU: one NVIDIA A40 `GPU-889f95d1-…`, exclusive, no other compute process.

## 10.5 Artifacts and authority status

| Path | Authority |
|---|---|
| `natural_gate_v3_20260816_e9401e8` | **current** for the workload-oracle question; reducer-accepted, 39/39 verify, seed 2026081531. NOT integration or performance evidence |
| `natural_gate_v3_20260816_e37801e` | equivalent re-run after the Phase A repairs; byte-identical summary digest |
| `natural_gate_v3_20260816_d721f7f` | superseded (pre-TGN/SD1.5 resolution) |
| `continuation_transport_profile_20260816_71ed2ea` | **DIAGNOSTIC** before-profile; manifest `d2ba3057…c0d6` |
| `emformer_rtt_f10_20260815_1b52591` | current for F10; the two earlier F10 artifacts REJECTED |
| `six_natural_gate_v2_20260816_c9c1d86` | superseded (v2 oracle) |
| `six_natural_gate_v2_20260815_5ca5de7` | **REJECTED**, marker file alongside |
| `six_natural_gate_v2_20260815_0275824` | **REJECTED** |
| two `.inprogress` staging paths | **REJECTED**, retained unreused |

## 10.6 The nineteen reference-model rules (`MODEL_VERSION = 1`)

`version-monotonicity` · `existence` · `no-publish-after-release` ·
`no-borrow-after-release` · `no-tiering-after-release` · `balanced-borrows`
(also checked at end-of-history) · `drain-before-release` ·
`conflict-is-effect-free` · `operation-identity` ·
`replay-requires-publication` · `replay-identity` · `epoch-monotonicity` ·
`epoch-rejection-is-justified` · `stale-epoch-never-publishes` ·
`no-publish-after-close` · `no-publish-after-lease-expiry` ·
`export-freezes-state` · `commit-is-idempotent` ·
`cuda-completion-precedes-publication`.

Each has a rejecting test; the state-scoped ones also have an accepting
counterpart. `COVERAGE` and `LIMITS` are declared and pinned.

## 10.7 The frozen negative result — all six workloads

| Workload | Reproduced | Complete oracle | Contract expressible | Admission | Exact rejection |
|---|---|---|---|---|---|
| `rnn_word_lm` | yes | **yes** | no | **no** | backward, gradient clipping and in-place SGD are not expressible in a flat `aten::` DAG with detached outputs. RNG measured **not** a blocker (dropout=0.0) |
| `emformer_online_asr` | yes | **yes** | no | **no** | RNN-T beam search is data-dependent control flow; the hypothesis is non-tensor structured state |
| `dqn_cartpole` | yes | **yes** | no | **no** | epsilon-greedy branching, replay sampling, AdamW, backward and the simulator step are Python control flow; draws from Python's generator |
| `botorch_closed_loop` | yes | **yes** | no | **no** | SciPy-backed acquisition optimization, GP refitting and QMC sampler state are Python control flow; needs RNG |
| `sd15_ddim` | yes | no | no | **no** | UNet/text-encoder/VAE plus scheduler control flow outside the DAG; sampler consumes RNG. Oracle incomplete: DDIM at the pinned revision accepts no partial schedule (15 sibling schedulers do; switching **refused** as outcome-informed) |
| `pyg_tgn` | yes | no | not evaluated | **no** | `protocol_incompatible`: identical state and RNG differ by 2.235e-08 and `use_deterministic_algorithms(True)` raises — `TransformerConv` scatter attention has no deterministic CUDA implementation |

Reproduced **6/6**, complete oracle **4/6** (`rnn_word_lm`,
`emformer_online_asr`, `dqn_cartpole`, `botorch_closed_loop`), structural
opportunity **2/6**, admitted **0/6**.

**Holdout status.** These six are now **development workloads** for any contract
repair informed by them. If the contract is widened to admit them, confirmation
requires a fresh holdout selected before the extension is designed.

## 10.8 Transport before-profile

`artifacts/asplos/continuation_transport_profile_20260816_71ed2ea`, 4.999 MiB
over 144 storages, 50 repeats: build 19.93 ms (IQR 4.99), split 0.39, join
16.61, restore 17.64 — **total median 54.57 ms**. Against the F10 per-boundary
RTT overhead of ~84 ms, transport dominates. Six full-copy sites:
`continuation_bundle.py:296,373,647,648` and `registered_transition.py:125,131`.
DIAGNOSTIC only; not a performance claim.

## 10.9 The redundant bytes — classified, nothing deleted

**Correction: four copies, not three as the review stated. 2.30 GiB, not 2.2.**

| Size | Path | Class | Action |
|---|---|---|---|
| 534.0 MiB ×4 | `…_c9c1d86`, `…_d721f7f`, `…_e9401e8/raw`, `…_e37801e/raw` `/wikipedia.csv` | redundant sealed copy of an original upstream asset | replace with the acquisition receipt already in the record |
| 108.1 MiB ×2 | `…_e9401e8`, `…_e37801e` `/processed/data.pt` | generated cache, derivable from the CSV | regenerate; not an irreplaceable raw result |

All four CSVs hash to `a6b73e09c0d1e5b9…`, identical to the upstream acquisition
receipt, so each is deterministically reacquirable from
`http://snap.stanford.edu/jodie/wikipedia.csv` + that hash + byte count. **No
irreplaceable raw result is among them** — the raw results are the per-workload
JSON receipts and logs (≤ 72 KiB per artifact). Git deduplicates the identical
blobs, so repository objects are ~49 MiB; the cost is in the working tree.
Nothing is deleted during the active session, and licensing metadata should be
added with the receipt when the replacement is made.

## 10.10 Earliest unresolved dependency and next action

Phase A is complete (9 PASS) and the continuation API is frozen at v1, so §19's
Phase B entry conditions are formally met. **They are nonetheless not the right
next step.** The transport before-profile shows serialization dominating the
candidate's boundary cost, and a Ray baseline built now would compare against a
transport we already know to be uncompetitive.

Next action: the **preregistered, bounded, generic transport kill experiment**,
frozen before execution, targeting the six full-copy sites rather than any
Emformer-specific fast path, with an explicit stop rule. Ray, COW, Fabric
placement and distributed work stay gated.

Before that, one project-wide invariant is owed: an **identity-coverage record**
for every identifier — model, transition, request, continuation, experiment arm,
artifact — each with a planted semantic-collision test. All four historical
defects were instances of reviewing identifiers for uniqueness and stability but
never for semantic completeness. The structural reducer cannot substitute for
this; it validates artifact completeness and provenance, which is layer 1 of
three, and it has never caught a semantic defect.
