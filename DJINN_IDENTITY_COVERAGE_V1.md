# Djinn identity-coverage record v1

Status: **project-wide invariant**, 2026-08-16.
Executable half: `tests/test_identity_coverage.py` (36 pass, 2 `xfail(strict)`).

## Why this exists

Four defects in this project were one design defect:

| # | Identifier | It was | It was not | Consequence |
|---|---|---|---|---|
| 1 | model fingerprint | unique, stable | covering weight content | served one tenant another's weights |
| 2 | transition digest | unique, stable | derived from deployed content | ran a different function than the caller registered |
| 3 | receipt key | unique, stable | covering the request | returned an outcome for a request that never executed |
| 4 | arm independence | checked | checked below the top level | compared objects with themselves |

Every one was reviewed. Every one was unique and stable. Every one still
addressed two different things. The missing question was never asked:

> **Does the preimage of this identity cover every fact whose difference must
> change it?**

Uniqueness and stability are properties of the *function*. Semantic completeness
is a property of the *preimage*. Reviewing only the first is what let the same
defect recur four times, twice inside the fix for the previous instance.

## The invariant

For every identifier in the system there must be:

1. a declared **must-bind** preimage — the exhaustive list of facts whose
   difference must change the identity;
2. a declared **collision oracle** — the concrete construction of two things
   that must differ; and
3. a **planted collision test** that performs that construction and asserts the
   identity separates them, plus a stability test asserting identical content
   still collides deliberately (an identity that separates everything is as
   useless as one that separates nothing).

A gap is recorded as `xfail(strict=True)`, never omitted. Closing a gap then
*fails the suite*, forcing this record to be updated in the same commit.

**A structural reducer cannot substitute for any of this.** All four defects
produced well-formed, internally consistent, fully provenanced artifacts. The
reducer validates artifact completeness and provenance — layer 1 of three. Layer
2 is semantic oracles with planted defects; layer 3 is adversarial review. Every
defect this project has found came from layers 2 and 3.

## The record

| # | Identifier | Must bind | Collision oracle | Status |
|---|---|---|---|---|
| 1 | **Model** | exact weights, config, code/adapters affecting execution | same name and revision, one differing weight | **covered** — content digest separates; identical content still shares. Depth in `test_asplos_m0_text_segment_aliasing.py` |
| 2 | **Transition** | exact deployed behaviour and measured dependencies | same declaration, changed global or function | **covered with one gap** — code object, module file bytes, qualname, declared dependencies (RECORD contents) and declared binds all separate; `source=` permanently absent. **Gap: undeclared mutable module globals** |
| 3 | **Request** | transition, inputs, states, expected versions, schema, generation | same operation ID, different input | **covered** — all nine preimage fields mutated independently, plus tensor bytes, dtype and shape; identical requests still replay |
| 4 | **Continuation** | manifest, payload, session, version, storage topology, metadata | mutate each component independently | **covered** — including the subtle two: identical values differing only in *storage topology*, and identical values differing only in *stride* |
| 5 | **Experiment arm** | the entire independent mutable object graph | nested shared-state mutation | **covered** — sharing at depth three, shared dict, shared tensor inside a list; genuinely independent graphs still accepted |
| 6 | **Artifact** | code, environment, inputs, protocol, outputs, reducer | replace or omit one receipt | **covered with one gap** — omission, replacement, addition and a two-file content swap all detected. **Gap: the reducer and protocol commits are prose, never verified** |

## The two open gaps

### Row 2 — undeclared mutable module globals

The transition digest covers the marshalled code object and the defining module
file's bytes. Neither changes when a module global is rebound at runtime, so a
transition reading such a global has stable identity and unstable behaviour.

*Mitigation available today:* declare it in `binds`, which folds it into the
identity. The Emformer gate does exactly this for its decoder. This is the
caller's obligation and the registry cannot detect the omission.

*Test:* `test_transition_identity_binds_undeclared_mutable_globals`,
`xfail(strict=True)`.

*Options if closed:* bind the function's `__globals__` subset reachable from its
`co_names`; or refuse a transition whose code references a module global not
listed in `binds`. The second is fail-closed and cheap to check statically.

### Row 4 — CLOSED by DDR-2 (2026-08-17)

Found by G3's second seam, which was written to be able to fail against Djinn and
did. A continuation records `session_id`, `continuation_id`, `version`, its
storage topology and its metadata. It does **not** record which transition
produced it, so state produced under a transition bound to model M1 can be
executed under a transition bound to M2 — **with differing transition digests** —
and nothing refuses.

*Why this is not simply a bug:* a session may legitimately run more than one
transition over one continuation — training and evaluation, or a corrected
implementation after a fix. Binding a continuation to a single producing
transition would forbid that. What is not defensible is the present state, in
which the pairing is neither recorded nor checkable by a caller who wants it.

**Closed by DDR-2**, taking *both* recorded options: the producing transition
digest is stamped into the continuation and exposed on restore, **and** a request
may carry an optional `expected_producer` that is checked when present. Absent,
multi-transition sessions stay legal — a session may train and evaluate over one
continuation, and the contract has no business calling the second transition
illegitimate.

Provenance is therefore **recorded and checkable, not enforced**. A caller that
never asks gains visibility it did not have, not safety it did not have.

*Tests:* `tests/test_producer_provenance.py`, ten falsifiers, including the two
that keep the design honest — a seeded continuation has no producer and stays
valid, and `expected_producer` against a continuation with no recorded producer
is **refused** rather than silently unchecked. Schema bumped v2 → v3.

### Row 6 — the artifact does not bind its own reducer

`MANIFEST.sha256` binds every file's bytes, so tampering after sealing is
caught. But `git_revisions.txt` records the protocol and reducer commits as
*prose inside a sealed file*: the seal proves the string was not edited, not
that the named reducer produced the summary. An artifact reduced by a different
reducer version cannot be detected from the seal alone.

*Test:* `test_artifact_identity_binds_the_reducer_that_produced_it`,
`xfail(strict=True)`.

*Options if closed:* have the reducer write its own file digest into
`summary.json` and verify it on read; or fold the reducer and protocol digests
into a top-level artifact identity that the reducer recomputes.

## Applying this to new identifiers

Before adding any identifier — a placement key, a Ray actor generation, a KV
session coordinate, a cache key — add a row here first, with its must-bind list
and collision oracle, and write the planted test before the implementation. On
current evidence the cost of skipping that step is roughly one silent
correctness defect per identifier.

Two identifiers are already foreseeable and **not yet covered**:

- **Worker/actor generation identity** — must bind the process incarnation, not
  the actor name or handle. Collision oracle: restart an actor, keep the name,
  and confirm the old generation cannot publish. Required before any Ray work.

  > **AMENDMENT 2, 2026-08-17, after a threat-model audit.** This row has now been
  > stated wrongly twice, in opposite directions, and both statements are withdrawn.
  > It said the mechanism *"[does] not exist"* (false), and then that generation
  > identity must encode OS process facts (an unjustified demand). The audit below
  > freezes a threat model first and then reads the code against it.
  >
  > **The property, and it is the standard one.** *Once generation `g+1` becomes
  > authoritative, no publication carrying `g` may commit.* This is about
  > **authoritative allocation plus transactional validation**. A centrally allocated
  > monotonic token satisfies it. PID or boot-id derivation becomes necessary only
  > against a **Byzantine** worker forging a token it was never issued, and no G4 row
  > claimed Byzantine resistance — row 17 reads *"a stale worker/actor incarnation
  > cannot publish"*, which is accidental staleness.
  >
  > | threat-model question | answer |
  > |---|---|
  > | who may issue a generation token? | Djinn: the `SessionManager` that owns the lease, monotonically under its lock. Arm R: the SQLite metadata service, monotonically. |
  > | can a stale incarnation obtain the current token? | not without becoming the newest: allocation advances the fence. It can *re-assert* the current value, which does not create a second authority. |
  > | can two incarnations hold the same accepted authority? | no, under monotone allocation in either arm. |
  > | is every publication validated transactionally? | Djinn: yes where a guard is supplied — `publication_guard` is held **across** the publication point inside `compare_and_swap_many`. Arm R: yes — the epoch check precedes the CAS and the receipt insert inside one `BEGIN IMMEDIATE`. |
  > | restart behaviour | Arm R survives metadata-service restart (WAL-durable `workers.epoch`). Djinn's authority is a process-local dict and has **no memory across manager loss**; a fresh manager starts at `epoch=None` and accepts a lower token. Characterised in `tests/test_registered_transition_fencing.py`; whether it is exploitable depends on who issues tokens after a restart, which is untested. |
  > | must identity encode OS process facts? | **no**, under this threat model. An authoritative logical-incarnation token suffices. |
  > | who is the attacker? | accidental staleness. Byzantine workers are out of scope and were never claimed. |
  >
  > **What is therefore true of each implementation:**
  >
  > 1. **Djinn's mechanism exists and satisfies the property where it is wired.**
  >    `SessionManager.accept_epoch` advances monotonically and rejects stale tokens;
  >    `publication_guard` refuses a mismatched epoch at the publication point; the
  >    fence is deliberately **preserved across ABA-safe session-identifier reuse**
  >    (`create_session` carries `previous_epoch` forward). `djinn/server/server.py`
  >    calls `accept_epoch` for every epoch-bearing request and supplies
  >    `publication_guard` at **two** publication points.
  > 2. **The registered-transition path — the path the frozen ABI is about — has no
  >    fenced caller anywhere in the tree.** `execute_registered_transition` accepts
  >    `publication_guard` and defaults it to `None`, and `compare_and_swap_many`
  >    falls through to `nullcontext()`. Every non-test caller omits it: the F10, F11
  >    and F13 gates, the transport endpoint, the G3 seam, the blocker probe, and G4's
  >    Arm D. **G4's Arm D was representative of every existing caller of that path,
  >    not misconfigured** — which is worse for Djinn than a setup artifact, not
  >    better. `tests/test_registered_transition_fencing.py` proves the property holds
  >    when a guard *is* supplied and that the same stale publication commits when it
  >    is not, and pins the wiring gap so it cannot change silently.
  > 3. **Arm R binds the logical actor incarnation and satisfies the property.** The
  >    earlier claim that it "leaves the identity-binding half open" is **withdrawn**:
  >    it demanded PID derivation without a threat-model reason. Arm R's epoch is
  >    centrally allocated, monotone, and validated inside the publishing transaction,
  >    which is the ordinary fencing-token construction.
  >
  > **So what remains uncovered in this row?** Not fencing under accidental staleness,
  > which both arms provide given wiring. What remains uncovered is: (a) a **fail-open
  > default** on a load-bearing safety property in the ABI path, with no caller opting
  > in; (b) **behaviour across independent authorities and process restarts, which is
  > unproved**; and (c) **Byzantine token forgery, which is out of scope and should be
  > declared out of scope rather than left ambiguous.** The row stays open for (a) and
  > (b).
  >
  > **Not tested:** whether the wire server's fencing is correct end to end. G4 never
  > exercised `djinn/server/server.py` or the session-lease path.
  >
  > *Options if closed:* make `publication_guard` mandatory on any path that
  > publishes state, so the default is fail-closed; and give the epoch authority a
  > durable record if cross-restart fencing is required, having first decided whether
  > it is.

- **Cross-namespace equality** — an inference-engine session coordinate is not a
  Djinn continuation id. Collision oracle: equal in one namespace, different in
  the other. Required before any vLLM/SGLang integration.

Both are named in the integration decision memo (§7.2, §8.1). Neither has an
implementation, so neither has a row above; adding the mechanism means adding
the row and the planted test in the same change.
