# Evaluating the thesis: transactional tensor continuations

Date: 2026-08-17. Sources, in the precedence order they establish themselves:
`DJINN_INFRASTRUCTURE_INTEGRATION_DECISION_20260816.md` (most recent),
`DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md`,
`DJINN_DESIGN_AND_RESEARCH_PLAN.md`, `ASPLOS_C1_BOUNDARY_ARGUMENT.md`,
`DIRECTION_MEMO.md` (v3, 2026-08-07 — **superseded** on strategic confidence).

> **READ §0d FIRST.** On 2026-08-17 the Ray-actor substitution test this memo names
> as its own defeater (G4) was built and run. Two levels must be kept apart, and
> `docs/CLAIM_LEDGER.json` enforces the distinction mechanically:
>
> - **H-TC1's marginal-code threshold failed numerically on both tested workloads**
>   — 26 against 41 and 12 against 33 workload-specific trusted SLOC, where the
>   hypothesis required Djinn to need *half* the baseline's;
> - **G4's overall confirmatory verdict is `indeterminate`**, because its own frozen
>   rule conditions any verdict on equal load-bearing coverage and on a planted
>   defect per load-bearing row, and neither precondition was met.
>
> Coverage was **unequal in both directions** — rows 5 and 12 favour Djinn, row 17
> favours the baseline — so neither arm covered more overall. Sections 1 through 6
> are retained as written, because the record of what was believed before the
> experiment is part of the result. Where a section is now wrong, §0d says so.

## 0a. Corrections from external review (2026-08-17, same day)

An external senior review checked this memo against the tree and found five
defects. All five verified; all accepted.

1. **"No history recorder, no reference model" is false.** `djinn/core/history.py`
   exists (2026-08-16) with an append-only recorder *and* an executable
   `ReferenceModel` carrying an explicit `COVERAGE` declaration. §4's list was
   wrong. What is genuinely absent is the *scientific* apparatus: a formal
   specification independent of implementation code, a refinement map, a
   linearizability search over concurrent histories, and model-checked crash
   schedules. Corrected in the table and in §4.
2. **H-TC1's minimum is NOT met.** F13's own verdict line reads *"executable;
   **refused as shipped** for `rng_not_carried`"* — B1 passes only with RNG
   restored **outside** the continuation, and B2 (continuation alone) diverges at
   boundary 0. I read B1 as the headline and skipped my own memo's verdict. The
   defensible count is **two workloads admitted, plus one conditional
   executability demonstration whose required state is outside the frozen
   contract.** The effort and adapter-code thresholds remain unmeasured, so the
   hypothesis is **partially supported**, not met.
2b. **DQN is ineligible, not conditional — a sharper form of the correction
   above.** The frozen contract's §4.2 already says *"RNG is not carried ... no
   sampling transition can be admitted."* That is categorical. DQN samples, so it
   was **never a candidate for H-TC1's count**, and B2's divergence at boundary 0
   is the declared limit operating correctly rather than a partial success. The
   contract stated the limit and the results memo stated the outcome, but nothing
   connected them — which is how an ineligible result got counted. The
   cross-reference is now recorded in the freeze document's §4.2.
3. **"Moved" is unearned.** No cross-worker migration or worker-loss durability
   exists. Correct verb: *paused and restored through the same local continuation
   machinery.* Reserve "moved" for a real worker-to-worker test.
4. **The freeze record had drifted two schema bumps.**
   `DJINN_CONTINUATION_API_FROZEN_V1.md` declared `djinn.continuation/v1` while
   the implementation was at `v3`. Drift began at `90fc0c5` (v1→v2); **I
   compounded it at `226ec93`** by bumping v2→v3 and updating only the enforcing
   test, which DDR-2 §5 explicitly required me not to do. Amended in place with a
   recorded amendment, and closed by
   `tests/test_frozen_record_matches_implementation.py`, which parses the version
   table and compares it to the imported values (planted-drift check included).
   The contract was never wrong — only the document a reviewer reads.
5. **I never read `osdi_review.txt`.** The OSDI'26 submission scored **three
   Accepts and one Weak Reject**. My characterisation of it as a broad claim on
   weak evidence was about the *evidence as presented in `docs/0_OVERVIEW.md`*
   and stands on that narrow point, but omitting the scores was a material
   omission. The reviewers also predicted nearly every failure later uncovered —
   SRG classification lacking a correctness argument, density claimed without a
   matching experiment, vLLM's batching model not properly compared, gains
   conflated with caching. That *strengthens* the "what changed" narrative rather
   than weakening it, and it means the architectural vision resonated with experts
   even where the numbers did not hold.

Two points where I hold ground, narrowed:

- **The `T_min` result's state-independence is real; its numeric value is not
  universal.** That `S` and `N` cancel between the capacity and traffic
  constraints is a structural property of the two-constraint model. The **9–12 s**
  figure is specific to `f=0.25`, `u=0.5`, `B=5.27 GB/s`, `M=44.5 GiB`, full
  synchronous park-and-restore. `DJINN_PARKING_VALUE_SCREEN.md` §8 already labels
  it "a screen, not a threshold"; my prose summary overreached and is corrected to
  *"approximately 9–12 s under current A40 assumptions."* Incremental, selective,
  shared, or asynchronous restore all move it.
- **"Every stateful ML service hand-rolls pause/resume and is silently wrong"
  was rhetoric, and is withdrawn.** The defensible claim is the one G1/G2 actually
  support: *common checkpoint and actor compositions provide different, incomplete
  guarantees for selective tensor state, alias topology, provenance, and
  request-level transactional replay, and some plausible restoration patterns
  silently preserve values while changing future behaviour.*

The review's framing is adopted: **a nested thesis.** The long-term vision remains
framework-level semantic management of stateful ML workloads; the currently
defensible foundation is a transactional tensor-continuation ABI; scheduling,
parking, density and cluster management re-enter only where measurement justifies
them. That is correction, not abandonment.

## 0c. Second external review — four scope decisions taken

### The falsifiable thesis, restated

The "nested thesis" wording was criticised as unfalsifiable, correctly. Separating
the two:

> **Paper thesis (falsifiable).** For a prospectively defined class of stateful
> PyTorch applications, Djinn provides portable, alias-preserving, versioned and
> retry-safe state transitions with materially less workload-specific trusted code
> than an equivalently correct Ray actor composition, at acceptable overhead.

**Its measured clause FAILED on the tested class, 2026-08-17, by G4.** 41 vs 26 SLOC
and 33 vs 12, both inside the frozen *marginal-code* defeat condition. Coverage was
**unequal in both directions** — row 5 and row 12 favour Djinn, row 17 favours the
baseline — so neither arm covered more overall, and G4's **overall** verdict is
`indeterminate`. See §0d and §0e. Kept here verbatim because a failed thesis is a
result, not a mistake to be edited out.

> **Research vision (not a fallback).** Framework-level semantic management of
> stateful ML workloads.

**The vision may not rescue the paper if the thesis fails.** A research agenda need
not die to one experiment; a paper contribution must. The decision rule is frozen in
`experiments/djinn_g4_ray_substitution_accounting_v2.md` §8, including what is
claimed if the baseline wins. **The baseline won; see §0d.**

### RNG is now a contract decision, not a workload detail

The review's transition signature is
`T(program_digest, state_version, input, RNG_state)`. The implemented ABI **does not
carry RNG** and refuses it (`DJINN_CONTINUATION_API_FROZEN_V1.md` §4.2). Leaving RNG
in the formal specification and outside the implementation is
**specification-to-implementation incompleteness**, not a workload inconvenience.

**Decision taken now: narrow the hypothesis.** H-TC1's application class is
restricted to transitions that do not consume randomness, and that restriction is
stated in the hypothesis rather than discovered per workload. Carrying RNG
first-class — CPU plus per-device CUDA generators, still refusing undeclared
randomness — is a **schema bump and a real design change**, and is filed as a
proposal rather than done here, because it would widen a frozen contract in the same
session that narrowed a claim. **Recommendation: do it, after G4.** If the Ray
baseline wins, the contract's width stops mattering; if it loses, RNG is the single
change that most widens the admitted class.

### The conditional theorem, stated as conditional

RTT executes arbitrary Python. It binds *which code was authorised to run*, not that
code's semantic closure. The honest form:

> Given a transition whose consequential state, inputs, RNG, dependencies and
> external effects are **completely declared**, Djinn preserves the represented
> state and transactionally publishes its result according to the continuation
> protocol.

Every "byte-identical" result in this project is a result about experiments that
satisfy that premise. **Exactly-once is likewise scoped:** Djinn provides
exactly-once *publication and replay within its state protocol*. It does **not**
provide exactly-once arbitrary Python or exactly-once external side effects, and the
unqualified phrase should not appear again.

### "Non-KV state" replaced by a positive definition

Defining the territory as "what Ray and vLLM do not own" describes an integration
seam, not a user population. Adopted instead:

> **Long-lived stateful ML applications with explicit quiescent boundaries,
> consequential mutable tensor state beyond model weights and KV cache, and
> requirements for pause/resume, retry, relocation, or provenance.**

Candidate communities: online and continual training services; streaming perception
and ASR; RL and simulator-coupled agents; personalisation and online adaptation;
iterative scientific ML; multimodal agents carrying learned state across external
waits. **"Non-KV" is a boundary condition, not the paper title and not the user
description.** Prevalence and common structure across this class remain uncensused.

### Two corrections to §0a and §2 of this memo

- **"The artifacts were never wrong" was itself an overreach** — the same error
  class this memo catalogues. The repository contains a compromised Phase B harness,
  superseded artifacts, paths marked invalid or in-progress, adapters that destroyed
  the state they carried, and protocols that did not answer the question later asked
  of them. The narrower true statement: in the four cases at issue the record was
  faithful and the *inference* was not.
- **The prose gate was ranked above the Ray experiment. That was wrong.** Install
  the minimal claim gate, then run G4. More documentation without the baseline
  repeats the imbalance the project already has.

### Sequence

1. Repair the canonical plan and the document index — **done**
   (`docs/DOCUMENT_INDEX.json`, design plan §0).
2. Freeze the comparative accounting protocol — **done** (G4).
3. **Implement and run G4.** It is allowed to kill the paper thesis — **done, and
   it did.** See §0d and `DJINN_G4_RAY_SUBSTITUTION_RESULTS.md`.
4. Then decide RNG, and only then revisit transport or parking. **Superseded by
   §0d:** widening a contract whose comparative advantage is refuted is not the next
   move, so RNG is deferred behind the scope decision in §0d.

## 0d. G4 has been run. Its marginal-code condition failed on both workloads.

Result record: `DJINN_G4_RAY_SUBSTITUTION_RESULTS.md`. Protocol
`experiments/djinn_g4_ray_substitution_accounting_v2.md`, frozen and committed
before any line of the baseline existed. Artifact
`artifacts/asplos/g4_ray_substitution_v3_20260817_4c71563`.

The §5.1 defeater was built: a real Ray actor across a real process boundary, with
a SQLite/WAL transactional metadata service providing versions, compare-and-swap,
worker epochs, content-derived request receipts and producer provenance, and
`torch.save`/`torch.load(weights_only=True)` for state. It was run against the same
workloads, the same boundaries, the same inputs and the same six-axis oracle as
Djinn.

**Marginal workload-specific trusted SLOC, the frozen §8.1 decision variable:**

| workload | Djinn | Ray | ratio | outcome |
|---|---:|---:|---:|---|
| `rnn_word_lm` | 41 | **26** | 0.63 | **defeated** |
| `emformer_online_asr` | 33 | **12** | 0.36 | **defeated** |

**This is the subcondition, not the overall verdict.** §8.1 conditions any verdict
on equal coverage of every load-bearing row and §9.7 makes any row without a planted
defect `unverified`; coverage was unequal on rows 5, 12 and 17, and fourteen Arm D
rows plus one Arm R row were unverified. **G4's overall verdict is therefore
`indeterminate` and no overall verdict is reported.** The scientific reading is
unchanged by that: strong evidence against the thesis, no positive support for
defending it, and every measured quantity pointing the same way.

The baseline needs **less** workload-specific trusted code, not more. Two mechanisms
explain it, both structural rather than incidental:

1. **`torch.save` preserves the alias partition, strides and storage offsets
   exactly, in one call** — including Emformer's 126-group graph whose unique-storage
   count varies boundary to boundary, the case that motivated Djinn's manifest. D1
   is therefore not a differential against this baseline. Its honest scope is
   "APIs that restore into caller-provided objects", which excludes the baseline
   that matters.
2. **A Ray actor holds live state; Djinn's contract round-trips it every boundary.**
   That is the whole of the 34-vs-16-line difference in the word-LM step.

**And G4 found something narrower about Djinn than first reported.** Djinn *does*
implement an epoch fence — `SessionManager.accept_epoch`,
`SessionManager.publication_guard`, and reference-model rules
`stale-epoch-never-publishes` / `epoch-monotonicity` /
`epoch-rejection-is-justified`. What G4 measured is that **the tested
registered-transition configuration did not engage it**: the Arm D worker built
`PersistentStateStore(device=...)` with no session manager and published with
`publication_guard=None`, so a second incarnation was seeded from the first's
published continuation and the first then published successfully.

Three findings survive at that scope, and none of them is "the mechanism is absent":

1. **Publication is fail-open by default** — `session_manager=None`,
   `publication_guard=None`, and `compare_and_swap_many` falling through to
   `nullcontext()`. Neither the frozen ABI record nor `registered_transition.py`
   tells a caller to fence.
2. **Both arms satisfy the fencing property; see §0e, which corrects this item.**
   The token is centrally allocated and monotone in each arm and validated inside the
   publishing transaction, which is the ordinary fencing-token construction. An
   earlier version of this item demanded that generation identity encode OS process
   facts; that demand had no threat-model basis and is withdrawn in §0e.
3. **`DJINN_IDENTITY_COVERAGE_V1.md` is imprecise here** — it lists generation
   identity among mechanisms that *"do not exist"*, when what does not exist is an
   epoch whose preimage covers the incarnation.

**Not tested:** the wire server and the session-lease path. Nothing here is a claim
about whether a production deployment fences correctly.

### What this changes in this memo

- **§0c's paper thesis fails on its measured clause.** "Materially less
  workload-specific trusted code than an equivalently correct Ray actor
  composition" was the falsifiable part; it failed numerically on both tested
  workloads, in the direction opposite to the hypothesis. **H-TC1 overall remains
  formally indeterminate** where its deciding experiment's frozen preconditions were
  unmet — which is a statement about what G4 may conclude, not a reprieve for the
  claim.
- **§0c's sequence item 3 is done.** The experiment was allowed to end the thesis
  and its measured condition did.
- **The ABI thesis has insufficient positive evidence and must not receive further
  thesis-defending experiments.** RNG carriage, parking, copy-on-write, transport
  optimisation and distributed placement **may not be invoked to rescue it**; each is
  a separate question with a separate baseline, screened in
  `experiments/djinn_post_g4_direction_screen_v1.md`.
- **The implementation is not deleted.** `experiments/g4/`, the continuation contract
  and the adversarial harness are retained as a research artifact and reference
  implementation, and the harness is the main asset if the negative-result study in
  that screen goes ahead.
- **§4's weakness 3 is closed.** The substitution test has been run.
- **§5's item 1 is done and its outcome inverts items 2–5**: building H-TC2's proof
  apparatus for an abstraction whose comparative advantage is refuted would be
  proving the correctness of a layer that has no measured reason to exist. H-TC2's
  *mechanisms* remain correct and are now independently corroborated — the baseline
  had to reproduce every one of them to reach parity — but their correctness was
  never the contested question.
- **§2's H-TC1 row moves from "unmeasured" to "measured and failed"** on the
  adapter-code threshold. The engineer-day threshold stays `indeterminate`, declared
  so in advance because both Djinn adapters pre-existed.
- **§6's one-paragraph claim is withdrawn in its comparative form.** Everything it
  says Djinn *enables* is true and was demonstrated again here — pause, byte-identical
  restore, retry without duplicate effect, provenance, through one contract. What is
  false is the clause that matters for a paper: that this is materially cheaper than
  what a competent engineer builds on Ray in an afternoon.

### What survives, at its own scope

- **Bounded pre-parse decoding of state that *shares storage*** — narrower than it
  looked this morning. `safetensors` already bounds before parsing
  (`MAX_HEADER_SIZE = 100_000_000`, offsets bounds-checked before access, externally
  audited by Trail of Bits in 2023) and **refuses shared storage by design**;
  `torch.load` accepts shared storage and bounds nothing meaningfully
  (`strlen > sys.maxsize`, then `read(strlen)`). Djinn does both. That intersection
  is one property wide, is a **library** property rather than a systems one, and is
  screened — with kill criteria that currently look unsurvivable — in
  `experiments/djinn_post_g4_direction_screen_v1.md` §A. It lives in 1430 lines of
  new project-maintained framework code, against an audited third-party
  implementation whose cost is externally maintained rather than absent.
- **The identity-coverage discipline.** Declare each identifier's must-bind
  preimage, write the collision oracle, plant the test before the implementation.
  It found four defects in this project and two more in G4's own plant mechanism.
  A **methods** contribution.
- **The measured prior-art map** from G1/G2/G3, at the narrowed scope above.

### What does not survive as an ABI-level differential

Alias-topology fidelity; complete request identity; producer provenance; receipts
with ack-loss replay and duplicate suppression; and the central "materially less
trusted code" claim. **Each is reproducible by a competent composition at low
marginal cost** — the first for free via a single-call serialiser, the rest in
roughly twenty lines of shared baseline code. That is the measured finding, and it is
the one that matters.

### The honest next step — both candidates have now been screened

Not another experiment defending the ABI claim. Both successors named earlier have
been screened against primary sources, with prospective kill criteria, in
`experiments/djinn_post_g4_direction_screen_v1.md`:

- **(a) bounded decoding of untrusted tensor state — screened, does not merit
  research work.** `safetensors` already implements bounded pre-parse validation and
  has been externally audited; it refuses shared storage *by design*, with documented
  reasons. `torch.load(weights_only=True)` carries sharing and bounds nothing. Djinn
  occupies the one-property-wide intersection, and the strongest baseline for it is
  safetensors plus a small alias-table sidecar rather than `torch.load`. Worse, the
  only setting that needs aliased state to cross a trust boundary is an architecture
  like Djinn's own, so the motivation is circular. Five kill criteria are recorded;
  three look unsurvivable today.
- **(b) a negative-result / experience study — merits further work, conditionally.**
  The condition is a **second implementer who did not design either arm**. G4's
  n = 2, its single implementer with high prior familiarity, and the fact that the
  baseline's author benefits from its result are confounds no rewriting can remove.
  With an independent implementer this becomes a rigorous study with a defined
  population, a sealed stratified selection rule and a minimum scope of ≥8 workloads
  across ≥4 strata; without one, the defensible output is an **experience report**
  with the conflict of interest declared.

The OSDI-derived vision is screened separately in §C of the same document as a set of
five independently testable mechanisms. **None is recommended for a fresh prospective
experiment now** — three face cheap incumbent baselines of exactly the kind that just
won here, placement is untestable on one GPU, and long-wait scheduling is gated by the
parking inequality this project already derived. The one cheap prerequisite worth
doing is the Phase 1 census, whose outcome is genuinely unknown.

What is settled: the current paper thesis is not available, and no further experiment
should be run in order to defend it.

## 0e. Post-G4 reconciliation cycle, 2026-08-17 (later)

Three ambiguities left open by §0d are now closed, and one census has been run. All
three corrections move *against* Djinn's interest or leave it unchanged; none of them
reopens the ABI thesis.

### Row 17 — the fencing question, resolved by a threat model

§0d asserted that *neither* arm's epoch binds the process incarnation. **That is
withdrawn.** It conflated *identity derivation* with *authoritative fencing*. The
property at issue is the standard one — *once generation `g+1` becomes authoritative,
no publication carrying `g` may commit* — and it is satisfied by a centrally allocated
monotonic token. PID or boot-id derivation is required only against a **Byzantine**
worker forging a token, which no G4 row ever claimed.

- **Arm R satisfies the property** and binds the logical actor incarnation.
- **Djinn satisfies it too, where it is wired.** `SessionManager.accept_epoch` is
  monotone and rejects stale tokens; `publication_guard` refuses a mismatched epoch at
  the publication point; the fence is deliberately preserved across ABA-safe session
  identifier reuse. `djinn/server/server.py` calls `accept_epoch` for every
  epoch-bearing request and supplies `publication_guard` at two publication points.
- **The finding, at full strength:** the registered-transition path — the path the
  frozen ABI is about — has **no fenced caller anywhere in the tree**.
  `publication_guard` defaults to `None`, `compare_and_swap_many` falls through to
  `nullcontext()`, and every non-test caller omits it: the F10/F11/F13 gates, the
  transport endpoint, the G3 seam, the blocker probe, and G4's Arm D. **Arm D was
  representative of every existing caller, not misconfigured** — worse for Djinn than
  §0d's phrasing, not better.
- **Still open:** the fail-open default, and behaviour across independent authorities
  and process restarts, which is **unproved**. **Out of scope and now declared so:**
  Byzantine token forgery. **Not tested:** the wire server end to end.

Decided by `tests/test_registered_transition_fencing.py`, which proves the property
holds when a guard is supplied, that the same stale publication commits when it is
not, and pins the wiring gap so it cannot change silently.

### The GPU failure was the environment, not Djinn

The legacy study environment carries transformers 5.15.0 against `pyproject.toml`'s
declared `>=4.40.0,<4.45`. In a **compliant environment** — transformers 4.44.2,
tokenizers 0.19.1, huggingface_hub 0.36.2, torch 2.8.0+cu128 — the M0
activation-patching test **passes** and the GPU suite is 28 passed, 1 skipped, 0
failed. In the legacy environment only the *reference* arm raised; Djinn's own client
reported 0.0 maximum absolute error on every axis. Sealed receipt:
`artifacts/asplos/compliant_env_20260817_87ef5de`. **CVE-2025-32434 affected torch
`< 2.6.0` and was fixed in 2.6.0; it does not affect the 2.8.0 used here.**

### Phase 1 census — insufficient population

Protocol frozen before any candidate was selected
(`experiments/djinn_phase1_census_v1.md`); nine candidates across four strata at
pinned upstream revisions; scored mechanically by `scripts/djinn_phase1_census.py`;
sealed at `artifacts/asplos/phase1_census_20260817_87ef5de`.

> **Decision: insufficient population.**

| kill criterion | outcome |
|---|---|
| K2 a competent live actor suffices | **fires** — 8 of 9 (89%), threshold > 50% |
| K3 state already owned elsewhere | **fires** — 62%, threshold > 50% |
| K7 untrusted aliased exchange is self-created | **fires** — 0 of 9 require it |
| K4 parking screen | **fires** on its frozen alternative clause: the joint distribution the screen needs cannot be obtained from source code. **The inequality itself was never evaluated.** |
| K1 too few candidates | not fired — 9 candidates, 4 strata, minimum was 8 and 4 |
| K5 lifecycle need not real | **not fired** — 38% have a genuine requirement, threshold was < 25%. The need is real in a minority, and the incumbents already meet it |
| K6 declarations comparable | **indeterminate** — no census candidate has a Djinn adapter and the protocol forbids writing one |
| K8 no owner | **indeterminate** — a source-code census cannot name a deployment owner |

The sharpest single finding: **HuggingFace Accelerate 1.14.0 already persists a
superset of Djinn's frozen contract** — models, optimizers, schedulers, GradScaler,
dataloader sampler position, step count, and *all* RNG generators (`random`, NumPy,
torch CPU, `torch.cuda.get_rng_state_all`). RNG is the axis Djinn's contract refuses
categorically and that §0c filed as future work.

Two strata — multimodal/tool-using agents with learned non-token state, and recurrent
world-model/robotics — have **no canonical reference implementation in any admitted
corpus**.

### Bounded decoding — parked

> Bounded alias-preserving decoding is low priority and presently lacks a demonstrated
> novelty and user-demand case. No implementation is authorized unless the census
> identifies a real population needing aliased state across an untrusted boundary.

The census answered that question negatively (K7), so it stays parked.

### Negative study — feasibility undetermined

Whether a genuinely independent second implementer is available **cannot be determined
from this repository and was not inferred**. Absent a named implementer who designed
neither arm, the achievable output is an **experience report** with declared conflicts,
not a controlled negative-results study.

### The exact next decision

Not mine to take: it is an integration-review decision, and the repository now carries
a newer direction than this memo does. `DJINN_DESIGN_AND_RESEARCH_PLAN.md` §0.3/§0.4
and `DJINN_INFRASTRUCTURE_INTEGRATION_DECISION_20260816.md` have been amended by the
project owner to retain declared-subset PyTorch GPU disaggregation as the north star
with a **guard-qualified semantic-resource-control** prospective mechanism. **This
memo does not evaluate that mechanism and must not be read as evidence for or against
it.** What this cycle establishes is only that the continuation-ABI thesis and the two
successor directions screened after it are closed or parked, and that the census found
no population to justify reopening them.

## 0. Correcting yesterday's recommendation

`DJINN_STORYLINE_RECONCILIATION_20260817.md` recommended returning to the
KV/density hero framing and unshelving transport work to serve it. **That is
wrong**, for a reason the project had already written down:

- The 2026-08-13 review **explicitly retires** that framing. H1 (expressiveness)
  and H3 (economics) are recorded as **unmet** against the plan's own frozen
  candidates, and §2.5 states: *"KV-specific agent state is becoming crowded.
  Djinn should not compete as another KV-cache manager."*
- The 2026-08-16 decision makes it **kill criterion #3**: *"Consequential state
  is overwhelmingly KV/encoder cache and vLLM/SGLang reproduces the benefit."*

I read the v3 direction memo and treated it as current. It is dated 2026-08-07
and two later documents supersede it. The reconciliation memo is bannered and
retained.

## 1. The thesis as it actually stands

From the 2026-08-16 executive decision:

> Djinn should be a **substrate-neutral transactional tensor-continuation and
> state-placement layer**. Ray should be the preferred production cluster/process
> substrate. vLLM or SGLang should retain token execution and KV-cache ownership.

> Ray schedules and supervises distributed computation; vLLM/SGLang serves
> language models and manages KV; **Djinn gives the rest of a stateful ML
> application's tensor state a portable, versioned, transactional,
> placement-aware lifecycle.**

The irreducible unit, from the review's §2.4:

```text
T(program_digest, state_version, input, RNG_state)
  -> (new_state_version, output_handles, commit_receipt)
```

with the falsifier stated in the same breath: *"If a frozen actor plus an
ordinary transactional metadata service and `torch.compile` implements this with
comparable code and economics, the abstraction claim fails."*

**This is a coherent, honest, and genuinely well-scoped thesis.** It carves at a
real joint — the state that neither Ray nor vLLM owns — and it names its own
defeater. **That defeater has since been built and the thesis lost to it (§0d).**
The joint is still real; what is refuted is that a dedicated ABI is the cheaper way
to work it. It is materially better than both the density framing and the
correctness framing I proposed earlier.

## 2. Where this session's evidence actually lands

The session was executing this program, not departing from it. Mapping it:

| hypothesis | requirement | status |
|---|---|---|
| **H-TC1** expressiveness | ≥3 applications, ≥2 classes, **≥2 with consequential non-KV state** | **NOT MET — 2 of ≥3** (see §0a.2, §0b) — Emformer and word LM admitted, both non-KV. **DQN is ineligible a priori**, not merely conditional: the frozen contract's §4.2 excludes every sampling transition, and DQN samples actions and replay batches |
| H-TC1 (strong form) | ≥4 **held-out** across 3 nonredundant classes | **not met** — Phase B's holdout was compromised by my re-implementation |
| H-TC1 (thresholds) | ≤1 engineer-day/app, ≥50% less adapter code than strongest alternative, ≥75% completion | **adapter-code threshold MEASURED AND FAILED** by G4: the strongest practical alternative needs 26 and 12 SLOC against Djinn's 41 and 33, so Djinn needs *more*, not 50% less (§0d). Engineer-day threshold **indeterminate**, declared so in advance because both Djinn adapters pre-existed |
| **H-TC2** correctness | refinement of a **frozen formal state machine**; **linearizability checker**; TLA+/PlusCal model, executable reference model, history recorder, refinement map | **partially implemented, not proved** — recorder and executable `ReferenceModel` **exist** (`djinn/core/history.py`); independent formal spec, refinement map, linearizability search and model-checked crash schedules absent |
| **H-TC3** economics | ≥1.25× crash-inclusive SLO goodput, LCB>0, two lineages | **not met**, and now screened against |
| H-TC4 branch/COW | conditional on a natural branch workload | not attempted — correctly |

Two things follow that I had not seen.

**The six-workload gate *is* Phase 1's census.** The review's Phase 1 asks for
8–10 candidates drawn from "streaming video/world models, multimodal audio/video,
iterative scientific ML, recurrent perception, non-token VLA/RL, and streaming
ASR", and instructs: *"Kill the state-economics direction early if no natural
candidate enters the feasible region of Section 6."* The six workloads are that
census, and the parking screen is that instruction. **The kill criterion fired.**
That was the census working, not the project failing.

**H-TC1 is partially supported, and is still the strongest live result.** Two
applications admitted outright — Emformer (streaming ASR) and the word LM
(training with `loss.backward()` and an in-place optimizer) — plus DQN as a
**conditional** demonstration: executable through the registered-transition path,
but refused as shipped because its RNG is outside the contract. All non-KV, all
with byte-identical six-axis oracles across a pause/restore boundary. That is
still
what §2.5 identified as the opening: *"a general, restricted, and transactional
contract for non-KV state spanning heterogeneous tensor programs and application
waits."*

## 3. The economics, properly screened

The review's §6 gives four inequalities. My parking screen used one. Eliminating
`N*S` between the capacity and traffic constraints removes state size entirely:

```text
    T  >=  2*f*M / ( u*B*(1-d) )        ->   T_min ~ 9-12 s
```

Derivation and tables in `DJINN_PARKING_VALUE_SCREEN.md` §8. In words:

> **Parking pays only across waits of roughly ten seconds or more, regardless of
> how large the state is.**

`rnn_word_lm` misses by ~900×; Emformer by ~73×; an agent turn clears by ~2× on
an optimistic `B`. **Large state opens capacity and closes traffic
simultaneously** — which is why the KV/density framing cannot be rescued by
picking a bigger workload, and why kill criteria #5, #6 and #7 (resume budget,
link budget, double-buffering) all sit adjacent to it.

This reframes the census: **look for long boundary intervals, not large state.**
State size sets how much is reclaimed; the boundary interval decides whether
anything can be. It also gives the transport work its first quantified value
case, since `T_min` scales as `1/B` — a real lever, though not one that closes a
73× gap.

## 4. Honest assessment of the thesis

**What is strong.** The boundary is real and defensible: the state that neither
Ray nor vLLM owns is a genuine gap, and "portable, versioned, transactional,
placement-aware lifecycle for non-KV tensor state" is a claim with a crisp
defeater attached. Substrate-neutrality is already tested
(`test_core_substrate_neutrality.py`). The scoping discipline — eleven kill
criteria, named non-claims, evidence labels, prospective freezing — is better
than most published systems work and is itself contribution 4.

**What is weak, in priority order.**

1. **H-TC2 is implemented but not proved.** This is the biggest gap and the one
   most under our control. We have mechanisms — versioning, epochs, receipts,
   exactly-once, provenance, alias preservation, ten enforced rejection classes —
   property tests over them, **and** an append-only history recorder with an
   executable `ReferenceModel` in `djinn/core/history.py` that declares its own
   coverage limits. What is missing is the apparatus that would turn that into a
   proof: **no** formal specification independent of the implementation, **no**
   refinement map, **no** linearizability search over concurrent histories, **no**
   model-checked crash schedules, and no planted-defect evidence that each checker
   can reject a plausible bad implementation. The
   hypothesis explicitly says *"random testing does not prove all possible
   histories"*. Every hostile schedule in review §7 (lost update, fence-as-barrier,
   retry collision, crash cuts, lease expiry) needs to be shown *inexpressible*,
   not merely untriggered.
2. **The economic hypothesis is screened against by our own model.** H-TC3 should
   be explicitly narrowed or parked rather than left standing as an open target.
   The feasible region is waits ≥ ~10 s, which is a real but narrow band.
3. ~~**The strongest-alternative substitution test has not been run.**~~ **CLOSED
   2026-08-17: it was run, and the abstraction claim lost.** A Ray actor plus a
   SQLite/WAL transactional metadata service reached full parity on the guarantee
   matrix — and beyond it on cross-incarnation fencing, which Djinn does not
   implement — with less workload-specific trusted code on both workloads. §0d and
   `DJINN_G4_RAY_SUBSTITUTION_RESULTS.md`.
4. **Integration effort is unmeasured**, and H-TC1's thresholds are integration
   thresholds. Contemporaneous recording was required and did not happen.
5. **The held-out set is compromised** and needs a fresh draw under the sealed
   rule, with real upstream code.

## 5. What I would do next, in order

1. ~~**Run the strongest-alternative substitution (review §5.1).**~~ **DONE
   2026-08-17.** The comparison was frozen before the baseline was built, the
   baseline was built, and the claim was defeated on both workloads. **Items 2–5
   below were written on the assumption that this step would survive; §0d explains
   why they are no longer the right order.**
2. **Build H-TC2's apparatus.** Frozen state machine, executable reference model,
   runtime history recorder, linearizability checker, refinement map — then replay
   review §7's hostile schedules against it. This converts a pile of good property
   tests into the actual hypothesis, and it is the part of the thesis least
   dependent on finding a favourable workload.
3. **Narrow H-TC3 in writing** to the `T >= T_min` band, and stop treating general
   density as reachable.
4. **Redraw the hold-out** under the sealed rule with imported upstream code, and
   record engineering time contemporaneously this time.
5. Leave H-TC4/fork alone, per its own instruction.

## 6. What Djinn claims and enables, in one paragraph

**Withdrawn in its comparative form by §0d.** Everything this paragraph says Djinn
*enables* was demonstrated again in G4 and is true. The clause that fails is the one
a paper needs: that one contract is materially cheaper than what a competent
engineer builds on Ray. Retained as written.

Djinn claims that the tensor state of a stateful ML application — the state that
is not tokens and not KV cache, that lives across application waits, that evolves
by mutation rather than by function application, and that today is hand-managed
inside bespoke actors — deserves a first-class, versioned, transactional
lifecycle with an explicit contract, and that such a contract can be given
without modifying the framework the application is written in. What it enables,
if H-TC1 and H-TC2 hold, is that a streaming recogniser, a training loop, and an
RL agent can each be paused mid-flight, restored byte-identically, retried
without duplicate effect, and audited for provenance — through **one** contract
rather than three bespoke ones — while Ray keeps owning processes and vLLM keeps
owning tokens. **"Restored", not "moved":** every result to date is local
pause/restore through the continuation machinery. Cross-worker migration and
worker-loss durability are unbuilt and unmeasured. That is a narrower claim than "GPU operating system" and a
sturdier one, and it is the claim the evidence is closest to supporting.
