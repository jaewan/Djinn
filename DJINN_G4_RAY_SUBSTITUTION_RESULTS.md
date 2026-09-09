# G4 — the Ray-actor substitution test, and its verdict

Date: 2026-08-17. Protocol: `experiments/djinn_g4_ray_substitution_accounting_v2.md`,
frozen and committed at `4c71563` **before any line of Arm R existed**.
Artifact: `artifacts/asplos/g4_ray_substitution_v3_20260817_4c71563`
(50/50 manifest lines verify; no unlisted files).
Effort log: `experiments/g4/EFFORT_LOG.md`.
Machine-readable claims: `docs/CLAIM_LEDGER.json`, enforced by
`tests/test_claim_ledger_gate.py`.

## 0. CORRECTION RECORD — 2026-08-17, later the same day

<!-- claim-gate: allow g4_overall_defeat_phrasing; this block exists to preserve the
     superseded verdict verbatim, which the correction record requires. -->

This document's first version reported an **overall verdict of "defeated"**. Under
the prospectively frozen rule that verdict was **not available**, and the original
sentence is preserved here verbatim rather than edited out:

> ~~**The ABI abstraction claim is defeated at the frozen scope, on both tested
> workloads.**~~ — *reported first, withdrawn as protocol-invalid.*

<!-- /claim-gate -->

Three defects in that reporting, found by re-auditing the run against §8.1, §8.2
and §9 rather than against intuition:

1. **§8.1 conditions defeat on equal coverage of every load-bearing row, and
   coverage was not equal.** The first version acknowledged the inequality and then
   argued past it, on the grounds that one unequal row favoured the baseline and the
   other could not move `C_D`. **That argument is a post-hoc reinterpretation of the
   decision rule after seeing the counts**, which is precisely what §9.3 exists to
   forbid. §8.2's fourth row is explicit: *any load-bearing row unequal/unverified →
   invalid or indeterminate — no verdict is reported.*
2. **Non-vacuity was not demonstrated for fourteen Arm D rows.** §4.2 requires a
   *planted defect* per row marked load-bearing. During implementation, Arm D's rows
   whose mechanism lives inside Djinn's frozen core were switched to *citations* of
   pre-existing repository tests (`plants.ARM_D_CITED_NON_VACUITY`). That was an
   **undeclared relaxation of a frozen requirement**, and §9.7 assigns the
   consequence: those rows are `unverified`, and §8.1 forces indeterminate.
3. **Row 17 was reported as an absent Djinn mechanism. It is not absent.**
   `djinn/server/session_manager.py` implements `accept_epoch`, `_validate_epoch`
   and `publication_guard`, and `djinn/core/history.py` carries reference-model
   rules `stale-epoch-never-publishes`, `epoch-monotonicity` and
   `epoch-rejection-is-justified`. G4's Arm D constructed
   `PersistentStateStore(device=...)` with **no session manager** and passed
   `publication_guard=None`, so it exercised an unfenced configuration. The
   corrected finding is narrower and is stated in §"Row 17" below.

### The protocol-valid verdict

| level | verdict |
|---|---|
| **`marginal_code_condition`** | **defeated on both workloads.** Validly measured: the AST rule was imported unchanged from `scripts/djinn_adapter_cost_measure.py`, Arm D's spans were frozen at `4c71563` and its numerator sealed at `dc87aa7` before Arm R existed, and Arm R's counted semantics and file paths were frozen in the same commit (only the function *names* changed, to match the implementation). |
| **`overall_G4_confirmatory_verdict`** | **indeterminate.** Forced independently by (a) unequal load-bearing coverage on rows 5, 12 and 17 and (b) fourteen Arm D load-bearing rows `unverified` under §9.7. **No overall verdict is reported.** |
| **`scientific_interpretation`** | **Strong evidence against the ABI abstraction thesis, and no positive support for continuing to defend it.** The hypothesis predicted the baseline would need ≥2× Djinn's workload-specific code; it needed 0.63× and 0.36×. An indeterminate confirmatory verdict is not a reprieve: nothing in this run supports the claim, and the direction of every measured quantity is against it. |

A stricter reader may invoke §9.3 directly — *rules reinterpreted after seeing
counts → the run is development data, not a result* — and treat the whole run as
development data. That reading is not adopted here, for a stated reason: **no
counting rule and no §4 row was changed.** The spans, the AST rule and the
guarantee matrix are as frozen; the reinterpretation was confined to the verdict
paragraph, which is corrected above. Under either reading there is no Djinn win.

## 1. The measured condition

Under §8.1, `C_R <= 1.25 * C_D` is the defeat condition on marginal
workload-specific trusted SLOC:

| workload | `C_D` (Djinn) | `C_R` (Ray) | `C_R / C_D` | code condition |
|---|---:|---:|---:|---|
| `rnn_word_lm` | 41 | **26** | 0.634 | **defeated** |
| `emformer_online_asr` | 33 | **12** | 0.364 | **defeated** |

**The 50%-less-workload-specific-code hypothesis failed numerically on both
workloads**, and failed in the direction opposite to the hypothesis: H-TC1 required
`C_D <= 0.5 * C_R`, and the measurement is `C_D = 1.58 * C_R` and `C_D = 2.75 * C_R`.

Including per-workload declarations, which §3 counts and §3.1's frozen spans
excluded, does not change the code condition: 56 vs 29 and 46 vs 15. The
sensitivity was computed because the counting choice existed, not because it
helped.

**Two workloads do not establish universal substitutability.** §8.2 forbids reading
survival as generality, and the same restraint binds a failure: this is the
substitution test's outcome on one training workload and one streaming-inference
workload, both non-KV and both free of RNG. It is not a demonstration that no
stateful PyTorch application benefits from the contract.

## Why. Two mechanisms, both structural

**1. `torch.save` already preserves the alias partition.** Measured before Arm R
was designed (protocol §0.1) and confirmed on both real workloads here: one
`torch.save` call, decoded with `torch.load(weights_only=True)`, reproduces the
storage partition, strides and storage offsets exactly — including Emformer's
126-group graph whose unique-storage count varies boundary to boundary, the case
that motivated Djinn's manifest representation in the first place. Arm R's
`capture` is 5 SLOC for both workloads. Djinn's equivalent must name the graph
explicitly, so it is 7 SLOC of `_state_tensors` plus roughly nine lines of
`TensorRef`/`params` bookkeeping inside the transition's return.

D1 — alias-topology fidelity — is therefore **not a differential against this
baseline.** G2 measured four serialization systems that lose or refuse topology,
and that measurement stands: `torch.distributed.checkpoint` and `torchsnapshot`
restore *into* caller-allocated structures and cannot carry sharing, and
`safetensors` refuses to save it. But all three are structured selective-capture
APIs. A single-call pickle is not, and a Ray actor has no reason to use anything
else. **The honest scope of D1 is "APIs that restore into caller-provided
objects", which excludes the baseline that matters.**

**2. A Ray actor holds live state; Djinn's contract round-trips it.** Djinn's
registered transition receives its state as carried tensors, so every boundary must
load parameters into a skeleton, and every boundary must rebuild the tensor and
metadata graph for publication. The actor's step does neither: it mutates the model
it already holds. That is the whole of the 34-vs-16 SLOC difference in the word-LM
step, and it is architectural, not a matter of implementation quality.

Arm R still pays a capture per boundary — it must, because the version it publishes
has to be a digest of real bytes — and it still restores on migration, which is
exercised and passes. What it does not pay is a restore per boundary.

## The guarantee matrix, filled in

Both arms were run against the **same** cases through the same interface. Arm R
passed every case it was given on both workloads; Arm D passed every case except
row 17, which its tested configuration does not fence.

**Coverage was unequal in both directions, and neither arm covered more overall.**
Three rows differ: row 17 favours Arm R *as configured here*, row 5 favours Djinn,
and row 12 is **vacuous for Arm R** — its single-row representation has no
multi-state publication to be atomic about, so its pass count is smaller than
Djinn's on that axis by construction rather than by capability. Any summary that
says one arm "covered more guarantees" without naming all three is wrong.

| # | Property | Arm D | Arm R | note |
|---|---|---|---|---|
| 1 | alias/stride/offset partition | pass | pass | identical digests, both workloads |
| 2 | caller isolation | pass | pass | live objects overwritten, published state unmoved |
| 3 | closed decoder type set | pass | pass | Djinn: closed vocabulary. Ray: `weights_only=True` refuses an out-of-allowlist type |
| 4 | content digest verified on read | pass | pass | |
| 5 | resource bounds enforced | pass | pass | **enforcement ordering differs — see below** |
| 6 | non-finite metadata refused | pass | pass | |
| 7 | session/continuation binding | pass | pass | |
| 8 | transition/step identity binds code + binds | pass | pass | |
| 9 | complete request identity | pass | pass | Djinn refuses with `StateTransitionCollision`; Ray refuses via an op-id index |
| 10 | producer provenance, checkable | pass | pass | both refuse `expected_producer` against state with no recorded producer |
| 11 | version check + CAS | pass | pass | |
| 12 | multi-state atomic publication | pass | **n/a** | Djinn publishes two states; Arm R's representation is one row, so the property is vacuous for it, not absent |
| 13–15 | receipts, ack-loss replay, duplicate delivery | pass | pass | |
| 16 | concurrent writers, one wins | pass | pass | |
| 17 | **stale incarnation cannot publish** | **not fenced in the tested configuration** | pass | Djinn's fence exists but was not engaged; see below |
| 18 | crash before publication leaves state unchanged | pass | pass | |
| 19 | CUDA completion before publication | pass | pass | identical mechanism |
| 20 | declared RNG refused | pass | pass | |
| 21 | external effects, process-loss durability | non-claim | non-claim | excluded from both by §2.1 |

### Row 17 — resolved by a threat-model audit, 2026-08-17

<!-- claim-gate: quotes the two withdrawn row-17 phrasings verbatim so the
     correction is auditable; the resolution follows immediately below. -->
Reported wrongly twice, in opposite directions, and both are withdrawn: first as
"Djinn has no cross-incarnation fencing" (false), then as a requirement that
generation identity encode OS process facts (an unjustified demand).
<!-- /claim-gate -->
The audit is in
`DJINN_IDENTITY_COVERAGE_V1.md` and the semantics are decided by
`tests/test_registered_transition_fencing.py`.

**The property, the standard one:** *once generation `g+1` becomes authoritative, no
publication carrying `g` may commit.* It is about authoritative allocation plus
transactional validation. A centrally allocated monotonic token satisfies it. PID
derivation matters only against a **Byzantine** worker forging a token, and row 17
says *"a stale worker/actor incarnation cannot publish"* — accidental staleness. No
row claimed Byzantine resistance.

| | Arm D (Djinn) | Arm R (Ray) |
|---|---|---|
| token issuer | `SessionManager`, monotone under its lock | SQLite metadata service, monotone |
| validated transactionally | yes, where a guard is supplied: `publication_guard` is held **across** the publication point inside `compare_and_swap_many` | yes: epoch check precedes CAS and receipt insert in one `BEGIN IMMEDIATE` |
| survives identifier reuse (ABA) | yes, deliberately — `create_session` carries `previous_epoch` forward | yes, monotone from the stored value |
| survives authority restart | **no** — process-local dict, no durable record | yes — WAL-durable `workers.epoch` |
| wired on the tested path | **no** | yes |

**Arm R binds the logical actor incarnation and satisfies the property.** The earlier
claim that it "leaves the identity-binding half open" is withdrawn.

**Djinn's mechanism also satisfies the property where it is wired**, and
`djinn/server/server.py` wires it: `accept_epoch` for every epoch-bearing request,
and `publication_guard` at two publication points.

**What G4 actually found, stated at full strength:** the registered-transition path —
the path the frozen ABI is about — has **no fenced caller anywhere in the tree**.
`execute_registered_transition` takes `publication_guard` and defaults it to `None`;
`compare_and_swap_many` falls through to `nullcontext()`; and every non-test caller
omits it — the F10, F11 and F13 gates, the transport endpoint, the G3 seam, the
blocker probe, and G4's Arm D. **Arm D was therefore representative of every existing
caller of that path, not a G4 misconfiguration.** That is worse for Djinn than a
setup artifact, and the earlier phrasing "the tested configuration did not engage it"
softened it too far.

Three things remain open on this row, and three are now closed:

- **open:** a fail-open default on a load-bearing safety property, with no caller
  opting in; behaviour across independent authorities and process restarts, which is
  **unproved**; and Byzantine forgery, which should be declared out of scope rather
  than left ambiguous.
- **closed:** the mechanism exists; it satisfies the property when wired; and PID
  derivation is not required.

**Not tested:** the wire server end to end, and the session-lease path. Nothing here
is a claim about whether a production deployment fences correctly.

### Row 5 — the axis on which Djinn is stronger, and its real prior art

Djinn enforces eleven limits **inside its decoder**, before and during parsing:
`check_manifest_bounds` refuses an oversized or over-nested manifest *before*
`json.loads` sees it. Arm R can bound total bytes before decoding and structure only
*after*, because `torch.load` exposes no earlier hook. Both arms refuse the same
malformed probes in the harness; a hostile input designed to exhaust memory *during*
decode would be refused by Djinn and admitted-then-rejected by Arm R.

Confirmed from primary source: `torch/_weights_only_unpickler.py` restricts
*constructible types* via an allowlist and its only length guard is
`strlen > sys.maxsize`, after which it calls `read(strlen)` — allocation follows a
caller-supplied length with no meaningful bound. That is a *resource*-safety
observation about the current implementation, read from source; it is not a reported
vulnerability. On *type* safety the allowlist itself was once bypassable to remote
code execution — **CVE-2025-32434, CVSS 9.3, affected `< 2.6.0`, first patched in
2.6.0.** Both environments used here run torch **2.8.0**, which is **not affected**;
the CVE is cited as evidence that the threat model is real and that PyTorch is
actively hardening this surface, not as a live exposure.

**But `torch.load` is not the strongest prior art for this property, and Arm R was
not obliged to be.** `safetensors` enforces `MAX_HEADER_SIZE = 100_000_000` before
parsing the header, validates the declared header length against the buffer, bounds-
checks every offset range before access, and requires the offsets to cover the
buffer exactly — with named `HeaderTooLarge` / `HeaderTooSmall` /
`InvalidHeaderLength` / `InvalidOffset` / `MetadataIncompleteBuffer` errors — and it
was externally audited by Trail of Bits in 2023. Bounded pre-parse decoding of
tensor state is therefore **implemented, audited and the ecosystem default**, not a
Djinn invention. What safetensors declines is *storage aliasing*, deliberately and
with documented reasons. Djinn's genuine residual differential on this row is
narrow: bounded pre-parse decoding **of state that shares storage**.

**That residual is parked.** Bounded alias-preserving decoding is low priority and
presently lacks a demonstrated novelty and user-demand case. No implementation is
authorized unless the census identifies a real population needing aliased state
across an untrusted boundary. Screen and kill criteria:
`experiments/djinn_post_g4_direction_screen_v1.md` §A.

**This row does not rescue the code condition**, for a reason the numbers make
plain: Djinn's bound enforcement lives in framework code, not in the 41 or 33 lines
of adapter the decision rule measures. No decoder-ordering advantage appears in
`C_D`.

## Why the overall verdict is indeterminate

§8.1 conditions both survival and defeat on *equal* load-bearing coverage, and §9.7
turns any load-bearing row without a demonstrated planted defect into `unverified`.
Both triggers fired.

**Unequal load-bearing coverage, three rows:**

| row | direction | nature of the inequality |
|---|---|---|
| 5 | favours Djinn | bounds enforced before/during parsing, versus bytes-before and structure-after |
| 12 | favours Djinn | vacuous for Arm R: one state row, so no multi-state publication exists to be atomic |
| 17 | favours Arm R | Djinn's fence exists but the tested configuration did not engage it |

**Unverified load-bearing rows:** fourteen Arm D rows (3, 4, 5, 7, 8, 9, 10, 11, 12,
13, 14, 15, 16, 20) were evidenced by citing pre-existing repository tests instead of
by a planted defect. Those tests pass and were sealed before this experiment, so they
cannot have been tuned to it — but §4.2 asked for a plant and did not get one, so
under §9.7 the rows are `unverified`.

**§8.2's fourth row therefore applies: no overall verdict is reported.** The first
version of this document argued past both triggers. That argument is withdrawn.

What does *not* follow from indeterminacy: any suggestion that the ABI claim might
still hold. The code condition is separately valid and went against the hypothesis
by 1.6× and 2.75×, and the two rows that favour Djinn are both incapable of moving
the decision variable. **Indeterminate here means "this run cannot confirm a defeat
under its own rule", not "the claim may yet be true".**

## Correctness, as run

| suite | Arm R | Arm D |
|---|---|---|
| `rnn_word_lm` equivalence + adversarial | 23 pass, 0 fail | 20 pass, 0 fail, 1 n/a |
| `emformer_online_asr` equivalence + adversarial | 23 pass, 0 fail | 20 pass, 0 fail, 1 n/a |
| decoder | 6 pass, 0 fail | 6 pass, 0 fail |

The single `n/a` in each Arm D row is `stale_epoch_refused` (row 17). Arm R's three
extra cases are `arm_r_imports_no_djinn` (the in-actor half of §9.6 — the actor
process holds **no** `djinn` module), `successor_can_publish`, and
`stale_epoch_refused` itself.

Both arms reproduced the native reference **exactly** on both workloads: identical
losses to full precision for the word LM, identical token sequences for Emformer,
identical value digests, and identical alias digests — 6 storage groups with 1 shared
for the word LM, 126 groups with 3 shared and 150 tensors for Emformer.

## Non-vacuity — seventeen plants, and fourteen rows left `unverified`

Seventeen planted defects, each switching off exactly one guarantee and each
required to break named cases. **All seventeen broke what they were supposed to
break**; details in the artifact's `planted` block.

**Coverage of the plants against §4.2's requirement:**

| | rows with a planted defect | rows evidenced by citation | rows with neither |
|---|---|---|---|
| Arm R | 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 20 | — | **12** (vacuous for its representation) |
| Arm D | 1, 2, 18 | 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20 | — |

§4.2 required a plant for every load-bearing row, of both arms. **Fourteen Arm D
rows and one Arm R row do not have one**, so under §9.7 they are `unverified` and
§8.1 forces indeterminate. This is recorded here as the second independent trigger
for the corrected verdict in §0.

Two defects **in the plant mechanism itself** were caught by running the plants
rather than trusting them, and both are worth recording because both are the kind
of thing that turns a green suite into a fiction:

1. **Two actor-scope plants silently did nothing.** Ray's generated actor class does
   not resolve patched class attributes, so `Class.method = ...` applied cleanly and
   changed no behaviour — and the case still passed. Fixed by patching module-level
   functions instead.
2. **Two worker-scope plants patched the wrong module object.** The Arm D worker runs
   as `__main__`, so `import arm_d_worker` inside a plant created a second module
   and patching its class changed nothing. Fixed by handing the plant the live
   module.

A third finding sits in the same category: the first attempt to plant Arm D's
alias defect **was refused by Djinn's registry**, because wrapping the transition
made it a closure and closures are not admissible. That is Djinn's identity
discipline working as designed, and the plant had to be rewritten as a module-level
function.

Arm D's rows whose mechanism is inside Djinn's frozen core were **not** re-planted
here; Djinn's core is not patched by this experiment. Their non-vacuity is cited to
the repository's own falsifier tests (`tests/test_continuation_bundle.py`,
`tests/test_registered_transition.py`, `tests/test_transition_registry.py`,
`tests/test_identity_coverage.py`, `tests/test_producer_provenance.py`,
`tests/test_manifest_bounds_equivalence.py`), all of which pass. That is weaker
evidence in one respect — the tests were not written for this experiment — and
stronger in another: they were sealed before it and could not be tuned to it.

**The substitution was still a relaxation of a frozen requirement, taken during
implementation without declaring it as a protocol amendment.** §4.2 said *planted
defect*; citation is not that. The right procedure was either to plant inside
Djinn's core behind a monkeypatch — the same thing the Arm R plants do to Arm R's
code — or to amend the protocol and say so before running. Neither happened. The
consequence under §9.7 is applied rather than argued away, and the substitution is
recorded here so a future protocol does not repeat it.

## Code accounting, all five figures

| | Arm D (Djinn) | Arm R (Ray) |
|---|---:|---:|
| marginal `rnn_word_lm` | 41 | **26** |
| marginal `emformer_online_asr` | 33 | **12** |
| per-workload declaration (reported separately) | 15 / 13 | 3 / 3 |
| shared infrastructure written on top of the framework | **315** | 436 |
| total, one workload (k=1) | 356 / 348 | 462 / 448 |
| total, both workloads (k=2) | **389** | 474 |
| amortised per workload, k=2 | **194.5** | 237.0 |
| amortised per workload, k=10 *(projection)* | 68.5 | **62.6** |
| **new project-maintained framework implementation** | **1430** | **none newly written** |

Reported in full because §5 forbids omitting a contradictory total, and there is
one: **Arm D's shared glue is smaller than Arm R's** — 315 against 436 — because
Djinn already provides the transactional machinery that Arm R had to assemble from
SQLite. At k=2 Djinn's total is lower, and the k=10 projection is roughly a tie.

That is the strongest true statement available to Djinn from this experiment, and
it is not enough, for two reasons:

- **The decision variable is marginal code**, frozen in §8.1 before any of this
  was measured, and Djinn loses it by 1.6× and 2.75×.
- **The last row is an asymmetry in what must be maintained, not a cost that
  vanishes.** Stated precisely: **1430 lines of new project-maintained Djinn
  framework code (`continuation_bundle.py` 715, `transition_registry.py` 429,
  `registered_transition.py` 286) versus no newly maintained equivalent framework
  implementation in the Ray arm.** Ray, SQLite and PyTorch's serialization are each
  substantial implementations — larger than 1430 lines by orders of magnitude — and
  their cost is **externally maintained, not nonexistent**. The claim is about who
  carries the maintenance and audit burden for *this* functionality, not about total
  engineering effort in the world.
  <!-- claim-gate: preserves the withdrawn total-cost-of-ownership phrasing verbatim
       so the correction is auditable rather than silent. -->
  The earlier phrasing "1430 versus zero total cost of ownership" was wrong and is
  withdrawn.
  <!-- /claim-gate -->

There is a second, sharper way to read the same column that is fair to both arms:
**Djinn's 1430 lines are the reason its shared glue is only 315.** The work is not
absent from Arm R; it is delegated. Whether delegating it is better depends on
whether the delegated implementations provide the properties needed — which is what
the guarantee matrix measured, and the answer was "all of them except row 5's
enforcement ordering".

## Performance — mixed, and it does not favour either arm overall

Reported as a **separate endpoint with no acceptance predicate**, per §7: no
defensible single overhead budget exists for a contract with no SLO, so the §8
verdict contains no overhead term. 30 warm boundaries per repeat after 3 discarded,
5 repeats, arm order alternated across repeats, paired at the repeat level on the
within-repeat median, bootstrap 95% CI over 10 000 resamples with seed 2026081721.
Raw per-boundary samples are in the artifact.

| | `rnn_word_lm` | | `emformer_online_asr` | |
|---|---:|---:|---:|---:|
| | **Djinn** | **Ray** | **Djinn** | **Ray** |
| warm p50 (ms) | 254.90 | **117.35** | **63.99** | 79.92 |
| warm p95 (ms) | 258.19 | 164.44 | 69.02 | 90.20 |
| cold, first boundary (ms) | 261.19 | 147.59 | 87.94 | 107.72 |
| one-time startup (s) | 4.09 | 3.96 | 3.56 | 3.46 |
| transport bytes / boundary | 3 098 | 256 | 10 386 | 6 984 |
| captured state / boundary | 56 014 712 | 56 018 005 | 5 480 528 | 5 521 696 |
| metadata commit (ms) | — | 0.364 | — | 0.345 |

**Paired median difference, Djinn minus Ray:**

- `rnn_word_lm`: **+136.87 ms**, 95% CI [+86.73, +233.12] — Djinn ~2.2× slower.
- `emformer_online_asr`: **−17.77 ms**, 95% CI [−22.21, −6.31] — Djinn ~1.25×
  *faster*.

The sign flips with state size, and both directions have a mechanism:

- **At 56 MB of state, Djinn's per-boundary round trip dominates.** The contract
  restores the continuation, runs, and rebuilds and republishes the whole tensor and
  metadata graph every boundary. The actor restores only on migration. Capture cost
  is essentially identical between arms (56.01 vs 56.02 MB), so the gap is the
  restore-and-rebuild half that only Djinn pays.
- **At 5.5 MB of state, Arm R's two extra round trips dominate.** A boundary in Arm
  R is: receipt lookup, `prepare` on the actor, publish transaction, `commit` on the
  actor — two Ray RPCs and two SQLite transactions against Arm D's single pipe
  exchange. The SQLite commit itself is only ~0.35 ms, so it explains almost none of
  the 16 ms; the actor round trips do.

**This is not a Djinn win to bank.** It is a statement about where each shape's
overhead lands, on two workloads, with n = 5 repeats and visibly wide intervals. It
does not enter the verdict, and the §8 rule was written that way before any of these
numbers existed.

Two asymmetries to read alongside the table:

- **Arm R's metadata is durable and Djinn's is not.** SQLite in WAL mode with
  `synchronous=NORMAL` survives process loss for versions, receipts, epochs and
  provenance; Djinn's in-process store does not. Arm R pays a commit per boundary
  that Djinn does not; the median commit time is in the table so a reader can
  subtract it, and subtracting it does not change either sign.
- **`torch.compile` is used in neither arm.** It is available to both and is not
  part of either arm's trusted adapter code, so using it in one would confound the
  comparison. This is a deviation from the §5.1 defeater's literal wording and is
  conservative for Arm R.

## What survives, at its own scope

Per §8's closing clause, individual mechanisms may remain publishable engineering
results and must be claimed at that scope. After G4, the defensible list is
shorter than it was this morning:

**Survives, narrowed.**

- **Bounded pre-parse decoding of state that shares storage — PARKED, low
  priority.** Not "bounded decoding", which `safetensors` already provides and has
  had externally audited (§Row 5). The residual differential is one property wide:
  `safetensors` bounds before parsing but **refuses** shared storage by design;
  `torch.load` accepts shared storage but bounds nothing meaningfully. Djinn does
  both. **It presently lacks a demonstrated novelty and user-demand case, and no
  implementation is authorized unless the census identifies a real population needing
  aliased state across an untrusted boundary** (`experiments/djinn_post_g4_direction_screen_v1.md` §A).
- **The identity-coverage discipline** in `DJINN_IDENTITY_COVERAGE_V1.md`: declare
  each identifier's must-bind preimage, write the collision oracle, plant the test
  before the implementation. G4 is itself evidence for it — the discipline found four
  defects in this project, two more in this experiment's own plant mechanism, and
  (via this correction record) one in the record's own claim about epochs. A
  **methods** contribution, not an ABI one.
- **The measured prior-art map** from G1/G2/G3, at the narrowed scopes stated above.

**Does not survive as an ABI-level differential.** Each of these is reproducible by
a competent composition at low marginal cost, which is the measured finding:

- **Alias-topology fidelity (D1).** Reproduced by `torch.save` in one call, on both
  workloads, including Emformer's varying-storage-count graph.
- **Complete request identity (G3 S1).** Reproduced in ~20 lines of shared baseline
  code. The seam G3 found is a statement about what compositions *typically* do, not
  about what is hard to do.
- **Producer provenance.** Reproduced in one SQLite column plus one comparison.
- **Receipts, ack-loss replay and duplicate-delivery suppression.** Reproduced by a
  receipt table keyed on the content-derived request digest.
- **"Materially less workload-specific trusted code."** Measured, and false in the
  direction claimed, on both tested workloads.

**Negative about Djinn, at the scope actually tested.**

- **The registered-transition path has no fenced caller anywhere in the tree**, and
  publication is fail-open by default (§Row 17). Djinn's epoch mechanism exists and
  satisfies the fencing property where wired — `server.py` wires it — so this is a
  **defaults-and-wiring** finding about the ABI path, not an absent mechanism, and it
  is not a claim about the wire server, which was not exercised.
- **Cross-restart authority is unproved.** Djinn's epoch authority is a process-local
  dict with no durable record; Arm R's is WAL-durable. Whether the difference is
  exploitable depends on who issues tokens after a restart, which is untested.
- **Per-boundary state round-trip** is intrinsic to the contract's shape, is the
  larger half of its adapter cost, and is the mechanism behind the word-LM latency
  gap.

## Limits of this result

- **Two workloads do not establish universal substitutability.** §8.2 forbids
  reading survival as generality; the same restraint binds a failure. The code
  condition failed on one training workload and one streaming-inference workload,
  both non-KV and both free of RNG. That is not a proof that no stateful PyTorch
  application benefits from the contract, and it is not a claim that a Ray actor
  composition subsumes a specialised ML-state ABI in general. What population and
  selection rule would be needed to generalise is specified in
  `experiments/djinn_post_g4_direction_screen_v1.md` §B.
- **The overall verdict is `indeterminate`** (§0). Only the marginal code condition
  was validly decided by this run.
- **The engineer-day component of H-TC1 is `indeterminate`**, declared so in
  advance (§6). Both Djinn adapters pre-existed and no contemporaneous log was
  kept. The Ray side took roughly two minutes of workload-specific work per
  workload on top of a ~9-minute shared layer, which is reported one-sided and is
  not a comparison.
- **Familiarity favours the baseline.** Arm R was written by someone who had
  already read both Djinn adapters, the frozen contract and both gate results, and
  therefore knew each workload's state graph before writing a line. That direction
  is conservative for Djinn and is stated rather than corrected for.
- **Both arms keep state in worker memory** (§2.1). Neither demonstrates parking to
  an external tier, and neither is durable across process loss. A baseline that
  persisted state to disk would be stronger than Arm D on durability and slower;
  it was excluded from both rather than granted to one.
- **Row 12 is vacuous for Arm R**, whose representation is a single row. Djinn's
  two-state atomic publication is real and is tested; there was nothing
  corresponding to test in the baseline.

## Deviations from the frozen protocol

1. **§8.1's "equal coverage" precondition was not met** — rows 5, 12 and 17. The
   first version of this document argued past it; §0 withdraws that argument and
   applies §8.2's fourth row instead. **Overall verdict: indeterminate.**
1b. **§4.2's planted-defect requirement was relaxed to citation for fourteen Arm D
   rows**, during implementation and without declaring a protocol amendment. §9.7's
   consequence is applied: those rows are `unverified`, which independently forces
   indeterminate.
1c. **Row 17 was originally reported as an absent Djinn mechanism.** Corrected in §0
   and §Row 17: the mechanism exists in `SessionManager`; the tested configuration
   did not engage it.
2. **`torch.compile` was used in neither arm**, against the §5.1 defeater's literal
   wording. Frozen in v2 §2.2 before Arm R existed; conservative for Arm R.
3. **Three figures were added to §5's accounting** — the declaration bucket, whole-file
   shared counting, and project-maintained framework SLOC — all declared before any
   Arm R code was measured and all reported whichever way they fell. The §8
   decision variable was not changed.
4. **Two runs were discarded**, neither sealed, neither path reused: attempt 1 was
   interrupted when the plant registry changed shape mid-run, and attempt 2 when a
   bound-raising plant also enlarged the probe that tested it. Both are recorded in
   `experiments/g4/EFFORT_LOG.md`.
5. **The reported run did not hold `/tmp/djinn-resource-locks/gpu0.lock`.** The lock
   was free before and after, `nvidia-smi` recorded 1 MiB in use before the run
   (`gpu_before.txt`) and the same after, so no contention occurred — but the
   omission is recorded rather than assumed harmless. The GPU test suite was run
   under the lock.

## The sealed artifact says "DEFEATED". It has not been altered.

`artifacts/asplos/g4_ray_substitution_v3_20260817_4c71563/git_revisions.txt`
contains the line `verdict=DEFEATED on both workloads`, written before this
correction. **The artifact is not edited and not resealed** — its 50-line manifest
verifies as sealed, and rewriting a sealed record to match a later interpretation is
the one thing a seal exists to prevent.

The reconciliation is therefore here and in `docs/CLAIM_LEDGER.json`: the artifact's
`verdict=` line records the **marginal code condition**, which is defeated and
valid; the **overall confirmatory verdict is indeterminate**; and
`tests/test_claim_ledger_gate.py` fails if any canonical document promotes the first
into the second.

## The immediate consequence

H-TC1's marginal-code threshold — *"at least 50% less workload-specific
remote/server adapter code than the strongest practical alternative"* — **failed
numerically on both tested workloads**, in the direction opposite to the hypothesis.
H-TC1 **overall remains formally indeterminate**, because the preconditions its
deciding experiment froze were not met.

Neither reading supports another experiment designed to defend the ABI thesis. The
two directions that are worth screening — and they are *screened*, not adopted — are
in `experiments/djinn_post_g4_direction_screen_v1.md`.
