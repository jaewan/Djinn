# G4 v2 — comparative accounting protocol for the Ray-actor substitution

Status: **prospectively frozen**, 2026-08-17, **before any line of Arm R exists.**
Supersedes `experiments/djinn_g4_ray_substitution_accounting_v1.md`, which is
retained unedited as the scientific record of what was frozen first.

This freezes *how the comparison will be counted and decided*, not what it will
show.

## 0. Why v2 was required

v1 was frozen after the Djinn numerator was known and before the baseline
existed — the right ordering — but an execution audit found six defects that
would have let the experiment produce an unfalsifiable or asymmetric result.
Correcting them silently inside v1 would be exactly the drift the freeze exists
to prevent, so v1 stands and this document supersedes it.

| # | v1 defect | v2 correction |
|---|---|---|
| 1 | v1 compares `rnn_word_lm` and `emformer_online_asr`, but the known numerators (41, 126 SLOC) are word LM and **DQN** — and v1 excludes DQN. Only **one** applicable numerator was known. | §3.1: Emformer's Djinn-side marginal code is measured under the v1 AST rule **before** any comparative number. DQN's 126 lines are **not** a G4 numerator and are not cited as one. |
| 2 | "Equivalent guarantees" was named but never enumerated, so the baseline's coverage could be argued after the fact. | §4: a twenty-one-row guarantee matrix, frozen here, with each row marked load-bearing / not / excluded, and each row's adversarial test named. |
| 3 | "Shared infrastructure is amortised, not charged" can be gamed by moving workload-specific code into a helper that two workloads call. | §5: five figures reported for every arm (marginal, shared, total at k=1, total at k=2, amortised at k=1/2/10), classification **by semantics not reuse count**, and a standing rule that a contradictory total may not be omitted. |
| 4 | v1 claimed writing Arm R first makes familiarity accrue to the baseline. Both Djinn adapters **already exist**, so no contemporaneous Djinn time can be reconstructed. | §6: the engineer-day component of H-TC1 is declared **indeterminate** in advance. Ray time is recorded contemporaneously; Djinn time is recorded as unavailable and is not estimated. |
| 5 | §8 conditioned survival on "overhead within the frozen budget" — and no budget was ever frozen. | §7: a fully specified measurement procedure, and the explicit decision that **performance is a separate reported endpoint and not a predicate in the verdict**, because no defensible single budget exists. |
| 6 | The rule decided per workload and never defined the overall verdict. | §8.2: a frozen four-way aggregation rule, and the requirement that survival be phrased as survival on the tested class, never as generality. |

### 0.1 Facts established before this freeze

Recorded here so that no one later mistakes them for post-hoc rationalisation.
Each is a fact about *mechanisms available to the baseline*, measured before the
baseline was designed:

1. **`torch.save` + `torch.load(weights_only=True)` preserves the alias
   partition, strides and storage offsets exactly**, in one call, and
   `weights_only=True` is a restricted (non-arbitrary-code) decoder. Measured in
   this environment on a four-tensor aliased graph: one storage group, strides
   `(4,1)/(4,1)/(1,4)/(1,)`, offsets `0/12/0/0`, all preserved. G2 had already
   measured the `weights_only=False` half of this. **Arm R therefore gets alias
   fidelity and typed decoding almost free**, and D1's differential is not
   available to Djinn at the ABI level against this baseline.
2. **A Ray actor holds live state**, so Arm R pays capture-per-boundary but
   **restore only on migration**, while Djinn's registered-transition path
   restores from the store every boundary. This is an architectural advantage for
   Arm R on latency and it is not an artifact of implementation quality.
3. `torch.load` enforces **no** size, count, or nesting bounds; Djinn enforces
   eleven, at build *and* decode. This is the axis on which the arms are least
   likely to reach parity.

Facts 1 and 2 both point toward defeat. They are recorded before the experiment
because a protocol that only records surprises favourable to the hypothesis is
not a protocol.

## 1. Research question

For a stateful PyTorch application with consequential non-KV tensor state, does
the Djinn continuation contract require **materially less workload-specific
trusted code** than a competent Ray actor composition **providing the guarantees
enumerated in §4**?

Performance is measured and reported (§7) but does not enter the verdict.

## 2. Arms

**Arm D — Djinn.** The registered typed transition over the frozen `v3`
continuation contract, using the **existing, unmodified** adapters measured in
`DJINN_ADAPTER_COST_RESULTS_V1.md`. Arm D's workload-specific code is imported
verbatim from `scripts/djinn_word_lm_rtt_gate.py` and
`scripts/djinn_emformer_rtt_gate.py`. **Changing it in response to Arm R's
difficulty invalidates the run** (§9.2).

**Arm R — Ray actor + transactional metadata service.** Real Ray actors, real
process boundaries. Not an in-process class named `Ray`. It must implement every
row of §4 marked load-bearing, using ordinary, credible components.

### 2.1 Deployment shape, frozen for both arms

The crash and epoch rows of §4 are only meaningful across a real process
boundary, so **both arms cross one**:

| | Arm D | Arm R |
|---|---|---|
| worker | one `subprocess` worker holding `PersistentStateStore` + `TransitionRegistry` | Ray actor holding the model and live state |
| transport | the frozen `encode_continuation` / `decode_continuation` bundle wire form | Ray's own actor-call transport |
| metadata | Djinn's store versions + `compare_and_swap_many` + receipts | SQLite in WAL mode: versions, epochs, receipts, provenance |
| state residency | worker process memory | actor process memory |

**State resides in worker/actor memory in both arms. The metadata service
persists metadata only.** Consequence, frozen: **durability across worker or
actor loss is a non-guarantee in both arms** (§4 row 21), and a baseline that
persisted state to disk would be *stronger* than Arm D on that axis while also
slower — so it is excluded from both rather than granted to one.

### 2.2 What Arm R may and may not borrow

- **May** use `torch.save`/`torch.load(weights_only=True)`, SQLite, `hashlib`,
  `json`, and Ray's own APIs.
- **May not** import anything from `djinn.core` or `djinn.server`. Arm R that
  calls `build_continuation` is Djinn running under Ray, not a baseline.
  Mechanically checked by a test asserting no `djinn` module is imported in the
  Arm R process.
- **`torch.compile` is used in neither arm.** It is available to both and is not
  part of either arm's trusted adapter code, so including it in one would
  confound the comparison. Its absence is conservative for Arm R and is recorded
  as a deviation from the §5.1 defeater's literal wording.

## 3. What counts as workload-specific trusted code

Unchanged from v1 §3, restated with the v2 correction:

**Counted** in both arms: the transition/step body as that arm requires it;
capture of native objects into the arm's transport form; reconstruction from that
form; per-workload schema/type/bound declarations; per-workload failure handling
that exists only because execution is remote.

**Not counted** in either arm: the native workload; the harness, oracle, arm
selection, seeding, reporting; tests.

Metric: non-blank, non-comment, non-docstring source lines, resolved from the AST
by function name, using **the same `_sloc` implementation** as
`scripts/djinn_adapter_cost_measure.py` — imported, not reimplemented, so the
counting rule cannot drift.

### 3.1 The Emformer numerator, measured before comparison

`DJINN_ADAPTER_COST_RESULTS_V1.md` measured word LM (41) and DQN (126). DQN is
excluded from G4, so **Emformer's Djinn-side marginal code must be measured under
the same rule before any Arm R number is produced.** Declared spans, fixed now:

| workload | Arm D marginal | Arm D shared |
|---|---|---|
| `rnn_word_lm` | `word_lm_train_step`, `_state_tensors` | — |
| `emformer_online_asr` | `emformer_stream_step`, `encode_continuation_state`, `decode_continuation_state` | `to_refs` |

`to_refs` is classified **shared**, not marginal, on semantics: it is a
workload-agnostic recursive tensor→`TensorRef` walker that names nothing about
Emformer. Classifying it as marginal would inflate Djinn's numerator; classifying
it as shared is the choice that is *against* Djinn's interest here, which is why
it is made explicitly and before the comparison.

## 4. The guarantee matrix — frozen before Arm R

Column meanings. **LB** = load-bearing for the ABI thesis: if the property is
absent, a claim the thesis makes is false. **Test** names the single adversarial
case both arms are run against; every test is in the common harness and is run
identically against both arms.

| # | Property | Djinn mechanism | LB | Required of Arm R | Common test |
|---|---|---|---|---|---|
| 1 | Alias/view/stride/storage-offset partition survives a round trip | manifest storage+tensor entries; `alias_signature` digest | **yes** | identical alias partition, strides, offsets | `alias_topology` |
| 2 | Caller isolation: bytes copied out at capture | `build_continuation` copies | yes | mutating the source after publish must not change published state | `caller_isolation` |
| 3 | Decoder admits only a closed type set | closed metadata vocabulary; no pickle | **yes**, on the untrusted-state axis only | `weights_only=True` or equivalent | `decoder_type_closure` |
| 4 | Content digest over stored state, verified on read | per-storage sha256 + bundle digest | yes | digest the blob, verify on read | `store_corruption_refused` |
| 5 | Explicit resource bounds enforced at decode | eleven limits, at build and decode | **yes** | bounds on size and structure, enforced at decode | `oversized_state_refused` |
| 6 | Non-finite metadata refused | `validate_continuation` | no | — | *(recorded as a coverage difference if absent)* |
| 7 | Stored state's session/continuation must match the request | checked in `registered_transition` | yes | same check | `wrong_session_refused` |
| 8 | Transition identity binds deployed code, dependencies and binds | `transition_digest` over eight fields | **yes** | identity over the step function's code and declared binds | `changed_bind_changes_identity` |
| 9 | Request identity covers the complete request, including input bytes | `canonical_request_digest` over nine fields | **yes** | content-derived request key over the same facts | `same_id_different_input` |
| 10 | Producer provenance recorded, and checkable on demand | `produced_by` + optional `expected_producer` | yes | stamp producer; check when the caller asks; refuse when asked about state with no producer | `wrong_producer_refused` |
| 11 | Version check on read, CAS on publish | `expected_versions` + `compare_and_swap_many` | **yes** | CAS in the metadata transaction | `stale_version_refused` |
| 12 | Multi-state publication is all-or-nothing | `compare_and_swap_many` | yes | one transaction | `partial_publish_atomic` |
| 13 | A receipt decides whether an operation took effect | receipt keyed on the request digest | **yes** | receipt table keyed on the request digest | `receipt_decides` |
| 14 | Acknowledgement loss replays the prior result, state advances once | receipt replay | **yes** | same | `ack_loss_replay` |
| 15 | Duplicate delivery does not double-apply | receipt replay | **yes** | same | `duplicate_delivery` |
| 16 | Concurrent writers: exactly one wins, the loser is told | CAS | **yes** | CAS | `concurrent_writers` |
| 17 | A stale worker/actor incarnation cannot publish | version CAS (no actor concept) | yes | epoch column, fenced in the transaction | `stale_epoch_refused` |
| 18 | Crash before publication leaves state unchanged | publication is the only mutation point | yes | same | `crash_before_publish` |
| 19 | CUDA work completes before bytes are published | recorded `cuda_sync` rule; sync before capture | no — identical mechanism in both | `torch.cuda.synchronize()` before capture | `cuda_completion` |
| 20 | RNG consumption is declared and **refused**, not silently mishandled | non-empty `generators_consumed` refused | **yes** (fail-closed) | declare and refuse | `rng_declared_refused` |
| 21 | External effects, and durability across process loss, are **not** guaranteed | non-claim | n/a | non-claim | *(excluded from both arms; see §2.1)* |

### 4.1 The pickle decision, taken now

Row 3 is the one where a baseline could be called equal-coverage while silently
dropping a safety property, so the decision is frozen here rather than argued
later:

**Arm R must use `torch.load(weights_only=True)`.** An Arm R built on
`weights_only=False` would execute arbitrary code from stored state and would
**not** be equal-coverage on row 3; using it would make the baseline weaker and
Djinn's win an artifact. Since `weights_only=True` is measured (§0.1) to preserve
everything row 1 requires, the strongest Arm R has no reason to use the unsafe
mode, and Djinn earns nothing on row 3 that the baseline cannot have.

**Rows 5 and 6 are where the arms are expected to differ.** `torch.load` bounds
nothing. If Arm R's bounds are materially weaker than Djinn's eleven limits after
a competent effort, that is recorded as a **coverage difference**, the code counts
are reported *alongside* it, and the verdict is qualified — not silently
converted into a Djinn win (v1 §4, retained).

### 4.2 Non-vacuity

Every row marked **yes** must have a **planted defect** demonstrating that its
test can fail: the defect is introduced, the test is shown to fail with the
expected message, and the defect is reverted. A green row with no demonstrated
rejection path is reported as **unverified**, not as passing.

## 5. Code accounting — five figures, not one

For each arm, report all of:

1. **marginal** trusted SLOC per workload;
2. **shared** trusted infrastructure SLOC for that arm;
3. **total** to support one workload alone (`marginal_i + shared`);
4. **total** to support both (`Σ marginal + shared`);
5. **amortised** at k = 1, k = 2, and k = 10 — the last **explicitly labelled a
   projection**, computed as `Σ marginal / k + shared / k` extrapolated at the
   measured mean marginal cost, with no claim that the eleventh workload
   resembles the first two.

**Classification is by semantics, not reuse count.** A helper is shared only if
it names nothing about any workload. Two workloads calling one function does not
make it generic; one workload calling a genuinely generic function does not make
it marginal. Every classification decision is recorded with its reason in the
result record, and the same test is applied to both arms.

**A contradictory total may not be omitted.** If Arm D wins on marginal and loses
on total, both are reported, in that order, in the headline.

The frozen thresholds apply to **marginal** code (v1 §8, retained): survival
requires `C_D <= 0.5 * C_R`; defeat is `C_R <= 1.25 * C_D`.

## 6. Engineering effort — declared indeterminate in advance

Both Djinn adapters were written before this protocol existed and no
contemporaneous log was kept. Therefore:

- **H-TC1's one-engineer-day component is `indeterminate` for G4.** It is not
  estimated, reconstructed, or inferred from `git` timestamps.
- Ray implementation time **is** recorded contemporaneously, per workload, in
  wall-clock minutes, and reported as a one-sided figure.
- Prior familiarity is recorded per workload per arm.
- v1's claim that writing Arm R first removes familiarity bias is **withdrawn**.
  Familiarity with both workloads and with Djinn's contract is already high, which
  **favours Arm R** on the code axis (the baseline is written by someone who
  already knows what the state graph looks like). That direction is conservative
  for Djinn and is stated rather than corrected for.
- A fresh held-out workload or an independent implementer would measure this
  properly. **Neither may be added during G4**, because choosing one after seeing
  partial results is outcome-informative.

## 7. Performance — measured, reported, and not in the verdict

No defensible single overhead budget exists for a contract with no SLO, so per
the audit's own option: **performance is a separate endpoint.** The verdict in
§8 contains no overhead predicate.

Frozen procedure:

- **Latency endpoint.** Client-side `time.perf_counter_ns`, from immediately
  before the request is handed to the transport to immediately after the receipt
  is validated. Identical placement in both arms.
- **CUDA.** `torch.cuda.synchronize()` inside the worker before capture, in both
  arms, so no unfinished work is hidden past the endpoint.
- **Bytes.** Bytes crossing the process boundary per boundary, counted at the
  transport in both arms: request payload plus reply payload.
- **Warmup.** Three boundaries per arm, discarded.
- **Trials.** 30 boundaries per arm per workload per repeat; 5 repeats;
  arm order alternated across repeats (`D,R,R,D,D,R,R,D,D,R`) so any drift in
  machine state is not aligned with arm.
- **Pairing.** Paired at the repeat level on the within-repeat median.
- **Statistics.** Report within-repeat p50 and p95; across repeats report the
  paired median difference with a **bootstrap 95% CI, 10 000 resamples, seed
  2026081721**. Raw per-boundary samples are preserved in the artifact.
- **Isolation.** One GPU (A40), no other job on it; actors pinned with fractional
  `num_gpus`; recorded `nvidia-smi` before and after.
- **One-time costs.** Actor startup, worker startup, store construction, and any
  compilation are excluded from per-boundary latency and reported **separately**
  as one-time cost.
- **Cases.** Cold (first boundary after startup), warm (steady state), retry
  (duplicate delivery), and acknowledgement-loss replay are each reported
  separately; only *warm* enters the paired comparison.
- **No acceptance predicate.** Numbers are reported with uncertainty. Any
  statement of the form "overhead is acceptable" is out of scope for G4.

## 8. Decision rule

### 8.1 Per workload

Let `C_D`, `C_R` be **marginal** counted SLOC at equal coverage on every §4 row
marked load-bearing.

- **Survives** on a workload iff `C_D <= 0.5 * C_R` **and** every load-bearing
  row is equal-coverage **and** every load-bearing row's non-vacuity is
  demonstrated.
- **Defeated** iff `C_R <= 1.25 * C_D` at equal load-bearing coverage.
- **Indeterminate** in between, or if any load-bearing row is unequal or
  unverified. An indeterminate result is reported as indeterminate.

### 8.2 Overall — frozen now

| Per-workload outcomes | Overall verdict |
|---|---|
| survives on both | **the ABI substitution claim survives on the tested class**, n = 2 |
| survives on one, defeated on the other | **mixed — the thesis must narrow**, and the narrowing must name the mechanism that explains the difference, not the workload |
| defeated on both | **the ABI abstraction claim is defeated at the frozen scope** |
| any invalidating condition of §9, or any load-bearing row unequal/unverified | **invalid or indeterminate — no verdict is reported** |
| survives on one, indeterminate on the other | **indeterminate overall**; the surviving workload is reported as a single data point, not a result |

**Two favourable workloads cannot establish generality.** Survival is phrased as
*survival of the substitution test on the tested class* — two non-KV stateful
PyTorch applications, one training, one streaming inference — and never as a
claim about stateful PyTorch generally.

**If defeated:** the broad ABI contribution is declared defeated and is **not**
rescued by the OSDI vision or the long-term research agenda. Individual
mechanisms — explicit storage-topology manifests, complete request identity,
producer provenance, bounded decoding — may remain publishable engineering
results and must be claimed at that scope.

## 9. What makes this experiment invalid

1. Arm R missing any load-bearing §4 row → invalid, **not** a win for Djinn.
2. Arm D changed in response to Arm R's difficulty → refreeze and redraw.
3. Counting rules or §4 rows reinterpreted after seeing counts → the run is
   development data, not a result.
4. A workload added or dropped after counting begins → recorded with its first
   outcome retained.
5. Shared infrastructure charged asymmetrically → recompute both symmetrically.
6. Arm R importing `djinn.*` → invalid; the baseline is not a baseline.
7. A load-bearing row passing with no demonstrated planted-defect failure →
   that row is `unverified` and §8.1 forces indeterminate.

## 10. Acceptance

Environment receipt (Python, Ray version and wheel digest, torch/CUDA, GPU
identity, commit, dirty-state manifest); the §4 matrix filled in per arm with
test outcomes; planted-defect results per load-bearing row; the five §5 figures
per arm; the §6 effort record including its declared indeterminacy; the §7
endpoint with raw samples and CIs; and the §8 rule applied without amendment.
Sealed with a SHA-256 manifest under a fresh artifact path.
