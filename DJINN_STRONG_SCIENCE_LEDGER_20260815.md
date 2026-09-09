# Djinn strong-science research ledger

Opened: 2026-08-15. Workstream: `DJINN_STRONG_SCIENCE_NEXT_SESSION_20260815.md`.

Evidence labels: **O** observed, **D** derived, **I** interpretation,
**H** hypothesis, **A** assumption, **F** falsifier.

Phases 0 (actual state), 1 (corrected v2 protocol), and 5 (v2 gate run) are
complete. Phase 2 (contract-extension design) is next. No paper update is
authorized. No natural-workload performance campaign is authorized: zero
workloads are admitted by the current contract.

## 1. Checkpoint verification (O)

Verified at takeover, 2026-08-15:

| Item | Prompt value | Observed | Status |
|---|---|---|---|
| branch | `paper/asplos-runtime` | `paper/asplos-runtime` | match |
| HEAD | `6bdcc73` | `aacae2b` | advanced by the prompt commit itself |
| frozen protocol | `2d0a544` | `2d0a544` in artifact `git_revisions.txt` | match |
| runner | `2aa8074` | `2aa8074` | match |
| hardened reducer | `62ba97c` | `62ba97c` | match |
| six-workload manifest SHA-256 | `368a12bc…f54d` | identical | match |
| six-workload summary SHA-256 | `48b661c6…079a` | identical | match |
| `ASPLOS_NEXT_SESSION.md` | `de6ae5d4…c717f` | identical | protected, untouched |
| `artifacts/asplos/kv_park_probe_positive.json` | `69d74b6e…f507ae` | identical | protected, untouched |

O1. The sealed diagnostic additionally self-verifies: `sha256sum -c
MANIFEST.sha256` reports OK for all 15 files. Artifact integrity is intact; per
`DJINN_SIX_NATURAL_WORKLOADS_PROTOCOL_AUDIT_V1.md` D1 this does not repair
construct validity, and the artifact remains a sealed non-authoritative
diagnostic.

O2. Machine state at takeover: one NVIDIA A40 (`GPU-889f95d1-…`, 46068 MiB,
driver 560.35.03), zero compute processes, no Djinn port listening, 8.6 TiB
free. No GPU/process/port conflict existed when the suites below were run.

O3. All 16 files on the mandatory reading list are present. No substitutions
were made.

## 2. Test baseline at `aacae2b` (O)

Environment `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311`
(Python 3.11.0, torch 2.8.0+cu128). No package was installed or modified.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python -m pytest -m "not gpu" -q -p no:cacheprovider
# 730 passed, 11 skipped, 22 deselected, 2 warnings in 39.75s
PYTHONPATH=. python -m pytest -m "gpu" -q -p no:cacheprovider
# 21 passed, 1 skipped, 741 deselected, 1 warning in 47.82s
```

O4. Both suites are green on the named A40. **Green tests are not application
evidence** and none of these tests exercises a natural workload.

## 3. What the current contract actually is (O, from source)

The admission unit is a *declarative bounded ATen DAG*, validated by
`validate_state_program` and executed by `execute_state_program`
(`djinn/server/state_program_executor.py`), over worker-resident tensors held in
`PersistentStateStore` (`djinn/server/persistent_state_store.py`).

A transition carries: `state_inputs` (tensor-id → state-id), ordinary
`input_tensors`, a flat list of `aten::…` `operations`, `state_outputs`,
`result_outputs`, `expected_versions` (CAS preconditions), and optional
replay-chain fields. Limits: 4096 operations, 256 inputs, 128 batch steps.

Structural constraints, each read directly from the validator/executor:

| # | Constraint | Source |
|---|---|---|
| C1 | Operations must match `^aten::[A-Za-z0-9_.]+$`; a flat DAG with no branching, loop, or Python callable | `state_program_executor.py:24,98` |
| C2 | `state_outputs` must be a **subset** of `state_inputs` — a transition cannot allocate new state | `state_program_executor.py:162` |
| C3 | Every program output must be a tensor | `state_program_executor.py:317` |
| C4 | Every output is `.detach()`ed; no autograd graph survives a transition | `subgraph_executor.py:469` |
| C5 | No RNG state exists anywhere in the contract | §4 O5 below |
| C6 | No alias/view/storage identity exists anywhere in the contract | §4 O6–O8 below |

O5. The operation *vocabulary* is not the binding constraint:
`execute_bounded_program` dispatches through a universal ATen dispatcher rather
than a fixed allowlist. The binding constraints are C1–C6 above — structure,
not coverage. This refines audit interpretation I1 ("contract expressiveness"):
the deficit is in expressible *shape of state and control*, not in op count.

## 4. New Phase-0 findings: two unmet guarantees (O)

The takeover prompt's Phase-2 guarantee list requires (4) exact dtype, shape,
stride, storage offset and alias/view topology, and (5) deterministic RNG
restoration. Both are currently **unimplemented**, not merely untested.

O5. **No RNG state in the contract.** `grep -rniE
"rng_state|manual_seed|torch\.Generator|set_rng|get_rng"` over `djinn/` returns
hits only in `djinn/evaluation/state_workloads.py` (the synthetic evaluation
generator). The server, store, and state-program paths contain none. A probe of
the public API found 0 of 81 public `djinn` symbols relating to RNG, seed, or
generator. No test in `tests/` references `rng_state`.

O6. **Layout is canonicalized on every store path.** `_copy_to_device` and
`_copy_to_host` both `clone().contiguous()` into `contiguous_format`
(`persistent_state_store.py:1110–1161`). Directly measured on CPU through the
real store:

| Probe | Input | Output | Preserved |
|---|---|---|---|
| stride | `(1, 6)`, non-contiguous | `(4, 1)`, contiguous | no |
| storage offset | 5 | 0 | no |
| park→restore stride | `(1, 6)` | `(4, 1)` | no |

Values and shapes were exactly preserved in every case (`torch.equal` true).
This is a **layout/identity** loss, not a value corruption.

O7. **Alias topology cannot be expressed.** Two states carved from one storage
are restored as two independent storages (measured: `restored_states_share_storage
= false` where the sources shared one). There is no `storage_offset`,
`as_strided`, `untyped_storage`, or `data_ptr` handling anywhere in
`djinn/server/` or `djinn/core/`.

O8. **On the audit's top-ranked workload, storage identity is measurably lost.**
On the A40, an `nn.LSTM(200, 200, num_layers=2)` after `flatten_parameters()`
holds its 8 parameters in **exactly 1** storage. A value-only restore of the
kind the store performs yields **8** storages. Byte accounting that counts
unique storage therefore changes across a Djinn round trip for this workload.

O9. **The stronger form of that hypothesis is falsified.** I hypothesized the
broken flat-weight view would change LSTM outputs. It does not: after the
value-only restore, `_flat_weights` still aliased the parameters and the forward
pass was **bitwise identical** (`max_abs_diff = 0.0`) on both CPU and CUDA.
Recorded as a rejected hypothesis, not quietly dropped.

O10. **Aliasing-dependent mutation does break.** With upstream `tie_weights`
(decoder weight *is* encoder weight, one storage), a value-only restore produces
two storages; one update then diverges by `1.0` where native semantics keep them
equal. Scope caveat: demonstrated on raw tensors modelling the store's
clone-contiguous behaviour, **not** end-to-end through the store, and
`--tied` is an upstream option that the frozen `rnn_word_lm` configuration does
not select. This is a real hazard for the general contract and a *conditional*
one for the pinned configuration.

D1. From O6–O8: the store's guarantee is **value-and-shape fidelity**, not
**layout-and-identity fidelity**. Restoring N aliased tensors costs N× the
unique-storage bytes and silently converts one object into N.

I1. The non-aliasing is deliberate, not accidental:
`test_asplos_m0_state_store.py:49`
(`test_resident_state_does_not_alias_the_callers_tensor`) pins caller isolation
as a wanted property, and `RUNTIME_INTERFACE.md` states local mutation must not
reach remote state. Any v2 contract extension must therefore *add* an explicit
intra-continuation alias graph without removing caller isolation — these are two
different aliasing relationships and the design must not conflate them.

## 5. Claim-to-code-to-test matrix

Guarantees are those the takeover prompt requires the extension to preserve.

| # | Guarantee | Implementation point | Test | Missing hostile schedule | Level |
|---|---|---|---|---|---|
| 1 | One authoritative owner/version at publication | `compare_and_swap_many` (ordered entry locks, identity recheck, single commit point) | `test_versioned_multi_state_publication_is_atomic_and_rejects_stale_writer`, `test_two_conditional_writers_from_one_version_have_one_winner` | none material for CPU | **proven (CPU)** |
| 2 | No lost update / no stale async publication | CAS preconditions + `_transition_receipts` keyed `(session, transition_id)` | `test_conditional_transition_retry_is_effect_free_and_digest_bound`, `test_client_maps_transition_id_collision_to_public_typed_error` | delayed *network* delivery of a duplicated async result racing a later transition | **proven for retry; partial for async** |
| 3 | Read isolation from unpublished mutation | staging before publication under held locks | `test_versioned_publication_staging_failure_changes_no_state`, `test_commit_guard_failure_discards_every_staged_replacement` | reader racing park+restore mid-publication | **proven (CPU)** |
| 4 | Exact dtype, shape, stride, storage offset, alias/view topology | **absent** — `clone().contiguous()` canonicalizes | **none** (no test asserts stride/offset/alias in the state path) | all | **UNMET (O6–O8)** |
| 5 | Deterministic RNG restoration | **absent** | **none** | all | **UNMET (O5)** |
| 6 | Worker/session/lease fencing | `FENCE`, epoch checks, `_require_live_session`, lease renewal | `test_nsdi_session_epoch.py`, `test_asplos_m0_session_lease.py`, `test_ws1c_lease_drain.py` | session-id reuse concurrent with in-flight publication | **proven; one gap** |
| 7 | Complete, non-double-counted traffic accounting | `server_resource_receipt` in `execute_state_program` | `test_state_transition_contract.py` digest/receipt tests | accounting under aliased state (O8 changes unique-storage bytes) | **proven for non-aliased only** |
| 8 | Bounded cleanup on failure | `_drain_borrows_locked`, `release_session`, cleanup callbacks | `test_release_waits_until_an_active_execution_borrow_finishes`, `test_failed_*` family | worker death *between* staging and publication | **proven; one gap** |
| 9 | Rejection of unknown/unsupported state | `validate_state_program` (C1–C3) | `test_state_program_executor.py` (`InvalidStateProgram` cases) | none material | **proven** |

D2. Guarantees 1, 2, 3, 8, 9 are genuinely well covered, including real
threaded hostile schedules. Guarantees 4 and 5 are **not implemented at all**.
Guarantee 7 is sound only where no continuation state aliases.

## 6. Standing conclusions carried forward

O11. No workload has passed both a complete native pause/serialize/restore
oracle and current contract admission (sealed diagnostic: `full_pause_restore_oracle_count = 1`
— and audit O8 shows even that one label is too strong — `current_contract_admitted_count = 0`).
Therefore **no natural-workload performance campaign is authorized**, unchanged.

## 7. Falsifiers registered for Phase 1/2

F1. If a v2 contract admits a workload while omitting its RNG state, then a
seed-sensitive transition will diverge from the native oracle at some boundary
within ten steps. Any admission claim must run that comparison.

F2. If a v2 alias graph is added and the store still returns `contiguous()`
copies, then a probe restoring two aliased states and writing one must show the
other unchanged. That probe is the acceptance test for guarantee 4.

F3. Any structural-opportunity number must state which counting convention it
used. **Corrected 2026-08-15:** this falsifier originally predicted an 8×
disagreement for the pinned LSTM. That is wrong — its eight parameters tile the
flat buffer without overlapping, so a value-only copy produces eight storages
summing to the same bytes. Aliasing of this shape costs storage count and object
identity, not bytes; byte inflation needs overlapping views. Both cases are now
covered by tests.

## 8. Rejected / non-authoritative

- `artifacts/asplos/six_natural_gate_r2_20260815_2aa8074_NONAUTHORITATIVE_PROTOCOL_AUDIT`
  — sealed diagnostic, integrity verified, construct validity rejected by audit
  O6–O11. Never rename, modify, or quote as final results.
- Hypothesis "broken LSTM flat-weight view changes outputs" — **rejected** by O9.

## 9. Phase 1 complete (O)

O12. The corrected protocol is committed as
`experiments/djinn_six_natural_workloads_protocol_v2.md` at commit `40e42b9`,
written and committed before any v2 adapter exists and before any v2 outcome was
observed. v1 is retained unmodified. It resolves all ten audit items plus two
repairs originating in this session's source audit (R11: v1's RNN oracle had no
uninterrupted native arm; R12: the contract carries neither RNG nor alias
topology, so neither may be assumed away at admission).

O13. Acceptance seed for v2 is `2026081521`, with block seeds
`2026081522`–`2026081525`. No outcome at any of these had been observed at
authoring time. They deliberately differ from v1's `2026081501`, whose outcomes
are known.

O14. The sampling frame was re-verified against
`state_census/audit/manifests/mini_audit_v0.json`: exactly seven `deep` entries
(`rnn_word_lm`, `emformer_online_asr`, `sd15_ddim`, `cifar10_training`,
`dqn_cartpole`, `pyg_tgn`, `botorch_closed_loop`). The frame v1 and v2 both
claim is accurate.

O15. **The v1 upstream source checkouts are gone.** The `--source-root` tree the
v1 runner consumed is absent from the filesystem (no `word_language_model`
directory exists anywhere under `/home/anna_yoon`). The v1 study environment
`.venv-six-natural-2d0a544` survives (516 MiB), alongside a
`.venv-six-natural-2d0a544.corrupt-20260815` sibling.

D3. From O15: no v2 run can reuse v1's source trees. Every upstream repository
and asset must be re-acquired over the network, and `pyg_tgn`'s official JODIE
Wikipedia endpoint already failed eight retries under v1. A v2 gate run is
therefore a fresh-acquisition exercise with a known-unreliable dependency, not a
rerun. This is also a retrospective provenance weakness in v1: its source
receipts can no longer be re-verified against the trees that produced them.

## 10. Phase 5 complete: the v2 gate ran (O)

O16. The corrected gate ran under protocol v2 at acceptance seed `2026081521`.
Authoritative artifact `artifacts/asplos/six_natural_gate_v2_20260815_5ca5de7`
(manifest `08585005...b91311`, summary `391efcdd...793373`), reducer accepted
with zero rejections. Full memo: `DJINN_SIX_NATURAL_WORKLOADS_RESULTS_V2.md`.

O17. Axes, denominator six: native reproduction 5, **complete native oracle 2**
(corrected 2026-08-15 from 4, see O27), structural opportunity 2,
**current-contract admission 0**, correct Djinn execution 0, differentiated
advantage 0.

O18. **Corrected — see O27.** DQN does not pass a complete oracle. What stands
is that CartPole's environment state is not opaque: state vector,
`steps_beyond_terminated`, and both bit-generator states snapshot and restore
successfully. v1's `incomplete_opaque_environment_state` was an adapter
property, not an application property; the v2 adapter's defect is a different
one.

O19. The alias gap is now measured on the real pinned workload: `rnn_word_lm`
holds all eight LSTM parameters in **one** storage (and their gradients in
another). This confirms O8 outside the synthetic probe.

O19a. **Correction (post-seal).** O19 originally also credited
`emformer_online_asr` with a shared storage. Retracted: its one "shared" group is
20 zero-sized tensors, which all report `data_ptr() == 0`. Emformer has no
genuine intra-continuation aliasing, so the *first* admission target does not
exercise guarantee 4 — the LSTM case is the only real test of it. Metric fixed in
the adapter; sealed artifact retained unmodified, oracle verdicts unaffected.

O21. **RNG consumption measured per transition** (new, post-seal): `rnn_word_lm`
none (dropout=0.0), `emformer_online_asr` none (beam search is top-k),
`dqn_cartpole` Python `random` only, `botorch_closed_loop` `torch` CPU only. This
retracts an earlier claim of mine that all four consume RNG, and it means RNG
carriage is not required by either structural-opportunity target.

O20. `emformer_online_asr` requires 298.01 MiB of device storage but only 5.28
MiB of it ever changes; v1 independently measured 5,464,144 B with a different
adapter, seed, and environment. `rnn_word_lm`: 53.42 MiB mutable, matching v1's
56,014,712 B.

D4. The decisive result changed shape, at reduced strength after O27. v1
supported "these workloads may not be faithfully pausable". That is falsified by
`rnn_word_lm` and `botorch_closed_loop`, which pause, serialize, restore, and
match on outputs, state, RNG, metadata and alias signature — and are still
refused by the contract. The blocker is contract expressiveness alone.

D5. Reducer acceptance is necessary and not sufficient, demonstrated on this
session's own first artifact: `six_natural_gate_v2_20260815_0275824` passed all
ten rejection classes and a line-by-line audit still found that the
structural-opportunity figure counted immutable inference weights, overstating
Emformer by ~56x. Retained unmodified, non-authoritative.

## 11. Rejected / non-authoritative (updated)

- `six_natural_gate_r2_20260815_2aa8074_NONAUTHORITATIVE_PROTOCOL_AUDIT` — v1
  sealed diagnostic; construct validity rejected by its audit.
- `six_natural_gate_v2_20260815_0275824` — v2 first run; reducer-clean but
  superseded by D5. Never rename, modify, or quote.
- Hypothesis "broken LSTM flat-weight view changes outputs" — rejected by O9.
- Hypothesis "these workloads cannot be faithfully paused" — rejected by D4.

## 12. Contract extension: DDR-1 steps 1-4 complete (O)

O22. `DJINN_CONTINUATION_CONTRACT_DDR_V1.md` is implemented through step 4.
`djinn.continuation/v1` (bundle + restore rules), a content-addressed transition
registry, and registered-transition execution over the unchanged store all pass
their gates. Suites: 830 CPU, 22 GPU.

O23. **F10 passes.** Emformer's ten boundaries run through the
registered-transition path match the native arm on output tokens, decoded text,
final state, beam tokens, beam scores, and alias signature (identical digest,
126 storage groups). Artifact
`artifacts/asplos/emformer_rtt_f10_20260815_74c0c7a`, manifest `a0880e98…0122b7`.

O24. A continuation occupies exactly two states — manifest and payload — so the
storage graph may change shape freely. This was forced by measurement:
Emformer's unique-storage count varies 144-146 across ten boundaries because
beam hypotheses are views into batched predictor outputs. The earlier
per-storage representation is superseded.

O25. The unoptimized RTT path is ~3.3x slower per boundary than native
(~120 ms vs ~36 ms), because every boundary round-trips the whole ~5 MiB
continuation through bytes. Recorded as a measurement of an unoptimized
mechanism, **not** a performance claim, and not quotable as a Djinn result.

D6. F10 establishes that the extended contract can express Emformer correctly.
It does **not** change the v2 gate's 0/6, which is measured against the frozen
protocol and requires a re-run, and it does not authorize comparative
measurement, which requires a separately frozen comparison protocol.

O26. **The step-2 identity claim was falsified by audit and is retracted.**
Identity was computed from caller-asserted `source` bytes with an
`inspect.getsource` fallback; two callables under identical claimed source got
one digest and the second registration silently returned the first
implementation, and every closure from one factory collided with no override at
all. Registered schemas were mutable after hashing. Reproduced, then closed:
identity is now derived from the marshalled code object, module file bytes and
qualname, declared dependencies resolved to RECORD content hashes, declared
binds, and deep-frozen schemas; closures and locally defined functions are
refused. `artifacts/asplos/emformer_rtt_f10_20260815_1b52591` is the current F10
artifact: derived identity, independently constructed decoders. It supersedes
`…_0fa5569` (shared decoder) and `…_74c0c7a` (retracted identity scheme), both
retained and non-authoritative.

O27. **The complete-oracle count was overstated and is corrected to 2/6.**
Confirmed by line-by-line re-read. `emformer_online_asr` builds one decoder and
uses it in both arms (violating §5.3, and making the decoder half of its alias
signature a comparison of an object with itself) and its `passed` flag is
`outputs AND rng AND alias` — it never calls `compare_oracle`, so it performs
**no final-state comparison at all** and never compares non-tensor metadata,
leaving the beam hypothesis untested. `dqn_cartpole` restores into the same
`env` and the same `ReplayMemory` the transition closure captures, and its
compared state omits replay contents and environment state. `rnn_word_lm` and
`botorch_closed_loop` were re-audited and conform.

O28. `six_natural_gate_v2_20260815_5ca5de7` is **reclassified non-authoritative**
via the sibling marker `…_5ca5de7.NONAUTHORITATIVE.md`. The sealed directory is
retained byte-identical — not renamed, modified, or repaired — so its manifest
still verifies. Its inventories, reproduction outcomes and structural-opportunity
figures are unaffected; its oracle counts and the terminal statuses of Emformer
and DQN are not to be quoted.

O29. The F10 gate shared a decoder between arms too. Rebuilding the RTT arm's
decoder independently leaves F10 passing on all six axes, so there the shared
decoder was harmless in outcome; the gate now builds its own, making conformance
demonstrated rather than argued. This does not rehabilitate the v2 Emformer
oracle, whose absent state comparison is a separate defect.

D7. The reducer could not have caught O27: it validates record structure and
internal consistency, not whether an adapter compared what the protocol
requires. This is the second time in the study that a label outran its arm, and
it is the concrete case for §11's "reducer acceptance is necessary and not
sufficient".

O32. **The corrected counts are now machine-derived.** The gate re-ran under a
mandatory, non-bypassable oracle and independently produced
`complete_native_oracle_count = 2` with Emformer, DQN and SD15 at
`incomplete_native_oracle`. Authoritative artifact
`artifacts/asplos/six_natural_gate_v2_20260816_c9c1d86` (manifest
`0ef16fe2…03ff1`, 36/36 verify), reducer accepted, all ten classes evaluated.
Terminal status is derived from the oracle, so an adapter can no longer assert
`unsupported_contract` over a failing oracle.

O33. **New finding, only visible once replay was compared:** `dqn_cartpole`
fails on `alias`. Its replay buffer's contents round-trip but its storage
topology does not match the native arm's. While replay was inventoried and not
compared, this was undetectable.

O34. Findings 3 and 4 are closed. The reducer verifies the manifest, compares
runtime identity against the freeze, and reports declared-vs-evaluated classes;
the bundle rejects non-finite metadata, enforces every bound at decode, and
refuses silent device flattening. Four defects the hardened gate exposed on its
first run were genuine and fixed: metadata equality crashing on numpy arrays,
provenance depending on adapter success, a freeze parser blind to editable
installs, and the reducer writing into its own sealed directory.

O35. The apparent F10 timing regression was **noise**. A controlled re-run of
the identical probe gives 55.63 ms against 56.24 ms before the hardening. The
real defect was that F10's single-run medians cannot distinguish a 25% change
from noise — its native arm moved 34.5→41.1 ms with no change to native code.
`scripts/djinn_continuation_roundtrip_profile.py` now provides the repeatable
answer, calling a change a change only when it clears both the observed spread
and a relative floor.

O36. **The DQN and Emformer adapters are rebuilt against a newly frozen oracle
protocol** (`experiments/djinn_natural_workload_oracle_protocol_v3.md`, `2463c6e`,
acceptance seed `2026081531`). Authoritative artifact
`artifacts/asplos/natural_gate_v3_20260816_d721f7f` (manifest `9d6f7e6b…a71c1`,
36/36 verify, zero rejections, ten classes evaluated). Both rebuilt workloads
now pass a complete native oracle.

O37. Axes under v3: native reproduction 5, **complete native oracle 4**,
structural opportunity 2, **admission 0**, correct Djinn execution 0,
differentiated advantage 0. The count matches v2's retracted four, but v3's bar
is strictly stronger: the harness computes the verdict, the compared roots are
the inventory roots, and arm independence is checked by object identity.

O38. **DQN needed two fixes before its alias topology matched.** Natively the
replay buffer holds 132 aliased pairs because `memory[i].next_state` is the
object pushed as `memory[i+1].state`. Moving the buffer and the current state in
separate calls gave each its own memo and severed the pair spanning them; and
the snapshot itself cloned the current state, severing the same alias before the
bytes were written. Alias preservation is a property of the whole snapshot. Both
arms now report 460 storage groups with 132 shared.

O39. Emformer builds its own decoder, compares the full beam, and declares the
sentencepiece token processor as immutable registered content with behavioural
evidence — a fixed probe digested at the first and last boundary, unchanged.
Its features are treated as input-side and replayed from the native arm.

D8. Admission is still **0/6** and the comparative campaign remains prohibited.
Improving the oracle did not move the contract axis, which is the point: the
blocker was never oracle fidelity.

O40. **TGN and SD1.5 are resolved.** Authoritative artifact
`artifacts/asplos/natural_gate_v3_20260816_e9401e8` (manifest `bde93085…1ef62`,
39/39 verify, zero rejections). Native reproduction is now **6/6**.

O41. TGN was never an unavailable asset: the official endpoint serves 534 MB at
20 MB/s. Two defects of mine caused the earlier failures — an adapter guard that
raised when the download *succeeded*, and a missing `pandas`. It reproduces
(asset SHA-256 `a6b73e09…`, ten boundaries) but is `protocol_incompatible`:
repeating one forward from identical state and RNG differs by 2.2e-08 and
`use_deterministic_algorithms(True)` raises, because TransformerConv's scatter
attention has no deterministic CUDA implementation.

O42. My first determinism probe was wrong and would have condemned any model
with dropout: it left modules in train mode and measured 5.6e-01 of sampled
noise, and never ran the op under the deterministic flag. Corrected to restore
RNG between repeats and run the op.

O43. The pinned TGN example builds Adam over a Python **set**; set order is
unstable and optimizer state is indexed positionally, so a restored optimizer
mapped moments onto the wrong tensors. Deterministic deduplication fixes it
without changing the parameter set or the maths.

O44. SD1.5 keeps its negative with the surface enumerated: DDIM at this revision
accepts no partial schedule, while **15 sibling schedulers do**. The obstacle is
the scheduler, not the model. Switching it would make the workload pass and is
**refused** as an outcome-informed change.

D9. Admission remains **0/6**. Reproduction rose 5→6 and the oracle count held
at 4; neither moved the contract axis. Every axis except admission has now been
pushed about as far as the frozen workloads allow, which sharpens rather than
softens the standing result.

## 13. Open audit findings not yet addressed

O30. **Finding 4 is fixed.** Non-finite metadata is refused at encode and
decode; tensor values stay exempt by default (`-inf` is legitimate data) with an
opt-in `require_finite_tensors`, justified by measuring that all 110 Emformer
beam scores are finite. Storage, tensor, payload, metadata depth, node,
collection, string and bytes bounds are enforced at decode as well as build.
Mixed-device bundles refuse silent flattening. F10 still passes under the
stricter rules. Suites 846 CPU / 24 GPU.

O31. The remaining part of finding 4 — repeated full copies in transport — is
deferred with a before-profile rather than silently: a 5 MiB, 144-storage
continuation round-trips in ~56 ms (build 21.7, join 16.1, restore 18.0) against
the ~84 ms per-boundary RTT overhead measured in F10, so transport copies
dominate. No efficiency conclusion is drawn from this.

The reducer and bundle items are closed (O34), and the adapter rebuild is done
(O36-O39). What remains:

1. **Reducer coverage is overstated.** `MANIFEST.sha256` is never verified, no
   module hash or version is compared against the environment freeze, and the
   adapter's `distribution_files_sha256` hashes file *names* rather than RECORD
   contents.
3. **The bundle is a prototype, not transport.** NaN and inf round-trip;
   `MAX_STORAGES`/`MAX_TENSORS` are not enforced at decode; metadata depth,
   collection lengths and payload size are unbounded; mixed-device placement is
   recorded but flattened to the target device on restore.

## 14. Next action

Highest value: **Phase 2** — the design decision record for the narrowest
contract extension, now grounded in measured v2 evidence rather than hypothesis.
The extension must carry RNG state, an explicit alias/view graph, and a
registered training-step or streaming-step transition; `rnn_word_lm` and
`emformer_online_asr` are the two targets, and H1/H2 in the v2 memo are the
hypotheses to test.

Authorization status: paper update **prohibited** pending Phase 7; comparative
measurement **prohibited** (0 admitted); later block seeds **prohibited**
(`sd15_ddim` lacks a complete oracle); Phases 0, 1, 5 **complete**; Phase 2
design authoring **authorized**.
