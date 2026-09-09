# Djinn six natural-workload study protocol v2

Status: **prospectively frozen**. Written and committed before any v2 adapter
exists and before any v2 outcome has been observed. It supersedes
`experiments/djinn_six_natural_workloads_protocol_v1.md`, which is retained
unmodified as the historical record.

Supersession basis: `DJINN_SIX_NATURAL_WORKLOADS_PROTOCOL_AUDIT_V1.md` (audit
items O6–O11) and `DJINN_STRONG_SCIENCE_LEDGER_20260815.md` §4 (contract gaps
O5–O10). The v1 artifact
`artifacts/asplos/six_natural_gate_r2_20260815_2aa8074_NONAUTHORITATIVE_PROTOCOL_AUDIT`
is a sealed diagnostic; none of its counts may be carried into a v2 result.

## 0. What changed from v1, and why

| # | v1 defect (audit) | v2 repair |
|---|---|---|
| 1 | Two conflicting acceptance seeds | §2: exactly one acceptance seed, separate block-seed list |
| 2 | Boundaries and entry points under-specified | §3: per-workload exact entry point, config, warm-up, boundary |
| 3 | Source checkout recorded, wheel actually imported | §4: runtime identity is the imported module, not the checkout |
| 4 | "Restore" was replay from an in-memory object | §5: byte serialization into independently reconstructed objects |
| 5 | Only tensors compared | §6: outputs, state, RNG, metadata, side effects, alias signature |
| 6 | Final inventory only | §7: inventory at every boundary, unique storage once, `Unknown` kept |
| 7 | Opportunity from a single snapshot | §8: ≥1 MiB required mutable device storage at ≥5 of 10 boundaries |
| 8 | Outcome axes collapsed | §9: six named axes, never summed |
| 9 | Failures under-typed | §10: fail-closed terminal record vocabulary |
| 10 | Reducer too permissive | §11: ten rejection classes |

Two additional repairs originate in this session's source audit, not in the v1
audit:

- **R11.** The v1 RNN oracle compared branch A against branch B, both started
  from one in-memory checkpoint. There was no uninterrupted native reference
  arm at all, so it measured determinism, not restoration fidelity. v2 requires
  a native uninterrupted arm (§5).
- **R12.** The current Djinn contract has **no RNG state and no alias/view or
  storage identity** (ledger O5–O8), and both store paths canonicalize layout.
  v2 therefore requires alias/RNG evidence to be *collected* (§6, §7) and
  forbids admitting a workload by assuming either axis (§9).

## 1. Question and evidentiary scope

Unchanged from v1 in substance. This is a purposive mechanism-diversity study of
six pinned upstream PyTorch application lineages. It asks whether each exposes
authentic repeated quiescent boundaries with consequential evolving tensor
state; whether the complete transition is representable by Djinn's current
explicit state-program contract; and, only for representable cases, whether
Djinn improves state placement without changing results.

It does not estimate prevalence. Project popularity is a selection input, never
a measured outcome. "Would benefit" is a prospective hypothesis, not a promised
finding. Six purposively selected workloads cannot support a population claim.

## 2. Seeds

**Acceptance seed: `2026081521`. This is the only acceptance seed.**

Later block seeds, used only if §12 permits: `2026081522`, `2026081523`,
`2026081524`, `2026081525`.

These five values are new in v2 and no outcome at any of them has been observed
by anyone at authoring time. They deliberately differ from the v1 seed
`2026081501`, whose outcomes are known; reusing it would let an already-observed
result influence a supposedly prospective gate. v1's second seed list
(`2026081511`–`2026081515`) is abandoned along with the ambiguity that created
it.

Seeding is applied as `random.seed`, `numpy.random.seed` where NumPy is used,
`torch.manual_seed`, and `torch.cuda.manual_seed_all`, plus every
application-level seed the upstream entry point accepts (for example a Gymnasium
`env.reset(seed=…)` and `env.action_space.seed(…)`). Deterministic algorithms
are enabled where the upstream path supports them; where enabling them changes
the upstream transition, the workload records `protocol_incompatible` rather
than silently running non-deterministically.

## 3. Per-workload freeze

The sampling frame is unchanged: the seven `deep` entries named on 2026-07-31 in
`state_census/audit/manifests/mini_audit_v0.json`, excluding `cifar10_training`
(an uninterrupted training loop with no application-native wait). No
substitution is permitted for an unfavourable state size, compatibility, or
performance result.

Each workload must record, in its receipt, all of: upstream commit or immutable
wheel; the **resolved entry point** (module file path and the symbol invoked);
asset identity and SHA-256; the exact bounded configuration; the warm-up rule;
and the boundary definition. A field the adapter cannot fill is
`protocol_incompatible`, never a default.

### 3.1 `rnn_word_lm`

- Upstream: `pytorch/examples@acc295dc7b90714f1bf47f06004fc19a7fe235c4`.
- Entry point: `word_language_model/model.py::RNNModel` and
  `word_language_model/data.py::Corpus`, imported from the pinned checkout.
- Config: `RNNModel("LSTM", ntokens, 200, 200, 2, dropout=0.0, tie_weights=False)`,
  batch 20, bptt 35, SGD lr 20.0, grad-norm clip 0.25, `NLLLoss`, the corpus
  shipped with the checkout, on `cuda:0`.
- Transition: one BPTT chunk — zero grads, forward, loss, backward, clip,
  in-place SGD update — with the hidden tuple detached across the boundary.
- Warm-up: exactly one transition, excluded from timings and from the ten.
- Boundaries: the ten consecutive transitions immediately following warm-up.
- Note: `tie_weights=False` is frozen here. Ledger O10 shows the tied variant
  breaks under value-only restoration; a tied run would be a **different**
  workload and must not be silently substituted in either direction.

### 3.2 `emformer_online_asr`

- Runtime identity is the **installed wheel**, recorded per §4. The v1 practice
  of recording a clean `pytorch/audio` checkout that the runtime never imported
  is prohibited. Either (a) bind to the installed `torchaudio` wheel and record
  its distribution name, version, and RECORD hash, or (b) build the pinned
  source at `eaa9e4e4dd413dca1084116581dc84fad403db3b` and prove the imported
  module resolves inside that build tree. The receipt states which was used.
- Entry point: the pinned streaming-inference path and its published pretrained
  bundle; record the bundle symbol and the resolved module file.
- Config: one pinned speech asset, segmented according to the bundle's declared
  segment and context lengths.
- Boundaries: ten consecutive decoded audio chunks after one warm-up chunk.

### 3.3 `sd15_ddim`

- Upstream: `huggingface/diffusers@7685bffe89041496c2c0ae07ea933df1c80d1f43`.
- Config: Stable Diffusion v1.5 at a pinned model revision, DDIM, 512×512,
  batch 1, guidance 7.5, prompt `a photograph of an astronaut riding a horse`,
  ten scheduler steps.
- Boundaries: the ten end-of-scheduler-step latent boundaries. The final latent
  is decoded so a user-visible output exists to compare.
- Warm-up: a separate pipeline invocation, not one of the ten steps.

### 3.4 `dqn_cartpole`

- Upstream: `pytorch/tutorials@4d66ab3f9226b7e712b725f9cf0f03fe5b0f1531`, CartPole-v1.
- **Repair (audit O7a).** The adapter must preserve the pinned tutorial's
  **epsilon-greedy** `select_action`, including its decaying threshold and its
  RNG draw. Selecting the greedy action directly is a different algorithm and is
  prohibited.
- **Repair (audit O7b).** Warm-up excludes the **first** post-warm-up transition,
  not the last. Concretely: warm the replay buffer until optimization begins,
  discard exactly one transition, then measure the next ten. An eleven-iteration
  loop that keeps iterations 1–10 and drops 11 is prohibited.
- Config: batch 128, gamma 0.99, tutorial epsilon and target-update formulas
  unchanged.
- Boundaries: ten environment-step boundaries, each covering environment step,
  optimization step, and target update as the tutorial orders them.
- Known hazard: CartPole's full environment state was `Unknown` under v1. If it
  remains non-serializable, the terminal record is
  `incomplete_native_oracle`, and the workload is **not** admitted (§9).

### 3.5 `pyg_tgn`

- Upstream: `pyg-team/pytorch_geometric@cc678a392255a1467872f54582724b8dce434603`,
  `examples/tgn.py`, JODIE Wikipedia, batch 200.
- **Repair (Phase 5 rule).** v1 recorded `reproduction_failed` because the
  official JODIE Wikipedia endpoint timed out across eight retries. v2 does
  **not** substitute a dataset. A substitute is permitted only if this protocol
  names a verified official immutable source with a pinned hash — and it does
  not. Absent that, `reproduction_failed` stays in the denominator with its
  failing receipt.
- Boundaries, if the asset resolves: the first ten post-warm-up event
  minibatches without epoch reset.

### 3.6 `botorch_closed_loop`

- Upstream: `meta-pytorch/botorch@db15bbc49e347bdf226a3f47db8c6d3a8506934d`.
- **Repair (audit O11).** v1 called one iteration a "sequential trial" while it
  evaluated batches from **two** acquisition functions. v2 fixes the unit of
  progress explicitly:

  > One **boundary** is one completed closed-loop iteration: fit the model(s) on
  > all observations acquired so far, optimize every acquisition policy the
  > frozen configuration declares, evaluate the resulting candidate batch on the
  > test problem, and append the observations. The number of acquisition
  > policies and the batch size `q` are recorded in the receipt and are part of
  > the boundary definition.

  If the frozen configuration declares two acquisition policies, the receipt
  must say so, and the phrase "sequential trial" must not appear.
- Config: double precision, the pinned tutorial's default test problem
  (`Hartmann`), its declared acquisition function set, `q` recorded explicitly.
- Boundaries: the ten completed iterations following initialization and one
  warm-up iteration.

## 4. Source-to-runtime identity (audit O10)

For every third-party module the transition actually executes, the receipt
records: the imported module's `__name__`, its resolved `__file__`, the SHA-256
of that file, the owning distribution name and version, and the SHA-256 of that
distribution's `RECORD`/`METADATA`. A recorded source checkout counts as runtime
provenance **only** when the resolved `__file__` lies inside that checkout.

A workload whose executed code cannot be bound to a pinned wheel or a pinned
built source records `protocol_incompatible`. "A clean unused checkout" is not
provenance.

Environment: a new study environment, recorded by a full freeze plus its
SHA-256. The existing validated Djinn environments are not modified. Python,
PyTorch, CUDA, driver, GPU UUID, adapter SHA-256, and the exact command are
recorded.

## 5. The native oracle (audit O8, repair R11)

A workload passes the **complete native oracle** only if all three arms run and
the comparison in §6 is exact:

1. **Native uninterrupted arm.** From the post-warm-up state, run all ten
   boundaries without interruption. This is the reference. v1 had no such arm.
2. **Snapshot arm.** At the chosen pause boundary, take a complete pre-boundary
   snapshot of every component enumerated in §7, and **serialize it to bytes**.
3. **Restore arm.** In an independently constructed runtime — fresh module
   objects, fresh optimizer, fresh scheduler/decoder/environment, not a
   `deepcopy` of a live object — deserialize those bytes and run the remaining
   boundaries on the same subsequent inputs.

The serialization must be a real byte round trip (write, then read back from
those bytes). Comparing two branches started from one in-memory checkpoint is
**deterministic replay**, and its terminal label is
`passed_deterministic_replay_only`, never `passed_pause_serialize_restore`.

A run that cannot serialize some required component records
`incomplete_native_oracle` naming that component. It is not a pass.

## 6. What is compared

Every item below is compared between the native uninterrupted arm and the
restore arm. Any mismatch fails the oracle.

1. **All user-visible outputs** — per-boundary losses, logits, decoded tokens,
   latents, acquisition values, rewards, as the workload produces them.
2. **Final exported state** — every tensor reachable from §7's roots.
3. **RNG state** — CPU `torch.get_rng_state`, CUDA `torch.cuda.get_rng_state`,
   Python `random.getstate`, NumPy where used, and any application-level
   generator (for example a Gymnasium `np_random`).
4. **Non-tensor metadata** — step counters, schedules, epsilon values, decoder
   hypothesis structures, scheduler internals, dictionaries and vocabularies.
5. **External side effects** — files written, environment transitions consumed,
   network calls. A workload with un-replayable side effects records
   `unsupported_side_effects`.
6. **Alias/view signature** — for the full tensor set, the partition of tensors
   into shared `untyped_storage().data_ptr()` groups, together with each
   tensor's dtype, shape, stride, and `storage_offset`. Two runs match only if
   the partitions are isomorphic and every per-tensor layout tuple is equal.

Floating comparisons use the upstream metric where one exists, otherwise
`torch.testing.assert_close(rtol=1e-5, atol=1e-6)`. Integer, Boolean, token,
identity, topology, and RNG comparisons are exact. Any non-finite value fails.

The alias signature is collected even though the current Djinn contract cannot
reproduce it (ledger O7). Its purpose is to size the gap, not to be assumed
away.

## 7. State inventory at every boundary (audit O9)

At **each of the ten boundaries** — not only the last — enumerate every
component reachable from: model parameters and buffers; gradients; optimizer
state; application state (hidden tuples, latents, replay buffers, decoder
hypotheses, memory modules, neighbour loaders, observation sets); declared
caches; RNG state; and adapter-known non-tensor state.

Counting rules:

- Each unique `(device, untyped_storage().data_ptr())` is counted **once**, at
  its full `storage.nbytes()`. Logical tensor bytes are recorded separately.
- Every tensor is additionally tagged **required** or **present-not-required**
  for the continuation. Gradient buffers are the motivating case: at a boundary
  placed after the optimizer update they occupy device storage but are
  recomputed next transition. v1's walker omitted `.grad` entirely; v2 records
  it, tagged. Only **required** storage feeds §8.
- Any opaque or non-serializable component is recorded as `Unknown` with a
  reason. It is never dropped and never silently zero.
- The inventory states which convention produced each number, because storage
  identity is not preserved across a Djinn round trip (ledger O8, falsifier F3):
  an LSTM's eight parameters are one storage natively and eight after a
  value-only restore.

## 8. Structural opportunity

A workload has **structural opportunity** only if at least **1 MiB of required
mutable accelerator storage** is present at **at least five of the ten
boundaries**, measured by the unique-storage rule in §7.

A single final snapshot is insufficient; v1's 1 MiB numbers were snapshots and
are not carried forward. Model size and wall-clock cost are not proxies: v1
observed that Stable Diffusion's large immutable weights coexist with small
mutable latent state, and that BoTorch is expensive with a tiny continuation.

## 9. Six outcome axes, never collapsed

Report each separately, with its own denominator of six:

1. **native reproduction** — the pinned entry point ran ten boundaries;
2. **complete native oracle** — §5 three arms and §6 comparison all passed;
3. **structural opportunity** — §8;
4. **current-contract admission** — §9.1;
5. **correct Djinn execution** — the transition ran on Djinn with a passing oracle;
6. **differentiated performance advantage** — §12's decision rule.

Never sum these into one "success rate". A workload may have structural
opportunity and fail admission; that is the expected v1 pattern.

### 9.1 Current-contract admission

A workload is admitted only if its **entire required continuation** at the
boundary is expressible under the contract as implemented at the recorded
revision. Admission is refused (`unsupported_contract`) if the continuation
requires any of:

- control flow, iteration, or a Python callable inside the transition (the
  contract is a flat `aten::` DAG);
- allocating new state, because `state_outputs ⊆ state_inputs`;
- non-tensor state as a program output, because every output must be a tensor;
- an autograd graph surviving the transition, because outputs are detached;
- **RNG state**, which the contract does not carry at all (ledger O5); or
- **alias/view topology or exact layout**, which the contract does not preserve
  (ledger O6–O8).

The last two are explicit: a workload must **not** be admitted by treating RNG
or aliasing as out of scope. If its faithful continuation needs either, the
terminal record is `unsupported_contract` naming which.

No component may be omitted because it is small or inconvenient. Small state
still matters for correctness even when it cannot yield a placement benefit.

## 10. Fail-closed terminal records

Exactly one terminal status per workload, from this closed vocabulary:

| Status | Meaning |
|---|---|
| `reproduction_failed` | asset, dependency, licence, or capacity failure; stays in the denominator |
| `protocol_incompatible` | the frozen configuration or entry point is undefined at the pinned revision, or runtime identity is unbindable |
| `incomplete_native_oracle` | a required component could not be snapshotted, serialized, or compared |
| `unsupported_side_effects` | external effects cannot be replayed |
| `unsupported_contract` | native oracle passed, contract admission refused (§9.1) |
| `admitted` | native oracle passed and the full continuation is expressible |

Non-finite values, opaque required state, unsupported transitions, and asset
ambiguity all map into the table above; none may produce a silent pass. A
workload stopped before comparative measurement keeps its negative receipt.

## 11. Reducer rejection classes

The v2 reducer must reject an artifact — fail closed, no partial credit — on any
of:

1. **missing** — fewer than six workload records, or a required field absent;
2. **duplicate** — two records for one workload ID;
3. **unexpected** — a workload ID outside the frozen six;
4. **stale-source** — a recorded upstream commit differing from §3;
5. **stale-runtime** — a resolved module hash or distribution version differing
   from the environment freeze (§4);
6. **stale-environment** — environment-freeze SHA-256 mismatch;
7. **stale-adapter** — adapter SHA-256 differing from the one the run recorded;
8. **wrong-seed** — any seed other than §2's single acceptance seed;
9. **non-finite** — any non-finite value in outputs, state, or timings;
10. **internally inconsistent** — for example `structural_opportunity: true`
    with fewer than five qualifying boundaries, `admitted` with a non-passing
    native oracle, a boundary count other than ten on a reproduced workload, or
    a manifest that does not verify.

Passing the reducer is **necessary and not sufficient**. Before an artifact is
called authoritative, a human/source audit must check adapter-to-protocol
conformance line by line, as the v1 audit did after its reducer passed cleanly.

## 12. Comparison, and when it is permitted

No comparative campaign runs until at least one workload reaches `admitted`
under §9.1 with a passing complete native oracle. If none does, the study stops
with a design result. Benchmarking an altered workload to obtain a positive
number is prohibited.

For each admitted workload, freeze a separate comparison protocol before
observing any comparative outcome. Arms, at minimum:

1. resident GPU continuation;
2. Djinn park/restore through the production path;
3. a competent semantics-matched server-local pinned-host/network actor.

Fresh worker generations, paired deterministic blocks, randomized arm order by
deterministic SHA-256 shuffle, identical inputs and state, complete
output/state/RNG/alias oracles, and complete client/server/host/device traffic
accounting. Declared idle intervals 0, 10, 100, 1000 ms are deployment
sensitivity points, not observations of natural arrival frequency.

Primary correctness endpoint: zero oracle, version, ownership, isolation,
traffic-accounting, or artifact-integrity failures. Any failure vetoes a value
claim for that cell.

A differentiated Djinn advantage requires, in all five blocks, strictly lower
median active time **and** strictly lower total charged tensor bytes than the
matched actor, **and** p95 resume latency no worse than the resident arm by more
than 10%. This rule is deliberately stringent and may yield no wins.

Later block seeds (§2) may run only after all six entries hold an honest
terminal record and every reproduced entry passes its native oracle.

## 13. Artifacts

A fresh, never-reused directory. An interrupted or partial directory stays
non-authoritative and is never reused, renamed, or repaired. Seal: raw commands
and stdout/stderr; source, runtime-module, and asset manifests; environment
lock; adapter; GPU and process snapshots; **per-boundary** inventories;
serialization receipts; complete oracle comparisons; contract decisions; and a
canonical file-set SHA-256 manifest.

The result memo separates observation (O), derivation (D), interpretation (I),
and hypothesis (H). It may support claims only about these six pinned, bounded
applications on the named A40. It cannot establish general PyTorch transparency,
population prevalence, production arrival distributions, capacity, GPU
economics, durable recovery, or exactly-once external effects.
