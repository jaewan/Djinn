# Djinn six natural-workload gate, protocol v2 results

Date: 2026-08-15. Protocol: `experiments/djinn_six_natural_workloads_protocol_v2.md`
(frozen at `40e42b9`, before any adapter existed).

**Current artifact:** `artifacts/asplos/six_natural_gate_v2_20260816_c9c1d86`
— manifest `0ef16fe2…03ff1`, summary `658c79fa…1704af`, reducer accepted with
zero rejections, manifest verified, all ten classes evaluated.

**Superseded, NON-AUTHORITATIVE** (reclassified 2026-08-15, see §Correction 1):
`artifacts/asplos/six_natural_gate_v2_20260815_5ca5de7`, marker
`…_5ca5de7.NONAUTHORITATIVE.md`. Retained byte-identical; not renamed, modified,
or repaired. Its counts below are superseded by the run above, which derives
them mechanically.

- file-set manifest SHA-256 `08585005a15945b96c7a1c65126d1eb91d9ecea3420fe9aeda56d23895b91311`
- summary SHA-256 `391efcdd3522ce63f6f3f3f17542252a7f7ba9442e22892ecf6f2a81e6793373`
- adapter `5ca5de7`, reducer `5ca5de7`, acceptance seed `2026081521`
- reducer verdict at the time: accepted with zero rejections — but that reducer
  did **not** enforce all ten classes (it never verified `MANIFEST.sha256` and
  compared no module hash against the freeze). The reducer has since been fixed
  and now reports declared-vs-evaluated classes; the current artifact above was
  reduced by the fixed one.

Superseded artifact (retained, never modified, never reused):
`artifacts/asplos/six_natural_gate_v2_20260815_0275824` — see D4.

Labels: **O** observed, **D** derived, **I** interpretation, **H** hypothesis.

## Headline (corrected)

**Two** of six workloads pass a complete native pause/serialize/restore oracle.
An earlier version of this memo said four; that claim is retracted — see
Correction 1, and the mechanical confirmation below it. `rnn_word_lm` and
`botorch_closed_loop` conform. `emformer_online_asr` and `dqn_cartpole` do not
restore into an independently reconstructed runtime, and DQN's restored replay
buffer is not topology-faithful, so their oracles are incomplete.

**Zero of six are admitted by the current Djinn contract.** No comparative
campaign is authorized.

## Outcome axes (§9, denominator six, never collapsed)

| Axis | Count |
|---|---|
| native reproduction | 5 / 6 |
| complete native oracle | **2 / 6** (was reported 4/6; retracted) |
| structural opportunity | 2 / 6 |
| current-contract admission | **0 / 6** |
| correct Djinn execution | 0 / 6 |
| differentiated performance advantage | 0 / 6 |

## Per workload (O)

| Workload | Terminal | Oracle | Struct. | Mutable MiB | Required MiB | Snapshot bytes |
|---|---|---|---|---|---|---|
| `rnn_word_lm` | `unsupported_contract` | pass | yes (10/10) | 53.42 | 53.42 | 56,031,373 |
| `emformer_online_asr` | `incomplete_native_oracle` (corrected) | **fail** | yes (10/10) | 5.28 | 298.01 | 4,745,111 |
| `dqn_cartpole` | `incomplete_native_oracle` (corrected) | **fail** | no | 0.33 | 0.34 | 489,227 |
| `botorch_closed_loop` | `unsupported_contract` | pass | no | 0.00 | 0.00 | 16,221 |
| `sd15_ddim` | `incomplete_native_oracle` | fail | no | 0.03 | 0.03 | 47,649 |
| `pyg_tgn` | `reproduction_failed` | — | — | — | — | — |

O1. **Corrected.** Two workloads passed every §6 axis: `rnn_word_lm` and
`botorch_closed_loop`. The original claim of four was wrong; see Correction 1.

## Correction 1 confirmed mechanically (2026-08-16)

The corrected count is no longer a hand-edit of this memo. The gate was re-run
after the oracle was made mandatory and non-bypassable, and it **derives** the
same verdict independently: `complete_native_oracle_count = 2`, with
`emformer_online_asr`, `dqn_cartpole` and `sd15_ddim` at
`incomplete_native_oracle`. Terminal status is now computed from the oracle
rather than asserted by an adapter, so the two failing workloads cannot be
labelled `unsupported_contract` again.

The machine-derived reasons match the audit exactly:

* `emformer_online_asr` — `arm_independence MISMATCH: arms share the same object
  for ['decoder']` and `completeness MISMATCH: ['token_processor …'] are
  Unknown`. Detected by object identity, not by review.
* `dqn_cartpole` — `alias MISMATCH`. **New finding:** now that the replay buffer
  is actually compared, its restored storage topology differs from the native
  arm's. Its contents round-trip, but the alias partition does not, so the
  restore is not topology-faithful. This was invisible while replay was
  inventoried but not compared.

O1c. One defect in the new oracle surfaced and was fixed: it forced every output
list through `torch.tensor`, which reports `too many dimensions 'str'` for
Emformer's transcripts — a false mismatch that hid whether the text agreed.
Outputs are now length-checked, compared with tolerance when numeric and exactly
otherwise. The fix changed no verdict; the summary digest is byte-identical
across the runs before and after it.

## Correction 1 (2026-08-15, post-seal): the complete-oracle count was overstated

An audit found, and a line-by-line re-read confirmed, that two adapters do not
meet the bar §5.3 and §6.2 set:

* **`emformer_online_asr`.** One `decoder` is constructed once and used by both
  arms, so the restore arm is not independently reconstructed and the decoder
  portion of its alias signature compares an object with itself. Its `passed`
  flag is `outputs AND rng AND alias` — it never calls the shared
  `compare_oracle`, performs **no final-state comparison at all**, and never
  compares non-tensor metadata, so the beam hypothesis (the actual streaming
  continuation) is untested. The token processor is marked `Unknown` in the
  inventory and never compared.
* **`dqn_cartpole`.** Policy, target and optimizer are freshly constructed, but
  the restore arm reuses the **same** `env` object and mutates the **same**
  `ReplayMemory` the transition closure captures. Its compared state omits
  replay contents and environment state; metadata carries only `memory_len`.

`rnn_word_lm` and `botorch_closed_loop` were re-audited and conform: the RNN
restores into a fresh `RNNModel` and has no optimizer object to miss (manual
SGD); BoTorch refits a fresh `SingleTaskGP` from the carried `train_x`/`train_y`
each iteration, so those tensors are the complete state.

Consequences: `complete_native_oracle_count` is **2**; the terminal status of the
two workloads becomes `incomplete_native_oracle` (§10 reserves
`unsupported_contract` for a workload whose oracle passed). Unchanged:
reproduction 5/6, structural opportunity 2/6 (an inventory measure independent
of the oracle), admission 0/6, and the comparative prohibition.

D-corr. The reducer could not have caught this. It validates record structure and
internal consistency, not whether an adapter compared what the protocol
requires. That is precisely why §11 states reducer acceptance is necessary and
not sufficient, and it is the second time in this study that a label outran the
arm supporting it.

O1b. A related question was settled empirically rather than assumed. The F10
Emformer gate also shared one decoder between arms. Rebuilding the RTT arm's
decoder independently leaves F10 passing on all six axes, so for F10 the shared
decoder was harmless in outcome — but the gate now constructs its own decoder,
so conformance is demonstrated instead of argued. This does **not** rehabilitate
the v2 Emformer oracle, whose missing state comparison is a separate and
substantive defect.

O2. **Corrected.** This entry said `dqn_cartpole` passes a complete oracle; per
Correction 1 it does not, and its terminal status is `incomplete_native_oracle`.

What survives the correction is the narrower and still useful finding that
CartPole's environment state is **not opaque**: the four-element state vector,
`steps_beyond_terminated`, and the bit-generator states of both
`env.unwrapped.np_random` and `env.action_space.np_random` were all snapshotted
and restored successfully. v1's `incomplete_opaque_environment_state` label was
a property of its adapter, not of the application. The v2 adapter's defect is
different: it restores that state into the *same* environment object and never
compares the environment or the replay buffer at the end.

O3. `pyg_tgn` failed reproduction again. Three attempts against the official
JODIE endpoint `http://snap.stanford.edu/jodie/wikipedia.csv` returned nothing;
an independent `curl` returned code 000 after 30 s. Per §3.5 no substitute was
used and the failure stays in the denominator.

O4. `sd15_ddim` ran ten boundaries and its latent survived a bitwise-equal byte
round trip, but it cannot complete the oracle. Verified at the pinned revision:
`StableDiffusionPipeline.__call__` has no `denoising_start` or `strength`
parameter, and although it accepts a `timesteps` list, `retrieve_timesteps()`
rejects one because `DDIMScheduler.set_timesteps(num_inference_steps, device)`
takes no custom timesteps argument. Passing `latents` alone restarts the whole
schedule. Reimplementing the denoising loop would substitute a proxy for the
upstream transition, which §1 and §3.3 forbid. Recorded
`incomplete_native_oracle`, not a pass and not a silent omission.

O5. Alias topology is real in `rnn_word_lm`: ten storage groups of which two are
shared — all eight LSTM parameters occupy **one** storage (cuDNN flat weights),
and their eight gradients occupy another.

**Correction (2026-08-15, post-seal).** This entry originally also reported one
shared storage group for `emformer_online_asr`. That group is spurious and the
claim is retracted. Measured: of 80 streaming-state tensors across 61 storages,
the "shared" group is 20 **zero-sized** tensors, and every zero-sized tensor
reports `data_ptr() == 0`, so grouping by pointer invents sharing. Emformer has
no genuine intra-continuation aliasing. `alias_signature` now excludes zero-byte
storages and reports `zero_sized_tensor_count` separately. The sealed artifact is
retained unmodified and its oracle verdicts are unaffected: both arms produced
the identical spurious grouping, so the digest matched and no pass or fail
changed.

O6. Gradients are visible for the first time. At every `rnn_word_lm` boundary the
inventory records ~53 MiB of gradient storage tagged present-not-required. v1's
walker never descended into `.grad`, so that allocation was invisible to it.

## Derivations (D)

D1. **The blocker is contract expressiveness, not oracle fidelity.** v1 could be
read as "these workloads cannot be paused faithfully." That reading is now
falsified: workloads in this frame do pause, serialize, restore and match on
every axis — `rnn_word_lm` and `botorch_closed_loop` demonstrably so (two of six
after Correction 1) — and are still refused by the contract. The
recorded reasons are structural — backward and in-place optimizer updates
(`rnn_word_lm`), dynamic beam hypotheses (`emformer_online_asr`), branching plus
replay sampling plus a simulator step (`dqn_cartpole`), and SciPy-backed
acquisition optimization with GP refitting (`botorch_closed_loop`).

**Correction (2026-08-15, post-seal).** An earlier version of this derivation
said all four transitions consume RNG. That is false and is retracted. Measured
directly by snapshotting every generator across one transition:

| Workload | Generators advanced |
|---|---|
| `rnn_word_lm` | none (frozen config sets `dropout=0.0`) |
| `emformer_online_asr` | none (beam search is top-k, not sampled) |
| `dqn_cartpole` | Python `random` only |
| `botorch_closed_loop` | `torch` CPU only |

RNG is therefore **not** a blocker for either structural-opportunity workload.
The sealed artifact's free-text `contract_reason` for `rnn_word_lm` contains the
same overstatement; it is retained unmodified, and the workload's *terminal
status* is unaffected because backward and the in-place optimizer update are
independently sufficient grounds for refusal.

D2. **Model size is not continuation size, and this run measures the gap
directly.** `emformer_online_asr` requires 298.01 MiB of device storage to
compute but only 5.28 MiB of it ever changes across boundaries. A movable
continuation is the mutable part. `sd15_ddim` repeats the pattern with large
immutable weights and 0.03 MiB of mutable latent.

D3. **Genuine aliasing appears in exactly one workload, `rnn_word_lm`.** Its
Djinn continuation must either reproduce the storage partition or accept a change
in object identity and in unique-storage byte accounting; the current store
cannot do the former (ledger O6–O8). `emformer_online_asr`, the other
structural-opportunity workload, does **not** alias (O5 correction), so alias
reconstruction is required for guarantee 4 in general but is not exercised by the
workload with the best mutable-to-resident ratio.

D4. **Reducer acceptance is necessary and not sufficient — demonstrated on this
run's own first artifact.** The first sealed run
(`six_natural_gate_v2_20260815_0275824`) passed all ten rejection classes with
zero rejections, and a line-by-line §11 audit still found a construct flaw: the
structural-opportunity figure counted every *required* storage rather than every
required **mutable** storage, reporting 298.01 MiB for Emformer. Mutability is
now decided empirically by comparing per-path content digests between
consecutive boundaries. The 2/6 verdict was unchanged, but the reported quantity
was wrong by roughly 56×. The flawed artifact is retained unmodified and is
non-authoritative.

D5. Two independent measurements now agree. v1 measured Emformer at 5,464,144 B
and the word LM at 56,014,712 B of mutable device state with a different adapter,
a different seed, and a different environment. v2 measures 5.28 MiB and 53.42
MiB. The agreement is evidence that the mutable-state quantities are properties
of the workloads rather than of either harness.

## Interpretations (I)

I1. The highest-value contract targets remain `rnn_word_lm` and
`emformer_online_asr`, now for a sharper reason than v1 could give: they are the
only two with ≥1 MiB of mutable device state at every boundary *and* they are
the only two whose faithful continuation requires an alias partition the
contract cannot express.

I2. The gap between "can be paused" (4/6) and "Djinn can express it" (0/6) is
the paper-relevant finding of this study. It locates the work in contract
design, not in state-transfer throughput.

I3. Six purposively selected workloads establish neither population prevalence
nor production benefit. Nothing here supports a general claim about PyTorch
applications.

## Hypotheses (H)

H1. A contract extension carrying (a) RNG state, (b) an explicit alias/view
graph, and (c) a registered training-step or streaming-step transition would
admit `rnn_word_lm` and `emformer_online_asr` without weakening ownership,
version, or fail-closed guarantees. Untested.

H2. Because Emformer's mutable continuation is 5.28 MiB against 298.01 MiB
resident, a park/restore mechanism that moves only mutable state would move ~1.8%
of its residency. Whether that yields a measurable advantage over a competent
matched actor is unknown and unauthorized to measure until admission exists.

## Standing authorization

- Comparative performance campaign: **prohibited** (0 admitted).
- Later block seeds `2026081522`–`2026081525`: **prohibited**; §12 requires every
  reproduced entry to pass its native oracle, and `sd15_ddim` does not.
- Paper update: **prohibited** pending the Phase 7 red-team memo.
