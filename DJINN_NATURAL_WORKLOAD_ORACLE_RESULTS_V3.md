# Djinn natural-workload gate, oracle protocol v3 results

Date: 2026-08-16. Oracle protocol:
`experiments/djinn_natural_workload_oracle_protocol_v3.md` (frozen at `2463c6e`,
before the v3 adapters existed). Inherits every non-oracle section of protocol
v2 by reference.

Authoritative artifact: `artifacts/asplos/natural_gate_v3_20260816_e9401e8`

- manifest SHA-256 `bde93085cfc94b6c0ce3ea5253f568dbd7a86dfb0f62846427f5a5e963b1ef62`
- summary SHA-256 `9fdf5e369e911a02b14330011e533d7798aee455fdadc9edc56f67edec948a4c`
- acceptance seed `2026081531`, manifest verified, all ten reducer classes
  evaluated, zero rejections, 39/39 files verify
- supersedes `…_d721f7f` (same protocol, before TGN and SD1.5 were resolved)

Labels: **O** observed, **D** derived, **I** interpretation, **H** hypothesis.

## Headline

**Four of six workloads pass a complete native oracle — this time under a bar
strict enough to mean it.** v2 also reported four and was wrong; that count is
retracted and its artifact is non-authoritative. The number is the same and the
evidence is not.

**Zero of six are admitted by the current Djinn contract.** No comparative
campaign is authorized.

## Outcome axes (denominator six, never collapsed)

| Axis | Count |
|---|---|
| native reproduction | **6 / 6** |
| complete native oracle | 4 / 6 |
| structural opportunity | 2 / 6 |
| current-contract admission | **0 / 6** |
| correct Djinn execution | 0 / 6 |
| differentiated performance advantage | 0 / 6 |

| Workload | Terminal | Oracle |
|---|---|---|
| `rnn_word_lm` | `unsupported_contract` | pass |
| `emformer_online_asr` | `unsupported_contract` | pass (rebuilt) |
| `dqn_cartpole` | `unsupported_contract` | pass (rebuilt) |
| `botorch_closed_loop` | `unsupported_contract` | pass |
| `sd15_ddim` | `incomplete_native_oracle` | fail |
| `pyg_tgn` | `protocol_incompatible` | — (reproduces; cannot run deterministically) |

## What changed, and why the same number now means something (D)

D1. Under v2 the four was produced by adapters that each wrote their own oracle.
Emformer never called the shared comparison at all and set its own pass flag;
DQN handed the comparison a narrower root set than it inventoried. Under v3 the
harness computes the verdict, the compared roots *are* the inventory roots, and
arm independence is checked by object identity. The count survived a stricter
test rather than a looser one.

## Each rebuild exposed a distinct restore defect (O)

O1. **DQN needed two fixes before its alias topology matched**, and neither was
visible until the replay buffer was actually compared.

Natively the buffer holds 132 aliased pairs, because `memory[i].next_state` *is*
the object pushed as `memory[i+1].state`. First, moving the buffer and the
current state to the device in **separate calls** gave each its own memo, so the
one pair spanning them was severed — alias preservation is a property of the
whole snapshot, not of each component. Second, the snapshot itself did
`state.detach().cpu().clone()`, and that `.clone()` severed the same alias
*before the bytes were written*. With one memo over the whole payload and no
clone, both arms report **460 storage groups with 132 shared**.

O2. **Emformer's oracle had been vacuous in the part that mattered.** It now
builds its own decoder, so the comparison is between two independently
constructed runtimes rather than an object and itself, and it compares the full
beam: every hypothesis's tokens, score, predictor output and per-layer state.

O3. The sentencepiece token processor is now declared **immutable registered
content** rather than `Unknown`, with behavioural evidence: a fixed token probe
digested at the first and last boundary and shown unchanged. v2's `Unknown`
correctly blocked a pass but described a fixed asset as if it were uncaptured
mutable state.

O4. Emformer's features are treated as **input-side** and are recorded from the
native arm and replayed to the restore arm. A streaming server receives audio;
the feature extractor sits upstream of the transition boundary. This isolates
the continuation from the feature pipeline rather than carrying hidden state.

## TGN: never an unavailable asset (O)

O5. **`pyg_tgn` now reproduces**, taking reproduction to 6/6. The official JODIE
endpoint serves the file at 20 MB/s; the earlier failures were two defects of
mine. The adapter raised when the download *succeeded*, conflating "asset
resolved" with "a substitute was used" — §3.5 forbids only a substitute
dataset, and downloading the official URL the pinned `JODIEDataset` itself uses
is the reproduction the protocol wants. The study environment also lacked
`pandas`. With both fixed: 559,937,473 bytes, SHA-256 `a6b73e09…`, dataset
processed, ten minibatch boundaries executed.

O6. **It is nonetheless `protocol_incompatible`, on measured grounds.** Repeating
one forward from identical state *and identical RNG* differs by **2.2e-08**, and
running it under `torch.use_deterministic_algorithms(True)` raises, because
`TransformerConv`'s scatter-based attention uses CUDA atomics and has no
deterministic implementation. Protocol v2 §2 records that as
`protocol_incompatible` rather than running non-deterministically in silence.

O6a. The first version of that probe was wrong and is recorded as such. It left
the modules in `train()` mode, so it measured dropout at 5.6e-01 rather than
kernel non-determinism, and it toggled the deterministic flag without ever
running the operation under it. A probe like that would condemn any model using
dropout. It now restores RNG between repeats and actually runs the op.

O6b. The pinned example builds `Adam` over a Python **set** of parameters. Set
order is unstable and `optimizer.state_dict()` indexes state positionally, so
the restored optimizer mapped Adam moments onto the wrong tensors and failed on
a shape mismatch. Deduplicating by identity in a deterministic order keeps the
identical parameter set and identical per-parameter maths.

## SD1.5: the obstacle is the scheduler, and the fix is refused (O)

O7. `sd15_ddim` remains `incomplete_native_oracle`, now with the surface
enumerated at the pinned revision. `DDIMScheduler.set_timesteps` takes only
`(num_inference_steps, device)` — it accepts neither a custom `timesteps` list
nor `sigmas` — and `retrieve_timesteps()` raises for such a scheduler, so the
pipeline's public `timesteps=` argument cannot carry a partial schedule. Passing
`latents` alone restarts the whole schedule on a different timestep grid, which
is a different continuation.

O7a. **Fifteen sibling schedulers at the same pinned revision do accept a custom
timesteps list.** SD1.5 through this pipeline is resumable; DDIM is not. The
obstacle is the scheduler, not the model and not the pipeline.

O7b. Switching scheduler would make this workload pass, and is **refused**. The
configuration was frozen on DDIM before any outcome was seen, so changing it now
would be an outcome-informed alteration — the precise move both protocols and
the takeover prompt forbid. A separately frozen study may ask the scheduler
question on its own terms.

## Unchanged (O)

O8. Structural opportunity is unchanged at 2/6 (`rnn_word_lm`,
`emformer_online_asr`). It is an inventory measure and does not depend on the
oracle.

D2. Reproduction rose 5→6 and the oracle count held at 4; **neither moved
admission, which stays at 0/6**. Reproduction fidelity and oracle strictness
have now been pushed about as far as the frozen workloads allow. That sharpens
the standing result rather than softening it: the blocker is contract
expressiveness, and nothing about the measurement was hiding it.

## Standing authorization

- Comparative performance campaign: **prohibited** (0 admitted).
- Later block seeds `2026081532`–`2026081535`: **prohibited**; §12 of v2 requires
  every reproduced entry to pass its native oracle, and `sd15_ddim` does not.
- Paper update: **prohibited** pending the Phase 7 red-team memo.

## Superseded

- `artifacts/asplos/six_natural_gate_v2_20260815_5ca5de7` — non-authoritative;
  its four-complete-oracle count is retracted.
- `artifacts/asplos/six_natural_gate_v2_20260816_c9c1d86` — correct under v2's
  oracle (2/6) and superseded by this run's stricter oracle. Retained.
