# G4 engineering-effort log

Recorded contemporaneously, per G4 v2 §6. All times UTC, 2026-08-17.

## The declared indeterminacy, restated

**H-TC1's one-engineer-day component is `indeterminate` for G4.** Both Djinn
adapters (`word_lm_train_step`/`_state_tensors` in F11,
`emformer_stream_step`/`encode_continuation_state`/`decode_continuation_state`/`to_refs`
in F10) were written before this protocol existed, with no contemporaneous log.
Their cost cannot be reconstructed and is **not estimated here**. Nothing below
should be read as a comparison of engineering time; only the Ray side is measured,
and it is measured one-sided on purpose.

v1 §5's claim that writing Arm R first makes familiarity accrue to the baseline is
**withdrawn**. It is false in this setting: the implementer had already read both
Djinn adapters, the frozen contract, the identity-coverage record and the F10/F11
result records in detail. Arm R was written by someone who already knew the exact
shape of each workload's state graph, which storages alias, and which axis of the
oracle catches which mistake.

**That direction favours Arm R, and it is conservative for Djinn on the code
axis.** It is stated rather than corrected for.

## Prior familiarity, per workload per arm

| | `rnn_word_lm` | `emformer_online_asr` |
|---|---|---|
| Djinn adapter | pre-existing; implementer had read it closely, including its alias-preservation comment | pre-existing; read closely |
| native workload | high: upstream `model.py`/`data.py` read, hyperparameters and warm-up sequence copied from the F11 gate | high: pinned torchaudio pipeline, chunking and beam shape read from the F10 gate |
| state graph | known before writing Arm R: 13 tensors, 6 storage groups, one shared (LSTM flat weight) | known before writing Arm R: 150 tensors, ~126 storage groups, 3 shared, count varies per boundary |
| Ray/SQLite | high with both; no learning curve was paid | same |

## Ray-side wall clock

| span | UTC | minutes | what |
|---|---|---:|---|
| start | 10:43 | — | protocol v2 frozen and committed; no Arm R code existed |
| environment | 10:34–10:41 | 7 | pinned venv, ray 2.57.0 installed, overlay resolved, `torch.save` alias-fidelity probe |
| Arm R shared (`ray_transactional.py`) | 10:43–10:52 | ~9 | bounds, encode/decode, step and request identity, SQLite WAL metadata service, two-phase actor, client driver |
| Arm R `rnn_word_lm` | ~2 | 2 | `step`, `capture`, `restore`, `declare` |
| Arm R `emformer_online_asr` | ~2 | 2 | `step`, `capture`, `restore`, `declare` |
| Arm D driver + worker (shared) | 10:52–10:58 | ~6 | subprocess worker holding the store and registry, frame transport, wire-form restore |
| harness, oracle, refusal taxonomy | 10:58–11:04 | ~6 | one case set, both arms |
| debugging both arms to green | 11:04–11:12 | ~8 | see below |
| plants + non-vacuity | 11:05–11:12 | ~7 | 14 Arm R plants, 3 Arm D plants, catalogue and runner |

**Ray-side workload-specific time is the two 2-minute spans**: writing `step`,
`capture` and `restore` for each workload once the shared layer existed. That is
the figure comparable to "one engineer-day per workload", and it is far under it.
The shared layer took ~9 minutes and is a one-time cost, reported separately per
§5.

Everything else in the table is harness or Arm D plumbing and belongs to neither
arm's marginal cost.

## Defects found while getting to green, in order

Recorded because they are the honest content of "debugging both arms":

1. **Ray workers could not import the adapter modules.** Fixed by putting the
   directory on `PYTHONPATH` before `ray.init` (`init_ray`), not by a `runtime_env`
   per actor.
2. **Arm R was charged for bytes it never moved.** The first version counted the
   captured blob (56 MB) as transport. The blob stays in the actor, exactly as
   Djinn's continuation stays in its worker's store. Split into `transport_bytes`
   and `capture_bytes`; neither arm is charged for bytes it does not move.
3. **Arm D's restore path was reconstructing metadata.** `restore_continuation`
   resolves `TensorRef`s into live tensors, so round-tripping its output would
   have to guess the names back and a wrong guess would silently change the
   storage graph. Replaced with the frozen `encode_continuation` /
   `decode_continuation` wire form, which is what §2.1 specifies anyway.
4. **Two actor-scope plants silently did nothing.** Ray's generated actor class
   does not resolve patched class attributes, so `Class.method = ...` plants were
   applied and had no effect -- the case still passed. Found by running the plant
   and seeing a pass where a failure was required, which is the plant mechanism
   catching a defect in itself. Fixed by patching module-level functions
   (`published_state`) or moving the plant to driver scope (`r_no_abort`).
5. **Two worker-scope plants patched the wrong module object.** The Arm D worker
   runs as `__main__`, so `import arm_d_worker` inside a plant created a *second*
   module and patching its `Worker` class changed nothing. Same failure mode as (4),
   found the same way. Worker plants now receive the live module.
6. **Djinn's registry refused the first Arm D alias plant.** Wrapping the
   transition in a nested function made it a closure, and closures are
   inadmissible: *"its behaviour depends on captured cells that the deployed
   artifact does not determine."* That is Djinn's identity discipline working as
   designed; the plant was rewritten as a module-level function reading a module
   global.
7. **A bound-raising plant enlarged the probe that tested it.** `r_no_bounds` sets
   `MAX_TENSORS` to `2**30`, and the decoder probe sized itself as
   `MAX_TENSORS + 1` -- so it tried to build a billion tensors. Probe sizes are now
   literals chosen to exceed both arms' real limits and nothing more.
8. **One plant covered three matrix rows.** Switching off the receipt table breaks
   rows 13, 14 and 15 at once. The registry took a single `row`, so two rows would
   have been reported as unplanted. Changed to `rows: list[int]`; inventing extra
   plants to make the count come out would have reported more demonstrations than
   were made.
9. **A planted defect must fail a case, never crash the child.** With receipts off,
   the retry cases raised out of the harness instead of being recorded as failures.
   The retry and restart paths are now caught and recorded.

## Discarded runs

Neither was sealed and neither path was reused. Both partial outputs were moved out
of the repository with a `WHY_DISCARDED.txt`.

| attempt | artifact path | why |
|---|---|---|
| 1 | `g4_ray_substitution_20260817_4c71563` | the plant registry changed from `row=` to `rows=` during phase 3, so the parent process held stale code |
| 2 | `g4_ray_substitution_v2_20260817_4c71563` | defect (7): the `r_no_bounds` plant enlarged its own probe |
| 3 | `g4_ray_substitution_v3_20260817_4c71563` | **the reported run** |

Each of the seventeen plants was additionally dry-run individually before the third
attempt, which is how (5) through (9) were found. A plant catalogue that had only
ever been executed as part of a full run would have reported five demonstrations
that were not made.
