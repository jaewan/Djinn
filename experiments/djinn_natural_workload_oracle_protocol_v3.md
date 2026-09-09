# Djinn natural-workload oracle protocol v3

Status: **prospectively frozen**. Written and committed before the v3 adapters
exist and before any v3 outcome has been observed.

Scope: this document supersedes **§5 (the native oracle) and §6 (what is
compared)** of `experiments/djinn_six_natural_workloads_protocol_v2.md`. Every
other section of v2 — question and scope (§1), selection and per-workload
freezes (§3), runtime identity (§4), per-boundary inventory (§7), structural
opportunity (§8), the six outcome axes (§9), terminal statuses (§10), reducer
rejection classes (§11), comparison gating (§12) and artifact rules (§13) —
is retained unchanged and by reference.

v2 is not repaired in place. It remains committed as the historical record.

## 0. Why a new oracle protocol

v2's oracle was written per adapter, and two adapters compared less than they
inventoried. Both defects were found by audit, not by the harness:

* `emformer_online_asr` never called the shared comparison helper. It built its
  own result and its own pass flag, compared **no final state** and **no
  non-tensor metadata**, and used one decoder object for both arms — so the
  decoder half of its alias signature compared an object with itself.
* `dqn_cartpole` restored into the **same** environment and replay objects the
  transition closure captured, and its compared state omitted replay contents
  and environment state entirely.

A third defect was found only after the oracle was made mandatory and DQN's
replay buffer was actually compared: **the restore destroyed the buffer's alias
topology**. Natively, `memory[i].next_state` *is* `memory[i+1].state` — one
object pushed into consecutive transitions, giving 134 aliased pairs. After a
byte round trip followed by a per-field `.to(device)`, only the 5 pairs created
after the restore survived. The contents round-tripped; the topology did not.

v3 therefore fixes the *mechanism* rather than the individual adapters: an
adapter must not be able to express these mistakes.

## 1. Acceptance seed

**Acceptance seed: `2026081531`.** Later block seeds, gated by §12 of v2:
`2026081532`, `2026081533`, `2026081534`, `2026081535`.

These are new. No outcome at any of them has been observed at authoring time.
They deliberately differ from v2's `2026081521`, whose outcomes are known;
reusing it would let an observed result influence a supposedly prospective gate.

## 2. Three arms, and how the restore arm must be built

Unchanged from v2 in shape: a **native uninterrupted** arm, a **snapshot**
serialized to real bytes at the pause boundary, and a **restore** arm that
consumes those bytes and completes the remaining boundaries on the same inputs.

What v3 makes explicit is how the restore arm is constructed:

> **R1. Every stateful object the transition touches must be newly constructed
> in the restore arm.** Not reused, not `deepcopy`d, not mutated in place from
> the native arm's object. This includes the model, the optimizer, the
> scheduler, the decoder, the environment, the replay buffer, and any container
> the transition closure captures.

> **R2. Sharing is checked, not trusted.** The harness compares the two arms'
> root objects by identity and fails the oracle if any root is the same object
> in both. Reviewing for this was tried and did not work.

Immutable content is exempt from R1 and named in §4.

## 3. What is compared

Every axis below is computed by the harness. **An adapter may not compute the
verdict.** The verdict is the conjunction of all axes plus an empty `Unknown`
set plus no side effects.

| Axis | Rule |
|---|---|
| `arm_components` | both arms expose the same root names |
| `arm_independence` | no root object is shared between arms (R2) |
| `completeness` | the `Unknown` set is empty (§4) |
| `outputs` | length-checked; numeric compared at `rtol=1e-5, atol=1e-6`, non-numeric compared exactly |
| `final_state` | every tensor reachable from the roots, by dtype, shape and value |
| `rng` | CPU, CUDA, Python and NumPy generator states, plus any application generator |
| `metadata` | all non-tensor state, compared deeply; NumPy arrays compared by value |
| `alias` | the storage partition and every `(dtype, shape, stride, storage_offset)` |
| side effects | none, or the workload records `unsupported_side_effects` |

> **R3. The compared roots are the same mapping the per-boundary inventory was
> taken from.** One mapping, used for both. A component cannot be inventoried
> and then left out of the comparison, which is how the beam hypothesis and the
> replay buffer went untested.

> **R4. Alias fidelity is required, and it must survive device placement.**
> Restoring tensors that shared a storage as independent allocations is a
> failure even when their contents are identical. A per-tensor `.to(device)`
> over a deserialized structure does exactly that and is non-conforming: the
> restore must map each distinct source storage once and rebuild views over it.

## 4. Immutable registered content vs Unknown

v2 had one bucket for anything not carried, and Emformer's sentencepiece token
processor landed in `Unknown`, which correctly blocked a pass but described it
wrongly: the token processor is a fixed asset, not mutable continuation state.

v3 splits the bucket:

* **Immutable registered content** — fixed assets a transition reads but never
  mutates: model weights, tokenizers, vocabularies, test problems. Exempt from
  R1, because constructing a second copy proves nothing about continuation
  fidelity. Its **identity must be recorded** (a digest or a pinned bundle
  name), and the adapter must demonstrate immutability by digesting it at the
  first and last boundary and showing the digest unchanged.
* **`Unknown`** — anything that is or may be mutable and cannot be captured.
  A non-empty `Unknown` set still forces `incomplete_native_oracle`.

Declaring something immutable without the unchanged-digest evidence is not
permitted.

## 5. Terminal status is derived

The harness computes the terminal status from the oracle. An adapter may not
label a workload `unsupported_contract` when its oracle did not pass; §10 of v2
reserves that status for a workload whose native oracle passed. `admitted`
likewise requires a passing oracle.

## 6. Per-workload rebuild requirements

Only the two workloads whose adapters are being rebuilt are specified here. The
other four inherit §2–§5 unchanged.

### 6.1 `dqn_cartpole`

* Restore arm constructs a **fresh** `gym.make("CartPole-v1")`, a fresh
  `ReplayMemory`, fresh policy/target networks and a fresh optimizer. The
  transition must take these as arguments, not capture them from an enclosing
  scope, so the fresh objects are genuinely the ones used.
* The snapshot carries the full environment state — state vector,
  `steps_beyond_terminated`, and both bit-generator states — and the complete
  replay buffer.
* The replay restore must preserve the buffer's alias partition (R4).
* Compared roots include the replay buffer and the environment state.

### 6.2 `emformer_online_asr`

* Restore arm constructs a **fresh** decoder and a fresh streaming feature
  extractor from the pinned bundle.
* The token processor is declared **immutable registered content** (§4) with its
  identity recorded and its digest shown unchanged across boundaries.
* Compared roots include the full beam: every hypothesis's tokens, score,
  predictor output and per-layer state, plus the streaming caches.

## 7. Artifacts

v2 §13 applies unchanged: a fresh never-reused directory, sealed with a
canonical manifest the reducer verifies. A v3 run records this protocol's path
and commit alongside v2's, since it inherits most of v2.
