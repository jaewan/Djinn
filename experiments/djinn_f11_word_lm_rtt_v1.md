# F11 — `rnn_word_lm` through the registered-transition path

Status: **prospectively frozen**, 2026-08-17, before the adapter was written.

## 1. Why this workload, and why now

`DJINN_PARKING_VALUE_SCREEN.md` applied a two-quantity screen to all six pinned
workloads. **`rnn_word_lm` is the only one that opens**, needing ~213 concurrent
sessions against Emformer's structurally unreachable 0.045%. Emformer was the
wrong candidate: its duty cycle has a floor of 22.2% because a streaming session
never stops.

`rnn_word_lm` is also refused by the StateProgram contract for a reason the RTT
extension may not share:

> "the transition requires backward, gradient clipping, and an in-place SGD
> update; StateProgram is a flat `aten::` DAG with detached outputs and cannot
> express them."

RTT executes arbitrary Python. `loss.backward()` is arbitrary Python. Emformer
was refused by StateProgram and admitted by RTT; whether the same holds here is
untested, and it is the only live positive hypothesis this project has.

## 2. Why this is a harder test than F10

For Emformer the model was **immutable registered content** — 293 MiB of weights
that never move — and the continuation carried 4.5 MiB of streaming state. Here
**the weights are the mutable state**: the transition updates every parameter in
place, so the continuation must carry the model itself, ~53 MiB.

That exercises parts of the contract F10 never touched:

- a continuation whose payload is dominated by parameters rather than activations;
- **LSTM flat weights**, where `nn.LSTM` may hold several parameters in one
  storage — exactly the alias case F2 exists for, now on the real path;
- gradients, which are *not* state and must not be carried;
- an optimizer step expressed inside a registered transition.

## 3. Design

**Registered content (bound, not carried):** the `RNNModel` class from the pinned
upstream checkout, the corpus and its `train_data` tensor, `criterion`, and the
hyperparameters `bptt`, `lr`, `clip`. These are fixed for the run and are
declared through `binds` so they enter the transition identity.

**Carried state:** every model parameter by name, plus the LSTM hidden pair.
Metadata carries the step index.

**Inputs:** none. The batch is a slice of the bound `train_data` selected by the
step index, exactly as the native transition does.

**The transition** loads the carried parameters into a module skeleton under
`no_grad`, runs forward → loss → `backward` → `clip_grad_norm_` → in-place SGD,
and returns the updated parameters and detached hidden state. Gradients are
deliberately **not** returned: they are recomputed each step and are not state.

## 4. Acceptance — the same six axes as F10

Native arm and RTT arm run from one shared post-warm-up state, with the RTT arm
using an **independently constructed model**, never a deepcopy. Admission
requires all six:

1. `outputs` — the per-boundary loss sequence, exactly equal;
2. `final_state` — every parameter and hidden tensor within `rtol=1e-5,
   atol=1e-6`;
3. `metadata` — step index and scalars;
4. `alias` — storage-partition digest identical between arms;
5. no gradient tensors present in the restored continuation;
6. the run is reproducible under the frozen seed.

**Floating-point non-associativity is the expected failure mode**, not a
formality. This transition does backward and a norm-clipped update; if the two
arms diverge it will show here first, and a mismatch is a **negative result about
contract admissibility**, recorded as such, not a bug to tune away with looser
tolerances. Tolerances are frozen at the values above, matching F10.

## 5. Possible outcomes, all recorded

- **ADMITTED** — the contract expresses a training transition. The admission axis
  moves from 0/6 to 1/6 and the project has, for the first time, a workload with
  both admission and a value case that survives the screen.
- **REFUSED, mechanism identified** — e.g. flat weights not reconstructible,
  gradient state leaking into the continuation, or numeric divergence. This
  sharpens the expressiveness negative with a second, independent instance.
- **REFUSED, mechanism not identified** — recorded as unresolved; no tuning.

## 6. What this does not establish

Admission is not value. Even if F11 admits, the value case still requires a
deployment with ~213 concurrent per-tenant training sessions at low duty cycle,
which is a **deployment assumption this project has not justified** and which the
screen explicitly refuses to assume. F11 tests expressiveness only.

No performance measurement is authorised here. The transport endpoint remains
unqualified and no timing from this run may be quoted as a result.
