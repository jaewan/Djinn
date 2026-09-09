# F13 — DQN executed on the RTT path: results (Phase A-2)

Date: 2026-08-17. Protocol: `experiments/djinn_f13_dqn_rtt_execution_v1.md`,
frozen before the adapter was written. Artifact:
`artifacts/asplos/f13_dqn_rtt_20260817`.

## Verdict: executable; refused as shipped for `rng_not_carried`

| run | result |
|---|---|
| **B1** — RTT path, RNG restored alongside the continuation | **PASSED all axes** |
| **B2** — RTT path, continuation alone | **diverges at boundary 0** |
| **A** — `generators_consumed` declared on the request | **refused** |

**B1 is the result that matters.** It establishes what F12 could not: **the RTT
contract can execute DQN.** Ten boundaries ran through
`execute_registered_transition`, and outputs, final state, alias signature and
gradient-exclusion all matched the native arm.

## What B1 proves, item by item

The transition had to reconstruct, from a continuation, everything a DQN training
step needs:

- **policy and target parameters** — loaded into bound skeletons;
- **AdamW moments** — reinstated through the optimizer's own `load_state_dict`;
- **the replay buffer** — 448 storage groups with **134 shared, 134 aliased
  pairs**, identical between arms. This was the axis I pre-registered as most
  likely to fail, because two earlier adapters destroyed exactly this sharing
  with a stray `.clone()`. It held;
- **a live gym environment** — its internal floats, `steps_beyond_terminated`,
  and **both object-local `np_random` bit-generator states**, pushed back into a
  bound env object each boundary.

That last item was the executability risk F12 named and did not test. **A
simulator is not a tensor, and it travelled as metadata successfully.** There is
no executability blocker behind RNG.

## The F12 claim, now properly supported

F12's scope correction narrowed the headline to "RNG is the only *known* blocker,
on the evidence of state expressibility". B1 lifts that restriction:

> **RNG is the only blocker for DQN, on the evidence of both representation and
> execution.** With RNG supplied out of band, the contract runs the workload and
> matches the native arm exactly.

And B2 shows why the refusal is not pedantry. The same continuation, executed on
the same path with RNG *not* supplied, **diverges at the first boundary**. The
contract refusing is the difference between a wrong answer and no answer — now
demonstrated on the contract's own path rather than by proxy.

## A defect found: the refusal is deferred on the write path

`seed_continuation` does **not** call `validate_continuation`. A continuation
declaring `generators_consumed` is therefore accepted into the store and only
refused later, on the first `join_continuation`.

Safety is intact — nothing can ever execute from it, because every read path
validates. But **the store accepts state it can never use**, and a caller gets no
error until execution is attempted. This is the write-path/read-path trust split
the architecture review describes, showing up as a fail-fast gap rather than a
safety one. Worth closing; not urgent.

## Three bugs in my own adapter, and what each taught

1. **Mixed-device continuation refused.** AdamW keeps `step` as a **0-dim CPU
   tensor** while its moments live on the GPU, so a naive capture spans device
   classes. The contract refused rather than silently flattening — correct, since
   flattening changes placement semantics. Fixed by carrying scalars as metadata
   floats. *This is a real interaction worth knowing: optimizer state is not
   uniformly on the compute device.*
2. **`TensorRef` is an encode-side type.** On decode the metadata system resolves
   a ref into the tensor it names, so the transition receives tensors, never
   refs. I wrote reload code expecting refs.
3. **A `torch.Tensor` has a `.name` attribute, and it is `None`.** So
   `tensors[entry[f].name]` silently became `tensors[None]` and raised
   `KeyError: None` rather than an `AttributeError` pointing at the real mistake.
   A sharp edge worth remembering.

None of these were contract defects; all three were mine, and two of them were
caught by the contract refusing me.

## Correctness gates

CPU suite 1078 passed (same 5 pre-existing failures); v3 gate summary digest
byte-identical at `9fdf5e36…`.

## Still open from the F13 protocol

The protocol also placed **T1 expressibility for `sd15_ddim` and `pyg_tgn`** in
scope, on the grounds that a missing native arm blocks the oracle but not the
question of whether their state is carryable. **That was not run.** Both require
re-running their workloads to obtain live state — SD1.5 needs the diffusers
pipeline and model weights, TGN needs its dataset — and neither was attempted
here.

Recording it as outstanding rather than quietly dropping it: F12 was corrected
for over-broad classification of exactly these two workloads, and leaving the
follow-up undone without saying so would repeat the pattern in a smaller way.

## What this does not establish

Admission is not value. The screen places DQN far outside the parking case, and
its whole continuation is 0.34 MiB. This is expressiveness and executability
only; no performance claim is made and none is authorised.
