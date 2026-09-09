# F13 — DQN executed on the RTT path (Phase A-2)

Status: **prospectively frozen**, 2026-08-17, before the adapter was written.

## 1. What this closes

F12 tested state **representation** and I presented it with the weight of an
end-to-end result. It was not one: for DQN and BoTorch a continuation was built
and validated, and **no registered transition was ever run**. Phase A specified
"build RTT adapters and run each against the same six-axis oracle as F10/F11",
and that was substituted for a probe without the deviation being flagged.

This builds the adapter Phase A asked for, and runs a stronger experiment than
either the plan or F12 specified.

## 2. Design — three runs, and the control is the point

A single DQN continuation is captured after warm-up. A native arm advances ten
boundaries from it. Then the same continuation is executed on the RTT path
**twice**:

| run | RNG handling | expected | what it establishes |
|---|---|---|---|
| **B1** | global RNG explicitly restored alongside the continuation | **six axes MATCH** | the adapter is correct and **the RTT path can execute DQN** |
| **B2** | RNG *not* restored — the continuation alone | **outputs MISMATCH** | the continuation alone is insufficient; this is the failure the refusal prevents |
| **A** | `generators_consumed` declared | **refused** on the real path | the contract stops B2 from ever happening silently |

**B1 is the control and it carries the weight.** Without it, a B2 mismatch is
indistinguishable from a bug in my adapter. With it, B2 isolates exactly one
variable: whether RNG travelled with the continuation.

This is a stronger demonstration than F12's T3, which used the *native* machinery
and therefore said nothing about whether the contract could run DQN at all.

## 3. What the transition must reconstruct

Bound registered content: the `DQN` class, one environment object, and the
hyperparameters. Carried in the continuation:

- policy and target parameters;
- **AdamW moment tensors**, reloaded through `load_state_dict`;
- the **replay buffer**, including terminal `next_state` as a metadata null and
  its **124 aliased pairs**;
- the current state tensor, `steps_done`;
- the environment's internal floats, `steps_beyond_terminated`, and **its two
  object-local `np_random` bit-generator states**.

That last item is the one F12 flagged as plausible-but-untested, and it is the
main executability risk: if a live gym environment cannot be reconstructed from
carried metadata, B1 fails and the finding is that the contract cannot express
this workload for a reason **other** than RNG.

## 4. Acceptance

**B1 must match on all six axes** — outputs, final state, metadata, alias, no
gradient state, independent objects. If B1 fails, that is the result: DQN is
refused by the RTT contract for a newly identified mechanism, and the F12
headline is wrong in a way the scope correction did not anticipate.

**B2 must mismatch on outputs.** If B2 *matches*, the RNG exclusion is
over-strict on the contract path and DDR D4 should be revisited.

**A must refuse** at the site the declaration reaches.

## 5. Also in scope — the classification F12 got too broad

Run **T1 (expressibility only)** for `sd15_ddim` and `pyg_tgn`. Their missing
native arm blocks T3 and the six-axis oracle; it does **not** block asking
whether their state is carryable, which needs no reference. F12 called them
"untestable" wholesale, which was too broad.

Both are expected to be expressible and neither will be admitted, because
admission needs an oracle they cannot supply. Recorded either way.

## 6. Pre-registered expectations

B1 matches; B2 mismatches on outputs at the first boundary; A refuses. The
environment reconstruction works.

The genuinely uncertain one is **B1's alias axis**: the replay buffer's aliased
pairs must survive a round trip through the continuation *and* through my
reconstruction of the `Transition` namedtuples. Two earlier adapters destroyed
exactly this sharing with a stray `.clone()`. If B1 fails, alias is where I
expect it.

## 7. What this cannot establish

Admission is not value — the screen places DQN far outside the parking case.
This is expressiveness and executability only. No performance claim is
authorised, and no timing from these runs may be quoted.
