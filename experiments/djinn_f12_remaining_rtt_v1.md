# F12 — the four remaining workloads under RTT

Status: **prospectively frozen**, 2026-08-17, before any adapter was written.
Phase A of `DJINN_IMPROVEMENT_PLAN.md`.

## 1. Why

The admission picture is currently stated against two contracts with two
denominators: **0/6 under StateProgram**, and **"2 of 6 *tested*" under RTT**
(F10 Emformer, F11 word LM). "2 of 6 tested" is a weak number in either
direction. This completes it.

Refusals are worth as much as admissions here. What matters is naming the
**mechanism** of each refusal, because that is what says whether the contract is
too weak, correctly scoped, or too strict.

## 2. Testability precondition, applied first

A workload can only be tested for RTT admission if it has a **passing native
oracle**. Without one there is no reference for the RTT arm to be compared
against, and any "match" would be comparing two unreliable things.

| workload | native oracle | testable |
|---|---|---|
| `dqn_cartpole` | **passes** | yes |
| `botorch_closed_loop` | **passes** | yes |
| `sd15_ddim` | **fails** (`incomplete_native_oracle`) | **no — precondition** |
| `pyg_tgn` | none (`protocol_incompatible`, cannot run deterministically) | **no — precondition** |

`sd15_ddim` and `pyg_tgn` are recorded as **untestable by precondition**, not as
refusals. Reporting them as contract refusals would credit the contract with a
result the evidence does not support.

## 3. What is actually being asked of the two testable workloads

Both are refused by StateProgram largely for "Python control flow", which is
precisely what RTT executes — so that reason does not transfer. Their remaining
declared blocker in both cases is **RNG**, which the continuation contract
**deliberately** refuses (DDR §7 D4 / INV-8), at two independent sites:

- `validate_continuation` — a bundle declaring `generators_consumed` raises
  `UnsupportedContinuationState: … rng_not_carried`;
- `admit_transition` — a request declaring it raises `UnsupportedTransition`.

So the question is not "is the contract strong enough" but **"is its one
deliberate exclusion what blocks these, and is that exclusion justified?"**

## 4. The three-part test, per testable workload

**T1 — expressibility of everything else.** Build a continuation from the
workload's real state and validate it. For DQN that is policy and target
parameters, AdamW moments, the replay buffer *including its 132 aliased pairs*,
the current state tensor, `steps_done`, and the CartPole simulator's internal
floats as metadata. If this validates, every component except RNG is carryable
and the contract is **not** too weak for this workload.

**T2 — the refusal fires.** Declare `generators_consumed` and confirm both sites
refuse, with the documented reason.

**T3 — the refusal is load-bearing.** Run the restore arm from an identical
state **without** restoring RNG and compare outputs against the native arm. This
is the decisive one: DDR D4 chose "fail closed rather than run silently without
it", and T3 is what makes that a measured claim rather than a design preference.

- If outputs **diverge**, the refusal protects a real correctness property and
  D4 is empirically justified.
- If outputs **match**, the contract is refusing something that does not matter,
  D4 is over-strict, and that is a finding against the current design.

## 5. Pre-registered expectations

T1 passes for both. T2 fires for both. T3 diverges for DQN — epsilon-greedy
action selection and replay sampling both consume the Python generator, so a
different draw gives a different trajectory. T3 for BoTorch is **genuinely
uncertain**: the QMC sampler is quasi-random and its effect on the acquisition
argmax may be small enough that ten boundaries do not separate the arms. A match
there would not prove RNG irrelevant, only that this workload and horizon do not
expose it, and it would be recorded that way.

Recorded so they can be wrong.

## 6. Outcome classes, all recorded

- `admitted` — six axes match.
- `refused: rng_not_carried` — T1 passes, T2 fires, T3 diverges. The contract is
  correctly scoped and its exclusion is justified.
- `refused: rng_not_carried (over-strict)` — T1 passes, T2 fires, T3 **matches**.
  The exclusion blocks something that does not affect the outcome.
- `refused: <other mechanism>` — T1 fails. The named component is recorded.
- `untestable_by_precondition` — no passing native oracle.

## 7. What this cannot establish

Admission is not value; the screen already places all four of these workloads far
outside the parking value case. This is an expressiveness measurement only.

It also cannot say whether RNG *should* be carried. If T3 shows the exclusion is
load-bearing, that establishes the refusal is honest — not that carrying RNG
would be wrong, and not that it would be right. Deciding to carry RNG would be a
contract extension needing its own DDR, its own falsifiers, and a fresh argument
about reproducibility across restore.

No performance measurement is authorised. The transport endpoint remains
unqualified and no timing from these runs may be quoted.
