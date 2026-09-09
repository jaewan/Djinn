# F14 — correctness differential against conventional checkpointing

Status: **prospectively frozen**, 2026-08-17, before the harness was written.

## 1. What this is for

Every measurement in this project says the performance case is dead for the
workloads available: memory at capacity is 0.78% of the device, and the screen
disqualifies five of six workloads structurally. What the project *has*
demonstrated is that the contract executes real workloads with exact state
fidelity — F10 (streaming inference), F11 (LSTM training), F13 (RL with a replay
buffer and a live simulator).

That is a capability, not a benefit. **This experiment asks whether the
capability prevents failures that conventional tooling produces.** If it does,
Djinn has a positive claim that owes nothing to a speedup.

## 2. The fairness rule, and it binds

The baseline is `torch.save` / `load_state_dict` plus ordinary session handling —
**implemented as a competent engineer would write it under normal deadline
pressure**, not as a strawman.

Specifically: the baseline may use a single-file `torch.save` of a dict (which
*does* record shared storages once), may reload into a freshly constructed
module, and may key its model cache by name and revision. What it may not do is
have the specific defence under test bolted on, because then the experiment is
comparing Djinn to Djinn.

**The claim being tested is about defaults, not about ceilings.** A sufficiently
careful engineer can prevent every failure below by hand. The question is what
the ordinary path gets you, and whether the failure is *silent*.

Any result must state this explicitly. "Conventional tooling cannot do X" would
be false and must not be written.

## 3. The three differentials

Each is a defect class this project **actually encountered and recorded**, not a
hypothetical.

**D1 — silent alias-topology loss.**
State whose tensors share storage (an `nn.LSTM`'s flat weights; a replay buffer
where `memory[i].next_state is memory[i+1].state`) is checkpointed and restored.
*Measure:* whether the restored storage partition matches, and — critically —
whether the conventional path **reports anything**. Precedent: this project
severed the partition twice with a stray `.clone()`, producing bit-identical
values and a wrong topology that four of six oracle axes passed.

**D2 — wrong weights under a name-keyed cache.**
Two models with the same name and revision but different weights. A name-keyed
cache is asked for one and may serve the other.
*Measure:* whether the wrong weights are served, and whether anything notices.
Precedent: identity-coverage row 1 — a fingerprint that was unique and stable and
did not cover weight content.

**D3 — double-applied training step under retry.**
A training transition is submitted, the acknowledgement is lost, and the client
retries — the ordinary behaviour of any at-least-once channel.
*Measure:* whether the optimizer step is applied once or twice, i.e. whether the
restored state is the correct one-step-advanced state or a corrupted
two-step-advanced one.
Precedent: Section 9 blocker 1 — a receipt keyed on the transition alone answered
a different request with the first one's outcome.

## 4. Acceptance

For each differential, both arms run and the outcome is recorded in three parts:

1. **did the failure occur** on the conventional arm — yes/no;
2. **was it silent** — did anything raise, warn, or return an error;
3. **did Djinn prevent or detect it** — refused, or produced the correct result.

A differential *counts* only if the conventional arm fails **and** the failure is
silent **and** Djinn refuses or gets it right. Any other combination is recorded
as it falls.

**Pre-registered:** D1 and D3 will fail silently on the conventional arm; D2 is
less certain, because a competent name-keyed cache may include a config hash that
happens to differ. If D2's baseline catches it, that is recorded as a
non-differential and the claim shrinks to two.

## 5. What a positive result would and would not license

**Would:** the claim that Djinn's contract turns three silent, recorded failure
modes into refusals or correct results by construction.

**Would not:** any claim of performance, of necessity ("only Djinn can"), or of
generality beyond the three classes tested. It also would not establish that
these failures are *common* in practice — this project encountered all three, in
its own code, written by people trying to be careful, which is evidence but not a
frequency estimate.

## 6. Scope

Single device, single process, three defect classes, one workload shape each.
No timing is measured and none may be quoted.
