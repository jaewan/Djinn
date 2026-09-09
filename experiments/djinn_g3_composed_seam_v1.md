# G3 — does composing the incumbents leave a seam?

Status: **prospectively frozen**, 2026-08-17, before the harness was written.
Phase G of `DJINN_IMPROVEMENT_PLAN.md`. **This is the load-bearing experiment for
the C3 thesis.**

## 1. Why this decides the thesis

G1 established that Djinn's three properties live in three domains and that **no
single incumbent spans them**. So the claim is a *conjunction*. A conjunction
claim is only worth making if the conjunction is **necessary** — that is, if
assembling the three incumbents yourself leaves a gap.

If a competent team can compose DCP + a content hash + an idempotency key and get
the same guarantees, Djinn is a convenience, not a contribution, and this project
should say so.

## 2. The composed baseline

Built as a competent team would, not as a strawman:

- **state** — `torch.save` in a single call over the whole structure. G1 showed
  this preserves aliasing, so the baseline gets the *strongest* available option
  on the axis where it can win.
- **identity** — a SHA-256 content hash of the model weights, checked before
  serving. This is the D2 defence, present.
- **execution** — an idempotency key, so a retry does not re-execute. This is the
  D3 defence, present.

**Every individual defence from F14 is in the baseline.** That is the point: the
question is not whether each property can be had, but whether having all three
*separately* is the same as having them *jointly*.

## 3. The two seams under test

**S1 — the idempotency key does not cover the request.**
The ordinary pattern is a client-generated key, or a key derived from the
operation id. It does not cover *which state the operation expected to act on*.
So a **second, different** request submitted under the same key is answered with
the first one's stored result.

*Precedent, in this project's own code:* Section 9 blocker 1 — "keying on the
transition identity alone let a second request that differed only in its inputs
be answered with the first one's outcome". Djinn's fix folds the complete request
— including `expected_versions` and the inputs — into the digest the receipt is
keyed on.

**S2 — state and identity are each valid, and mutually inconsistent.**
The content hash validates *the model*. The checkpoint validates *the state*.
**Nothing ties them to each other.** So state produced under model M1 can be
restored into a serving path running model M2, and **both local checks pass**
while the combination is wrong.

This is the classic composition failure: local invariants hold, the global one
does not. Djinn's continuation carries `session_id`/`continuation_id`, the
transition digest covers the bound model, and the request digest ties state
versions and transition identity together in one key.

## 4. What is measured, per seam

1. **Does the composed baseline accept it** — yes/no.
2. **Is it silent** — does any of the three defences raise.
3. **Does Djinn refuse or get it right.**

A seam counts only if the composed baseline accepts silently *and* Djinn refuses.

## 5. Pre-registered expectations

S1: the composed baseline replays the stale result silently; Djinn raises a
collision. **Confident** — I have already seen that collision fire in this
session, in F12's probe, when transition ids were reused with different inputs.

S2: **genuinely uncertain.** It depends on whether a natural implementation of
"check the weight hash, then load the checkpoint" has anywhere to notice the
mismatch. If a competent baseline *does* catch it — for instance by recording the
model hash inside the checkpoint, which is a fairly obvious thing to do — then S2
is not a seam and the finding is that composition suffices for this property.
That would be a genuine narrowing and must be recorded as one.

## 6. Outcomes and what each licenses

- **Both seams fire** — the conjunction is necessary; composition is not
  equivalent. This is the strongest available support for C3.
- **Only S1 fires** — the contribution is exactly-once *over versioned state*,
  which is narrower than "correct state migration" and must be stated that way.
- **Neither fires** — composition suffices, and **C3 is not a contribution**.
  The project should record that and stop, rather than argue about convenience.

## 7. What this cannot establish

Two seams are not a proof of non-composability; there may be others, and there
may be compositions that close these. It is single-process and single-device, at
toy scale (Phase H is still open).

And it says nothing about whether anyone *wants* the conjunction. Demonstrating
that composition leaves a gap is not the same as demonstrating that the gap
matters to a real deployment — that remains unestablished for every workload the
screen examined.
