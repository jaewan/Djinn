# G1 — do the incumbents already prevent the three failure modes?

Date: 2026-08-17. Protocol: `experiments/djinn_g1_prior_art_baselines_v1.md`,
frozen before the harness was written. Artifact:
`artifacts/asplos/g1_prior_art_20260817`.

## Result: the claim shrinks, and gets sharper

| system | D1b alias fidelity | D2 identity | D3 exactly-once |
|---|---|---|---|
| `torch.save` (one call, whole structure) | **prevents** | out of scope | out of scope |
| `safetensors` | **fails loudly — refuses to save** | out of scope | out of scope |
| `torch.distributed.checkpoint` | **does not carry** | out of scope | out of scope |

**3 in-scope cells; 1 already prevented by an incumbent.**

This is what the phase was for. Running it before a write-up rather than after
means the claim is narrowed by evidence instead of by a reviewer.

## What each result means

**`torch.save` in a single call already preserves the aliasing.** Pickle
memoisation records a shared storage once, so the whole structure round-trips
with its partition intact. F14's D1b failure required components saved
*separately* — which is the ordinary idiom for large checkpoints, but it is a
choice, not a constraint. **D1b is therefore a differential against a common
practice, not against the tool's capability**, and must be stated that way.

**`safetensors` refuses outright.** It raises rather than saving:

> *"Some tensors share memory, this will lead to duplicate memory on disk and
> potential differences when loading."*

This is the most informative cell in the table. The incumbent **knows about the
problem** and its design answer is *"don't do that"*. Djinn's answer is *"carry
it faithfully"*. Both are principled; they are different positions, and the paper
must present it as a design disagreement rather than as safetensors getting
something wrong.

**DCP does not carry topology at all.** Its `load` writes into tensors the
*caller* allocated, so the restored partition is whatever the caller built — 6
storage groups became 11 here purely because I allocated 11 separate targets. The
property is simply **not in the format**. That is the same structural fact that
made F14's `nn.LSTM` sub-case not fire: there, module construction supplied the
topology instead.

## The reframing this forces, and it is an improvement

F14 framed D1 as *"Djinn preserves aliasing, conventional tooling loses it."*
G1 shows that is too crude. The accurate claim is narrower and more distinctive:

> **Djinn carries storage topology as an explicit, checked part of the format.**
> `torch.save` preserves it as a *side effect* of pickle memoisation, and only
> within a single call. `safetensors` **refuses** structures that have it.
> DCP **delegates** it to whatever the caller allocates. None of the three treats
> it as a property to be recorded and verified on restore.

That is a real distinction and it survives the comparison. "We preserve aliasing"
would not have.

## The conjunction problem, now confirmed rather than suspected

**D2 and D3 are out of scope for both systems** — exactly as pre-registered.
A tensor serialisation format does not resolve models by coordinate, and neither
library has execution semantics at all. Scoring them down for that would be the
strawman the F14 protocol forbids, and they are recorded as `out_of_scope`, not
as failures.

So the structural worry in the revised plan is confirmed: **Djinn's three
properties belong to three different domains, and no single incumbent spans
them.** The claim is a *conjunction*, and the archived review brief already asked
whether such a conjunction is honest — it is, provided it is stated as one.

What a conjunction claim still owes: **evidence that composing the incumbents
leaves a seam.** DCP + a content hash + an idempotency key is a system a
competent team would build. Whether that composition has a gap is G3, and it is
now the load-bearing experiment for the whole thesis.

## A scoring error I caught in my own harness

DCP was first scored **`fails_loudly`**, because warnings were captured during
its save/load. Inspecting them, both said:

> *"torch.distributed is disabled, unavailable or uninitialized…"*

Nothing about aliasing. I had credited DCP with issuing a diagnostic it never
issued, on a property it says nothing about. The harness now counts only warnings
whose text pertains to the property under test, and DCP is scored
`does_not_carry`.

Two cheap lessons: *"was there a warning"* is not the same as *"was there a
warning about this"*; and the more favourable-to-Djinn scoring was the wrong one,
which is the direction an error is least likely to be noticed.

## Bounds

Two installed libraries are not the field. **TorchSnapshot, Orbax, Ray, and
CRIU-based GPU checkpointing remain unexamined** and are the G2 reading pass —
their competitor-table cells still carry `%TODO` citations the archived review
brief flagged. Nothing here says whether a *composed* baseline closes the gap.

And this is a fidelity comparison at toy scale: the structure under test is six
tensors of four floats. Phase H remains open.
