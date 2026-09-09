# F14 — correctness differential against conventional checkpointing: results

Date: 2026-08-17. Protocol:
`experiments/djinn_f14_correctness_differential_v1.md`, frozen before the harness
was written. Artifact: `artifacts/asplos/f14_differential_20260817`.

## Result: 3 of 3 differentials counted

A differential counts only when **all three** hold: the conventional arm fails,
the failure is **silent**, and Djinn refuses or gets it right.

| | conventional fails | silent | Djinn correct | counts |
|---|---|---|---|---|
| **D1b** cross-component alias loss | yes — 6 storage groups → **7** | yes | preserved at 6 | **yes** |
| **D2** stale name-keyed model cache | yes — serves old weights | yes | digest separates | **yes** |
| **D3** double-applied step on retry | yes — **−1.0** vs expected **−0.5** | yes | applied once | **yes** |

This is the project's first result that is a *benefit* rather than a capability.
It owes nothing to a speedup, which is fortunate, because the measurements say
there isn't one available here.

## The sub-case that did *not* count, and why it matters

I predicted D1 would fire on an `nn.LSTM`'s flat weights. **It did not.** A
`state_dict` saved and reloaded into a fresh module preserves the sharing — 1
storage group in, 1 out — because a fresh `nn.LSTM` builds its **own** cuDNN flat
buffer and `load_state_dict` copies values into it. **Topology there is a
property of module construction, not of the checkpoint.**

My premise was wrong and the corrected version is narrower and truer: the aliases
this project actually lost were never intra-module. They **span objects** —
`memory[i].next_state` *is* `memory[i+1].state`, and the agent's current state
*is* `memory[-1].next_state`. No `state_dict` covers that, and the ordinary
idiom of saving components separately (a replay buffer and an agent state in two
files is entirely normal in RL codebases) gives each its own memo and severs the
sharing.

That is verbatim the v3 DQN defect (memo O1), and it is what D1b measures:
**6 groups become 7, every value bit-identical, nothing raised or warned.**

Reporting D1a as a non-differential is the point. A version of this experiment
that only reported D1b would look stronger and be less honest.

## What each differential shows

**D1b — silent alias-topology loss.** Values identical, topology wrong, no
warning. Four of six oracle axes pass a continuation with this defect; only the
alias axis separates it.

> **Correction on scrutiny.** This memo originally claimed the consequence was
> that "a restored agent's replay buffer stops being consistent with its current
> state". **That is wrong for this workload.** A DQN replay history is read-only
> after restore — nothing writes through those tensors — so severing the alias
> leaves behaviour bit-identical. The measurable costs here are storage
> duplication (132 pairs of a (1,4) float32 tensor: about **2 KB**, negligible)
> and the loss of a property the oracle checks. **D1b as run demonstrates
> detection, not damage.**
>
> Alias loss bites for real when the shared state is *mutable*. The canonical
> case is **tied embeddings** — an LM whose input embedding and output projection
> are one tensor. Sever that in a checkpoint and a training update through one
> stops reaching the other, so the two copies **drift apart** and the restored run
> diverges from the original. That is a behavioural consequence, not an
> accounting one, and it is the demonstration D1 should have used. Recorded as
> the obvious follow-up rather than quietly restated.
>
> **RESOLVED — F15**, `artifacts/asplos/f15_tied_weights_20260817`. Two arms
> starting from **byte-identical** weights, differing only in whether the input
> embedding and output projection share one storage. Step 0 losses match exactly
> (13.82011); the untied arm **diverges at step 1** and reaches a gap of 1.599
> over 25 steps. The conventional path — a `state_dict` loaded into a model
> constructed without tying — comes back **silently untied**, because a
> `state_dict` records values and not the fact that two entries were one tensor.
> Djinn's partition is preserved. That is alias loss with a behavioural
> consequence, which D1b did not have.

**D2 — stale weights under a name-keyed cache.** Framed precisely, this shows
that content addressing **removes a discipline requirement** rather than catching
a bug: if revisions are treated as immutable, the failure cannot occur. The
differential is that Djinn makes the failure impossible instead of relying on an
operator convention holding. That is a weaker and more honest claim than
"catches wrong weights", and it is the one the evidence supports.

The realistic shape: an
artefact is updated in place — a fine-tune, a merged adapter, a re-pushed tag —
while its `(name, revision)` coordinate stays the same. A cache keyed on that
coordinate has no way to notice and serves the old weights. A content digest
separates them, and **identical content still collides deliberately**, which is
the property that keeps a content-addressed cache useful rather than merely
strict.

**D3 — double-applied training step.** A client submits a step, the
acknowledgement is lost, it retries; that is simply what an at-least-once channel
does. Without a server-side record of what was already applied, the step runs
twice: **−1.0 where one step gives −0.5.** For training this is silent corruption
of the run, not a crash. Djinn replays the receipt and the state advances once.

## Fairness, and the limits of the claim

The baselines are ordinary idioms, deliberately not strawmen. D1's uses
`torch.save` on live objects, which *does* record shared storages once within a
single call. D2's cache keys on name **and** revision. D3's client retries
because that is correct behaviour for its channel.

What each lacks is the specific defence under test — because a baseline with that
defence bolted on is Djinn with extra steps.

So the claim is bounded, and the bounds are not decoration:

- **"Conventional tooling cannot do this" would be false.** A careful engineer can
  prevent all three by hand: save components in one call, hash the weights, add an
  idempotency key. The claim is about **what the default path yields, and that the
  failure is silent when it yields the wrong thing.**
- **This is not a frequency estimate.** Three defect classes, each encountered *in
  this project's own code*, written by people trying to be careful — that is
  evidence they are easy to hit, not a measurement of how often they occur in the
  wild.
- **Three classes, one shape each, single process, single device.** No claim of
  generality beyond that.

## What this changes

Djinn now has a positive claim that does not depend on performance:

> The contract turns three silent, independently-recorded failure modes —
> cross-component alias loss, stale content under a name-keyed identity, and
> double application under retry — into preserved topology, a refused collision,
> and an exactly-once result.

Combined with F10/F11/F13 (three workloads executing with byte-identical six-axis
oracles, including training with an optimizer step and RL with a live simulator),
and with the screening criterion that says *when* state migration can pay, this
is a coherent contribution that does not require the speedup the measurements
say is unavailable.

It is evidence for **Phase C option C3** — correctness and isolation as the
thesis — and that decision is now better supported than when the plan proposed it.

## What it does not license

No performance claim. No claim that these failures are common. No claim of
necessity. And admission is still not value: the screen continues to place five
of six workloads outside the parking case, and nothing here changes that.
