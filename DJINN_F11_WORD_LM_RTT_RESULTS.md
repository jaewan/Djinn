# F11 — `rnn_word_lm` through the registered-transition path: results

Date: 2026-08-17. Protocol: `experiments/djinn_f11_word_lm_rtt_v1.md`, frozen
before the adapter was written. Artifact:
`artifacts/asplos/f11_wordlm_20260817_8d62d86`.

## Verdict: ADMITTED

All six axes match.

| axis | result |
|---|---|
| `outputs` (10 losses) | **exactly equal**, not within tolerance |
| `final_state` | match — every parameter and hidden tensor |
| `metadata_step` | match |
| `alias` | **match** — digests identical |
| `no_gradient_state` | match — no gradient tensor in the continuation |
| independent models | true — the RTT arm builds its own, never a copy |

Continuation: **53.42 MiB over 6 storages, 13 tensors**, constant across all ten
boundaries.

## Why this matters more than F10

F10 admitted Emformer, whose model is **immutable registered content**: 293 MiB
of weights that never move while a 4.5 MiB continuation carries streaming state.
Here **the weights are the state**. The transition runs forward → `backward` →
`clip_grad_norm_` → in-place SGD, and the continuation carries the model.

So the contract now demonstrably expresses:

- a **training** transition, including a backward pass and an optimizer step;
- a payload dominated by **parameters** rather than activations;
- **gradients excluded** — recomputed each step, never carried, verified by an
  explicit axis rather than by inspection;
- **LSTM flat weights**: eight parameters in one cuDNN buffer, preserved as one
  storage on both arms.

This is the second workload admitted by RTT after being refused by StateProgram,
and it is refused for a *different* reason than Emformer — backward and an
in-place optimizer update, rather than dynamic beam control flow. Two independent
instances of "StateProgram cannot express it, RTT can" is a materially stronger
expressiveness claim than one.

## The failure that came first, and it was mine

The first run failed on **exactly one axis: alias.** Native reported 6 storage
groups with eight LSTM parameters sharing one buffer; the RTT arm reported 13,
one per tensor. Outputs matched. Final state matched. State digests matched.

The cause was `.clone()` in my transition's return:

```python
next_tensors = {f"param.{n}": p.detach().clone() for n, p in model.named_parameters()}
```

`nn.LSTM` holds its eight parameters in a single cuDNN flat-weight buffer.
Cloning gives each its own storage — **every value identical, topology
destroyed.** Caller isolation is the bundle's job (`build_continuation` copies the
bytes out), so the clone was both redundant and destructive. Removing it fixed
it.

Two things worth stating plainly:

1. **This project had already found this exact defect once**, in the DQN adapter
   (v3 memo O1: "the snapshot itself did `state.detach().cpu().clone()`, and that
   `.clone()` severed the same alias before the bytes were written"). I
   reproduced a documented bug. The lesson did not transfer because it lived in a
   memo rather than in a check the code performs.
2. **Only the alias axis caught it.** A five-axis oracle — outputs, state,
   metadata, gradients, reproducibility — would have passed this run and reported
   a correct admission for a continuation whose storage topology was wrong. The
   alias axis is not a formality; on this run it was the entire difference
   between a true and a false positive.

## What this does *not* establish

**Admission is not value.** The screen puts `rnn_word_lm` at ~213 concurrent
sessions before parking reclaims a meaningful fraction of the device, and that
implies a **per-tenant training deployment at low duty cycle** — each tenant
owning its own weights and optimizer state, idle between bursts. That deployment
shape has not been justified as realistic, and the screen explicitly refuses to
assume a duty cycle. F11 tests expressiveness only.

Also unchanged: the 53.42 MiB here is training state including weights. A
*serving* LM with shared weights would carry only hidden state and would fail the
screen like the other four workloads.

**No performance claim.** The transport endpoint remains unqualified; no timing
from this run is quoted.

## Where the admission axis now stands

The headline "0/6 admitted" refers to the **StateProgram** contract and is
unchanged — that is a statement about a flat `aten::` DAG, and it remains true.

Under the **RTT extension**, admission is now **2 of 6 tested** (Emformer, word
LM), both refused by StateProgram, for different reasons. The other four have not
been attempted under RTT.

Those are two different contracts and the numbers must not be merged. Any write-up
must say which contract a count refers to.
