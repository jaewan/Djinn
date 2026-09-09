# G1 — do the incumbents already prevent the three failure modes?

Status: **prospectively frozen**, 2026-08-17, before the harness was written.
Phase G of `DJINN_IMPROVEMENT_PLAN.md`.

## 1. Why this gates the thesis

F14 turned three silent failure modes into refusals or correct results, against a
`torch.save` baseline. `torch.save` is the **idiom**, not the state of the art.
If systems built for correct checkpointing already prevent these, F14's
contribution shrinks or disappears — and that is worth knowing before anything is
written up, not after.

Testable here without changing the pinned environment:
**`torch.distributed.checkpoint` (DCP)** and **`safetensors`**. TorchSnapshot,
Orbax and Ray are not installed and are a reading pass (G2), not this experiment.

## 2. The structural claim being tested

The three differentials sit in three domains:

| | domain | what an incumbent is *for* |
|---|---|---|
| D1 alias/topology fidelity | serialization | DCP, safetensors, TorchSnapshot |
| D2 content-addressed identity | artefact registry | HF hub, MLflow |
| D3 exactly-once under retry | distributed execution | Ray, Temporal |

**Pre-registered expectation, and it is uncomfortable for the thesis:** each
incumbent is likely to prevent *its own* domain's failure and be silent about the
other two — because preventing the other two is not what it is for. If that holds,
Djinn's claim is a **conjunction**, not a novel capability, and the write-up must
say so plainly.

The interesting outcome is therefore not "Djinn wins 3/3" — it is *which* cells
the incumbents already cover.

## 3. What is measured, per system per differential

1. **Does the failure occur** on that system's ordinary path?
2. **Is it silent?**
3. **Is preventing it within that system's stated scope?** — recorded separately,
   because "safetensors does not do exactly-once" is not a defect of safetensors
   and must not be scored as one.

## 4. Specific tests

**D1 against DCP and safetensors.** The cross-component aliased structure from
F14 D1b (a replay chain where `memory[i].next_state is memory[i+1].state`, plus a
current state aliasing the last one). Save and reload through each system;
measure the storage partition.

*Note in advance:* **safetensors explicitly rejects shared tensors** — it raises
rather than silently duplicating. If so that is a **pass on silence, fail on
capability**, and it is the most interesting possible outcome for D1: an
incumbent that refuses exactly where the contract preserves.

**D2 against both.** Neither is an artefact registry, so the expected finding is
"out of scope". Recorded as out-of-scope, **not** as a failure.

**D3 against both.** Same: neither offers execution semantics. Out of scope.

## 5. Acceptance

There is no pass/fail for Djinn here. The output is a **coverage table** with
every cell one of: *prevents*, *fails silently*, *fails loudly*, or *out of
scope*.

**Gate.** If DCP or safetensors *prevents* D1b silently-and-correctly, F14's D1
collapses to "an incumbent already does this" and the claim reduces to D2+D3 —
which are exactly the two that are out of scope for serialization libraries, and
therefore the two that need a *different* comparison in G2.

## 6. What this cannot establish

Two installed libraries are not the field. TorchSnapshot, Orbax, CRIU-based GPU
checkpointing and Ray remain unexamined and are G2. And a coverage table says
nothing about whether **composing** the incumbents leaves a seam — that is G3,
and it is where a conjunction claim would have to be defended.
