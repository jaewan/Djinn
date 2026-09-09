# Phase B — the holdout selection rule

Status: **prospectively frozen**, 2026-08-17. **Written and committed before any
candidate was enumerated.** That ordering is the entire validity of this phase:
a selection rule written after looking at the candidates is not a selection rule.

## 1. Why

Six hand-picked workloads are not a sample. Every claim this project makes —
0/6 under StateProgram, 2 admitted under RTT, the screen's verdicts, and now
three correctness differentials — rests on a set assembled by a person who knew
what the system did. **The claims cannot be stated as general without showing the
selection did not produce them.**

## 2. Two samples, because there are two claims

Conflating these is the error that put Emformer at the centre of this project
for six transport experiments.

| claim | what the sample must vary | what it must NOT be selected on |
|---|---|---|
| **expressiveness** — what the contract can carry and execute | state *structure*: aliasing, non-tensor state, optimizer state, simulators, RNG use | whether the contract happens to admit it |
| **value** — where parking can pay | per-session state size and duty cycle (the screen's two inputs) | structural diversity, which says nothing about value |

**Sample E** (expressiveness) and **Sample V** (value) are drawn separately and
may overlap only by coincidence.

## 3. Source population — fixed now

Workloads must come from **upstream reference implementations that exist
independently of this project**:

- `pytorch/examples`
- `pytorch/tutorials`
- `huggingface/transformers` and `huggingface/diffusers` official examples
- `pytorch/audio`, `pytorch/vision`, `pytorch_geometric` official examples
- a library's own documented end-to-end example (as BoTorch was)

**Excluded:** anything written for this project; anything already used in the
development set; any workload chosen because a maintainer suggested it after
seeing Djinn.

## 4. Inclusion criteria — all must hold

1. runs to completion on one A40 within 30 minutes;
2. has a natural repeating **boundary** (a step, chunk, episode, or iteration);
3. carries state across boundaries — otherwise there is nothing to continue;
4. is pinned to a specific upstream commit, recorded before running.

## 5. Exclusion criteria — any one excludes

1. requires more than one GPU;
2. requires network access at run time (asset acquisition beforehand is fine);
3. cannot be made deterministic under a fixed seed — **recorded as an exclusion
   with its reason, not silently dropped**, because `pyg_tgn` failed exactly here
   and that failure is itself a finding;
4. is a variant of a development-set workload (a second Emformer configuration
   is not an independent draw).

## 6. Sample size and draw procedure

**n = 6 for Sample E**, matching the development set so the two are comparable.
**n = 4 for Sample V.**

The draw:

1. Enumerate **every** candidate meeting §3–§5, without evaluating any of them
   against Djinn. Record the full enumeration, including rejects and their reason.
2. Order the enumeration by `sha256(workload_id + "2026081521")`, a seed fixed
   here.
3. For Sample E take the first 6. For Sample V, take the first 4 that have a
   *measurable* per-session state size and a *statable* duty cycle — the screen's
   two inputs — since a workload without those cannot be screened at all.
4. **Record the enumeration and the ordering before running anything.**

Ordering by a hash of the name is deliberate: it is reproducible, it is fixed in
advance, and it does not let me pick.

## 7. Acceptance — stated before the data exists

**Expressiveness.** Run Sample E through the v3 oracle protocol and the RTT
gates, unchanged. Compare the admission rate to the development set (0/6
StateProgram; 2 admitted, 2 refused, 2 untestable under RTT).

- If the holdout rate is **materially different**, the development result was
  selection-driven and every count in this project must be restated.
- If it is **similar**, the expressiveness claims generalise to this population —
  and only to this population.

**Value.** Apply the screen unchanged. The development set gave 1 of 6 opening,
and that one under a deployment nobody has justified.

- If the holdout gives a **materially higher** open rate, the screen's verdict was
  an artefact of the development set.
- If it gives a **similar or lower** rate, the negative value result strengthens.

## 8. What Phase B cannot fix

A larger sample from the same population is still that population. Reference
implementations in public repositories are not a random sample of deployed
systems, and nothing here makes them one. **The claims stay scoped to "upstream
reference workloads", and that scope must appear in any write-up.**

Nor does it address deployment realism: the screen needs a duty cycle, and a duty
cycle is a property of how something is run, not of the code. This phase can make
the *sample* honest; it cannot make an unjustified deployment assumption
justified.
