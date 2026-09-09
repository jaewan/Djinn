# Phase 1 application census — protocol v1

Status: **prospectively frozen**, 2026-08-17, **before any candidate was selected.**
This freezes the population definition, the selection rule, the fields, the evidence
grading, the minimum counts and the kill thresholds. It is a **census**, not an
experiment that shows Djinn wins, and it is explicitly allowed to end the next Djinn
systems thesis.

Origin: the Phase 1 census instruction in
`DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md` §12, and the
demand in `DJINN_PARKING_VALUE_SCREEN.md` §9 for a **joint distribution** rather than
per-workload point values.

## 1. Research question

> Does a sufficiently large and coherent population of real stateful ML applications
> have consequential mutable state and lifecycle requirements that competent actors,
> checkpoint formats, and model-serving runtimes do not already handle adequately?

## 2. Population — defined positively

> **Long-lived ML applications with explicit quiescent boundaries, consequential
> mutable tensor or structured state across those boundaries, and a plausible need
> for pause/resume, relocation, retry, provenance, parking, or branching.**

"Non-KV" is a boundary condition, not the definition. An application qualifies on its
own structure, not on what Ray or vLLM decline to own.

## 3. Strata

| id | stratum |
|---|---|
| S1 | streaming perception or ASR |
| S2 | online / continual training |
| S3 | RL or simulator-coupled learning |
| S4 | personalisation / online adaptation |
| S5 | iterative scientific ML |
| S6 | multimodal or tool-using agents with learned non-token state |
| S7 | recurrent world-model or robotics |

## 4. Selection rule — frozen before selection

Candidates are drawn from **named, publicly enumerable corpora**, and within a
stratum the candidate is **the canonical reference implementation that the corpus's
own documentation names for that task**. No candidate is chosen because it looks
favourable, and none is adapted to Djinn in any way.

Admitted corpora: `pytorch/examples`, `pytorch/tutorials`, `pytorch/audio`,
`pytorch/rl` and `Farama-Foundation/Gymnasium`, `pyg-team/pytorch_geometric`,
`pytorch/botorch`, `huggingface/diffusers`, `huggingface/peft`,
`facebookresearch/habitat-lab`, `google-deepmind/dreamerv3`.

**Exclusion of the prior six.** `rnn_word_lm`, `emformer_online_asr` and
`dqn_cartpole` were selected during development partly for structural diversity and
partly for contract properties, so they are **not** the census population. They are
admitted only as **reference rows**, marked `prior=true`, excluded from every count
that a kill criterion reads, and retained because their state sizes and alias
structures were measured under seal and are reusable evidence.

## 5. Fields — recorded per candidate, without adapting it

`repo`, `revision`, `stratum`, `natural_boundary`, `consequential_state`,
`tensor_bytes`, `alias_structure`, `non_tensor_state`, `rng_use`, `external_effects`,
`native_persistence`, `current_actor_checkpoint_serving_use`, `wait_distribution`,
`mutation_frequency`, `live_actor_suffices`, `untrusted_exchange_required`,
`multi_state_atomicity_required`, `relocation_or_worker_loss_recovery_required`,
`strongest_practical_baseline`, `integration_burden_djinn`,
`integration_burden_baseline`, `evidence`.

## 6. Evidence grading — frozen, and it gates the conclusions

| grade | meaning |
|---|---|
| **M** | measured in this repository under seal |
| **R** | read from upstream source at the pinned revision |
| **D** | stated in upstream documentation, not verified in source |
| **I** | inferred by this author from structure; **not** evidence |
| **—** | absent: no source of evidence found |

**A kill criterion may only be decided on M or R evidence.** A criterion whose
deciding field is D, I or — is reported as **indeterminate with the missing evidence
named**. This rule exists because the project's repeated failure mode is a confident
summary over weak evidence.

## 7. The three questions, kept separate

- **A — contract need.** Does an explicit continuation/state ABI provide semantics not
  already obtained cheaply through a live actor plus standard persistence?
- **B — economic opportunity.** Does the population satisfy the aggregate reclaim,
  traffic, burst and latency constraints? **Using the state-weighted population
  equations, not mean waits:**

  ```text
  T_eff = Σ S_i / Σ (S_i / T_i)          feasible only if  T_eff ≥ 2 · Σ S_i / (u·B)
  ```

  with the review's planning constants `B = 5.27 GB/s`, `u = 0.5`, `f = 0.25`,
  `M = 44.5 GiB`. Per `DJINN_PARKING_VALUE_SCREEN.md` §9, per-workload point values
  are **not sufficient inputs**: the screen needs the joint distribution over a
  session population of state size, wait duration, duty cycle, resume burstiness,
  transfer direction and next-use predictability. **If the census cannot obtain that
  joint distribution, B is indeterminate and must be reported as such** — not
  approximated from point values.
- **C — security opportunity.** Is aliased tensor state ever exchanged across a
  genuinely untrusted boundary?

## 8. Minimum counts — frozen

- **≥ 8** candidates excluding the prior three;
- **≥ 4** distinct strata represented, with **≥ 1** candidate each;
- every candidate at a **pinned revision**.

Failing the minimum counts is itself kill criterion 1.

## 9. Prospective kill criteria — thresholds fixed now

The next Djinn systems thesis is killed if the census finds **any** of:

| # | criterion | threshold, fixed before selection |
|---|---|---|
| 1 | too few natural applications | fewer than 8 qualifying candidates, or fewer than 4 strata |
| 2 | a competent live actor suffices | `live_actor_suffices` is true (M/R) for **> 50%** of candidates |
| 3 | state already owned elsewhere | required state is owned by vLLM/SGLang or ordinary checkpoint tooling for **> 50%** |
| 4 | parking screen fails | the population's `T_eff` violates the §7-B inequality, **or** the joint distribution needed to evaluate it cannot be obtained |
| 5 | lifecycle need is not real | relocation, transactional replay or provenance is a genuine user requirement for **< 25%** |
| 6 | declarations are comparable | workload-specific declaration burden is comparable between Djinn and the strongest baseline, i.e. baseline ≤ 1.25 × Djinn, on the candidates where both are estimable |
| 7 | the untrusted exchange is self-created | the only aliased untrusted exchange found is one Djinn itself introduces |
| 8 | no owner | no coherent user community or deployment owner can be named |

**Thresholds may not be changed after inspecting the selected applications.** A
criterion that fires on M/R evidence kills; a criterion whose evidence is D/I/— is
reported indeterminate and **does not** rescue the thesis — it withholds a verdict.

## 10. What a census may and may not conclude

It may conclude that a population exists, that one does not, or that the evidence
needed is absent. It may **not** conclude that Djinn is the right answer for a
population it finds: that would require the comparative experiment whose last
instance produced `marginal_code_condition: defeated` and
`overall_G4_confirmatory_verdict: indeterminate`.

## 11. Acceptance

A machine-readable census record with every field and evidence grade per candidate; a
mechanical application of §9 by `scripts/djinn_phase1_census.py`; the three §7
questions answered or declared indeterminate with named missing evidence; and a
sealed artifact under a fresh path.
