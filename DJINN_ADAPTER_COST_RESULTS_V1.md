# Adapter cost of the continuation contract — first measurement

Date: 2026-08-17. Harness: `scripts/djinn_adapter_cost_measure.py`.
Artifact: `artifacts/asplos/adapter_cost_v1_20260817/adapter_cost.json`.

H-TC1 requires **"at least 50% less workload-specific remote/server adapter code
than the strongest practical alternative."** That threshold has been carried as
"unmeasured" in every status document. Its *numerator* had never been measured
either. This measures the numerator, against the one denominator available
without building a new baseline.

The definition is stated in the harness docstring **before** any number appears:
contract-facing code is the registered transition, capture into contract form, and
reconstruction from carried metadata. The native workload, harness, oracle, arm
logic, seeding and reporting are excluded, because counting them would inflate the
numerator in Djinn's favour.

## Result

| workload | contract-facing SLOC | native equivalent | delta | ratio |
|---|---:|---:|---:|---:|
| `rnn_word_lm` | 41 | 14 | **+27** | **2.93×** |
| `dqn_cartpole` | 126 | 38 | **+88** | **3.32×** |

Breakdown:

| workload | function | SLOC |
|---|---|---:|
| `rnn_word_lm` | `word_lm_train_step` | 34 |
| | `_state_tensors` | 7 |
| `dqn_cartpole` | `dqn_train_step` | 69 |
| | `_capture` | 36 |
| | `_env_metadata` | 13 |
| | `_restore_env` | 8 |

## Reading it

**Running a workload through the contract costs about three times the native
transition, plus 27–88 net new lines.** That is the honest numerator, and it is
not a favourable number.

For H-TC1's threshold to be met, the strongest practical alternative would have to
need **at least twice** the Djinn adapter — 82 lines for the word LM and 252 for
DQN. A competent Ray actor plus a transactional metadata service, implementing
version checks, CAS publication, epoch fencing, retry receipts and alias-preserving
capture, is plausibly in that range. **It is nowhere near certainly in that range**,
and the DQN figure is the harder case: 57 of its 126 lines are `_capture` plus
`_env_metadata` plus `_restore_env`, which is bespoke object-graph marshalling that
an actor could plausibly do with `__getstate__`/`__setstate__` in far fewer.

> **UPDATE, 2026-08-17 — the denominator was built and this numerator lost.** G4
> implemented the Ray actor plus transactional metadata service named below and
> measured its marginal workload-specific code at **26 SLOC** for `rnn_word_lm` and
> **12** for `emformer_online_asr`, against Djinn's 41 and 33. The threshold this
> section anticipates — *"the strongest practical alternative would have to need at
> least twice the Djinn adapter — 82 lines for the word LM"* — was missed by a factor
> of 3.2: the alternative needed 26. **DQN's 126 is not a G4 numerator**; DQN is
> excluded a priori because the frozen contract refuses sampling transitions, and
> Emformer's numerator (33) was measured and sealed before Arm R existed
> (`artifacts/asplos/g4_numerator_20260817_dc87aa7`). The speculation below that the
> alternative is *"plausibly in that range"* was wrong, and the sentence immediately
> after it — that it is *"nowhere near certainly in that range"* — was the accurate
> half. See `DJINN_G4_RAY_SUBSTITUTION_RESULTS.md`; G4's **overall** verdict is
> `indeterminate` and only this code condition was validly decided.

So this measurement does not settle H-TC1. It does two useful things:

1. **It removes "unmeasured" as a description of the numerator**, and replaces a
   guess with 41 and 126.
2. **It raises the stakes of the §5.1 substitution test.** That experiment was
   already the stated defeater of the abstraction claim; it is now also the only
   way to resolve the adapter threshold. Two of H-TC1's conditions turn on the
   same unbuilt baseline.

## What this is not

- **Not H-TC1's denominator.** "Strongest practical alternative" means the Ray
  actor plus metadata service. The native transition in the same file is a *lower
  bound* on the alternative's cost — it implements none of the transactional
  guarantees — so the true ratio is more favourable to Djinn than 2.93×/3.32×
  suggests, by an unknown amount. Quoting the ratio as if it were H-TC1's is
  wrong in Djinn's *disfavour*, and quoting it as settled is wrong in either
  direction.
- **Not a measurement of engineering time.** H-TC1's one-engineer-day threshold
  is separate and remains unmeasured; contemporaneous recording was required by
  the review's Phase 1 and did not happen.
- **Not a claim about Emformer.** F10's adapter predates the RTT gate scripts and
  is not structured as a comparable pair, so it is excluded rather than estimated.
- **Not lines-of-code as a quality metric.** SLOC is a proxy for integration
  burden, chosen because H-TC1 names it. It says nothing about how hard the lines
  were to write, which is what the engineer-day threshold was for.

## Reproduce

```
python scripts/djinn_adapter_cost_measure.py \
  --output artifacts/asplos/adapter_cost_v1_20260817/adapter_cost.json
```

Spans are declared by function name and resolved from the AST, so a rename or
deletion fails loudly rather than silently changing the number.
