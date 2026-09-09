# Prospective NNsight/NDIF substitution protocol v2

Status: **FROZEN** 2026-08-18, before any cross-arm comparison was computed and
before any tolerance was given a numeric value.

Supersedes: `experiments/asplos_nnsight_substitution_protocol_v1.md`
(SHA-256 `c4c7dcc81a5b3439f487adb087d5b53807bc7f1b1b6b9be33d9f589a6a3ca2f6`).
**v1 is preserved unmodified and was not amended in place.**

## 0. Correction record — the condition this protocol withdraws

v1 §3 required, verbatim:

> ~~the same numerical oracle: captured-activation equality and top-k logit
> agreement against the native reference~~
> — *withdrawn as an invalid oracle for these arms.*

v1's disposition is recorded in
`experiments/asplos_nnsight_substitution_results_v1.md` §9:

```text
v1 development smoke:
  exact cross-arm top-5 condition not met
  no confirmatory verdict produced
  observed output excluded from v2 threshold selection
```

This was not a correctness failure on either arm.

### Why the condition is withdrawn, derived independently of the observation

NDIF's model actor hard-codes its serving numerics
(`ndif-src/src/ndif/services/ray/deployments/modeling/base.py` @ `b8950c97`):
`dtype` defaults to `torch.bfloat16` (line 646); `torch.set_default_dtype(torch.bfloat16)`
and `torch.backends.cuda.matmul.allow_tf32 = True` are unconditional (lines 106–107);
and execution is wrapped in `autocast(device_type="cuda", dtype=torch.get_default_dtype())`
(line 441), so it runs in bf16 **regardless of the weight-dtype argument**.
`DeploymentConfig` exposes no dtype, and the only override — a custom
`actor_class` — would have to replace `__init__` and `execute` to defeat those
three lines, which would mean measuring a modified NNsight rather than NNsight.

Independently of any measured discrepancy: **bf16 cannot represent the relevant
distinctions.** Its spacing near a logit of −62 is 0.25, while the fp32 reference's
own gaps among the top-5 tail are 0.22 and 0.17. Rank order among those tokens is
therefore not a well-defined quantity in bf16 — it is `topk`'s tie-breaking over
exactly-equal values. Exact cross-arm top-k ordering equality is an invalid
oracle for a bf16-serving arm as a matter of representable precision.

The audit also established that nothing is unexplained: running the native model
under NDIF's configuration (bf16 weights, bf16 autocast, TF32 on, eager
attention) reproduces NDIF's captured activation **bit-for-bit**.

### Threshold provenance

Thresholds in §3 are **derived from repeated backend-matched references across
the allowed deterministic configurations**, never fitted to any Djinn-versus-
NNsight difference. The §8 development observation is excluded from calibration
by construction. Calibration prompts and confirmation prompts are disjoint (§4).
No threshold may be chosen because a particular position happened to agree — in
particular, "top-2" is not adopted merely because the development smoke agreed at
two.

## 1. Matched conditions carried forward from v1, unchanged

Model `distilgpt2` @ `2290a62682d06624634c1f46a6ad5be0f47f38aa` and
`openai-community/gpt2-xl` @ `15ea56dee5df4983c59b2538573817e1667135e2`; the same
prompts, module path, patch position and seeds across arms; self-hosting on the
same A40; isolated environments with no sealed Djinn environment mutated. The
eight required tasks (T1–T8) and the eleven required measurements are carried
forward from v1 §4–§5 unchanged, as are the code-counting rules (§6), the
guarantee-equivalence rules (§7) and the anti-gaming conditions (§9).

Each arm additionally records its full execution configuration: weight/activation/
logit dtype, default dtype, autocast state, TF32 and matmul precision,
deterministic-algorithm settings, attention backend, `eval()` state, transformers
version, generation configuration, exact input IDs, layer, position, and the
intervention tensor.

## 2. Two levels of correctness

### 2.1 Per-arm implementation correctness

Each remote arm is compared against a **backend-matched native reference** — a
local run configured with that arm's own dtype, autocast, TF32 and attention
settings. This catches implementation bugs without requiring two different
execution engines to be bit-identical.

Required to match its own backend-matched reference:

captured activation · clean logits · corrupted logits · patched logits · target
layer and position · output shape and dtype · intervention direction and causal
effect.

The audit in results §9 shows this level is achievable: NDIF's captured
activation reproduces bit-for-bit under its matched configuration.

### 2.2 Cross-arm application equivalence

Define the intervention effect

```text
Δ = patched_logits − corrupted_logits
```

computed in float64 after upcasting each arm's returned logits. Compare across
arms on:

1. full-vector cosine similarity of Δ;
2. relative L2 error of Δ;
3. target-token logit change;
4. target-token rank improvement;
5. clean / corrupted / patched causal ordering (a qualitative relationship that
   must hold in every arm);
6. top-k **set** overlap — **secondary only**, never ordering, and never decisive.

Δ is used rather than raw logits because the application's claim is about the
*causal effect of the intervention*, which is what an interpretability result
reports, and because a shared additive offset between engines cancels.

## 3. Threshold calibration, performed before any cross-arm comparison

1. For each arm's configuration, run its backend-matched native reference **N ≥ 10
   times** over the calibration prompt set, varying only what the allowed
   deterministic configurations permit to vary.
2. Record the within-configuration spread of every metric in §2.2.
3. Set each threshold from that spread — the tolerance is what a *single engine
   configuration* does to itself, widened by a stated factor recorded in advance.
4. **Freeze the numbers** into this file's appendix as an amendment with its own
   digest, before any cross-arm number is computed.
5. Confirm on the held-out set (§4). A threshold that fails on held-out prompts is
   reported as a calibration failure; it is not re-fitted.

If calibration shows a metric's within-configuration spread is comparable to the
cross-arm difference it is meant to adjudicate, that metric is **dropped as
uninformative** and the drop is recorded — not retained with a wider tolerance.

## 4. Prompt sets

- **Calibration set:** used only for §3. Includes the two prompts already used in
  development, which are thereby permanently disqualified from confirmation.
- **Held-out confirmation set:** new prompts and seeds, disjoint from calibration,
  fixed in this file before any confirmatory run, and never used to adjust a
  threshold.

## 5. The H-NN1 endpoint is separate from correctness

Correctness (§2–§3) is a gate. It is **not** the hypothesis. T4 asks:

> Can intervention state survive across independent, human-separated requests
> without client egress or recomputation?

Every legal strategy is implemented and measured, not just the one that suits
Djinn:

| arm | strategy |
|---|---|
| NNsight | save to client, re-upload in the later request |
| NNsight | recompute the activation in the later request |
| NNsight | bundle traces into one `session()` — and if the whole graph must be submitted in advance, that is **disclosed as incompatible with human decision time**, not scored as a pass |
| Ray actor | retain the activation in actor memory |
| Djinn | retain or park the worker-owned activation under an explicit handle |

Measured for each: correctness under §2; client and server bytes; worker HBM and
host memory; recomputation performed; resume latency; concurrent-session
SLO-goodput; ownership and cross-tenant refusal; failure, cancellation,
stale-handle behaviour and cleanup.

The development smoke's 485 KB / 474 KB downloads are **development evidence
only** and may not be cited as a protocol traffic result.

## 6. Decision rule, frozen

- If NNsight **retains** state remotely across independent requests → **H-NN1
  fails**; demote activation intervention to a compatibility example.
- If NNsight must egress or recompute but the cost is **operationally
  negligible** → activation cannot carry the paper.
- If Djinn materially reduces traffic or recomputation, or improves SLO-goodput,
  **while matching Ray's isolation and cleanup** → the application survives.
- If Ray matches Djinn → demote activation and move to the diffusion fallback.
- If private state remains too small for a meaningful system effect → fallback or
  narrow/defer. The Phase 4 bound stands: a full 48-site gpt2-xl cache is 0.63% of
  weights at 128 tokens and 5.05% at 1024.
- The `__torch_dispatch__` redesign remains **not started** until this resolves.

## 7. Anti-gaming

All of v1 §9 applies. Additionally: thresholds are frozen before cross-arm
numbers exist; the calibration set may never be used for confirmation; a metric
may be dropped for being uninformative but never widened after seeing a
cross-arm result; and reinterpreting any rule here after seeing counts makes the
run development data rather than a result, by
`djinn_g4_ray_substitution_accounting_v2.md` §9.3.
