# Prospective NNsight/NDIF substitution protocol v2.1

Status: **FROZEN** 2026-08-18, before any cross-arm quantity was computed —
including exploratory summaries — and before any tolerance had a numeric value.

Supersedes `experiments/asplos_nnsight_substitution_protocol_v2.md`
(SHA-256 `41e4fb385e0497870494bd52f8865516ab3d26d1097d4815426ee1c5416d41db`),
which supersedes v1
(SHA-256 `c4c7dcc81a5b3439f487adb087d5b53807bc7f1b1b6b9be33d9f589a6a3ca2f6`).
**v1 and v2 are preserved unmodified.** v2 produced no result of any kind.

## 0. What v2.1 changes, and why

v2 was frozen correctly on the oracle question but was wrong or incomplete on
three points, all corrected here before any comparative run.

### 0.1 Backend-matched references establish correctness, not systems fairness

v2 matched each arm against a reference in *its own* numerical regime. That is
right for catching implementation bugs and wrong as a basis for comparing
systems: if Djinn runs fp32/deterministic while NDIF runs bf16/autocast/TF32,
every latency, memory and byte-count difference is confounded with backend
numerics.

**v2.1 requires execution-configuration matching for the systems comparison.**
Djinn and the Ray actor arm run under NDIF's regime where feasible — bf16
weights, bf16 autocast, eager attention, `allow_tf32 = True` — because that regime
is the one that cannot be changed without modifying the incumbent (results §9).
Any arm that cannot adopt it records exactly which element it cannot adopt, why,
and the direction of the resulting bias.

Note the interaction with Djinn's own environment contract: the Djinn arm
normally runs with deterministic algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
Under this protocol the systems-comparison runs deliberately relax that to match
TF32, and **each such run records that it is not a deterministic-mode run**. The
per-arm correctness runs of §2.1 keep their own regime.

### 0.2 Tolerances may not be derived from repeated deterministic self-comparison alone

v2 §3 set thresholds from the spread of N ≥ 10 backend-matched self-comparisons.
That is unsound: under fixed seeds and deterministic kernels those runs can have
**exactly zero variance**, which would produce a zero tolerance and reject any
cross-system difference whatsoever — a vacuous gate that would "prove" whatever
the first comparison happened to show.

**v2.1 derives each margin from three independent sources, and takes the widest:**

1. **Expected numerical precision.** An analytic floor from the representation:
   for bf16, one ulp at the relevant logit magnitude — near −62 that is 0.25, and
   it is what makes exact rank order undefined (results §9).
2. **Independent prompts and interventions.** Spread measured across a set of
   *different* prompts, layers and patch positions within one configuration — so
   the margin reflects sensitivity to the application's own inputs, not just to
   re-running one input.
3. **Effect-size-relative practical bounds.** A margin stated as a fraction of
   the intervention's own effect magnitude ‖Δ‖, so a tolerance is meaningful
   relative to what the experiment is trying to detect rather than in absolute
   logit units.

A metric whose source-2 spread is comparable to the cross-arm difference it must
adjudicate is **dropped as uninformative** and the drop recorded. It is never
retained with a widened tolerance.

### 0.3 v2.1 is not confirmatory until the threshold amendment is sealed

**No cross-arm quantity may be computed before the threshold amendment exists and
carries its own digest — including exploratory summaries, sanity peeks, and
per-metric spot checks.** Any cross-arm number produced before that seal makes the
run development data, by
`djinn_g4_ray_substitution_accounting_v2.md` §9.3. Calibration runs are within-arm
or backend-matched only.

## 1. Carried forward unchanged

From v1: the eight tasks T1–T8 (§4), the eleven measurements (§5), the
code-counting rules imported unchanged from `scripts/djinn_adapter_cost_measure.py`
(§6), the guarantee-equivalence matrix scored in both directions with coverage
inequality forcing `indeterminate` (§7), and the anti-gaming conditions (§9).

From v2: the withdrawal of the exact cross-arm top-k ordering oracle and its
justification from bf16 tie structure (§0), the two-level correctness structure
(§2), and the requirement that every arm record its full execution configuration.

Matched conditions: `distilgpt2` @ `2290a626…` and `openai-community/gpt2-xl` @
`15ea56de…`; same prompts, module path, patch position, seeds; self-hosted on the
same A40; isolated environments; no sealed Djinn environment mutated.

## 2. Correctness

**Per-arm (§2.1).** Each arm matches a backend-matched native reference on:
captured activation, clean logits, corrupted logits, patched logits, target layer
and position, output shape and dtype, intervention direction and causal effect.

**Cross-arm (§2.2).** On Δ = patched_logits − corrupted_logits, upcast to float64:
cosine similarity of Δ; relative L2 error of Δ; target-token logit change;
target-token rank improvement; clean/corrupted/patched causal ordering; and top-k
**set** overlap as a secondary, non-decisive metric. Ordering is never used.

## 3. Prompt sets

- **Calibration set** — used only for §0.2. Includes the two development prompts,
  which are thereby permanently disqualified from confirmation.
- **Held-out confirmation set** — disjoint, fixed before any confirmatory run,
  never used to adjust a threshold.

## 4. The endpoint

Correctness is a gate, not the hypothesis. The decisive question:

> Across genuine human-separated requests, can Djinn retain private intervention
> state remotely and safely — avoiding transfer or recomputation while preserving
> correctness, isolation, cleanup and competitive latency — better than both
> NNsight/NDIF and a competent Ray actor?

All five strategies are implemented and measured under the **same idle-boundary
semantics**:

1. NNsight: activation egress, later re-upload.
2. NNsight: recomputation in the later request.
3. NNsight: bundled `session()`/graph — **explicitly marked incompatible** if
   future interventions must be chosen after observing prior results.
4. Ray actor: retaining private server-side state.
5. Djinn: retaining or parking private server-side state under an explicit handle.

Measured: exact wire bytes; worker and client memory; recomputation performed;
resume latency; crash-inclusive SLO-goodput; concurrent-session scaling; ownership
isolation; stale-session rejection; failure recovery; cleanup. **First-request
provisioning is reported separately from steady state** — the development smoke's
10.6 s first request versus 0.2 s second is exactly the confound this separates.

## 5. Decision rule, frozen

- NNsight supports genuine server-side persistence across independent *adaptive*
  requests → the proposed NNsight distinction is lost.
- Ray matches Djinn on correctness and operational behaviour → generic systems
  novelty defeated again.
- Retained state too small for transfer or recompute to matter → activation
  patching cannot carry the ASPLOS evaluation. The standing bound: a full 48-site
  gpt2-xl cache is 0.63% of weights at 128 tokens, 5.05% at 1024.
- Djinn wins **because of explicit ownership and lifecycle semantics under
  concurrency**, not because of backend configuration → the application becomes a
  credible paper anchor.
- Otherwise → move promptly to the independently selected diffusion fallback
  rather than extending infrastructure around a weak workload.

Out of scope until this resolves: `__torch_dispatch__` capture redesign, broad
operator certification, Dynamo integration, multi-GPU work.
