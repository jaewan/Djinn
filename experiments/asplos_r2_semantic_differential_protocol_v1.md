# R2 semantic differential protocol v1

> **SUPERSEDED by `experiments/asplos_r2_semantic_differential_protocol_v1_1.md`.**
> V1 is preserved because its reducer allowed unobserved fields to be marked
> irrelevant without positive evidence.

Status: **prospectively frozen before structured coding, reducer implementation,
counterfactual outcomes, or R3 implementation**

Date: 2026-08-20

## 1. Question and scope

Operator gate O established two phase-relevant units: Alibaba production diffusion
serving and a Roboflow production computer-vision workflow incident. Gate S asks a
narrower causal question:

> Does exact PyTorch program/artifact/storage/alias/guard information change a safe
> physical residency or loading decision, relative to the strongest explicit
> component/cache controller, for the observed operator problem?

This is not a claim that PyTorch metadata is exclusive to Djinn. Under trust parity,
the baseline may use public PyTorch APIs, content hashes, module structure, measured
resident bytes, load latency, runtime versions and explicit annotations. Djinn must
win because it binds those facts automatically and correctly to the execution—not
because the baseline was denied them.

The two frozen units are exactly those coded in
`experiments/asplos_r2_operator_evidence_reopening_coding_v2.json`. No workload or
source may be added after outcome inspection.

## 2. Frozen physical actions and strongest substitutes

For the Alibaba unit, the decision is which base-model, LoRA and ControlNet
components to retain, load, evict or prefetch under an HBM/cache budget. The
strongest substitute includes explicit component ID/version, measured size and load
latency, request arrivals, active-use fencing, asynchronous loading, MLoRA-style
sharing and SwiftDiffusion-style prefetch/overlap.

For the Roboflow unit, the decision is which explicit model/version blocks to pin,
prewarm, load asynchronously, protect by active use or evict with hysteresis. The
substitute observes the workflow graph, block ID/version, measured footprint/load
latency, request queue and cache telemetry.

Whole-model or component identity must be content/version complete in both arms.
A name-only cache is an invalid baseline. A public-module frontier alone is not a
semantic differential.

## 3. Candidate PyTorch semantic fields

Each unit is coded independently for four field classes:

1. **artifact validity:** exact parameter/buffer content, runtime/configuration and
   compiled-artifact/guard identity;
2. **storage topology:** unique backing storages, tensor views, tied/shared storage
   and storage-granularity bytes;
3. **effects and versions:** mutation/read effects and committed storage version;
4. **execution validity:** exact operator/program identity and a guard-qualified
   compatibility domain.

For each field class record:

- whether the natural source exposes or permits reconstructing the field;
- whether the strongest explicit substitute already observes an equivalent fact;
- a named pair of physical actions that differ when the field is enabled;
- source evidence linking that action difference to capacity, loading, eviction,
  OOM or SLO consequence; and
- whether a cheap falsifier can distinguish a correct decision from a planted
  identity/topology/version/guard defect.

Potential correctness hazards that do not change a residency/loading action are
recorded but cannot pass S. Likewise, a synthetic tied-weight, stale-version or
guard-mismatch plant proves only mechanism relevance unless the operator evidence
shows that the corresponding distinction occurs in the natural unit.

## 4. Counterfactual coding rule

A field class is `causal_differential=true` only when all of the following hold:

1. the field is observed or reconstructable for the natural unit;
2. semantic-on and semantic-off choose different physical actions under the same
   controller and policy;
3. the source supplies a physical consequence for that distinction;
4. an explicit baseline using its frozen inputs cannot make the correct distinction;
5. giving the baseline equal public PyTorch access still leaves a material
   automation/integration difference; and
6. a prospective plant can make an unsafe or measurably inferior action fail.

Missing source linkage is `unknown`, never `false`. A field is `explicitly_matched`
when the baseline can recover the decision-relevant fact from explicit identity,
version, measured bytes, load telemetry or the same public PyTorch API.

## 5. Mechanical verdict

The reducer derives one of:

- `PASS_S_PHASE`: both independent operator units contain at least one causal
  differential, the winning classes are not identical synthetic plants, and every
  winning field has a named falsifier;
- `DEFER_S_EXPLICIT`: every decision-relevant field in both units is observably
  matched by the strongest explicit substitute and no causal differential remains;
- `INDETERMINATE_S_EVIDENCE`: neither pass nor defer is justified because one or
  more load-bearing natural semantic fields or physical links is unavailable;
- `INVALID_S`: missing units/fields, malformed coding, failed reducer plants, or
  source/identity drift.

The reducer must be frozen before coding and pass synthetic plants for all four
outcomes, including: one-unit-only differential, a name-only invalid baseline,
equal-PyTorch-access defeat, and missing natural linkage.

## 6. Consequences

Only `PASS_S_PHASE` authorizes an R3 vertical slice, and only for the winning field,
action and operator population. `DEFER_S_EXPLICIT`, `INDETERMINATE_S_EVIDENCE` or
`INVALID_S` leaves R3--R6 unauthorized.

Storage/effect batching H-SEB is separate evidence and cannot satisfy S: its P1--P5
fixtures are not either operator population, and the explicit PyTorch baseline
matched its local decision matrix. Guard-qualified admission is also not imported
as a win; it must change one of the physical actions above in natural evidence.
