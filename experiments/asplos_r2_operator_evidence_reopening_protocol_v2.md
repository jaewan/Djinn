# R2 operator-evidence reopening protocol v2

Status: **frozen after disclosed source discovery and read-only inspection; before
structured coding, reducer implementation, verdict, or semantic gate S**

Date: 2026-08-20

This protocol does not rewrite the v1 `DEFER_O` result. It exercises v1's frozen
reopening clause after a new search found a genuinely public production trace that
the v1 corpus missed. The gate remains an existence/ownership gate, not a
prevalence estimate.

## 0. Disclosed development contact

Before this file was committed, the following facts were seen and must not be
presented as blinded or prospectively discovered:

- Alibaba's public GenTD26 repository appeared to expose natural diffusion request
  model IDs, component-loading latency, per-pod GPU memory/utilization, queueing and
  end-to-end latency from one commercial service;
- a Roboflow issue appeared to report production multi-model workflow cache churn,
  3--19 second model loads and 3--10x endpoint latency inflation; and
- SwiftDiffusion appeared to describe a large commercial text-to-image trace and
  explicit component-level serving optimizations.

No formal unit coding or gate verdict existed. The source set and unchanged v1
rules are frozen below before that work.

## 1. Imported question and thresholds

The definitions and decision rule of
`experiments/asplos_r2_operator_evidence_protocol_v1.md` are imported unchanged.

A unit qualifies only if it identifies a natural deployed non-LLM GPU workload,
connects immutable model/component residency or loading causally to a measured
capacity/cost/OOM/eviction/cold-start/SLO consequence, supplies GPU-specific
evidence, and names an operational response or incumbent limitation.

A public trace qualifies only if its released records contain natural model
identity/arrivals and an observed GPU residency/loading outcome. A paper that only
summarizes an unreleased trace is an operator report, not a public-trace unit.

A unit is phase relevant only if its evidence contains a stable model-component or
workflow-stage boundary, component-specific residency/loading behavior and a
decision not reducible to treating the complete workflow as one indivisible model.
An explicit public boundary strengthens the explicit-component baseline; it is not
itself a Djinn advantage.

The mechanical outcomes remain:

- broad O passes with at least one qualifying public trace, or at least six
  qualifying reports across three organizations;
- `PASS_O_PHASE` additionally requires at least two phase-relevant qualifying units
  from two operating organizations;
- broad O without that phase condition is `DEFER_O_PHASE`;
- failure of broad O is `DEFER_O`; and
- inaccessible provenance or unresolved load-bearing coding is `INDETERMINATE_O`.

## 2. Frozen late-source set and identity

1. Alibaba `clusterdata/cluster-trace-v2026-GenAI`, repository master
   `0d0f3f1efdbf1add6a7bcc63676eafbd1eb11f71`, including its README and released
   trace files.
2. Lin et al., *Understanding Diffusion Model Serving in Production*, SoCC 2025,
   DOI `10.1145/3772052.3772206`. It is coded with source 1 as one unit if it
   describes the same operating population.
3. Roboflow `inference` issue 2448, opened by a user whose public profile states
   `Infrastructure @ @roboflow`; issue API snapshot SHA-256
   `8bef8d66df938232ee942a6061f3dea6b648defe8927d25ef712e2d805783522`,
   comments snapshot SHA-256
   `fed369d59ff5d657b6dbc1b2dcc3a491172074034ae19d082ef5cd382358e023`.
4. Li et al., *SwiftDiffusion: Efficient Diffusion Model Serving with Add-on
   Modules*, arXiv:2407.02031. Deduplicate it with source 1 if organization and
   service lineage are not independently separable.

No source may be replaced after formal coding. Additional discoveries remain late
and require another explicit amendment.

## 3. Structured coding

For every unit record:

- source identities and operating organization;
- `deployed_non_llm`, `natural_population`, `gpu_specific`;
- `immutable_residency_or_loading`;
- exact measured consequence and causal evidence;
- `public_trace_records`, `natural_model_identity`, `natural_arrivals`,
  `gpu_residency_or_loading_outcome`;
- incumbent/operational response;
- `stable_component_boundary`, `component_specific_outcome`,
  `whole_workflow_indivisible`, and derived `phase_relevant`;
- deduplication group; and
- quotations limited to short locators, with the substantive evidence paraphrased.

The reducer derives qualification and verdict; result fields may not directly set
those values. Plants must cover `PASS_O_PHASE`, `DEFER_O_PHASE`, `DEFER_O`, trace
qualification, organization deduplication and phase deduplication.

## 4. Consequences

`PASS_O_PHASE` authorizes only freezing and running semantic gate S. It does not
authorize R3, ring/runtime implementation, a scheduler, or a paper claim.

S must start with the strongest explicit component/cache controller visible in
these sources. For diffusion that includes specialized systems such as
SwiftDiffusion/MLoRA; for Roboflow-style workflows it includes explicit model-block
prewarming, pinning, asynchronous loading and cache hysteresis. Djinn advances only
if PyTorch-derived artifact/storage/guard information changes a correct physical
decision beyond those explicit observations.

If `DEFER_O_PHASE` or `DEFER_O` results, S and R3 remain unauthorized.
