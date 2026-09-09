# R2 operator-evidence gate O protocol v1

Status: **frozen before full-text coding and verdict**

Date: 2026-08-19

This protocol operationalizes the already frozen gate O in
`experiments/asplos_r2_residency_population_protocol_v1.md`. It changes neither
that gate's threshold nor R2's implementation stop rule.

## 1. Question and unit

Does public operator evidence establish that non-LLM immutable GPU residency causes
static over-reservation, eviction/reload, OOM, or SLO loss in a natural deployment
population relevant to phase-aware PyTorch execution?

One unit is one independently authored operator report about one deployed workload
population or one public deployment trace whose records directly contain the
relevant model/residency behavior. Multiple pages about one service/population are
one unit. A vendor benchmark is not an operator report merely because the vendor
operates a cloud.

## 2. Frozen acceptance coding

A report qualifies only when all are explicit:

1. an identified operating organization and deployed/production workload, not a
   proposed architecture or synthetic-only benchmark;
2. non-LLM DNN inference or training is included and separable from LLM/KV claims;
3. immutable model/artifact residency or loading is causally connected to one of
   static over-reservation, eviction/reload, OOM/capacity refusal, cost, or SLO loss;
4. the evidence concerns GPU memory rather than CPU memory, compute utilization
   alone, input pipelines, or mutable KV/state;
5. the report supplies an observation, measurement, incident, or operational design
   forced by that problem; and
6. the described need is not already fully reduced to a fixed whole-model API
   without any possible phase/component decision. This last field is recorded
   separately as `phase_relevant`; whole-model evidence may establish the broad
   problem but cannot authorize Djinn's phase mechanism.

A public trace qualifies by the alternative branch only if it contains natural
model identity/arrival information and an observed GPU residency outcome. Mapping a
generic serverless trace onto synthetic model requests does not qualify.

## 3. Frozen corpus

The corpus is the following primary/operator sources, identified in a development
search before coding. That non-blinded acquisition is a limitation and forbids a
prevalence estimate; the gate itself and coding fields predate full-text coding.

1. Salesforce Engineering, *How AWS SageMaker Inference Components Save AI
   Inference Costs by up to 8X*.
2. Uber Engineering, *From Predictive to Generative—How Michelangelo Accelerates
   Uber's AI Journey*.
3. Uber ATG, *Introducing Neuropod*.
4. Airbnb Engineering, *Task-Oriented Conversational AI in Airbnb Customer
   Support*.
5. AWS, *Achieve High Performance at Scale for Model Serving Using SageMaker
   Multi-Model Endpoints with GPU*.
6. AWS SageMaker documentation, *Multi-model endpoints*.
7. KServe, *Multi-Model Serving Guide*.
8. NVIDIA, *Cut Model Deployment Costs While Keeping Performance with GPU Memory
   Swap*.
9. Clockwork, OSDI 2020 paper and artifact description.
10. Nexus, SOSP 2019 paper.
11. INFaaS, ATC 2021 paper.
12. Alibaba PAI, *MLaaS in the Wild*, NSDI 2022 trace and paper.

The search log and URLs are recorded with the result. No source may be replaced
after coding because it is inconvenient. A newly discovered source is `late` and
cannot change the v1 confirmatory verdict.

## 4. Decision rule

The pre-existing O threshold passes only with either:

- one qualifying public deployment trace; or
- at least six qualifying independent operator reports spanning at least three
  operating organizations.

For the phase-aware immutable-residency action, at least two qualifying units from
two organizations must additionally be `phase_relevant=true`. Otherwise the broad
problem may pass while the action-specific O gate remains `DEFER_O_PHASE`.

More than four inaccessible/unverifiable corpus units makes the result
`INDETERMINATE_O`. Otherwise failure to meet the threshold is `DEFER_O`.

## 5. Consequences

- `PASS_O_PHASE`: freeze semantic gate S; do not implement R3.
- broad O passes but phase relevance fails: narrow to whole-model caching/offload or
  stop; do not use Djinn phase machinery.
- `DEFER_O`: do not run S or implement R3. Reopening requires independently
  collected operator interviews or a genuinely relevant public trace.
- `INDETERMINATE_O`: repair only through a new prospective version.

No benchmark result from Djinn or the 18-lineage reference frame may satisfy O.
