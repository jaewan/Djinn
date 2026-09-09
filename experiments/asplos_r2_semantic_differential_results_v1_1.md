# R2 semantic differential results v1.1

Status: **`INDETERMINATE_S_EVIDENCE`; R3--R6 remain unauthorized**

Date: 2026-08-20

Correction protocol: commit `fba8a42`  
Corrected reducer: commit `2d49e21`  
Corrected coding: commit `da49bb1`

Machine result:
`experiments/asplos_r2_semantic_differential_result_v1_1.json`.

## 1. Correction and verdict

V1 reported `DEFER_S_EXPLICIT`, but its reducer allowed an unobserved field to be
declared irrelevant without positive evidence. That contradicted the frozen rule
that missing natural linkage is unknown, never negative. V1.1 plants and rejects
that bypass.

The corrected reducer records six unknown relevance values: storage topology,
effects/versions and execution validity in each of the Alibaba and Roboflow units.
It therefore returns `INDETERMINATE_S_EVIDENCE`, with no winner and
`r3_authorized=false`.

## 2. What is established

Exact artifact/content version is naturally decision-relevant in both units, but a
content/version-complete explicit component controller matches it. The public
sources establish real cache/loading problems and explicit phase actions; they do
not establish a Djinn semantic differential.

## 3. What remains unknown

The sources do not expose natural PyTorch storage topology, tensor effects/storage
versions or compiled guard identity. Consequently they cannot show whether those
fields alter unique resident bytes, safe reuse or artifact validity in the observed
deployments. Synthetic plants demonstrate possible hazards but cannot substitute
for natural operator linkage.

This is not `DEFER_S_EXPLICIT`: the evidence is insufficient to conclude that the
explicit controller matches every potentially relevant semantic distinction. No
natural causal differential exists in the record.

## 4. Consequence

R3--R6 remain unauthorized. Reopening requires targeted operator telemetry or an
independently frozen natural source that binds at least one of the unknown semantic
fields to a different physical action and consequence under equal baseline access.
It does not authorize another broad workload search or implementation in advance of
that evidence.
