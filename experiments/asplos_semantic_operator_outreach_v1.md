# Operator collaboration package v1

**Status:** drafts prepared for advisor/user review; nothing sent

## Scientific request

Djinn asks whether PyTorch-internal storage, mutation/version or execution-guard
identity ever changes a real component retain/load/evict/prefetch decision beyond
what a strong explicit component controller already knows. We need one
independently attested decision event from each of two already selected operator
settings. We do not request proprietary controller code, model weights, tensor
values, prompts, customer identifiers or signing keys.

The bounded recorder exports only content digests, logical storage topology,
identity comparisons, physical byte/action/timing measurements and detached
attestation. The operator controls inclusion, signing and release.

## Draft A — Alibaba GenTD26/AIOS collaborators

**Subject:** Collaboration request: framework-semantic component residency study
using GenTD26

We are studying whether framework-level PyTorch information can improve the
base-model/LoRA/ControlNet residency decisions documented by GenTD26 and the
associated production diffusion-serving work. Your public trace gives us
component loading, queue, GPU-memory and latency evidence, but intentionally does
not expose storage aliasing, mutation versions or compiled execution identity.

We have prepared a small operator-controlled recorder that wraps one existing
retain/load/evict/prefetch decision. It records no tensor values or model weights;
it exports logical storage IDs and byte/layout metadata, expected-versus-observed
effect/guard identity digests, physical before/after measurements and a detached
signature verified using your chosen mechanism. The same controller is evaluated
with and without those semantic fields.

Would an engineer be willing to review the schema and, if acceptable, capture a
small number of naturally occurring component-decision events? We will preserve a
negative or matched result and will not claim deployment prevalence. The protocol,
privacy boundary and complete plant suite are frozen before data collection.

Relevant public source:
https://github.com/alibaba/clusterdata/tree/0d0f3f1efdbf1add6a7bcc63676eafbd1eb11f71/cluster-trace-v2026-GenAI

## Draft B — Roboflow inference maintainers

**Subject:** Collaboration request: semantic audit of multi-model cache churn in
inference workflows

We are following the production cache-churn incident reported in Roboflow
inference issue 2448. The report provides unusually useful evidence about model
loads, workflow queues, active rotation, latency and low accelerator duty cycle.
We are testing a narrower question: whether PyTorch storage/effect/guard identity
would ever change the model-block pin/prewarm/load/evict action beyond a competent
explicit model/version cache controller.

We have prepared an operator-controlled recorder for one existing model-block
decision boundary. It exports no images, prompts, weights, tensor values, customer
data or proprietary scheduling logic. It records only content and runtime digests,
logical storage layout/bytes, expected-versus-observed effect or guard identities,
physical memory/action timing and a detached signature using a verifier you
control.

Would a maintainer or infrastructure engineer be willing to review the schema and
capture a small number of naturally occurring decisions if it satisfies your
privacy constraints? The study explicitly allows the result that the existing
explicit controller already has all useful information.

Relevant public source:
https://github.com/roboflow/inference/issues/2448

## Attachment checklist

Share these files only after reviewing the repository for release suitability:

- `experiments/asplos_semantic_telemetry_natural_observation_protocol_v1.md`;
- `experiments/asplos_semantic_telemetry_operator_handoff_v1.md`;
- `experiments/semantic_telemetry/{core,counterfactual,integration,operator_recorder}.py`;
- the focused tests named by the handoff; and
- the exact Djinn commit containing the package.

Do not send the broader repository, old artifacts, operator secrets or paper claims
by default. Nothing in this document authorizes contacting either organization;
the user/advisor must choose the sender, venue and disclosure language.
