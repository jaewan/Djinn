# R2 immutable-residency population protocol v1

Status: **prospectively frozen; no candidate has been scored**

Date: 2026-08-19

Purpose: provide the only evidence path currently authorized to reopen R2 candidate
A in `experiments/asplos_tensor_process_r2_action_selection_v1.md`. This is a
bounded opportunity screen, not a prevalence estimate for all deployed PyTorch.
It must not be described as a deployment census.

## 1. Question and unit

Question: in a neutral, non-LLM PyTorch reference population, is immutable artifact
residency a frequent and consequential enough problem to justify implementing a
Tensor Process residency mechanism, and is the required decision materially better
than a competent whole-model/manual/profile policy?

The unit is one independent model lineage plus its canonical inference deployment
mode. Model size, dynamic execution, compile success, aliasing and expected Djinn
support are outcomes. LLM causal-generation models are excluded because vLLM and
SGLang own that specialized domain; encoder NLP and non-text generative models are
not excluded.

## 2. Frozen frame

`experiments/asplos_r2_residency_population_frame_v1.json` contains 18 entries from
fixed official-suite constructors or pinned public model revisions. It covers at
least six task domains and no repository contributes more than four entries. The
frame was constructed before querying checkpoint file sizes, instantiating models,
running forwards or reading GPU outcomes.

The frame is intentionally a broad public-reference pilot. It does not establish
operator demand. A positive mechanism decision additionally requires the operator
evidence in section 7.

## 3. Measurements

For every entry, record without silently dropping failures:

1. resolved revision or pinned package/constructor identity;
2. checkpoint bytes from repository file metadata and, when loadable, unique
   parameter and persistent-buffer bytes at fp32, fp16 and declared dtype;
3. parameter count, duplicate names, object aliases and shared-storage/view aliases;
4. whether one canonical request invokes every parameter storage;
5. minimum and maximum invoked immutable bytes over at least three natural input
   shapes or modes when the interface permits variation;
6. whether phases expose a stable manual component boundary;
7. estimated A40 whole-model packing, active-set packing and the difference;
8. compile/capture outcome as an applicability measurement, never an exclusion;
9. named incumbent: whole-model LRU, explicit component offload, Accelerate or a
   specialized engine; and
10. every unavailable measurement with a typed reason.

Repository metadata is not a substitute for a physical measurement. On a
deterministically selected validation subset—the largest artifact in each observed
domain plus the smallest control, capped at six—measure allocated, reserved and
device-total HBM before load, after load, and at peak forward. If an artifact cannot
be obtained or executed, retain it as a failure; do not replace it.

Synthetic replication may illustrate aggregate pressure but cannot make a lineage
qualify and cannot count as population evidence.

## 4. Derived opportunity tests

Let `H=46,068 MiB`, the recorded A40 device total. Immutable bytes count unique
storages, not state-dict names.

An entry has a **consequential residency opportunity** only if at least one natural
request/mode meets one of:

- `Q1`: immutable artifact bytes are at least `0.25 H`;
- `Q2`: a naturally phased active set is at most 75% of total immutable bytes and
  releasing inactive immutable storage increases the conservative A40 packing
  floor by at least one instance; or
- `Q3`: input-dependent active immutable bytes vary by at least 25% of total and the
  absolute difference is at least `0.10 H`.

Whole-model multi-tenant cache pressure alone is recorded but does not satisfy Q2
or Q3: an actor-level whole-model LRU already addresses it.

## 5. Population gate P

The pilot authorizes a semantic-differential experiment only when all hold:

- at least 6 of 18 entries execute sufficiently to measure active immutable bytes;
- at least 6 of 18 satisfy Q1, Q2 or Q3;
- qualifying entries span at least three task domains and three maintaining
  organizations;
- at least four qualifying entries are not diffusion pipelines; and
- no more than one third of the frame is unavailable for infrastructure reasons.

These thresholds express the breadth needed for a general-PyTorch ASPLOS claim.
They are not estimates of real deployment prevalence.

If P fails, R2 remains `DEFER`; do not implement or repair the ring. The permitted
claim is limited to this frozen reference population.

## 6. Strongest substitute and semantic gate S

If and only if P passes, freeze a second protocol before comparative outcomes. Its
strongest substitute must receive the same controller and use:

- exact artifact revision/configuration identity;
- PyTorch module traversal plus storage-aware parameter enumeration;
- a whole-model LRU;
- explicit component boundaries where the public model API exposes them;
- an empirical per-shape/per-phase high-water profile with conservative fallback;
- Accelerate offload where applicable; and
- the same HBM accounting and safety margin.

The Tensor Process arm may proceed to R3 only if, on held-out lineages, PyTorch
program/storage identity produces at least 10% macro crash-inclusive SLO-goodput or
one additional safe colocated instance over this substitute, with zero unsafe
admissions, and replacing semantic evidence with the profile/manual key removes the
effect. A tied-weight or stale-revision plant must fail in the substitute only when
the missing Tensor Process field is genuinely outside its frozen mechanism—not
because the baseline was denied ordinary PyTorch introspection.

## 7. Operator-evidence gate O

A paper mechanism additionally requires either a public deployment trace or at
least six independent operator reports across three organizations showing that
non-LLM immutable residency causes static over-reservation, eviction/reload, OOM or
SLO loss. Reference programs alone cannot satisfy O.

This session may run P and physical validation. It may not claim O from benchmark
behavior, and it may not start R3 unless P, S and O all pass.

## 8. Non-vacuity and stop rules

- Plant checkpoint metadata to undercount one artifact; the census must detect a
  file-total inconsistency or mark it unknown.
- Plant two names for one storage; unique-storage accounting must not double count.
- Plant an unused parameter in a loadable toy calibration model; invocation
  coverage must fall below 100%.
- Plant a stable two-phase calibration model; Q2 must pass only when the packing
  floor actually increases.
- An unavailable forward may not be interpreted as sparse execution.
- Any edit to the frame, Q thresholds or P decision rule after a score is observed
  creates v2 and makes v1 development-only.

## 9. Frozen verdict vocabulary

- `PASS_P`: population opportunity gate passes; authorize only protocol S.
- `DEFER_P`: population opportunity not established; keep R2 deferred.
- `INDETERMINATE_P`: more than one third unavailable or a non-vacuity plant fails.

None of these is a performance or ASPLOS-paper verdict.
