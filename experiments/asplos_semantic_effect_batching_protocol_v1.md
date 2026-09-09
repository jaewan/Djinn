# H-SEB v1: storage/effect semantics and semantic batching feasibility

> **SUPERSEDED.** The raw v1 execution is retained as development data after its
> audit found three measurement defects. The corrected confirmatory protocol is
> `experiments/asplos_semantic_effect_batching_protocol_v1_1.md`. The frozen
> programs, cases, reducer and stop rules below remain historical evidence and are
> not edited in place.

Status: **prospective freeze after disclosed development probes; before project
implementation, plants, reducer, confirmatory execution, or result**

Date: 2026-08-19

This protocol evaluates one joint hypothesis rather than starting two subsystems:

> Exact PyTorch storage, view, mutation, program and version information can admit
> whole-program batches that preserve each request's native tensor semantics and
> transactional effects, while refusing batches whose effects conflict or are
> unknown.

This is a local semantic-feasibility gate. It reports no latency, throughput,
goodput, cluster, operator-prevalence, or ASPLOS result. The earlier `DEFER_O`
applies to phase-aware immutable residency and is neither contradicted nor reused as
evidence for this hypothesis.

### 0.1 Development observations excluded from confirmation

Before this file was committed, two read-only reviewers independently tried
PyTorch's stock transforms on P1--P5. Those observations cannot be hidden or called
confirmatory:

- `vmap` ran P1, P2, P4 and P5 in development; P3 hit a dynamic-shape limitation
  at boolean-mask indexing;
- both reviewers found the P2 mutation could be expressed by a stock PyTorch
  transform, but they disagreed about whether the returned view topology and
  strides were exactly preserved under the tested functionalization form; and
- no Djinn storage/effect implementation, compatibility reducer, plant campaign or
  aggregate outcome existed.

These observations strengthen the explicit PyTorch baseline and make P2 topology a
mandatory confirmatory oracle. They do not remove P3, choose thresholds, or count as
a v1 result. This file is therefore prospective from the first repository-auditable
boundary available, not falsely described as preceding all exploratory contact.

## 1. What could be novel, and what is not

Dynamic request batching, `torch.vmap`, functionalization, automatic batching of
functional graphs, and owner/version/effect-compatible transactional batching in a
specialized domain are prior capabilities. In particular, RW-TTT (arXiv:2605.28053)
already tags request-owned test-time-training state by owner, version and READ/WRITE
effect, batches compatible phases and commits owner-local updates. These are
mandatory primitives and baselines, not Djinn contributions. A positive result
would require the conjunction:

1. ordinary unbatched PyTorch program bodies;
2. remote storage represented as stable storage plus tensor views, not independent
   values;
3. derived, auditable read/write/alias/version effects;
4. automatic compatibility decisions over those effects;
5. batched execution with per-request staged effects and publication; and
6. fail-closed `Unknown` for opaque effects.

The residual candidate differential is **automatic derivation** of these contracts
from general non-LLM PyTorch storage/alias semantics plus transparent remote
execution. If the accepted programs reduce to the same explicit READ/WRITE phase
contract as RW-TTT, the generality/automation claim is too thin.

V1 tests only items 2--4 and local execution feasibility for item 5. It does not
establish that Ray/PyTorch cannot reproduce the conjunction at comparable cost.

## 2. Frozen programs and provenance

The program bodies are P1--P5 from
`experiments/asplos_lazytensor_causal_advantage_protocol_v1_3.md` and
`experiments/lt/programs.py`. They were selected independently of this hypothesis
and may not be changed, replaced or filtered because a transform rejects them.

- P1: functional matrix forward/loss.
- P2: transpose, narrow and in-place mutation through the subview.
- P3: manual stateful training step with transposed views, clone, boolean-index
  mutation and in-place weight updates.
- P4: dynamic repeated middle layer, at the already frozen repetitions 0 and 3.
- P5: functional polynomial/loss control.

P1--P5 are semantic patterns, not deployed applications. A later workload screen is
mandatory before performance engineering.

## 3. Frozen representation

The feasibility implementation may introduce a local representation with these
logical fields. Renaming fields is mechanical; deleting one is a protocol change.

```text
StorageRecord
    storage_id
    owner_id
    committed_version
    device
    nbytes

TensorView
    storage_id
    dtype
    shape
    stride
    storage_offset

EffectSummary
    program_identity
    guard_identity_or_unknown
    reads:  (storage_id, expected_version)
    writes: (storage_id, expected_version)
    allocations
    returned_views
    randomness_policy
    external_effects
    opaque_or_unknown_reason
```

V1 permits storage-granularity write sets; dirty byte extents are deferred. A view
must retain its storage relation. A mutating program must stage a new storage value
and may not mutate committed state before publication.

## 4. Evidence sources and authority

The implementation may combine:

- exact `torch._ops.OpOverload` identity and canonical schema;
- ATen schema alias/write annotations;
- `torch.export` graph and graph signature;
- `torch.func.functionalize` as a candidate transform;
- runtime storage implementation identity, dtype, shape, stride, offset and tensor
  version observations; and
- explicit input ownership and committed versions supplied by the harness.

No one source is total. Functionalization success is not proof for non-local state,
opaque custom operations or unsupported views. Schema declarations are evidence
about an operator contract, not proof that a custom implementation obeys it.
Unresolved disagreement yields `Unknown`.

## 5. Strongest explicit baseline

Implement the substitute before a Djinn-integrated batcher:

1. sequential native execution;
2. explicit `torch.func.functionalize` plus `torch.vmap`, with all mutable state
   passed as function inputs and returned explicitly;
3. manual buckets keyed by program and tensor metadata; and
4. explicit per-lane scatter-back into private state.

The local baseline is sufficient for this feasibility gate because Ray adds process
and transport semantics, not PyTorch alias semantics. If v1 authorizes continuation,
the same baseline must run inside the existing strongest programmable Ray actor
before any Djinn network or performance arm.

Unsupported programs stay in the denominator. Baseline code may not replace views,
in-place operations or boolean-index mutation in the shared original program. A
separate explicitly functionalized derivative is allowed and must record its
generated fix-up effects.

## 6. Frozen request pairs

Each pair has two lanes unless stated otherwise. Inputs derive from the committed
deterministic H-LT1 inputs; lane 1 must use a deterministic, prospectively specified
perturbation so accidental equality cannot satisfy an oracle.

| ID | program/state relation | required compatibility result |
|---|---|---|
| E1 | P1, independent inputs | `COMPATIBLE_PURE` |
| E2 | P2, distinct base storages | `COMPATIBLE_DISJOINT_WRITES` |
| E3 | P2, two aliases that write the same base storage/version | `CONFLICT_WRITE_WRITE` |
| E4 | P2 writer plus a reader of the same base/version | `CONFLICT_READ_WRITE` |
| E5 | P3, independent private `w1`/`w2` storages | `COMPATIBLE_DISJOINT_WRITES` |
| E6 | P3, one lane carries a stale expected `w1` version | `STALE_VERSION` |
| E7 | P4 repetitions 0 versus 3 | `DIFFERENT_PROGRAM_OR_GUARD` |
| E8 | an otherwise pure function containing an unregistered opaque Python effect | `UNKNOWN_EFFECT` |
| E9 | a random tensor program without explicit per-lane randomness identity | `UNKNOWN_RANDOMNESS` |
| E10 | one lane raises after batch execution begins | no publication from any failed lane; unaffected-lane policy reported explicitly |

E8--E10 are negative controls, not replacement workloads. E8 and E9 must never
execute inside an admitted batch. E10 tests the declared execution-failure boundary;
transactional publication must not be misdescribed as per-lane exception isolation.

## 7. Native semantic oracle

Every executed lane is compared with isolated native execution from byte-identical
initial state. The oracle covers:

- tensor values under an independently stated equality rule;
- dtype, device and shape;
- storage alias partition;
- stride and storage offset of every returned view;
- visibility of mutation through every alias;
- final committed storage values and version increments;
- exception type and diagnostic category;
- absence of effects for a refused lane; and
- lane-to-request correspondence.

For P2 the existing H-LT1 native observation is imported unchanged. For P3 both
weights and loss are checked; loss equality alone is insufficient.

## 8. Compatibility rule

Before execution, requests must match on program/guard identity, runtime regime and
batch-transform support. Then:

- immutable reads may overlap;
- reads of mutable storage require the named committed version;
- writes to disjoint storage IDs are compatible;
- any write/write or read/write overlap is a conflict in v1;
- commutativity, disjoint byte extents and speculative execution are not inferred;
- stale versions are refused;
- unknown effects, external effects and unspecified randomness are refused; and
- different P4 repetition guards occupy different buckets.

V1 deliberately rejects potentially safe cases rather than silently proving them.

## 9. Planted defects

Every plant must first be shown to reach the intended object and then break its
named oracle or decision:

1. collapse an overload identity;
2. omit P2's write effect;
3. assign a returned view a fresh storage ID;
4. accept a stale expected version;
5. mark overlapping writes compatible;
6. share one randomness stream across lanes;
7. swap lane outputs;
8. publish one staged mutation before all execution checks complete; and
9. turn `Unknown` into pure/read-only.
10. suppress or misroute one lane's exception.

A plant that silently fails to patch its target is a failed plant, not evidence of
non-vacuity.

## 10. Mechanical feasibility outcomes

V1 has three independently reported levels.

### SE -- storage/effect representation

`PASS_SE` requires P1--P3 effect summaries to match native read/write/alias behavior,
P2 view metadata and mutation to match exactly, P3 final weights to match, stale
versions to be refused, and plants 1--5 and 9 to fire. Otherwise `FAIL_SE`. Missing
load-bearing instrumentation is `INDETERMINATE_SE`, not a pass.

### B -- local semantic batching

`PASS_B_LOCAL` requires E1, E2 and E5 to execute with native-equivalent per-lane
results; E3, E4, E6--E9 to produce their frozen refusal classifications without
effect; E10 to preserve the declared no-publication failure boundary; and plants
6--8 and 10 to fire. Fewer than all three positive pairs executing is
`FAIL_B_COVERAGE`; any unsafe admission is `FAIL_B_SAFETY`.

### D -- semantic differential

The semantic differential is `OBSERVED_D` only if the shape/program-only ablation
admits at least one unsafe frozen pair or conservatively rejects a pair that the
effect-aware rule safely executes. This is a mechanistic observation, not novelty.
If manual storage IDs and versions reproduce every decision with a small explicit
wrapper, record `BASELINE_MATCHES_D`; do not promote automation to a contribution.

Only `PASS_SE + PASS_B_LOCAL + OBSERVED_D` authorizes a prospective application
screen and Ray-wrapped feasibility study. It does not authorize server integration
or performance claims.

## 11. Stop rules

Stop this direction for the current submission if any is true:

- PyTorch functionalization/vmap plus explicit state tuples handles the selected
  semantics and compatibility at comparable integration cost;
- accepted programs reduce to an RW-TTT-style explicit owner/version/READ-WRITE
  phase contract without a material benefit from automatic PyTorch derivation;
- the effect-aware rule reduces to ordinary same-program/same-shape bucketing;
- any admitted pair violates native alias, mutation, version or failure semantics;
- coverage excludes either P2 or P3;
- all apparent benefit requires heterogeneous operator-level fusion rather than
  whole-program batching;
- no independently selected application population contains small, repeated,
  stateful programs whose batching changes a physical SLO/capacity endpoint; or
- specialized domain runtimes already own every qualifying population.

## 12. Execution order and claim firewall

1. Commit this protocol.
2. Implement the explicit PyTorch baseline and native oracle.
3. Implement the local storage/effect oracle without changing P1--P5.
4. Dry-run all plants.
5. Commit code, inputs and result reducer before reading any aggregate outcome.
6. Execute once and seal complete outputs, environment and provenance.

No result from v1 may be described as throughput improvement, remote batching,
operator need, general PyTorch coverage, or an ASPLOS contribution.
