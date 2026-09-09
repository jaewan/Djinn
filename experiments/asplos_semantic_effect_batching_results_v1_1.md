# H-SEB v1.1 local feasibility result

Status: **confirmatory local result; no application, remote-system or performance
claim**

Date: 2026-08-19

Protocol: `experiments/asplos_semantic_effect_batching_protocol_v1_1.md`

Artifact: `artifacts/asplos/seb_local_feasibility_v1_1_20260819_cc6c902/`

## 1. Verdict

| level | result | interpretation |
|---|---|---|
| storage/effect representation | `PASS_SE` | Exact overload/schema evidence plus runtime storage observations represented P1--P3 reads, writes, aliases and versions. |
| local semantic batching | `FAIL_B_COVERAGE` | P1 and P2 executed exactly; P3 remained unsupported by stock `vmap` at boolean-mask dynamic-shape indexing. |
| semantic differential | `OBSERVED_D` | Program/guard-only bucketing admitted the shared-storage P2 write/write conflict. Effects change a safety decision. |
| explicit baseline | `BASELINE_MATCHES_D` | A separately implemented classifier supplied explicit owner/version/read/write fields reproduced all E1--E9 decisions. |
| authorization | false | Do not build Ray, server or performance arms for H-SEB in the current submission. |

## 2. What worked

The local storage/effect oracle closes the specific semantic gap that broke the
LazyTensor frontend in H-LT1. P2's base, transpose and narrow remain one storage
with native shapes, strides and offsets; mutation through the narrow updates the
base. P3 records independent writes to both weight storages and returns the native
updated weights. All storage/effect checks and all ten planted defects pass.

Functionalization is useful as a staged computation transform, but it is not the
alias authority. The strongest explicit baseline copies each updated authoritative
lane into private storage and reconstructs returned aliases from an independently
observed `(storage, shape, stride, offset)` recipe. With that repair, P1 and P2 are
bit-exact and topology-exact against isolated native execution.

## 3. What failed

P3 is classified effect-compatible for requests with disjoint weight storages, but
stock PyTorch 2.8 `vmap(functionalize(P3))` refuses boolean-mask indexing because it
can produce dynamic shape. Unsupported programs remain in the frozen denominator.
Therefore the result is `FAIL_B_COVERAGE`, not a partial pass and not a reason to
replace P3.

The effect-aware classifier rejects a shared-storage P2 pair that ordinary
program/guard bucketing admits. This establishes a semantic safety differential,
but not a Djinn differential: a small explicit classifier with manually supplied
storage IDs, versions and read/write effects reproduces every E1--E9 decision.
RW-TTT already demonstrates this explicit-contract pattern in a specialized domain.

## 4. Scientific decision

Do not integrate a semantic batcher into Djinn, Ray or the wire protocol for the
current ASPLOS submission. Two independent frozen stop conditions apply:

1. consequential P3 coverage is absent; and
2. explicit contracts reproduce the complete decision surface.

Retain the storage/effect oracle as research infrastructure and as a possible
correctness layer for future Tensor Process work. Reopen batching only with an
independently selected application population, evidence that automatic derivation
materially reduces operator burden or enables a physical endpoint, and a transform
that covers consequential mutation patterns without changing their semantics.

## 5. Claim firewall

This result does not show dynamic-batching speedup, remote execution, workload
prevalence, general PyTorch coverage, per-lane exception isolation, or an ASPLOS
contribution. It also does not make storage/effect semantics unimportant. It shows
that the semantics are representable and safety-relevant, while the proposed
batching use does not clear its own coverage and substitution gates.
