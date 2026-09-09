# Post-H-LT1 audit of the original OSDI mechanisms

Status: **senior-research decision record**, 2026-08-19. No new performance
result is reported. This record decides what may proceed to a prospective
experiment after H-LT1; it does not select a mechanism because one is present in
the old paper.

## 0. Executive decision

No currently measured mechanism clears the bar for the positive ASPLOS result.
The remote PyTorch boundary remains an important system destination, but the
present implementation has no demonstrated causal advantage over a warm,
programmable, cache-equivalent Ray/PyTorch service:

- GPU-free clients and server-resident models are implemented, but Ray and NNsight
  already demonstrate the same structural placement;
- immutable model reuse is real, but a shared actor can cache the same model;
- explicit state parking works, but the application screens found no compelling
  primary population and Ray matched adaptive state persistence;
- HBM admission, finite queues, leases and cleanup are valuable engineering, not
  a unique research mechanism;
- SRG fusion/lifetime authority and graph-local lifecycle are not on a
  claim-bearing path;
- ring-buffer weight streaming produced correct output only because zero expected
  parameters were rebound; and
- the guard-qualified compiler/resource controller remains a post-ASPLOS design,
  not an implemented result.

Therefore the next action is a bounded **mechanism feasibility gate**, not a
confirmatory performance campaign. The only original-OSDI mechanism with enough
potential system leverage to justify that gate is generic PyTorch weight-residency
control/streaming, but it is **not selected as the paper contribution**. It first
has to survive the implementation and incumbent threats below.

## 1. Audited mechanism matrix

| mechanism | implementation / measured path | strongest competent substitute | decision |
|---|---|---|---|
| GPU-free client + ghost model | implemented and measured; client has no CUDA, model stays worker-resident | GPU-free Ray client or NNsight/NDIF client attaching to a resident service | retain as boundary property, not novelty |
| immutable shared model cache | implemented and exercised by warm-fleet runs | one shared Ray actor with a keyed model cache | necessary infrastructure; no causal claim |
| LazyTensor subgraph batching | 16 functional additions captured in one subgraph; alias/mutation unsound | one cloudpickled/program RPC to a Ray actor | retain for functional closure; no advantage established |
| persistent state + phase parking | implemented and measured | actor-owned state, explicit offload/TTL; application screens weak | demoted from contribution |
| HBM reservation / typed overload | implemented and measured | actor-local admission using NVML/PyTorch memory accounting | correctness mechanism; baseline comparison absent |
| SRG lifetime analysis/fusion | constructed or traversed but decision-inert on audited paths | ordinary graph analysis / compiler IR | exclude until causal invocation exists |
| graph-local automatic lifecycle | disabled; realistic MLP closure unsupported | compiler liveness / explicit annotations | exclude |
| meta-simulation | estimates diverged materially from measured activation memory | profiling plus conservative bounds | explanatory only |
| ring-buffer weight streaming | code exists; sealed audit bound 0/104 resident and 0/477 streamed parameters, while the ordinary resident model produced output | Accelerate CPU/disk offload; vLLM UVA and asynchronous prefetch offload for LLMs | failed implementation; M0 feasibility only |
| guard-qualified resource contracts | design only | Dynamo guard-keyed profile cache plus Ray/NVML controller | post-ASPLOS unless independently implemented and gated |

## 2. Why ring/streaming is not an easy rescue

The sealed GPT-2-XL ring audit is a negative measured-path result. Registration
partitioned the state dict and allocated streaming slots, but model rebinding
reported zero resident views and zero streamed placeholders. The subsequent
forward therefore exercised the original fully resident parameters. Logs also
reported many streamed blocks as not prefetched. Matching logits and the apparent
130 ms result are not evidence for streaming.

The code has substantial machinery—block partitioning, pinned host buffers,
prefetch streams, events and hooks—but machinery is not path validity. A viable
implementation must prove all expected parameter objects are rebound, no original
GPU allocation remains, every consumed streamed block has a generation-correct
slot, and the resident-byte bound holds during an entire forward/decode sequence.

The novelty bar is also high:

- Hugging Face Accelerate's official Big Model Inference already places weights
  across GPU/CPU/disk and moves layers to the execution device as needed:
  <https://huggingface.co/docs/accelerate/v1.10.0/usage_guides/big_modeling>.
- Current vLLM documentation exposes CPU weight offload and group-based
  asynchronous prefetch controls:
  <https://docs.vllm.ai/en/v0.17.1/configuration/engine_args/>.

Djinn would need a positive domain they do not already own: a declared **non-LLM,
general-PyTorch** module class, automatic but exact module/parameter binding, and
multi-tenant policy value beyond single-model “fits despite insufficient HBM.”
The present ring code is transformer/Hugging-Face-oriented, so that differential
does not yet exist.

## 3. Prospective M0 gate for weight residency control

Do not run a performance comparison until all M0 conditions pass on a small pinned
model with the residency fraction forced below one:

1. **Binding completeness:** every expected resident parameter points into the
   managed slab; every expected streamed parameter is absent from ordinary HBM
   between uses. Tied parameters retain their alias partition.
2. **Original-allocation absence:** after registration and allocator quiescence,
   device-total memory agrees with managed resident bytes plus a frozen runtime
   allowance. Deleting the managed slab makes execution fail.
3. **Execution causality:** disabling prefetch or corrupting one streamed block
   breaks the oracle; the intact mechanism matches a backend-matched native oracle
   over multiple inputs and at least two passes.
4. **Slot safety:** plants for missing prefetch, stale pass generation, premature
   overwrite and wrong parameter-to-slot binding all fail before or during the
   affected block, never silently later.
5. **Applicability:** the same mechanism runs without model-specific edits on one
   transformer and one structurally different PyTorch module family. Failure on
   the second prevents a “general PyTorch” claim.
6. **Incumbent feasibility:** matched Accelerate offload runs in the same torch,
   dtype, model, input and HBM budget. For LLMs, vLLM prefetch/UVA is mandatory or
   the result is explicitly scoped away from LLM serving.

M0 is a correctness/feasibility gate. Passing it authorizes a protocol; it is not
paper evidence. Failure means park ring streaming for this submission.

## 4. Conditions for selecting a paper mechanism

After M0, freeze one endpoint and all arms before comparative measurements.
Selection requires:

- at least one real non-LLM PyTorch application where the managed residency policy
  changes safe co-location or crash-inclusive SLO-goodput;
- zero semantic failures and zero unaccounted original parameter allocations;
- a physical client/worker network;
- cache-equivalent Ray/PyTorch, Accelerate, static-resident and explicit-manual
  placement baselines; specialized engines where the workload is in their domain;
- mechanism-on/off, shared/unshared, and local/remote ablations;
- a practically significant macro result with uncertainty across application or
  trace units, not request-pooled confidence; and
- a causal ablation showing the gain disappears when the resource mechanism is
  replaced by the strongest static/profile policy.

If a generic actor plus Accelerate matches Djinn, or if the mechanism works only
for the same LLMs vLLM owns, stop. Transparency or lower client footprint does not
rescue the claim.

## 5. ASPLOS decision

The repository presently supports a rigorous implementation/evidence floor, not a
new positive ASPLOS conclusion. A credible submission needs one of two outcomes:

1. **Preferred:** M0 passes, a non-LLM multi-tenant residency mechanism clears the
   strongest incumbents, and the paper centers that cross-layer result with
   LazyTensor as a bounded frontend.
2. **Defer:** M0 or the strong baseline fails. Continue the broader PyTorch/Dynamo
   resource-contract program after the deadline rather than presenting client
   footprint, functional batching and generic actor functionality as an ASPLOS
   architecture result.

The earlier OSDI acceptance is evidence that expert reviewers found the problem and
architecture promising. It is not evidence that the present implementation invokes
the claimed mechanisms or that 2026 incumbents leave the same differential open.
