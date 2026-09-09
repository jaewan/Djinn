# R2 Tensor Process action selection v1

Status: **R2 DEFER — no lifecycle/resource action satisfies the frozen selection gate**

Date: 2026-08-19

This is an analytical decision over existing evidence and primary-source incumbent
documentation. It reports no new workload or performance result. R1's executable
contract is recorded in `experiments/asplos_tensor_process_contract_r1_v0.md`.

> **Later evidence, preserved rather than back-propagated:** this v1 decision was
> correct at its evidence boundary, but its immutable-residency population premise
> is superseded by the prospectively frozen v2 screen in
> `experiments/asplos_r2_residency_population_results_v2.md`. V2 validly records
> `PASS_P` for a broad public-reference phase opportunity. The current action
> decision is in `experiments/asplos_tensor_process_r2_action_selection_v2.md`;
> implementation remains unauthorized because operator and semantic-differential
> gates are still unmet.

## 1. Frozen selection rule

The canonical R2 rule requires one candidate to have all six properties before R3
implementation:

1. a named user or operator problem;
2. a safety decision that depends on Tensor Process information unavailable from
   coarse actor resource labels;
3. a credible affected application population, not a constructed anecdote;
4. a physical capacity or SLO endpoint;
5. a strongest practical incumbent; and
6. a cheap causal plant.

Selection by elimination is forbidden. A candidate with an unknown or failed row is
not selected merely because the other candidate is weaker.

## 2. Candidate A — immutable artifact residency or streaming

Population sought: repeated, shared-GPU, non-LLM PyTorch inference whose immutable
active artifact set exceeds the available HBM and whose execution has enough
structure/locality for selective residency to improve capacity or crash-inclusive
SLO-goodput.

| requirement | assessment | evidence and interpretation |
|---|---|---|
| named problem | **pass** | Oversized models and aggregate model sets can exceed accelerator memory. Accelerate explicitly supports a generic `ModelClass` that exceeds GPU memory. |
| PyTorch-specific safety dependency | **partial** | Exact parameter/buffer content, tied aliases and module-to-storage binding are necessary for safe reuse. They are PyTorch-level information, but no evidence yet shows that a competent actor using `state_dict`, module traversal and manual/profile placement cannot reconstruct enough of it. |
| credible affected population | **not established** | PyTorch documents a broad 163-model validation population across vision, detection, generation, NLP, recommendation and RL, including 56 TorchBench models. That establishes general-PyTorch breadth, not that a material fraction is HBM-oversubscribed, repeatedly reused or amenable to streaming on an A40. The repository's positive large-model evidence is predominantly LLM-specific. |
| physical endpoint | **pass in principle** | Safe co-location count and crash-inclusive SLO-goodput under an HBM bound are direct endpoints. No valid Djinn result exists yet. |
| strongest incumbent | **identified and threatening** | Accelerate already maps generic model layers across GPU/CPU/disk and moves them for execution; current vLLM provides UVA or group-based asynchronous weight prefetch for LLMs; a cache-equivalent Ray actor can apply manual/profile placement. |
| cheap causal plant | **pass** | Missing/corrupt prefetch, stale slot generation, wrong parameter-to-slot binding, unmanaged original allocations and tied-weight breakage are direct plants. |
| current feasibility | **fail** | The sealed GPT-2-XL audit bound 0/104 expected resident parameters and replaced 0/477 expected streamed parameters. Correct output came from the ordinary resident model. M0 has not passed. |

Primary sources:

- [PyTorch 2.x breadth and TorchBench population](https://pytorch.org/get-started/pytorch-2-x/)
- [Accelerate Big Model Inference](https://huggingface.co/docs/accelerate/v1.10.0/usage_guides/big_modeling)
- [vLLM weight offload and asynchronous prefetch](https://docs.vllm.ai/en/latest/configuration/engine_args/)

**Verdict:** not selected. The problem and endpoint are real, but the affected
non-LLM population and semantic differential are unestablished, while the current
implementation fails its own M0. Rewriting the ring before those two missing
premises would optimize an implementation before establishing a contribution.

## 3. Candidate B — transactional mutable-state placement

Population sought: long-lived ML applications with explicit quiescent boundaries,
consequential mutable tensor state, and a resource reason to park, relocate or
recover that state transactionally.

| requirement | assessment | evidence and interpretation |
|---|---|---|
| named problem | **pass for a minority** | Pause/resume, relocation, retry and provenance are real needs in some applications. |
| PyTorch-specific safety dependency | **pass in principle** | Alias topology, storage versions, mutation ordering and producer identity matter to safe relocation. |
| credible affected population | **fails at the frozen scope** | The Phase-1 reference-code screen did not establish the population; ordinary actors sufficed for most rows, state was often already owned by incumbents, and the joint deployment distribution needed for economics was unavailable. This does not prove the population absent, but it supplies no authorization to build for it. |
| physical endpoint | **indeterminate** | The aggregate parking inequality requires a joint state-size/wait/burst distribution that was not obtained. Activation and diffusion state were small relative to shared model state. |
| strongest incumbent | **already matched the tested capability** | A 169-line Ray actor matched adaptive server-side state persistence, ownership, fencing, retry, TTL and cleanup in T4. Ray actors are stateful worker processes by design. |
| cheap causal plant | **pass** | Lost alias, stale generation/version, ack-loss replay, conflicting request reuse and crash-cut plants exist. |
| current feasibility | **partial** | Continuations preserve topology and CAS/receipts work separately, but runtime persistent state has no durable alias/storage graph and state transfer makes contiguous per-state snapshots. |

Primary incumbent source:

- [Ray actors are stateful workers whose methods share and mutate actor state](https://docs.ray.io/en/latest/ray-core/actors.html)

**Verdict:** not selected. Lifecycle remains part of the Tensor Process architecture,
but the current evidence does not authorize it as this paper's causal resource
action.

## 4. R2 decision

Neither candidate satisfies all six frozen requirements:

- Candidate A has a real problem, endpoint and plants, but lacks an established
  affected non-LLM population, lacks a demonstrated semantic differential over
  Accelerate/manual placement, and fails current M0.
- Candidate B has a meaningful correctness contract, but its population/value gate
  did not pass and a strong Ray actor matched the tested capability.

Therefore **R2 records `DEFER` and selects no action**. R3 runtime implementation,
R4 plants for a selected action, and R5/R6 comparative campaigns are unauthorized.
This is a submission decision under current evidence, not abandonment of PyTorch GPU
disaggregation, lifecycle management, transactions or the Tensor Process research
direction.

## 5. What could reopen the gate

Reopening requires a new prospectively frozen R2 version based on evidence that did
not exist at this decision boundary. It may not merely rename one of the failed
premises. At minimum:

- for immutable residency: a neutral, mechanically enumerable non-LLM population
  screen showing that residency changes safe packing or an operator SLO for a
  material subset, plus a pre-implementation semantic ablation against
  state-dict/manual/profile placement; or
- for mutable state: independently obtained deployment evidence establishing a
  population with consequential mutable state, explicit boundaries and an aggregate
  parking/relocation endpoint that survives the Ray actor baseline.

Until then, the scientifically correct action is to preserve the R1 contract and
existing implementation as research infrastructure, resolve venue eligibility, and
not spend the ASPLOS cycle rebuilding a mechanism whose value premise is missing.
