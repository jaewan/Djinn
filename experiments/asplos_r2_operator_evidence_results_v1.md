# R2 operator-evidence gate O results v1

Status: **`DEFER_O`; semantic gate S and R3 are not authorized**

Date: 2026-08-19

Protocol SHA-256:
`5986c37ae8fbc19e5b0708d08d3930f411380820af032ff209c4452a3aafbacc`

Machine records:

- `experiments/asplos_r2_operator_evidence_coding_v1.json`
- `experiments/asplos_r2_operator_evidence_result_v1.json`
- reducer: `scripts/asplos_r2_operator_gate.py`
- plants: `tests/test_asplos_r2_operator_gate.py`

## 1. Mechanical verdict

All 12 frozen sources were accessible and every required field was coded. The
reducer found:

- 0 qualifying direct public deployment traces;
- 0 qualifying independent operator reports;
- 0 qualifying organizations; and
- 0 phase-relevant qualifying reports.

The formal verdict is `DEFER_O`. Six planted cases show that the reducer can return
`PASS_O_PHASE`, `DEFER_O_PHASE`, `DEFER_O`, and `INDETERMINATE_O`, including the
six-report/three-organization and inaccessible-source boundaries.

## 2. Why apparently positive sources did not pass

The negative verdict does **not** mean GPU model residency is unimportant. It means
the public evidence does not meet the frozen operator standard for this particular
phase-aware non-LLM action.

- [Salesforce's serving report](https://engineering.salesforce.com/how-aws-sagemaker-inference-components-save-ai-inference-costs-by-up-to-8x/)
  establishes real model-level over-provisioning and GPU sharing, but its quantified
  result is LLM hosting and does not separate non-LLM workloads.
- [Uber Michelangelo](https://www.uber.com/fr/en/blog/from-predictive-to-generative-ai/)
  establishes latency-sensitive non-LLM serving and elastic GPU sharing, but no
  immutable-residency consequence.
- [Uber Neuropod](https://www.uber.com/be/en/blog/introducing-neuropod/)
  establishes the value of transparent remote execution across hundreds of models,
  but not GPU weight residency pressure.
- [Airbnb's production PyTorch serving report](https://medium.com/airbnb-engineering/task-oriented-conversational-ai-in-airbnb-customer-support-5ebf49169eaa)
  establishes low-latency GPU serving and parallel model scoring, but no
  loading/eviction or memory outcome.
- [AWS's non-LLM GPU multi-model study](https://aws.amazon.com/blogs/machine-learning/achieve-high-performance-at-scale-for-model-serving-using-amazon-sagemaker-multi-model-endpoints-with-gpu/)
  directly measures model count, failures and latency under a memory threshold, but
  uses simulated random traffic rather than a natural deployment population.
- [SageMaker MME documentation](https://docs.aws.amazon.com/sagemaker/latest/dg/multi-model-endpoints.html)
  explicitly documents memory-pressure eviction and cold starts, but is product
  behavior rather than an independent operator report.
- [KServe's multi-model guide](https://github.com/kserve/kserve/blob/master/docs/MULTIMODELSERVING_GUIDE.md)
  motivates fewer GPUs, but its quantified overhead is host-side and it reports no
  natural immutable-residency outcome.
- [NVIDIA Run:ai swapping](https://developer.nvidia.com/blog/cut-model-deployment-costs-while-keeping-performance-with-gpu-memory-swap/)
  is a simulated LLM/vLLM experiment.
- [Clockwork](https://arxiv.org/abs/2006.02464) validates whole-model PageCache
  scheduling, but maps a generic serverless arrival trace onto experimental model
  requests; the trace does not directly contain model residency outcomes.
- [Nexus](https://www.microsoft.com/en-us/research/publication/nexus-a-gpu-cluster-engine-for-accelerating-dnn-based-video-analysis/)
  is the strongest phase-fragment evidence, but its long-running deployment is a
  research evaluation rather than an operator report of a naturally forced
  residency problem.
- [INFaaS](https://www.usenix.org/system/files/atc21-romero.pdf) establishes
  model-variant resource tradeoffs experimentally, not operator residency evidence.
- [Alibaba's public GPU trace](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020)
  is a real production trace, but lacks model identity, immutable loading/eviction
  and GPU-memory outcome fields.

## 3. Interpretation

The evidence supports three narrower statements:

1. whole-model multi-model serving and GPU sharing are important and already served
   by mature incumbents;
2. transparent PyTorch remote execution has independent operator motivation; and
3. phase/fragment execution has research evidence but not the required operator
   grounding.

It does not establish that automatic PyTorch phase-aware immutable residency is a
currently underserved operator problem. Running semantic gate S now would optimize
a mechanism before establishing its owner.

## 4. Decision and reopening condition

Per the frozen protocol:

- do not run S;
- do not implement the residency ring, scheduler, or Tensor Process R3 slice;
- retain the v2 `PASS_P` result as public-reference opportunity evidence; and
- retain guard-qualified Stack control, storage-aware movement, compiler variants,
  mutable lifecycle, and LazyTensor as parked hypotheses rather than parallel
  engineering projects.

O may reopen only with independently collected evidence: at least six operator
interviews across three organizations under the existing questions, or a public
trace that directly exposes natural model identity, arrivals, GPU residency and
loading/eviction/SLO outcomes. A benchmark generated by this project cannot repair
the missing operator evidence.
