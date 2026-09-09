# Djinn Infrastructure Integration Decision

- Status: working architecture decision record; not a frozen API, implementation
  specification, or paper claim
- Date: 2026-08-16
- Scope: the relationship among Djinn, Djinn Fabric, Ray, vLLM, SGLang, and the
  application-level workflow coordinator
- Paper policy: record the decision now; update paper prose only after the design,
  implementation, and prospective experiments stabilize

> **Current post-G4 decision (2026-08-17):** Djinn remains a PyTorch
> GPU-disaggregation project. The continuation ABI is preserved as an internal and
> reference mechanism but is not the supported headline abstraction. The current
> prospective mechanism is a new isolated path for guard-qualified, calibrated
> PyTorch resource contracts and cross-tenant compile-policy/admission control.
> Ray remains the process/cluster substrate; vLLM/SGLang retain KV/token ownership.
> Read the 2026-08-17 addendum (§A–§I) before acting on earlier phase ordering. This
> box resolves apparent conflict with §2; it does not alter any measured result.

> **Near-term priority override (2026-08-18):** First produce or decisively defer an
> ASPLOS-publishable repair of the accepted-but-unpublished OSDI Djinn system. Retain
> the declared-subset remote-PyTorch thesis and the working LazyTensor path; repair
> its scope, lifecycle authority, baselines, applications, concurrency model, and
> evidence. The guard-qualified resource-contract mechanism remains the post-ASPLOS
> program. Do not implement its new scheduler before the ASPLOS decision unless the
> frozen paper thesis requires a bounded compiler seam. Read §J before using §H's
> resource-control-first takeover order.

## How to use this record at takeover

This file is the architectural decision and resumption guide for the infrastructure
integration question. It is not a substitute for inspecting the live repository.
A fresh session should:

1. read this file completely;
2. capture the live branch, HEAD, worktrees, and dirty files before editing;
3. obtain the parallel session checkpoint using the template in Section 18;
4. compare that checkpoint with the creation-time evidence snapshot in Section 1.1;
5. classify each difference as `implemented and verified`, `implemented but
   unverified`, `still open`, `retracted`, or `new blocker`;
6. continue from the earliest unresolved correctness dependency in Section 9;
7. update canonical plans in the order in Section 14, with one file owner at a time;
   and
8. leave paper prose frozen until the implementation and confirmatory evidence gates
   pass.

Status vocabulary used in this record:

- **Observed:** reproduced in code, tests, or artifacts at the stated snapshot.
- **Decision:** the selected architecture until evidence causes an explicit revision.
- **Hypothesis:** a prospective scientific claim with a falsifier; not a result.
- **Planned:** proposed but not established as implemented.
- **Blocker:** a known condition that prevents the stronger claim or next phase.

When documents conflict, preserve prospective protocols and the scientific record.
For facts about implementation, prefer live code plus reproduced tests and sealed raw
artifacts over prose. For experimental analysis, a prospectively frozen protocol
continues to govern exclusions and endpoints even if later code changes. Record any
conflict rather than silently choosing the more favorable source.

## 1. Purpose

This document preserves the architectural conclusions reached after reviewing the
current runtime, transactional tensor-continuation proposal, state-census plans,
NSDI-named Fabric plan, natural-workload work, and the current capabilities of Ray,
vLLM, and SGLang.

It exists to prevent future sessions from drifting among three incompatible stories:

1. Djinn as a general replacement for Ray;
2. Djinn as a replacement for vLLM/SGLang; or
3. Djinn as only another remote tensor RPC and parking implementation.

The decision is intentionally recorded in a new file so an active parallel
implementation session can checkpoint without concurrent edits to canonical plans.
After that checkpoint, the canonical design, NSDI, continuation, and evaluation plans
must be reconciled with this record. This record does not overwrite newer measured
evidence and must be revised if prospective experiments falsify it.

### 1.1 Creation-time evidence snapshot

This snapshot is historical context for reconciliation, not a claim about the state
after the parallel session finishes.

- Checkout: `paper/asplos-runtime` at
  `7f26c811e371c377a225f6e4494caa92b643a9e3` on 2026-08-16.
- This memo was newly created and uncommitted. The checkout already contained many
  unrelated user/parallel-session changes, which this session did not modify.
- A typed continuation bundle, registered transition path, versioned persistent-state
  operations, atomic multi-state CAS publication, and matched actor/evaluation work
  exist. Their presence does not establish the full transactional or distributed
  claim.
- No implemented Ray adapter or vLLM/SGLang integration was found under `djinn/`.
  `djinn/backends/__init__.py` still described vLLM as future. Dependency declarations
  are not integrations.
- The registered-transition path replayed a receipt using session ID, operation ID,
  and registered-transition digest without binding the complete invocation. This was
  reproduced as a different-input/same-operation-ID replay and is a release blocker.
- Stored manifest/payload reconstruction, request-session binding, and exact deployed
  transition identity had additional known gaps described in Section 9.
- The NSDI documents describe a distributed tensor-session Fabric and prospective N1
  interfaces. This session did not validate a complete multi-host Fabric, durable
  cross-worker recovery, a Ray comparison, or cluster-scale placement evidence.
- The most recent six-natural-workload campaign visible at takeover was an
  `.inprogress` rejected/non-authoritative run with unresolved provenance/environment
  issues. It must not be converted into integration evidence by documentation edits.
- Prior focused and full CPU/GPU tests established useful prototype coverage, but no
  current test count is made normative here because the parallel session may change
  code and the new owner must rerun the suites appropriate to its changes.

The immediate technical direction at creation was therefore: repair transactional
identity and bundle/session binding, freeze and refine the state machine, then build a
competent Ray baseline before a Djinn-on-Ray adapter or broad Fabric scheduler.

### 1.2 Source map

Read only the sources needed for the resumed objective, but use this map to avoid
mistaking a historical or working document for implemented truth:

- `DJINN_DESIGN_AND_RESEARCH_PLAN.md`: working cross-paper architecture and gates.
- `DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md`:
  adversarial scientific review, substitution tests, hypotheses, and kill criteria.
- `DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_NEXT_SESSION.md`: historical continuation
  handoff with dated addenda; reconcile rather than assuming its earliest status.
- `DJINN_STRONG_SCIENCE_NEXT_SESSION_20260815.md`: correctness and evidence campaign
  requirements.
- `docs/STATE_CENSUS_RESEARCH_PLAN.md` and
  `state_census/audit/DECISION_MEMO.md`: prevalence, temporal, and economic gates.
- `RUNTIME_INTERFACE.md`: working shared-interface ledger; distinguish `DRAFT`,
  prospective, and verified rows.
- `NSDI_UNBLOCK_NEXT_SESSION.md`: audit of missing N1 dependencies at its recorded
  snapshot; reverify before reuse.
- `/home/anna_yoon/Djinn_pillar2_recovery/NSDI_SUBMISSION_PLAN.md`: NSDI-named Fabric
  research plan in the sibling recovery checkout at memo creation.
- `/home/anna_yoon/Djinn_pillar2_recovery/NSDI_WORK_SESSION_PROMPT.md`: historical
  Fabric work-session procedure.
- `ASPLOS_A40_CLAIM_EVIDENCE_LEDGER.md` and artifact-local manifests: claim/evidence
  provenance where current and sealed.

External capability sources consulted for this decision, all to be rechecked before a
new campaign because upstream systems change quickly:

- [Ray actors and resources](https://docs.ray.io/en/latest/ray-core/key-concepts.html)
  and [actor fault tolerance](https://docs.ray.io/en/latest/ray-core/fault_tolerance/actors.html);
- [Ray Direct Transport](https://docs.ray.io/en/latest/ray-core/direct-transport.html),
  including its alpha status and tensor mutability limitations at the review date;
- [Ray Serve LLM architecture](https://docs.ray.io/en/latest/serve/llm/architecture/core.html),
  including its vLLM and SGLang engine integration;
- [vLLM disaggregated prefill and KV connectors](https://docs.vllm.ai/en/v0.21.0/features/disagg_prefill/)
  and [current serving APIs](https://docs.vllm.ai/en/latest/serving/online_serving/);
  and
- [SGLang HiCache design](https://github.com/sgl-project/sglang/blob/main/docs_new/docs/advanced_features/hicache_design.mdx).

The paper and results summaries are consumers of verified evidence, not authorities
for whether a mechanism exists or a campaign is valid.

## 2. Executive decision

> Djinn should be a substrate-neutral transactional tensor-continuation and
> state-placement layer. Ray should be the preferred production cluster/process
> substrate. vLLM or SGLang should retain token execution and KV-cache ownership.
> A standalone Djinn substrate should remain as a reference implementation,
> correctness oracle, deployment option, and experimental control.

Djinn is not a general Ray replacement. Djinn Fabric may outperform Ray's generic
policies for the narrow problem of placing computation around explicitly described,
versioned tensor state. That is a domain-specific scheduling contribution, not a
claim to replace Ray's cluster membership, provisioning, actor/task framework,
autoscaling, deployment, observability, or ecosystem.

Djinn is not a replacement for vLLM or SGLang. For prompt-in/text-out workloads whose
consequential state is tokens, KV cache, or an engine-native encoder cache, the native
serving engine is the correct system. Djinn is justified only where consequential
state lies outside those engines' native state model.

The intended community value is therefore:

> Ray schedules and supervises distributed computation; vLLM/SGLang serves language
> models and manages KV; Djinn gives the rest of a stateful ML application's tensor
> state a portable, versioned, transactional, placement-aware lifecycle.

This is a hypothesis to test, not a current performance or adoption claim.

## 3. System boundary

The preferred stack is:

```text
Application / agent / scientific workflow
                  |
      Workflow coordinator / effect log
                  |
              Ray / Ray Serve
    provisioning-facing process substrate,
    actors, placement groups, supervision,
    autoscaling, deployment, coarse resources
                  |
         Djinn Fabric control plane
    continuation ledger, ownership, versions,
    epochs, receipts, state-aware routing,
    park/move/recompute decisions
                  |
        +---------+----------+
        |                    |
 Djinn tensor workers   vLLM/SGLang engines
 non-KV continuation    tokens, batching, KV,
 execution and state    prefix/encoder caches
```

The layers can be co-located, but co-location does not merge their correctness or
resource-ownership domains.

### 3.1 Responsibility matrix

| Responsibility | Primary owner | Required Djinn interaction |
|---|---|---|
| Machine/GPU provisioning | Kubernetes, cloud, Slurm, or operator | None beyond declared capacity and topology |
| Node membership, actor processes, placement groups, restart | Ray in the preferred substrate | Bind every process incarnation to a distinct Djinn worker generation |
| Generic task/actor scheduling | Ray | Djinn must not reimplement arbitrary task scheduling |
| Token scheduling and continuous batching | vLLM/SGLang | Djinn must not place individual decode steps |
| KV and engine-native prefix/encoder cache | vLLM/SGLang | Exchange typed session/continuation coordinates only where needed |
| Model-parallel engine rank placement | Ray plus vLLM/SGLang | Treat an engine replica/group as a placement unit |
| Logical tensor-continuation identity | Djinn | Bind session, continuation, schema, version, storage graph, and digest |
| Non-KV tensor storage/view/alias semantics | Djinn | Preserve the declared contract exactly or fail closed |
| Versioned update, CAS, operation identity, receipts | Djinn | Refine the frozen state machine and record histories |
| Ownership epochs, fencing, leases, close, cleanup | Djinn | Fence stale Ray actor/process generations before publication |
| Route/move/park/restore/recompute decision for Djinn state | Djinn Fabric | Use measured model, state, queue, topology, and SLO costs |
| Physical HBM admission across co-located systems | A single explicit admission authority | vLLM/SGLang and Djinn must not independently spend the same free bytes |
| External tool calls, database writes, and workflow effects | Application workflow coordinator | Use an outbox, saga, or effect log; Djinn receipts cover only Djinn state |

### 3.2 Substrate neutrality

The continuation ABI, state machine, validation, receipts, and history format must not
depend on Ray. A target organization is:

```text
djinn.core
    continuation ABI and validation
    transition identity and receipts
    reference state machine and histories

djinn.fabric
    semantic state ledger
    placement and movement planner
    fencing and migration protocol

djinn.substrates.local
    reference/local-process implementation

djinn.substrates.ray
    Ray actors, placement groups, lifecycle, and transport adapter

djinn.integrations.vllm
djinn.integrations.sglang
    sidecar/session-coordinate and admission integrations
```

Names above are conceptual and do not authorize source reorganization before an API
review. The design requirement is dependency direction: the core must not import Ray,
vLLM, or SGLang.

## 4. Why Djinn should not replace Ray wholesale

The NSDI-named Fabric plan proposes a cluster-wide control plane for tensor sessions.
That wording must not be expanded into a generic cluster manager. A credible Ray
replacement would additionally require mature implementations of:

- node discovery, membership, and failure detection;
- general task and actor scheduling;
- placement groups and gang scheduling;
- CPU, GPU, memory, and custom-resource isolation;
- autoscaling and infrastructure-provider integration;
- deployment rollout, draining, health checking, and rollback;
- logging, metrics, debugging, dashboards, and operational tooling;
- generic object/task lineage, transport, backpressure, and cancellation;
- multi-tenant quotas, authentication, and administrative policy; and
- ecosystem integrations already expected by production users.

Reimplementing these does not strengthen the tensor-continuation thesis. It creates a
large engineering comparison that Djinn is unlikely to win and obscures the scientific
question.

A standalone Djinn deployment remains legitimate for a fixed-purpose appliance or
research testbed with externally provisioned workers. It must be described as a
specialized tensor-session fabric, not as a full general-purpose Ray replacement.

## 5. Where Djinn may be better than Ray

Ray can place processes using resource requests and can exploit object locality. Djinn
may possess additional state semantics that materially change a legal placement:

- the complete declared continuation and its storage graph;
- private versus immutable versus reconstructible state;
- current committed version, expected version, and ownership epoch;
- outstanding borrows, publications, receipts, and retention obligations;
- state size, dirty fraction, tier, and measured movement cost;
- whether recomputation is legal and its measured cost;
- model identity and worker compatibility;
- predicted next use, idle interval, priority, and resume SLO; and
- the requirement to fence an old owner before a new owner can publish.

The defensible claim is not that Djinn beats an uninformed least-load Ray policy. The
defensible question is:

> Does Djinn provide a reusable abstraction, stronger correctness, or better
> crash-inclusive SLO goodput than a competent application author implementing the
> same stateful workload using Ray actors and a custom router?

If the competent Ray implementation is equivalent in semantics and performance and
requires comparable code and engineering time, Djinn Fabric should be narrowed.

## 6. Workload thought experiments and predicted outcomes

These predictions guide prospective workload selection. They are not results.

### 6.1 Ordinary chat or completion serving

State is tokens and KV. Ray Serve plus vLLM/SGLang already supplies deployment,
routing, batching, prefix reuse, and engine-native cache management. Djinn adds a
control path without a distinct state object.

Prediction: Djinn loses or is unnecessary. This is a negative control, not a hero
workload.

### 6.2 Long-context or multi-turn serving dominated by KV

Modern KV connectors, offload, disaggregated prefill, prefix/radix caching, and
hierarchical cache are the strongest alternatives.

Prediction: Djinn is unjustified unless the application also contains consequential
non-KV state. Djinn must never repackage KV as a generic tensor solely to create a
positive result.

### 6.3 Heterogeneous multimodal or agent workflow

Candidate state includes recurrent policy tensors, visual/world state, maps,
uncertainty, trajectory statistics, online adapters, or other application state that
survives tool waits. Ray can orchestrate components and vLLM can serve language
tokens, but the application author otherwise implements state identity, serialization,
retry, versioning, parking, migration, and cleanup.

Prediction: strong potential synergy if the non-KV state is large or expensive to
recompute, has natural idle intervals, and Djinn reduces workload-specific trusted
code while meeting the SLO.

### 6.4 Streaming ASR, temporal, recurrent, or iterative scientific ML

These programs may have natural non-KV continuations and no need for a token engine.
A Ray actor is the strongest generic baseline.

Prediction: Djinn may add portable exact tensor state, versioned transitions, parking,
and recovery beyond a process-local actor. Value fails if serialization or adapters
cost as much as a competent actor/checkpoint implementation.

### 6.5 Mixed branching search

vLLM/SGLang should share token-prefix KV. A future Djinn COW mechanism could share a
large non-KV continuation and copy only branch dirtied storage.

Prediction: potentially differentiated, but COW is authorized only after a natural
workload shows large branchable state, small dirty fractions, and a win over full copy,
native snapshot, and recomputation.

### 6.6 Actor crash, relocation, or scale-down

Ray can restart a process, but process-local tensor state must be reconstructed. A
mature Djinn could acquire a fenced committed continuation on a replacement actor.

Prediction: strong complement if Djinn demonstrates the documented outcome at every
crash cut. No durable recovery claim is permitted while state and receipts remain
process-local.

### 6.7 Online RL and weight updates

Serving engines increasingly expose native pause/resume and weight-update paths.
Djinn should not manage inference-engine model weights merely to claim integration.

Prediction: weak or moderate opportunity limited to non-KV rollout, optimizer,
controller, or environment state that the native RL stack does not already manage.

## 7. Ray integration contract

The first Ray integration should be deliberately small.

### 7.1 Initial shape

- Create stable, long-lived Ray actors representing Djinn workers.
- Use Ray resource requests and placement groups to place worker processes.
- Assign a new Djinn worker-generation identifier to every process incarnation.
- Let Djinn select among already placed workers for each session transition.
- Do not create, destroy, or migrate a Ray actor for each request.
- Treat Ray transport as a data plane, never as proof of continuation immutability or
  transactional publication.

### 7.2 Restart and retry rules

- A Ray actor restart reruns construction and therefore creates a new Djinn generation.
- Actor name or handle equality must not imply state-owner continuity.
- The old generation must be fenced before the replacement publishes.
- A retried request must carry the same operation ID and canonical full-request digest.
- Reuse of one operation ID for a different digest must fail as a collision.
- A receipt replay must return only the outcome bound to that complete invocation.
- Completed versus unknown outcomes must remain typed after acknowledgement loss.

### 7.3 Scale-down and draining

Ray's autoscaler can view an actor as idle even when it owns valuable state. Before
termination, the integration must:

1. stop new admission;
2. inventory committed continuations, borrows, receipts, and transfers;
3. migrate, park durably, reconstruct, or explicitly declare loss according to the
   contract;
4. fence the retiring generation;
5. confirm cleanup; and
6. only then allow actor termination.

An autoscaler that kills an actor without this handshake is not a valid recovery arm.

### 7.4 Scheduling ownership

Ray decides where worker processes exist. Djinn decides which eligible worker should
serve a tensor continuation and whether its state should move. A later integration may
feed Djinn drain cost, state inventory, or placement preferences into Ray, but there
must remain one authoritative decision at each layer.

## 8. vLLM and SGLang integration contract

Djinn should integrate as a sidecar state service or workflow layer, not by replacing
the engine scheduler or storing engine KV through the generic continuation path.

### 8.1 Identity

The workflow should distinguish at least:

- application/workflow ID;
- Djinn session and continuation ID;
- Djinn operation ID and request digest;
- inference-engine request/session/continuation coordinate where supported;
- model and adapter version; and
- external-effect ID where a tool or database is involved.

Equality in one namespace must not imply equality in another. In particular, a token
prefix/KV continuation is not automatically equal to the complete application tensor
continuation.

### 8.2 State ownership

- vLLM/SGLang owns token scheduling, KV blocks, prefix/radix sharing, and native
  encoder/cache objects.
- Djinn owns only explicitly declared non-KV tensor continuations.
- The application coordinator owns ordering between generation, tools, and Djinn
  transitions.
- No end-to-end exactly-once claim is allowed without an effect log, transactional
  outbox, or explicitly modeled saga.

### 8.3 HBM admission

Co-located Djinn and an inference engine cannot independently treat observed free HBM
as spendable. Integration requires one reservation protocol that accounts for:

- engine weights and KV reservations;
- Djinn resident and restoring state;
- old/new continuation overlap during publication;
- workspaces and in-flight transfers;
- allocator reserve and fragmentation; and
- a measured safety margin.

Until this exists, separate GPU allocation is safer and all claimed co-location gains
are premature.

## 9. Correctness prerequisites before integration claims

The following are release blockers for a transactional Ray integration, even if unit
tests or natural workloads otherwise run:

1. Receipt replay must bind the canonical complete request, not only the registered
   transition implementation.
2. Continuation manifest and payload storage must be bound to the expected whole
   digest and to request/session/continuation identity.
3. Registered transition identity must bind the exact deployed behavior and measured
   dependencies, not caller labels or mutable unmeasured globals.
4. Continuation roots and mandatory oracles must be mechanically derived from one
   declared inventory so missing final state is not expressible as a passing test.
5. Top-level arm separation must be strengthened where nested mutable state can be
   shared.
6. Fence, close, lease expiry, migration, receipt publication, and CUDA completion
   must refine one frozen state machine.
7. The implementation must record histories suitable for an executable reference
   checker and formal-model refinement.
8. Resource bounds must apply before hostile parsing/allocation as well as during
   validation.
9. Cross-worker durability and recovery must be claimed only for state actually
   stored outside the failed process generation.

Finding or repairing a prepublication bug does not permanently falsify the research
question. It invalidates the affected confirmatory campaign and requires repair,
refreeze, and fresh evidence.

## 10. Scientific hypotheses

### H-INT1: differentiated integration

A frozen Djinn continuation interface supports at least three successful applications
across two workload classes; a strong abstraction target is four applications across
three nonredundant classes. At least two lineages have consequential non-KV state.

Relative to the strongest practical Ray/application-RPC implementation:

- at least 75% of the declared application contracts complete;
- integration takes no more than one engineer-day per application;
- median workload-specific state/remote-execution adapter code is at least 50% lower;
- no Djinn runtime repair is made after a held-out application is disclosed; and
- every application meets a prospectively frozen class-specific SLO.

### H-INT2: transactional correctness under a Ray substrate

For the declared single-state, live-generation contract, every recorded completed
history is accepted by the frozen reference model; stale writers, epochs, and worker
generations never publish; duplicate operations obey complete-request digest identity;
and close/expiry drains or prevents all relevant publications. The threshold is zero
silent state, output, ownership, receipt, or cleanup divergence.

### H-INT3: economic state-aware placement

Compared with the strongest competent Ray baseline, Djinn improves crash-inclusive SLO
goodput by at least 1.25x with the lower 95% paired confidence bound above no
improvement across two independent workload lineages. Protected p95/p99 latency stays
within the frozen SLO and the protected secondary latency is no more than 20% worse.

GPU-hours, bytes moved, restore cost, queueing, aborted work, and host-link utilization
are prespecified secondary outcomes and must not be combined post hoc into a favorable
metric.

### H-INT4: benefit beyond native KV systems

At least two successful lineages derive material benefit from non-KV state that a
current vLLM/SGLang-native implementation cannot reproduce within the frozen
equivalence and SLO margins. A workload whose benefit is entirely KV, prefix, or
engine-native encoder cache does not support this hypothesis.

### H-INT5: optional branch efficiency

Only if a natural workload exhibits large branchable non-KV state and small dirty
fractions, explicit immutable COW fork improves SLO-feasible branches per HBM or
reduces copy/recompute cost while preserving exact branch isolation.

## 11. Mandatory baselines and ablations

All equivalent arms must use the same kernels, model versions, inputs, offered load,
admission budget, failure schedule, and correctness oracles where legal.

### 11.1 Required systems arms

1. Resident/local PyTorch reference.
2. Hand-written application RPC where it is the strongest practical alternative.
3. Serialized Ray actor with an operation-ID receipt cache.
4. Concurrent/versioned Ray actor with expected-version conflicts.
5. Ray actor with competent manual parking/movement and the same phase/next-use hints.
6. Djinn on the Ray substrate.
7. Standalone Djinn using the same continuation semantics and placement policy.
8. Relevant vLLM/SGLang-native implementation for KV/encoder-dominated applications.
9. Offline placement oracle for tractable traces.

The Ray baselines must receive semantic parity: acknowledgement-loss handling,
retention, fencing, cleanup, failure injections, and complete application correctness.
They must not be intentionally naive.

### 11.2 Required policy arms

- random eligible worker;
- stateless least load;
- sticky session/state affinity;
- model affinity;
- state transfer on demand;
- always move to least load;
- legal discard/recompute;
- Djinn measured cost policy; and
- offline oracle.

### 11.3 Required substrate ablation

Compare the same Djinn semantics and policy on standalone and Ray substrates. Report:

- control-path latency and throughput;
- queueing and backpressure;
- process start/restart and recovery time;
- transport bytes and copies;
- placement quality;
- operator/deployment complexity; and
- failure outcomes.

This ablation establishes whether Ray is a useful substrate, an unacceptable overhead,
or neutral. It is not a contest over unrelated Ray features.

## 12. Kill and narrowing criteria

Stop or sharply narrow the integration/Fabric thesis if a prospective campaign shows
any of the following:

1. A frozen competent Ray actor supports held-out applications with identical required
   semantics, comparable code/engineering, and crash-inclusive SLO goodput equivalent
   within a prespecified 10% margin.
2. Fewer than three applications across two classes succeed, completion is below 75%,
   or integration/code thresholds fail.
3. Consequential state is overwhelmingly KV/encoder cache and vLLM/SGLang reproduces
   the benefit.
4. Natural aggregate idle non-KV state does not bind schedulable HBM or reclaimed
   memory admits no additional SLO-qualified work.
5. Restore plus incremental queueing exceeds the frozen resume budget.
6. Park/restore/migration traffic exceeds the frozen host/network-link budget.
7. Transactional double buffering, retained borrows/receipts, or CAS-conflict waste
   eliminates the capacity benefit.
8. Shared HBM admission with vLLM/SGLang cannot be made safe or requires invasive,
   version-fragile engine changes.
9. Any silent state, ownership, receipt, output, cross-tenant, or cleanup divergence
   occurs. Stop, repair, refreeze, and discard the affected confirmatory campaign.
10. The only positive workload was selected or constructed around Djinn after its
    mechanism was implemented.
11. The standalone Fabric's only advantage comes from omitting production features
    supplied by Ray rather than from semantic state handling.

A failure of distributed placement does not erase a useful continuation ABI,
Inspector, StateBench, or Ray library integration. Claims must narrow to the surviving
evidence.

## 13. Implementation and research sequence

Senior-research priority order is:

```text
record this decision
        |
checkpoint parallel implementation work
        |
repair complete-request identity and bundle/session binding
        |
freeze continuation API and formal state machine
        |
build the strongest generic Ray actor baseline
        |
implement a minimal Djinn-on-Ray adapter
        |
run held-out natural non-KV applications
        |
test vLLM/SGLang sidecar composition where applicable
        |
measure integration and correctness advantage
        |
implement distributed placement only if headroom remains
        |
implement COW only if natural branching passes its gate
        |
update paper claims from sealed evidence
```

Do not build a broad cluster scheduler before the competent Ray baseline. Do not build
vLLM/SGLang integration around a workload whose state is already natively managed. Do
not optimize the continuation hot path before its retry/publication semantics are
correct.

## 14. Document reconciliation plan

After the parallel session reports a clean checkpoint, one integration owner should
update documents in this order:

1. `DJINN_DESIGN_AND_RESEARCH_PLAN.md`
   - incorporate the layered architecture and substrate-neutral core;
   - state Ray as the preferred production substrate;
   - preserve standalone Djinn as reference/control;
   - reject a generic cluster-manager claim.
2. The NSDI-named `NSDI_SUBMISSION_PLAN.md`
   - redefine "cluster-wide control plane" as a tensor-session control plane;
   - add Ray as both default substrate and mandatory strong baseline;
   - add actor-generation fencing, drain-before-scale-down, and substrate ablation;
   - retain real multi-host resource gates.
3. `DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_NEXT_SESSION.md` and the active
   continuation handoff
   - order request identity, bundle/session binding, transition identity, state-machine
     refinement, and Ray retry integration before COW or placement.
4. State-census and experiment protocols
   - add non-KV prevalence and Ray/vLLM substitutability fields;
   - freeze application selection, SLOs, equivalence, and kill criteria prospectively.
5. `RUNTIME_INTERFACE.md`
   - update only for implemented, tested, reviewed API or wire behavior;
   - never copy future architecture into the implemented-contract table.
6. Claim/evidence ledgers
   - distinguish observed, inferred, future, retracted, and falsified claims.
7. Paper prose
   - update last, after design and implementation upgrades and sealed experiments.

Historical documents should receive a dated supersession note rather than silent
rewriting when their original content is part of the scientific record.

## 15. Parallel-session coordination

While another session is active in a shared filesystem:

- this decision memo is the only file created for the present discussion;
- do not concurrently edit canonical plans owned by the other session;
- the active session should report branch, HEAD, modified files, tests, artifacts,
  public API/wire changes, unresolved failures, and conflicts with this decision;
- one integration owner should reconcile overlapping documents after checkpoint;
- implementation evidence overrides an assumption in this memo, but the discrepancy
  must be recorded explicitly; and
- no session should mark a design proposal as implemented merely because another
  session planned it.

## 16. Explicit non-claims

Until independently established, do not claim:

- that Djinn replaces Ray or is a general cluster manager;
- that Djinn outperforms Ray for generic tasks or actors;
- that Djinn replaces vLLM/SGLang or improves token throughput;
- that generic Djinn handling is superior for KV state;
- that Ray restart plus Djinn currently provides durable continuation recovery;
- that a Djinn receipt makes tool calls or database writes exactly once;
- that multi-GPU functional correctness proves cluster-scale placement value;
- that two GPUs on one host establish multi-host failure-domain behavior;
- that automatic Python/PyTorch lifecycle discovery is general or required;
- that tensor-state snapshot/fork is process or CUDA-process fork; or
- that planned Ray/vLLM/SGLang adapters exist in the current repository.

## 17. Open questions to resolve prospectively

1. Which natural applications have consequential non-KV state large enough and idle
   long enough for placement to matter?
2. Is the right Ray mapping one actor per GPU, one actor per model replica, or a
   separate Djinn state actor plus execution actors?
3. Where does durable continuation and receipt metadata live after worker loss?
4. Can the Djinn policy obtain accurate queue and reclaimable-memory information from
   Ray and serving engines without fragile private APIs?
5. Can one HBM admission authority safely coordinate Djinn with vLLM/SGLang?
6. Does Ray Direct Transport or NIXL preserve the ownership and immutability contract
   required by Djinn, or must payload transfer remain private and checksummed?
7. Does serialized per-session execution meet the SLO with less wasted GPU work than
   concurrent CAS?
8. Does a state-aware policy materially beat sticky and model-affine routing after all
   movement, conflict, and double-buffer costs are charged?
9. Is standalone Djinn operationally useful beyond serving as a reference and
   experimental control?
10. Can an independent application adopt the continuation ABI without adopting the
    full Fabric?

These questions must be answered by frozen protocols, matched baselines, prospective
experiments, and independently auditable artifacts rather than architectural
preference.

## 18. Required parallel-session checkpoint

Before canonical plan edits or new integration work, obtain a factual checkpoint from
the parallel session. A response in this form is sufficient:

```text
PARALLEL SESSION CHECKPOINT

Repository/worktree:
Branch:
Base HEAD:
Current HEAD:
Dirty tracked files:
Untracked files created:

Objective actually pursued:
Implemented mechanisms:
Public API or wire changes:
Guarantees now supported:
Explicitly unsupported behavior:

Tests run (exact commands and outcomes):
GPU/host resources used:
Artifacts produced:
Artifact authority status (diagnostic/prospective/confirmatory/rejected):

Known failures or counterexamples:
Scientific protocol deviations:
Claims invalidated or narrowed:
Files that must not be overwritten:

Earliest unresolved dependency:
Recommended next command or experiment:
```

The integration owner must verify this report against git, code, tests, manifests, and
raw outputs. A prose statement such as "all issues fixed" is not a checkpoint.

If the parallel session modified this memo, a canonical plan, the runtime interface,
or a protected artifact, stop reconciliation until the overlapping diffs and ownership
are understood. Preserve both versions; do not resolve a scientific disagreement by
blindly choosing the newest timestamp.

## 19. Takeover decision and readiness gates

After reconciliation, produce a short takeover ledger with one row for every blocker
in Section 9 and one of these outcomes: `PASS`, `FAIL`, `NOT TESTED`, or `SUPERSEDED`
with direct code/test/artifact evidence. Then select exactly one next phase.

### Phase A: correctness repair

Remain here if any complete-request identity, bundle/session binding, transition
identity, publication/fencing, hostile-bound, or history/refinement requirement is
`FAIL` or `NOT TESTED`. Do not begin Ray implementation merely because its scaffolding
is convenient.

### Phase B: strongest Ray baseline

Enter only when the declared local continuation contract is frozen, its adversarial
suite passes, and no known silent divergence remains. Freeze the Ray actor API and
application contracts before exposing held-out application outcomes.

### Phase C: minimal Djinn-on-Ray adapter

Enter only after the serialized and versioned Ray baselines execute through the same
workload kernels and correctness oracles. The first adapter proves process-generation
binding, retry identity, drain/close, and resource reporting; it does not implement a
broad placement optimizer.

### Phase D: natural application and sidecar evaluation

Enter only with prospectively selected applications, declared non-KV state,
equivalence oracles, SLOs, traffic accounting, and frozen exclusion rules. Add
vLLM/SGLang only where the native engine is a meaningful alternative or component.

### Phase E: distributed placement

Enter only if earlier results show semantic/integration value and measurable policy
headroom over competent sticky/model-affine Ray. Require the real multi-host resource
gate from the NSDI plan for network, failure-domain, and cluster-placement claims.

### Phase F: optional COW or broader automation

Enter only after natural branching or lifecycle evidence passes its separate
prospective gate. These mechanisms must not be added to rescue a failed placement or
integration result.

At the end of takeover, update the creation-time snapshot with a dated addendum rather
than rewriting it. Record the selected phase, falsification oracle, owned files, exact
test command, and stop condition. This makes the next session resumable without the
conversation that produced this memo.

---

## Addendum 2026-08-16: takeover checkpoint completed

Per §19, this appends to the record rather than rewriting §1.1.

The parallel implementation session named in the creation-time snapshot is the
session that produced HEAD `7f26c81`; its checkpoint, the Section 9
reconciliation ledger, and the phase selection are in
`DJINN_INTEGRATION_TAKEOVER_CHECKPOINT_20260816.md`.

Outcome: 4 `FAIL`, 2 `NOT TESTED`, 3 `PASS` against Section 9. Blockers 1, 2, 5
and 8 were reproduced on live code by
`scripts/djinn_section9_blocker_probe.py`. **Selected phase: A (correctness
repair)**; Phases B–F remain gated. No Ray, vLLM or SGLang work was performed or
authorized, no wire or public API changed, no canonical plan or paper claim was
edited, and §16's non-claims all still hold.

---

## Addendum 2026-08-17: post-G4 PyTorch semantic-control decision

This is the self-contained handoff for the discussion after G4. It updates the
research option, not the measured record. The detailed design constraints are also
canonicalized in `DJINN_DESIGN_AND_RESEARCH_PLAN.md` §0.3.

### A. Evidence boundary

G4 did not validate the continuation ABI abstraction claim. Its marginal-code
condition was defeated on both measured workloads, while the overall confirmatory
verdict is formally indeterminate because equal-coverage and non-vacuity
preconditions failed. Nothing in this addendum rescues that claim. The original OSDI
semantic-OS vision remains motivation and a research area, not evidence.

The post-G4 question is a new falsifiable question:

> Can PyTorch compiler/runtime evidence drive a cross-tenant resource decision that
> the strongest Ray composition cannot obtain with comparable correctness,
> engineering cost, and SLO economics?

`experiments/djinn_post_g4_direction_screen_v1.md` §C remains authoritative on the
five mechanisms it screened, especially the prohibition on treating one A40 as a
placement experiment. The present addendum introduces an earlier, different gate:
guard-qualified contract feasibility and node-local compile-policy/admission value.
It does not convert a one-GPU result into placement evidence or weaken §C's existing
kill criteria.

### B. Implementation boundary

Decision: **fresh path in the current repository**, neither a green-field rewrite nor
an extension of the old LazyTensor/SRG foundation.

Reuse scientific gates, workload/oracle infrastructure, identity/provenance lessons,
boundary storage observation, and independently validated worker/control-plane
utilities. Quarantine LazyTensor as universal capture, the old SRG/meta-simulator as
an exact authority, the old broad scheduler/cost estimator, per-op RPC as the new hot
path, unproven VMU activation control, and the continuation ABI as the headline.

The expected new boundary is:

```text
application-declared session/quiescence boundary
                |
PyTorch graph/export/guard and mutation evidence
                |
versioned ResourceContract + calibration + uncertainty
                |
node-local Djinn admission / compile-policy authority
                |
PyTorch execution and allocator
                |
Ray actor/process/cluster substrate
```

Ray retains cluster membership, actors, supervision, coarse placement and
autoscaling. PyTorch retains graph optimization, kernel generation, autograd and
allocation. vLLM/SGLang/NVIDIA Dynamo retain token/KV/prefix-cache serving. Djinn's
prospective responsibility is the validity, calibration and cross-workload use of
PyTorch semantic resource evidence.

### C. Prior-art threat audit

The generic idea is already occupied. Any future protocol and paper must include at
least the following systems or mechanisms as threats and, where implementable, as
baselines:

| threat | overlapping contribution | implication for Djinn |
|---|---|---|
| Salus | consolidated GPU execution, persistent/ephemeral memory separation, iteration scheduling | Text/Data/Stack and single-GPU memory sharing are not novel alone |
| Effective GPU Sharing Under Compiler Guidance | compiler-built tasks and runtime resource probes for memory-safe scheduling | compiler-derived admission is not novel alone |
| Quilt | compiler liveness, peak-memory analysis, pools/partitioning and multi-tenant inference scheduling | HBM prediction plus scheduling is not novel alone |
| Clockwork | predictable centralized model serving, caching and SLO admission | predictability and SLO scheduling are not novel alone |
| Gandiva | framework introspection, profiling, time slicing and migration | a semantic scheduler is not novel merely because it is framework-aware |
| Rubick | joint training execution-plan and cluster-resource selection, including checkpointing | adaptive memory/compute control needs a PyTorch-guarded, stateful, request/phase-granular differential |
| G10 | compiler-characterized tensor behavior and proactive tier migration | lifecycle-guided movement is not novel alone |
| PyTorch | Dynamo guards, compile variants, functionalized mutation, remote/local compile caches, activation-memory budgets | compiler features and caches should be composed, not reimplemented or claimed |
| Ray plus profiling | actors, dynamic declarations, affinity, manual/automatic shape buckets and GPU-aware transport | this is the practical defeater, not naive static Ray |
| vLLM/SGLang/NVIDIA Dynamo | engine-native KV/token lifecycle, routing, memory hierarchy and transport | exclude their native state domain unless Djinn adds measured complementary value |

Primary starting sources, to be refreshed at protocol freeze because the field is
moving:

- Salus, <https://proceedings.mlsys.org/paper_files/paper/2020/file/d9cd83bc91b8c36a0c7c0fcca59228f2-Paper.pdf>;
- Effective GPU Sharing Under Compiler Guidance,
  <https://arxiv.org/abs/2107.08538>;
- Quilt, <https://doi.org/10.1016/j.sysarc.2026.103696>;
- Clockwork, <https://www.usenix.org/conference/osdi20/presentation/gujarati>;
- Gandiva, <https://www.usenix.org/conference/osdi18/presentation/xiao>;
- Rubick, <https://openreview.net/forum?id=tuziIJjRj5>;
- G10, <https://arxiv.org/abs/2310.09443>;
- PyTorch Dynamo guards,
  <https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_overview.html>;
- PyTorch activation checkpointing and memory budget,
  <https://pytorch.org/blog/activation-checkpointing-techniques/>;
- PyTorch compile caching,
  <https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html>;
- PyTorch CUDA memory visibility limits,
  <https://docs.pytorch.org/docs/main/torch_cuda_memory>;
- Ray memory scheduling and logical resources,
  <https://docs.ray.io/en/latest/ray-core/scheduling/memory-management.html> and
  <https://docs.ray.io/en/latest/ray-core/scheduling/resources.html>; and
- Ray Direct Transport,
  <https://docs.ray.io/en/latest/ray-core/direct-transport.html>.

Absence of a surveyed system implementing the complete proposed combination is not a
novelty proof. The related-work search must be refreshed immediately before freezing
the experiment and again before paper submission.

### D. Prospective novelty and hypothesis

The candidate contribution is the combination of:

1. a resource envelope keyed to the same guards and exact artifact identity that
   justify reuse of compiled PyTorch code;
2. empirical calibration and explicit uncertainty covering compiler/allocator and
   opaque-allocation gaps;
3. cross-tenant selection among PyTorch memory/compute policies using global pressure
   and SLOs;
4. a guarded connection between graph-local liveness/functional mutations and
   explicitly owned boundary-persistent state; and
5. evidence-carrying decisions that fail to `Unknown` instead of silently applying
   an invalid optimization.

Prospective hypothesis:

> For trusted, `torch.compile`-compatible, stateful or multi-phase PyTorch services,
> guard- and compiler-artifact-keyed, runtime-calibrated resource contracts allow a
> node-local controller to choose execution policies and admit co-resident work with
> better SLO-qualified goodput and no more unsafe oversubscription than the strongest
> manually bucketed Ray composition.

This is potentially novel, but presently unimplemented and unmeasured. The novelty
depends on the complete intersection. Removing guard-qualified validity, cross-tenant
policy control, boundary-state evidence, or conservative invalidation leaves a claim
substantially covered by prior art.

### E. Load-bearing pitfalls

1. Information existing inside PyTorch is not necessarily available through a
   stable public interface. Record API stability and version dependence per field.
2. Dynamo/export evidence precedes final Inductor fusion, autotuning, CUDA graphs and
   workspaces. Static evidence is therefore a bound/input to calibration, not exact
   resource truth.
3. PyTorch allocator snapshots omit some native/custom/NCCL allocations. Reconcile
   allocator accounting with device-total observation and an explicit unexplained
   margin; excess uncertainty yields `Unknown`.
4. Independent peak memory is not additive. Streams, asynchronous kernels,
   fragmentation, dynamic batching and phase overlap require at least a conservative
   temporal model before fine-grained concurrency claims.
5. Ray fractional-GPU declarations do not enforce VRAM. A node-local execution
   authority, shared trusted multiplexor, hardware partition, or explicit
   advice-only scope is required.
6. A compiled-region boundary is not a session or quiescence boundary. Persistent
   application state remains explicit until a prospective lifecycle gate passes.
7. Functionalization can make mutation explicit while obscuring the original Python
   object/storage topology. Map and test aliases/views back to authoritative roots.
8. Higher memory occupancy can reduce latency-qualified throughput through compute,
   cache, bandwidth, copy-engine and communication interference. The endpoint is
   SLO-qualified goodput, not fitted models or admitted bytes alone.
9. Calibration and evaluation must use separate shapes/variants. Evaluate known
   guards, held-out values inside guards, new guard-triggering values, graph breaks,
   opaque allocations, fragmentation, and compiler/allocator policy changes.
10. The first scope is mutually trusted workloads under one deployment owner.
    Untrusted in-process isolation is not implied.

### F. First authorized vertical slice

This addendum authorizes planning and implementation of only the following isolated
feasibility slice after reconciling file ownership with the parallel session:

1. define the `ResourceContract`, evidence vocabulary, identity coverage table, and
   invalidation rules;
2. collect observation-only evidence through the least-private maintainable PyTorch
   interfaces for a declared full-graph/exportable subset;
3. bind calibration to program/weights, guards, compiled artifact, compiler and
   allocator policy, hardware/runtime, and memory-policy variant;
4. implement safe `Unknown`/serialization fallback;
5. generate at least default and alternative activation-memory/recomputation
   variants where PyTorch supports them; and
6. evaluate single-A40 admission using held-out variants.

Do not begin Fabric placement, migration, COW, multi-host scheduling, a general
cluster manager, or paper prose. The A40 can decide interface feasibility,
calibration quality, invalidation safety, adaptive policy value, and node-local
admission. It cannot establish multi-GPU placement or migration value.

### G. Baselines, endpoints and kill gates

Before seeing comparative outcomes, freeze numerical thresholds and include:

- eager/reactive OOM handling;
- static worst-case admission;
- one state-blind high-water mark;
- PyTorch default and manually selected fixed memory policies;
- Ray with strong manual and automatically profiled shape buckets;
- closest Salus/compiler-guided/Quilt-inspired admission;
- Djinn with semantic evidence removed, guard binding removed, adaptive policy
  removed, and runtime calibration removed; and
- an oracle with outcome information unavailable to deployable arms.

Measure crash-inclusive SLO-qualified goodput, p95/p99, OOM/oversubscription,
allocated/reserved/device-total memory, unexplained bytes, coverage/Unknown,
compile/recompile/cache cost, and held-out prediction error. State movement is not
part of the first endpoint.

Kill or narrow if a strong bucketed Ray or one-threshold controller is within the
frozen equivalence band; any consequential unsafe underprediction survives;
coverage is too low; private compiler patches are too extensive; adaptive policy
selection adds no SLO value; a few annotations reproduce the gain more cheaply; the
population collapses to engine-native KV/token serving; or enforcement complexity is
not repaid. A successful single-A40 result authorizes a real multi-GPU protocol; it
does not itself establish placement.

### H. Next-session takeover order

1. Read this addendum, `DJINN_DESIGN_AND_RESEARCH_PLAN.md` §0.2–§0.3,
   `DJINN_G4_RAY_SUBSTITUTION_RESULTS.md` §0, and
   `experiments/djinn_post_g4_direction_screen_v1.md` §C.
2. Inspect branch/HEAD/dirty files and obtain the parallel-session checkpoint before
   touching shared code.
3. Refresh the prior-art table using primary sources; search specifically for
   guard-/variant-keyed resource profiles, compiler-driven multi-tenant admission,
   cross-tenant recomputation-budget selection, and stateful PyTorch scheduling.
4. Write an identity-coverage table and interface-feasibility probe before the
   scheduler. For every key ask: what exactly does this identity cover?
5. Freeze workload population, held-out split, baselines, endpoints, plants and
   numerical kill thresholds before implementing the comparative policy.
6. Build the new path in an isolated package. Do not modify legacy LazyTensor/SRG or
   continuation behavior to make the feasibility result pass.
7. Stop at the earliest failed gate and update these canonical records in place.

This addendum is sufficient to resume the new direction without the conversation
that produced it. It is not sufficient to claim novelty, performance, safety,
placement, or community impact.

### I. Disaggregation north star and paper gate

The new mechanism does **not** abandon GPU disaggregation. It is the first proposed
semantic mechanism in the following hierarchy:

```text
destination: transparent declared-subset PyTorch GPU disaggregation
        |
candidate population: stateful, interactive, multi-phase applications
        |
post-ASPLOS candidate: guard-qualified resource contracts and policy variants
        |
node-local consequence: safe admission and SLO-qualified sharing
        |
later distributed consequence: model/artifact locality and justified state movement
```

The original OSDI framing may continue to motivate centralized GPU utilities,
remote PyTorch execution, and lifecycle-aware time/space sharing. Its old mechanisms
and numbers are historical until reproduced through the current causal path. Messy
prototype code is acceptable; a mechanism absent from the measured path, an
invariant that fails, or a result defeated by a competent baseline is not.

For any paper, record a mechanism-to-result ledger with one row per headline result:
named mechanism; code path proving invocation; decision changed; invariant checked;
matched ablation; strongest baseline; raw artifact; and permitted sentence. Missing
cells block the claim.

Two research horizons remain separate: the active OSDI-faithful disaggregation
repair in `ASPLOS_PAPER_SKELETON.md`, and a future semantic-resource-contract paper.
The latter is unimplemented and deferred until the active paper is submitted or
explicitly deferred. Do not import its anticipated benefits into ASPLOS unless one
causal thesis genuinely requires a bounded implemented component and a matched
ablation shows that it contributes.

Preserve and disclose the official OSDI administrative disposition and the technical/
evidentiary differences. The work reportedly did not become a publication because
the submission was invalidated; if that record still leaves ambiguity under
ASPLOS'27's **accepted for publication** wording, obtain a written program-chair
determination. Also prepare the required resubmission note, anonymized paper/artifact,
generative-AI disclosure, and the mandatory 11-page self-contained first-two-page-
ready manuscript only after the selected thesis passes its scientific gate.

### J. ASPLOS-first execution decision, 2026-08-18

The two horizons in §I now have an explicit order:

1. **Active:** repair the existing Djinn GPU-disaggregation implementation and
   accepted OSDI direction into a scientifically defensible ASPLOS candidate.
2. **Deferred, preserved:** after submit/defer, test the Dynamo/guard-qualified
   resource-contract and multi-GPU locality program described in §§A–H.

The active paper is broader than a client-footprint result but narrower than the old
universal “semantic tensor OS” language. Its prospective thesis is that a GPU-free
LazyTensor frontend transparently executes a declared and enforced PyTorch subset on
shared remote workers, and that explicit ownership/lifetime control provides a
causal deployment or sharing benefit below model-serving APIs. LazyTensor is not
discarded: it is the measured frontend to harden. Its supported operator/control-
flow/mutation envelope must be enumerated, native-equivalent, and fail-closed. SRG,
reference counts, operation names, and meta-simulation remain hints or explanatory
mechanisms unless new prospective evidence establishes the authority claimed for
them.

Before paper assembly, the active path must have: a frozen reviewer-closure and
claim ledger; at least three nonredundant real application classes; a precise client/
session/worker/model concurrency and failure model; native local PyTorch, explicit
RPC/offload, and a competent cache-equivalent Ray/PyTorch actor baseline; specialized
engines where they answer the same workload; a measured-path audit; planted failures;
and one practically important causal result that survives matched ablations. Cache
warmth, batching, correctness, isolation, restart, and cleanup must be made comparable
before attributing a gain to Djinn. Existing sealed A40 evidence is the floor, not
proof that these gates have passed.

Do not rewrite the system from scratch to make it look clean. Repair and reuse the
current runtime unless a measured invariant or baseline demonstrates that a component
must be replaced. Equally, accepted-review history is prior evidence of an interesting
direction, not validation of inherited numbers or mechanisms.

The OSDI submission reportedly became administratively invalid and was not published.
Preserve the official disposition, disclose the prior submission as required, and
prepare ASPLOS's change note. If that disposition does not resolve ASPLOS's public
“accepted for publication” wording, obtain a written program-chair determination;
do not let an avoidable administrative ambiguity invalidate the work.

`ASPLOS_PAPER_SKELETON.md` is the active paper plan, and
`DJINN_GPU_DISAGGREGATION_RESEARCH_NEXT_SESSION_20260817.md` is the active execution
prompt. §H resumes only after ASPLOS submit/defer.
