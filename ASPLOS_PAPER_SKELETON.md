# Djinn — ASPLOS-first paper assembly

Status: active ASPLOS'27 plan and current-evidence firewall, amended 2026-08-21.
This file supersedes the
2026-08-03 A100/density outline. `ASPLOS_A40_CLAIM_EVIDENCE_LEDGER.md` is the
claim firewall; `ASPLOS_A40_STOP_GO_20260813.md` records the historical narrow-scope
decision and is not the current submission authorization.

## Tensor Process implementation thesis, 2026-08-21 — authoritative

Implementation resume: the production vertical slice is committed
(`d1d4a52`–`299970e`). See `TENSOR_PROCESS_VERTICAL_SLICE_NEXT_SESSION.md` for
status; do not re-implement. Controlling spec:
`experiments/asplos_tensor_process_production_vertical_slice_protocol_v1.md`.
**Effects investment gate (2026-08-21):** EI-all-buffers closed AdaBN density
(`ALL_BUFFERS_TIE`); the torchvision census returned `KILL_EFFECTS_NOVELTY`.
Automatic compiler effects are not an ASPLOS contribution. Tensor Process is
architecture; AdaBN is a mutation/isolation fixture; shared frozen weights are
a systems fact, not certificate value. Do not two-host to rescue effects.
Salvage decision: `experiments/asplos_osdi_salvage_inventory_v1.md` records
`NO_DEFENSIBLE_ASPLOS_CORE`.

The new paired compiler design is the corrected implementation of Djinn's original
Tensor Process abstraction, not a replacement research direction. This section
overrides later wording that makes `LazyTensor`, inferred SRG lifecycle, or a
standalone compiler scheduler the center of the ASPLOS paper.

The paper's architectural insight is:

> A remote PyTorch process needs two linked forms of authority: native execution
> authority, which preserves PyTorch's numerical behavior, and effect authority,
> which determines what persistent storage a transaction may change. Djinn binds
> both to one lineage and enforces the resulting contract over shared immutable
> Text, versioned private Data and ephemeral Stack.

**Submission status after the 2026-08-21 gates:** that insight remains the
implementation architecture. It is **not** a demonstrated ASPLOS contribution.
Compiler-derived writable sets did not produce a material opportunity in the
frozen full-model torchvision transaction frame. Do not say effects never
matter; say they failed the predeclared investment gate and are out of the
submission program.

The implementation maps the abstraction to the runtime as follows:

| Tensor Process concept | Claim-bearing implementation |
|---|---|
| program and execution | strict raw export executing native PyTorch kernels |
| effect authorization | functionalized/decomposed representation derived from that exact export |
| Text | content-bound immutable model, buffer and compiled-artifact storage shared physically across sessions |
| Data | alias-aware, versioned session-private writable storage with two-version transactional publication |
| Stack | bounded execution-local workspace and outputs, discarded or returned as handles/projections |
| storage semantics | StorageGraph storage ids, view descriptors, alias groups, versions and topology |
| process semantics | session/generation identity, ownership, fencing, receipts, replay and cleanup |
| frontend | compiler capture for mutable claim-bearing programs; optional `LazyTensor` for a certified functional closure |

Each authority is intentionally one-way. Raw export cannot declare writes;
decomposition cannot supply numerical results; StorageGraph cannot invent effects;
observed post-state cannot retroactively authorize mutation. The exact raw/decomposed
lineage, guards, runtime, configuration, state topology and registered update policy
must match before execution. Unknown or unsupported semantics fail closed.

This design preserves the accepted paper's destination—PyTorch-level GPU
disaggregation, Tensor Processes and Text/Data/Stack—while replacing the part that
current evidence disproved: universal wrapper-level interception as complete
PyTorch storage and lifecycle authority. Lifecycle remains part of the abstraction,
but only committed versions may be shared, moved, parked or destroyed.

The current evidence is a development milestone only. The production vertical
slice (`d1d4a52`–`299970e`) integrates the paired certificate with production
RPC, multi-session shared Text, Gate 4 ResNet-18 `R+2ND`, and a labeled
LOCAL_LOOPBACK equal-information campaign. That is not a paper result, not
two-host, not an SLO, and not a second application. No paper result may imply
otherwise.

The ASPLOS system must be one vertical path:

```text
GPU-free client -> paired compiler certificate -> persistent binary RPC
  -> session/generation authority -> shared Text + per-session 2D + bounded Stack
  -> raw native execution -> effect-checked atomic publication
  -> receipt/replay -> remote handle or bounded result -> committed-state cleanup
```

The primary physical hypothesis is steady-state authoritative storage near
`R + 2ND + W`, not duplicated full models per session. The primary systems endpoint
is crash-inclusive capacity or SLO-goodput under a real multi-session workload. A
competent Ray/PyTorch baseline receives the same export information, caches and trust
scope; the candidate novelty is automatic derivation and integrated enforcement of
the Tensor Process contract, not exclusive access to PyTorch metadata.

Positive-paper authorization requires: production-path integration; native and
storage-effect correctness; physical sharing and memory-slope evidence; a validated
equal-information substitute; local-versus-physical-remote ablations; one real
application with a causal benefit; and confirmation on a second structurally
different application. Automatic lifecycle inference, semantic batching, ring
streaming, multi-GPU placement and transport-only optimization remain outside the
critical path until this path passes.

## Public-trace + controlled-deployment paper branch, 2026-08-20

The submission no longer waits on Alibaba or Roboflow deployment access. Preserve
the natural-observation record exactly: S remains `INDETERMINATE_S_EVIDENCE`, and
GenTD26 remains insufficient for an operator-attested PyTorch-semantic decision.
External collaboration would improve external validity but is not a prerequisite
for a controlled systems experiment.

The active branch is specified in
`experiments/asplos_public_trace_controlled_deployment_plan_v1.md`:

- Path 2 contributes public production-derived workload dynamics through a frozen
  GenTD26-to-open-artifact reconstruction; and
- Path 3 contributes an investigator-operated, physically remote comparison of
  Djinn with the strongest cache-equivalent, equal-information Ray/PyTorch service.

They support one claim or none. GenTD26 realism alone is not a contribution, and a
correct Tensor Process alone does not establish deployment value. The paper must
show the complete causal chain:

```text
PyTorch storage/effect/validity information
  -> a different safe physical action
  -> a measured SLO-goodput or capacity benefit
  -> survives an equal-information cache/profile baseline and physical network
```

The submission-critical implementation is the bounded production Tensor Process
vertical slice defined above. It incorporates the exact P1--P3 StorageGraph boundary
and the paired compiler lineage rather than treating either as a separate runtime,
then exercises that path in one real application. LazyTensor remains a certified
capture frontend, not storage authority or the architectural novelty. The strongest
substitute is implemented and planted before comparative results. Required ablations
are compiler-derived versus equivalent explicit metadata, shared versus unshared
Text, transactional versus equivalent explicit Data management, capture versus
program submission, mechanism on/off and loopback versus physical remote.

If the trace opportunity reduces to ordinary component caching, remote P2/P3 remain
incorrect, no physical host pair exists, the semantic ablation changes no action,
or the strongest substitute is practically equivalent, the September positive
paper is deferred. Do not fill the blank contribution with SRG, ring streaming,
automatic lifecycle, density, multi-GPU or cluster-management claims.

The first two pages must lead with one cross-layer insight and one supported causal
number. They must explicitly label the trace as a reconstruction and may not imply
Alibaba or Roboflow deployed or validated Djinn.

Current Path 2 evidence is explicitly non-positive. The deterministic descriptive
screen in `experiments/asplos_gentd26_path2_opportunity_results_v1.md` observes
strong base-model cache locality but zero joined semantic-action units and returns
`EXPLICIT_CACHE_ONLY`. It lacked an immutable protocol/implementation commit
boundary and is not a confirmatory result. It therefore supplies workload realism
only; no paper section may attribute a semantic scheduler or Djinn advantage to the
trace. A positive paper now depends on Path 3 independently establishing a real
storage/effect/validity action, after which the trace may exercise ordinary cache
pressure without being presented as that action's population evidence.

Current implementation evidence is stronger but still insufficient for a positive
paper.  Repository-frozen StorageGraph M0 passes 23/23 post-commit CPU/A40
loopback-TCP tests for P1--P3 and closes the earlier LazyTensor alias/mutation gap
at a bounded registered-graph boundary.  The equal-information Ray/PyTorch arm
passes 27 post-commit tests, 22 planted defect records and a real local Ray/A40
process-boundary check.  It is a credible actor-memory substitute, not a strawman.
The comparison is nevertheless `INDETERMINATE_PHYSICAL_TRACE`: no physical
two-host result, measured wire traffic, trace replay, real pinned component cache
campaign or comparative endpoint exists.  Accordingly, the current ASPLOS system
paper gate is deferred rather than filled with local correctness alone.

The newer bounded compiled-session result strengthens correctness and exposes the
right optimization boundary. It passes 45/45 focused tests, including low-level
P2 execution in a distinct spawned CUDA worker process, and preserves P2/P3
storage effects, and keeps committed Data resident while returning Stack values
and typed resident views. For a 1.05 MiB A40 fixture, this lowers loopback median
boundary time from 79.96 ms to 13.24 ms and framed reply bytes from 2,810,834 to
2,941. These are mechanism-ablation numbers only. The equal-information explicit
controller matches the storage-aware admission action, the current frontend has
not run against a separately launched worker, and canonical continuation
reconstruction/hash/publication still dominates at scale. Accordingly this is an
implementation milestone, not yet the paper's causal headline.

Storage-native incremental publication now strengthens the mechanism but not the
paper gate. It passes 69/69 CPU/A40 correctness/plants and stages/hashes exactly
the captured writable storage closure. Complete-protocol loopback medians improve
by 53.5%/59.7% on CPU at 1.05/4.20 MiB and 56.5% on A40 at 4.20 MiB, but only
29.7% on A40 at 1.05 MiB. The frozen rule required at least 40% at both large
sizes, so `FAIL_INCREMENTAL_PERFORMANCE` is the result. This mechanism may not be
presented as performance-optimal, as a Ray advantage or as an application result.
It remains evidence that PyTorch-derived storage/effect information can safely
drive write-local transaction publication.

## Post-H-LT1 paper correction, 2026-08-19

This section overrides later wording that presents LazyTensor semantic or
programming advantage as established.

H-LT1 fails on a decisive semantic condition: the tested mutation through a
transposed/narrowed view does not update the base, and LazyTensor reports the
transpose as contiguous. The client IR is an ancestor-traversed value DAG and does
not represent storage identity, view layout, storage versions or effect ordering.
The tested functional programs remain bit-exact. Ray's wrapping code is numerically
smaller on those comparable programs, but the formal F2 baseline status remains
indeterminate because its complete prerequisite plant matrix was not sealed.

Therefore:

- LazyTensor may be presented only as a batching/capture frontend for an enforced
  functional closure, not as the architectural contribution;
- mutation and alias-producing overloads are unsupported in paper evidence until a
  storage/effect implementation passes a new prospective protocol;
- neither application-state persistence nor transparent syntax anchors the paper;
- no positive ASPLOS submission is authorized until one original disaggregation
  resource mechanism causally beats a warm, cache-equivalent programmable
  Ray/PyTorch service on a real remote capacity or SLO endpoint; and
- SRG, exact planning, automatic lifecycle and ring/streaming mechanisms enter the
  paper only if measured-path audits prove that the named mechanism actually ran.

The next deliverable is an OSDI-mechanism audit and one predeclared causal winner,
not a mutation special case and not a third workload search. Required ablations are
shared versus unshared residency, mechanism on versus off, and local versus physical
remote client. If no mechanism survives the strongest baseline, defer this paper
rather than assemble the accepted OSDI narrative around unsupported claims.

### Reviewer #2 authorization gate, 2026-08-19

The mechanism audit is complete and found no current causal winner. The paper plan
therefore advances only through the R0–R7 program at the front of
`DJINN_DESIGN_AND_RESEARCH_PLAN.md`. R1 is complete at the specification layer and
repository-tracked in `experiments/asplos_tensor_process_contract_r1_v0.md`. R2 v1
selected no action at its evidence boundary. The production runtime does not
implement the integrated contract. No positive ASPLOS manuscript or R3–R6
implementation campaign is authorized under the current evidence.

The first residency screen remains formally `INDETERMINATE_P`, not confirmatory
`DEFER_P`: its Q2 harness was asymmetric and its reducer hard-coded the negative
verdict. The prospective v2 correction validly returns `PASS_P`: 12/18 public
reference lineages qualify through architecture-neutral public-module phase
structure, across nine non-diffusion domains and six maintainers. Q1 and Q3 are
0/18. See `experiments/asplos_r2_residency_population_results_v2.md`.

This reopened R2 only at operator gate O and semantic gate S. It is not deployment
prevalence, safe packing, performance, or a Djinn advantage: explicit
offload/profile controllers see the same components and layers. The current action
record is `experiments/asplos_tensor_process_r2_action_selection_v2.md`. The first
12-source corpus returned `DEFER_O` within its frozen frame. A prospective late-source
reopening then found a qualifying Alibaba public production trace and a second
phase-relevant Roboflow operator unit, so the current result is `PASS_O_PHASE`; see
`experiments/asplos_r2_operator_evidence_reopening_results_v2.md`. This authorizes S
only. The prospectively frozen S result in
`experiments/asplos_r2_semantic_differential_results_v1_1.md` is
`INDETERMINATE_S_EVIDENCE`: exact artifact identity is matched by the strongest
explicit controller, but natural storage/effect/guard relevance is unavailable. No
residency mechanism, ring, scheduler, R3 implementation or positive paper claim is
authorized.

The paper's intended architectural contribution is the integration of:

- PyTorch-derived program, artifact, storage, alias and runtime identity;
- transactional publication of versioned mutable tensor state;
- explicit ownership and lifecycle transitions; and
- one causally useful remote-GPU resource action.

Lifecycle and transactions remain part of Djinn even when a Ray actor can reproduce
their individual operations. They enter the contribution only if PyTorch-derived
information makes the combined action safer or materially better than a
guarantee-equivalent Ray/PyTorch composition. LazyTensor is one bounded frontend to
the Tensor Process contract, not the contract or novelty by itself.

No result section may be assembled around this statement until R4 correctness, R5
baseline equivalence and R6 physical-remote causality pass. The original OSDI
acceptance motivates this repair but is not evidence for those gates.

The separate H-SEB feasibility branch is also closed for this submission. It shows
that exact PyTorch storage/effect information is representable and prevents an
unsafe batch that program/guard-only bucketing admits. It does not supply the
missing causal action: stock functionalize plus `vmap` excludes the frozen P3
mutation pattern, and an explicit owner/version/read/write classifier matches all
compatibility decisions. See
`experiments/asplos_semantic_effect_batching_results_v1_1.md`. This is useful design
evidence for Tensor Process, not an authorized paper contribution, workload claim,
or dynamic-batching performance result.

> **Historical priority decision, 2026-08-18 — superseded by the 2026-08-21
> implementation thesis above:** This retained transparent declared-subset remote
> execution through `LazyTensor`. H-LT1 and the paired compiler result subsequently
> established that `LazyTensor` can remain a certified frontend but cannot be the
> storage/effect authority. Preserve this paragraph as decision history, not as the
> current architecture.

> **Prior-submission record — CORRECTED 2026-08-18, and now a blocker.** Phase A0
> located the official record at `OSDI_Paper/reviews.txt`, which the root-level
> `osdi_review.txt` truncates. The full file carries two administrative comments
> the truncated copy omits: `Comment @A1 by Administrator` — "All accepted papers
> have been assigned a shepherd" — and `Comment @A2 by Shepherd` asking the
> authors for their camera-ready editing plans.
>
> **What the located record shows:** OSDI '26 paper #429 was accepted, assigned a
> shepherd, and entered the camera-ready process. **What it does not show:** any
> invalidation, withdrawal, or rescission. No such record exists anywhere in this
> repository.
>
> Every statement in this project that the submission "was administratively
> invalidated" therefore rests on prose, not on a located official record, and
> Phase A0 forbids prose as the source for this fact. Until the user supplies the
> invalidation record, the honest reading of the evidence in hand is that the work
> is **accepted for publication**, which is precisely the condition ASPLOS's
> submission policy excludes. Do not submit, and do not treat the eligibility
> question as an administrative formality to be resolved later: it is a
> prerequisite. Obtain either the invalidation record or a written program-chair
> determination before manuscript assembly. The scientific repair below continues
> regardless, because its value does not depend on which venue receives it.

Working title: **Djinn: PyTorch-Level GPU Disaggregation with an Enforced Semantic Boundary**

## Submission thesis to establish

> Djinn executes a declared PyTorch program from a GPU-free client as a transactional
> Tensor Process on shared remote workers. A paired compiler lineage separates native
> numerical execution from effect authorization; StorageGraph and the runtime enforce
> the resulting shared-Text, versioned-Data and ephemeral-Stack contract. The system
> must demonstrate useful semantic coverage and a causal capacity or SLO advantage
> over a warm, equal-information programmable Ray/PyTorch service. The quantitative
> clause remains blank until a prospective comparison establishes it.

**Wording history, 2026-08-18.** This read "declared and enforced compatibility
subset" until A1.2 measured the runtime and found no registry gating admission;
it was narrowed to "measured compatibility set". The strict-mode capability
registry described in A1.2a now exists and the dispatcher consults it, so the
stronger form above is recoverable — but it is a claim about *mechanism*, not yet
about coverage. **The application-certified closure is currently empty.** Until
applications are selected and their overload closures differentially certified,
no experiment may be described as having run in strict mode, because strict mode
over an empty closure admits nothing.

This is the target thesis, not yet a permitted result sentence. “Transparent” means
application code within the declared subset does not manually replace tensor/model
operations with RPC calls. It does not mean arbitrary Python, every PyTorch operator,
training, custom native code, or automatic discovery of application lifetimes.

The original OSDI system insight remains valuable. The ASPLOS repair keeps:

- compiler capture as the claim-bearing program boundary, with LazyTensor retained as
  an optional remote-execution frontend where tests establish its semantics;
- Text/Data/Stack as an enforced storage, ownership and lifetime contract rather than
  only explanatory vocabulary;
- worker-side immutable model/weight reuse, private mutable state, and bounded
  execution;
- stateful, interactive, and multi-phase applications as motivating cases when the
  application evidence independently supports them; and
- GPU disaggregation as the system goal, with Ray or another cluster substrate
  underneath rather than as a straw-man competitor.

It narrows or removes universal transparency, refcount-authoritative SRG lifecycle,
exact meta-simulation, automatic persistence inference, and inherited performance or
density numbers that do not survive current evidence.

## ASPLOS publishability work program

Freeze this program before generating confirmatory results. Do not promote planned
work into the Contributions section until its artifacts pass the claim firewall.

1. **Reviewer-closure matrix.** Map every OSDI review concern to a design response,
   code path, experiment, evidence, and permitted sentence. At minimum close SRG and
   refcount correctness, vLLM/KV and batching scope, agent/application realism,
   density and serverless baselines, caching confounds, ring-buffer configuration,
   and overbroad “semantic” language.
2. **Declared compatibility contract.** Enumerate supported operations, mutation,
   aliasing, autograd/training status, dynamic control flow, Python effects, escape
   hatches, and typed rejection. Test native equivalence and fail-closed behavior;
   no silent local execution or accidental CUDA ownership on the client.
3. **Measured-path audit and vertical integration.** Prove that paired capture,
   StorageGraph, transactions, worker caches, ownership/lifetime controls,
   reservations, transport and cleanup form the path used by every attributed
   result. SRG may be evidence or a hint; it is not lifecycle authority unless a
   prospective oracle and adversarial test establish completeness.
4. **Applications.** Select one real primary application whose shared immutable and
   private mutable state exercise the Tensor Process resource action, then confirm
   the same mechanism on a second structurally different application. Treat
   application availability as breadth evidence, not population prevalence. Record
   unsupported applications and exclusions.
5. **Strong baselines.** Include native local PyTorch, explicit application RPC or
   offload, and a competent cache-equivalent Ray/PyTorch actor. Add serverless,
   checkpoint, or specialized serving engines where they answer the same workload.
   Equalize warm model/compiled-artifact caches, correctness, isolation, restart,
   and batching guarantees before attributing differences to Djinn.
6. **One causal value result.** Select prospectively a practically important primary
   endpoint—such as crash-inclusive SLO-goodput/capacity under real idle phases and
   shared weights—and show a material improvement over the strongest equivalent
   baseline. Report movement, queueing, cache warmup, failures, and cleanup. Use
   matched ablations to connect paired effect authority, physical sharing,
   transactions and lifetime control to the result. Microbenchmarks alone do not
   clear this gate.
7. **Concurrency model.** State whether clients, sessions, workers, and models are
   concurrent; what is shared; where linearization, isolation, backpressure,
   generations, and failure recovery occur; and which guarantees stop at process or
   host failure. Test hostile interleavings and overload.
8. **Paper and artifact.** Produce an 11-page, self-contained manuscript whose first
   two pages state the architectural insight, exact scope, and one supported number.
   Re-run the claim ledger, citation/document gates, dependency-contract suite, CPU
   and GPU tests in a sealed compliant environment. Include the required change note
   and anonymized artifact.

PyTorch export/Dynamo enters this paper as the bounded capture and effect-authority
implementation of the Tensor Process and must be backed by lineage, correctness,
coverage and ablation evidence. Djinn does not claim a new general compiler or
scheduler. Cross-tenant compiler-policy selection, a general resource-certificate
system, multi-host placement and continuation-ABI work remain post-ASPLOS.

## Current evidence thesis

> A GPU-free client preserves a declared, consequential subset of PyTorch
> model- and tensor-level behavior through a remote runtime below
> model-specific serving APIs.

“Declared subset” is load-bearing. The current evidence covers pinned causal-LM
loading and invocation, activation capture/patching, lazy tensor subgraphs,
explicit persistent state, phase barriers, and typed failure. It does not cover
general PyTorch, generic `AutoModel`, `generate()`, training, arbitrary Python
effects, or custom native code.

This narrower statement is what the existing sealed A40 evidence currently permits.
It becomes the submission thesis above only after the publishability work program
passes. If the competent baselines match Djinn, the causal value result fails, or
the application set cannot support the scope, defer/narrow the paper rather than
restoring unsupported OSDI claims.

## Current sealed contributions — evidence floor, not final contribution list

1. **An enforced GPU-free boundary.** A CPU-only client environment has zero
   CUDA devices and imports no server modules. Its measured installed
   site-packages footprint is 0.975 GiB versus 6.582 GiB for the CUDA/server
   environment (6.748x). Twenty fresh client processes join a warm GPT-2-XL
   worker in 1,220.454 ms median and 1,236.559 ms p95.
2. **Below-serving-API behavior with an explicit compatibility boundary.**
   DistilGPT-2 activation intervention and a streaming explicit-state transform
   execute through public tensor/model surfaces. CLIP retrieval fails closed
   before registration because generic `AutoModel` semantics are unsupported.
3. **Explicit phase-directed state parking.** Across five fresh-worker trials,
   Djinn changes a 64 MiB state’s idle HBM residency from 64 MiB to zero with a
   12.739 ms median-of-trial-medians restore. Explicit client offload also
   reaches zero but restores in 684.536 ms and accounts for 704 MiB across the
   application instead of Djinn’s one 64 MiB client-boundary crossing.
4. **Crash-inclusive operation and bounded overload.** Under the frozen
   workload, N=34 is a supported A40 point: 20/20 fresh-worker cohorts, 680/680
   clients, and 7,480/7,480 exact checkpoints pass with clean teardown. N=55 is
   one bounded-overload observation in which 55/55 clients receive typed
   `RESOURCE_EXHAUSTED`, the worker survives, and cleanup returns to zero.

N=34 is not a maximum, N=55 is not a comparative capacity claim, and neither
result establishes a density or economic advantage.

## Target ASPLOS manuscript structure

1. **Introduction.** State the declared-subset disaggregation problem, the PyTorch-
   level architectural insight, the application class, and one confirmed causal
   result. Distinguish the result from vLLM-style serving and generic Ray actors.
2. **Motivation and scope.** Use concrete application traces to show why a completion
   endpoint is insufficient and where remote PyTorch execution matters. Define the
   compatibility, trust, concurrency, and failure boundaries.
3. **Tensor-process abstraction.** Present shared immutable Text, versioned private
   Data and ephemeral Stack as an enforced ownership, storage and lifetime model.
   Introduce separate execution and effect authority; present LazyTensor only as one
   optional frontend and distinguish enforced contracts from unsupported inference.
4. **Architecture and mechanisms.** Explain paired compiler lineage, StorageGraph,
   transactional publication, the GPU-free client, worker execution, immutable reuse,
   private state, phase/lifetime control, admission, isolation, backpressure, fencing
   and cleanup. Use one running example from capture through publication and
   idle/resume.
5. **Implementation.** Identify the actual PyTorch capture/export seams, paired raw
   and decomposed representations, storage identities, negotiated operations,
   transport, materialization, caches and dependency/runtime constraints. Report
   engineering complexity and certified coverage honestly.
6. **Evaluation.** Lead with applications and the primary causal sharing/deployment
   endpoint. Then cover semantic equivalence and fail-closed coverage, comparison to
   native/explicit-RPC/cache-equivalent Ray and relevant specialized systems,
   mechanism ablations, overhead, concurrency/failure behavior, and sensitivity.
7. **Limitations and discussion.** State unsupported PyTorch and external effects,
   absent automatic lifecycle inference, single-node or hardware limits, and the
   post-ASPLOS compiler-policy/resource-contract and multi-GPU direction.
8. **Related work and conclusion.** Compare boundaries and guarantees rather than
   using bare feature checkmarks; conclude only at the measured scope.

## Historical narrow-outline structure and existing assets

The outline below describes how the already sealed A40 evidence can be presented. It
must be revised into the target structure above after the new gates pass; it is not
permission to submit the old narrow result unchanged.

1. **Introduction.** Motivate CPU processes that need tensor/model behavior
   richer than a completion endpoint while GPU execution remains remote. State
   the declared subset and fail-closed boundary in the first page.
2. **Boundary design.** Explain the CUDA, framework-operation, and application
   API cut points. Use the revised stack figure and the interface-category table
   without claiming arbitrary-framework coverage or a universal uniqueness
   result.
3. **Contract and implementation.** Describe negotiated v2 operations, pinned
   model identity, metadata-only ghosts, structured output reconstruction,
   explicit state ownership/leases, phase barriers, supervised worker
   generations, atomic reservations, a finite GPU queue, typed errors, and
   idempotent close. Ring-buffer streaming, Stack allocation, and automatic
   lifecycle are absent from this section except as unsupported/future work.
4. **Application boundary.** Present activation intervention and the 64 MiB
   explicit-state transform as the two supported applications. Present CLIP as
   a fail-closed boundary cell, not a value result.
5. **Evaluation.** Answer four questions: Is the client actually GPU-free and
   lighter? Does the interface express behavior below serving APIs? Does the
   phase signal causally change state residency and movement? Does the system
   remain correct and bounded under the declared A40 workload and overload?
6. **Limitations.** State the unsupported surfaces and negative ring-path audit;
   disclose that application trials are narrow, N=34 is not maximal, N=55 has
   one overload repetition, sessions do not survive worker restart, and no
   reactive-paging/economic comparison exists.
7. **Related work.** Compare interface categories and supported operations.
   Named-system claims and citations require a separate primary-source pass.
8. **Conclusion.** Reassert only the declared-subset result.

## Paper-ready figures and tables

All new numeric assets are derived by
`scripts/asplos_a40_paper_assets.py` from 31 sealed A40 artifacts. The committed
derivation is `docs/asplos/a40_paper_assets_20260813/`; its `aggregates.json`
records every input artifact and the SHA-256 of its manifest.

| item | reviewer question | source |
|---|---|---|
| Fig. 1: stack cut points | What boundary is being proposed, and what is its scope? | `docs/asplos/figures/fig2_stack_cutpoints.svg` |
| Table 1: interface categories | Is the comparison structural rather than an unsupported generality claim? | `ASPLOS_TABLE1_POSITIONING.md` |
| Table 2 + Fig. 2: client boundary | Is the client actually CPU-only, smaller, and quick to join a warm worker? | `table_client_boundary.csv`, `fig_cpu_client_cold_start.svg` |
| Table 3: application matrix | What works, what fails closed, and what behavior is below serving APIs? | `table_applications.csv` |
| Table 4 + Fig. 3: explicit state | Does the phase signal reclaim HBM, and what movement/restore cost does it impose? | `table_state_baselines.csv`, `fig_explicit_state_parking.svg` |
| Table 5 + Fig. 4: A40 envelope | Is the supported point repeated, correct, crash-inclusive, and bounded under overload? | `table_fleet_envelope.csv`, `fig_fleet_envelope.svg` |

The older A100 goodput/density plot, 21x footprint, reactive-LRU/Discard result,
InferCept label, weight-streaming/capacity table, resident-fraction diagram, and
last-token response optimization are not part of this submission evidence.

## Evaluation details that must appear in captions or nearby text

- Platform: one A40, UUID `GPU-889f95d1-3f7d-a668-d9a9-8642015a3d22`,
  47,729,344,512 torch-visible bytes.
- Cold start: 20 fresh CPU processes in one fresh-worker warm-fleet experiment;
  exact process-level 95% interval `[0.8316, 1.0]`; anchor registration is
  context, not a matched GPU cold-start baseline.
- Applications: one frozen Job 5 trial per matrix row; no population confidence
  claim. CLIP is unsupported and excluded from the count of value examples.
- State baselines: five paired fresh-worker trials; report medians of trial
  medians and exact correctness in every arm. Do not interpret the small total
  resume-time difference between resident and Djinn as a speedup.
- Fleet: 20 independent fresh-worker N=34 cohorts with exact trial-level 95%
  interval `[0.8315665, 1.0]`; all errors/crashes would fail a trial. N=55 is
  one typed-overload trial and has no confidence interval.

## Claim firewall

Do not add a performance bar or affirmative sentence for weight streaming,
resident fraction, reactive paging, InferCept, automatic lifecycle, Stack,
generic `AutoModel`, general transparency, maximum density, session survival
across worker restart, GPU-hours, or economics. The sealed ring-path audit is a
negative result: zero expected parameters were bound to the ring, so the
ordinary resident model produced the matching output.

## Phase A0 factual control checkpoint, 2026-08-18

Recorded by the takeover session executing
`DJINN_GPU_DISAGGREGATION_RESEARCH_NEXT_SESSION_20260817.md` Phase A0. This
section is a factual status record, not a new strategy. It creates no claim and
promotes nothing into the contribution list.

### Environment and identity as reproduced

- Repository `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos`,
  branch `paper/asplos-runtime`, HEAD `9e98f6b`, one worktree, no others
  registered.
- Dirty tree preserved and untouched: 10 modified/deleted tracked files and
  ~1,280 untracked paths (mostly sealed A40 artifact directories). The four
  tracked files stamped 2026-08-18 02:15–02:20 are the immediately preceding
  session's handoff edits, not a live concurrent owner. Nothing was staged,
  reset, cleaned, or committed.
- Host `a402`, one NVIDIA A40, UUID `GPU-889f95d1-3f7d-a668-d9a9-8642015a3d22`,
  driver 560.35.03, 46,068 MiB total. GPU idle at takeover: zero compute apps,
  1 MiB used, 0% utilization. No Djinn, pytest, or torch process was running.
- Compliant environments confirmed: `../.venv-a40-py311` (Python 3.11.0, torch
  `2.8.0+cu128`, 1 CUDA device, transformers 4.44.2) and
  `../.venv-a40-cpu-client-py311` (Python 3.11.0, torch `2.8.0+cpu`, zero CUDA
  devices). Ray 2.57.0 exists only in `../.venv-g4-ray-20260817`, whose
  transformers is 5.15.0 — **not** matched to the Djinn arm. vLLM and SGLang are
  installed in no environment on this host.

### Gates and suites reproduced

- Document, claim-ledger, frozen-record, substrate-neutrality, and
  registered-transition-fencing gates: **70 passed, 2 xfailed**. The two xfails
  are the recorded strict substrate-neutrality xfails (`djinn.core` still pulls
  in frontend modules and still triggers process-wide factory interception);
  they remain open and the "partial enforcement" wording remains required.
- Full suite `tests/` in the CUDA environment: **1,212 passed, 1 skipped,
  4 xfailed** in 97.5 s.
- An initial run without `CUBLAS_WORKSPACE_CONFIG=:4096:8` failed five
  state-program GPU tests with torch's deterministic-algorithms cuBLAS error.
  Setting the variable turns all five green. This is an invocation requirement
  of the compliant environment, not a code defect; it is already recorded in
  `DJINN_BATCH_ARRIVAL_SENSITIVITY_RESULTS_V1.md` §"deviation" and in the sealed
  `real_state_*` provenance commands. **Every future GPU command in this
  campaign must export it.**
- All 31 sealed artifacts named in
  `docs/asplos/a40_paper_assets_20260813/aggregates.json` re-verify: strict
  file-set and content verification passes with zero extras, zero missing, zero
  mismatches, and each `manifest.sha256` digest equals the recorded
  `manifest_sha256`. The A40 evidence floor is intact.

### Status table

Categories are exactly those required by Phase A0.

| # | subject | live path | status | what the status means |
|---|---|---|---|---|
| 1 | GPU-free client boundary | `../.venv-a40-cpu-client-py311`, `tests/asplos_client_harness.py` | implemented and on path | Zero CUDA devices and zero `djinn.server` imports enforced per process; C1a/C1b sealed and re-verified. |
| 2 | LazyTensor capture and dispatch | `djinn/frontend/core/lazy_tensor.py` (`__torch_function__`, `__torch_dispatch__`) | implemented and on path | Works for the operations the sealed applications exercise. Its envelope is not enumerated — see row 17. |
| 3 | Factory and model-loader interception | `djinn/frontend/core/{factory_interceptor,model_loader_interceptor}.py` | implemented and on path | Pinned causal-LM ghost creation with revision-bearing identity; generic `AutoModel`, `generate()`, training, and remote-code options fail closed. |
| 4 | Subgraph build, transport, materialization | `djinn/frontend/graph/*`, `djinn/wire/transport/*` | implemented and on path | All four historical local fallbacks now raise `RemoteExecutionError`. Remote materialization from a running event loop remains unsupported. |
| 5 | Worker execution and structured output | `djinn/server/{server,executor}.py`, `djinn/core/model_execution_serializer.py` | implemented and on path | `REGISTER_MODEL`/`EXECUTE_MODEL` over a real socket; registration is provably metadata-only. |
| 6 | Immutable model/weight reuse | `djinn/server/{model_cache_v23,memory_aware_model_cache,gpu_cache}.py` | implemented and on path | Reuse is exercised by the warm-fleet and sustained campaigns. |
| 7 | Ring-buffer weight streaming | `djinn/server/ring_buffer_model_cache.py` | historical only | The sealed ring-path audit bound zero parameters and installed zero placeholders. Negative result; no performance bar. |
| 8 | Explicit persistent state and park/restore | `djinn/server/persistent_state_store.py`, `djinn.persist` | implemented and on path | C2b and C3 sealed; `IO_WAIT`/`COMPUTE` are completion barriers. |
| 9 | Activation capture and patching | `djinn/frontend/core/activation_patch.py`, `djinn/server/activation_hooks.py` | implemented and on path | C2a sealed; the activation never crosses the wire in either direction. |
| 10 | Phase signals and idempotent close | `SIGNAL_PHASE`, `CLOSE_SESSION = 0x1B`, `djinn/server/server.py` | implemented and on path | Acknowledged only after worker-owned resources reach the close barrier. |
| 11 | HBM admission, finite queue, typed overload | `djinn/server/gpu_reservation.py` | implemented and on path | C4b sealed: 55/55 typed `RESOURCE_EXHAUSTED`, reason `physical_hbm_reservation`, worker alive. |
| 12 | Session lease and client-death cleanup | `djinn/core/session_lease.py`, `djinn/server/session_manager.py` | implemented and on path | Cooperative lease keyed by logical session id; a network pause longer than the timeout is indistinguishable from death (declared limit). |
| 13 | Worker supervision and generation fencing | `djinn/server/worker_supervisor.py` | implemented and on path | Typed `WORKER_GENERATION_FAILED`; sessions explicitly do **not** survive restart. |
| 14 | Epoch fencing on the registered-transition path | `djinn/server/{session_manager,registered_transition}.py` | implemented but unverified | The mechanism exists (`accept_epoch`, `_validate_epoch`, `publication_guard`), but no fenced caller exists in the tree, `publication_guard` defaults to `None`, and publication falls through to `nullcontext()`. This is the G4 row-17 finding. It sits on the continuation-ABI path, which is post-ASPLOS, so it blocks no ASPLOS claim — but it may not be described as an enforced default. |
| 15 | SRG / semantic analysis | `djinn/frontend/semantic/*`, `djinn/frontend/core/srg_*.py` | implemented but unverified | Retained as evidence and explanation. Not lifecycle authority; no prospective oracle establishes completeness. |
| 16 | Meta-simulator | `djinn/server/meta_simulator.py` | implemented but unverified | May not be described as exact deployed-memory prediction. |
| 17 | Automatic graph-local lifecycle | `djinn/optimizations/graph_local_lifecycle.py` | historical only | Disabled before export with `python_effects_unprovable`; the authoritative `a2ce67d` mechanism gate reclaims zero bytes; the realistic DistilGPT-2 MLP is 0 of 432 MiB supported. Outcome C, no claim. |
| 18 | Declared compatibility contract | `RUNTIME_INTERFACE.md` | implemented but unverified | A detailed frozen prose contract with per-surface fail-closed semantics exists and is a strong A1.2 base. What is **absent** is a machine-readable operator/mutation/alias/control-flow matrix that a native-equivalence oracle can enumerate and a gate can enforce. |
| 19 | Native-equivalence differential testing | `tests/test_subgraph_executor_native_semantics.py`, F14 harness | implemented but unverified | Per-application oracles are exact where they run. There is no systematic value/shape/dtype/device/alias/mutation/exception sweep across the declared subset. |
| 20 | Reviewer-closure matrix (A1.1) | — | absent | No file in the tree maps the four OSDI reviews to design response, code path, obligation, artifact, permitted sentence, and status. Required before confirmatory work. |
| 21 | Cache-equivalent Ray/PyTorch actor baseline for the disaggregation thesis | `experiments/g4/arm_r_*.py`, `djinn/evaluation/matched_network_actor.py` | absent | Existing Ray/actor arms answer the continuation-ABI and state-transition questions, on CPU-scale workloads, in an unmatched transformers environment. No warm-model-cache, batching-matched, GPU-resident Ray actor exists for the sharing/idle endpoint. |
| 22 | Third real application class (interactive/agent with natural idle) | `experiments/asplos_a40_job2_protocol_v7.md` | absent | The v7 workload is a frozen synthetic tool/decode schedule with uniform 2–4 s think time, not an independently justified real application. It is a valid envelope workload; it is not an application-realism answer to reviewer 429B/429D. |
| 23 | Primary causal value result | — | absent | No prospectively frozen practically-important end-to-end endpoint has been run. This is the load-bearing gate. |
| 24 | Concurrency, batching, and failure model | `RUNTIME_INTERFACE.md` §"Ownership and lifetime", `tests/test_asplos_m0_interleave_gpu.py`, `scripts/asplos_m0_two_client_interleave.py` | implemented but unverified | Stated in prose and partly tested. Batching relative to vLLM's model — the explicit 429B question — is neither stated nor tested. |
| 25 | Specialized-engine baselines | — | blocked | vLLM and SGLang are installed in no environment on this host. Any such arm requires a new environment and disk/time budget, or an explicit written exclusion. |
| 26 | Official OSDI administrative disposition | `osdi_review.txt` only | blocked | The repository contains the four reviews (three `4. Accept`, one `2. Weak reject`) but **no official disposition record** — no acceptance notice, no invalidation notice, no correspondence. Every statement that the submission "was administratively invalidated" traces to project prose, which Phase A0 forbids as the source. Needs the user. |

### First unresolved dependency

Row 26 is an authority question only the user can answer, and it gates the
manuscript's disclosure/change note but not the science. Row 20 gates everything
in Phase A1 and is the first item this session can execute. Rows 21, 22, and 23
are the load-bearing scientific gaps and are what a `SUBMIT` decision requires.

## A1.1 Reviewer-closure matrix — OSDI '26 paper #429

Built 2026-08-18 in Phase A1.1 against the four reviews in `osdi_review.txt`
(three `4. Accept`, one `2. Weak reject`). Every concern is recorded whether or
not it flatters the current system.

Status vocabulary is exactly `OPEN`, `CLOSED`, `WITHDRAWN_BY_SCOPE`.

- `CLOSED` requires all four of: a design response, a named live code path, a
  met proof obligation (a reproduced test or sealed artifact), and a permitted
  sentence. Prose that has not been written yet does not block `CLOSED` when the
  mechanism and its evidence exist; the permitted sentence is then mandatory.
- `WITHDRAWN_BY_SCOPE` means the ASPLOS paper does not make the claim the
  concern was about. It is not a rebuttal and it is not a repair. Each such row
  names the withdrawal so a reviewer can check that no result silently depends
  on the withdrawn mechanism.
- `OPEN` means load-bearing work remains.

Counts: 8 `CLOSED`, 10 `WITHDRAWN_BY_SCOPE`, 6 `OPEN`.

### Review #429A (Accept)

**A1 — SRG rule correctness and completeness.** *"How do we ensure the
correctness of these rules and the completeness of their coverage?"*

- design response: the ASPLOS system does not derive lifecycle from rules.
  Ownership and lifetime are explicit (`djinn.persist`, session ownership,
  `signal_phase`, `close_session`). SRG is retained as an explanatory and
  optimization hint with no correctness authority.
- code path: `djinn/frontend/semantic/*`, `djinn/frontend/core/srg_*.py`
  (hint only); authority path is `djinn/server/persistent_state_store.py`.
- obligation: partly discharged, 2026-08-18 — see "A1.1a" below. A static
  reachability audit plus a dynamic probe at the real worker entry point cover
  one representative workload; they do not yet cover the workloads behind all 31
  sealed artifacts.
- artifact: `scripts/asplos_inferred_lifecycle_audit.py`,
  `scripts/asplos_lifecycle_dynamic_probe.py`,
  `tests/test_inferred_lifecycle_inert.py` (5 passed, including three planted
  defects), and `artifacts/asplos/lifecycle_dynamic_probe_20260818`.
- permitted sentence, narrowed: "A static reachability audit found no call site
  for the SRG lifetime table's only reader, and a dynamic probe at the worker
  entry point observed the fusion and lifetime-analysis paths constructed but
  never invoked." Djinn may **not** yet claim that all reported results are
  independent of inferred lifecycle.
- status: **WITHDRAWN_BY_SCOPE** — the paper does not claim the classification is
  correct. Withdrawal is not the same as proving the old mechanism inert, and
  the inertness statement stays bounded until the probe covers the sealed
  workloads.

**A2 — running example, code snippets, diagrams.**

- design response: adopt it. Manuscript §4 carries one running example from
  client code through remote execution, idle, and resume.
- code path: n/a (exposition).
- obligation: the example must be executable and its output must come from a
  sealed run, not from prose.
- artifact: not yet produced.
- permitted sentence: n/a.
- status: **OPEN**.

**A3 — predicting human think time to pre-load state.**

- design response: withdrawn. No think-time predictor exists in the tree, and
  parking is phase-directed by an explicit application signal, never predicted.
- code path: `IO_WAIT`/`COMPUTE` handling in `djinn/server/server.py`; there is
  deliberately no client-selectable PARK message and no predictor module.
- obligation: none; the claim is not made.
- artifact: n/a.
- permitted sentence: "State residency changes on an explicit application phase
  signal; Djinn does not predict idle duration."
- status: **WITHDRAWN_BY_SCOPE**.

**A3b — aggressive cross-workload sharing to keep the model resident.**

- design response: retained as a mechanism (immutable worker-side model reuse
  across sessions) but not yet as a value claim.
- code path: `djinn/server/model_cache_v23.py`,
  `djinn/server/memory_aware_model_cache.py`.
- obligation: the primary causal value result (work-program item 6) against a
  cache-equivalent baseline.
- artifact: not yet produced.
- permitted sentence: none beyond mechanism description until that result exists.
- status: **OPEN**.

**A4 — duplicated text on page 4.**

- design response: the OSDI manuscript is not reused. The ASPLOS manuscript is
  written fresh against this skeleton.
- code path: n/a.
- obligation: editorial proofread before submission.
- artifact: n/a.
- permitted sentence: n/a.
- status: **OPEN** (trivially, until the manuscript exists).

### Review #429B (Accept)

**B1 — does the target scenario include batching; contrast with vLLM.**

- design response: stated explicitly rather than left ambiguous. The single-GPU
  worker serializes **all** GPU work — forward, KV evict, KV restore — through
  one process-wide mutex, because concurrent streams on one GPU bought no
  parallelism and did produce data races. Djinn concedes
  compute batching to vLLM by design and contributes time/space sharing of
  sessions, not intra-model request batching.
- code path: `djinn/server/gpu_serialization.py` (`gpu_execution_guard`,
  `DJINN_SERIALIZE_GPU_EXECUTION`, `DJINN_GPU_QUEUE_TIMEOUT_SECONDS`).
- obligation: met — `tests/test_gpu_serialization.py` passes in the reproduced
  suite, and queue expiry returns typed `RESOURCE_EXHAUSTED` with reason
  `gpu_queue_deadline` before launch. **Provenance caveat:** the module
  docstring's supporting observation — a device-side assert at N≥8 on
  Llama-2-7B that vanishes under `CUDA_LAUNCH_BLOCKING=1` — is a developer note
  in `djinn/server/gpu_serialization.py`, not a sealed artifact. It may motivate
  the design in prose only if attributed as an engineering observation, or it
  must be re-measured and sealed before it appears as evidence.
- artifact: `artifacts/asplos/a40_job2v7_overload_n055_seed2026081099_83d844b`.
- permitted sentence: "Djinn serializes GPU work on a single-GPU worker and does
  not perform cross-request compute batching; it multiplexes many sessions in
  time and space and composes with, rather than replaces, batching engines."
- status: **CLOSED** — the permitted sentence is mandatory in §2 and §4.

**B2 — KV cache allocation algorithm across requests.**

- design response: withdrawn as a contribution. The worker owns
  `past_key_values` per session and estimates its bytes for admission; there is
  no cross-request KV allocator, no paged-KV scheme, and no claim to one.
- code path: `djinn/server/kv_cache_estimator.py`,
  `djinn/server/server.py::_estimate_kv_cache_bytes`.
- obligation: none; the claim is not made. The admission path's typed refusal is
  already evidenced under B1.
- artifact: n/a.
- permitted sentence: "KV state is per-session and worker-owned; Djinn sizes it
  for admission and does not claim a KV allocation policy."
- status: **WITHDRAWN_BY_SCOPE**.

**B3 — differences from vLLM's allocation/virtual-memory model.**

- design response: answered as a boundary statement, not a competition. vLLM and
  SGLang retain ownership of tokens, KV, and prefix caches; Djinn's domain is
  non-KV session state, immutable weight reuse, and phase-directed residency.
- code path: same as B1/B2.
- obligation: met at the level the paper claims — the boundary is stated and no
  measured result compares Djinn's allocator to vLLM's.
- artifact: n/a.
- permitted sentence: "Djinn does not implement or claim vLLM's paged-KV
  allocator; the two systems own different state."
- status: **CLOSED**.

**B4 — SRG granularity; when is the SRG submitted.**

- design response: what actually crosses the wire is a captured **subgraph** per
  materialization, plus whole-model `EXECUTE_MODEL` calls for registered models.
  The paper describes those two units and drops "SRG" as the unit of submission.
- code path: `djinn/frontend/graph/subgraph_builder.py`,
  `djinn/frontend/graph/subgraph_cache.py`,
  `MessageType.EXECUTE_SUBGRAPH = 0x03` / `EXECUTE_MODEL = 0x06`.
- obligation: met — the wire contract is frozen and exhaustively gated by
  `tests/test_wire_transport_protocol.py`.
- artifact: `artifacts/asplos/a40_job5_streaming_state_64mib_20260811_b9509b0`
  exercises the subgraph path end to end.
- permitted sentence: "A materialization submits one captured subgraph; a
  registered model invocation submits one model execution request."
- status: **CLOSED**.

**B5 — agent-framework shim and cooperative yield points.**

- design response: withdrawn. No LangChain/LangGraph shim exists in the tree;
  grep for `langchain`, `langgraph`, and `tool.run` returns nothing under
  `djinn/` or `scripts/`. Phase boundaries are explicit public API calls the
  application makes.
- code path: `djinn.signal_phase` / `signal_phase_async`.
- obligation: the application-realism gap this exposes is real and is tracked as
  work-program item 4, not as a shim claim.
- artifact: n/a.
- permitted sentence: "Phase boundaries are explicit application calls; Djinn
  ships no agent-framework integration."
- status: **WITHDRAWN_BY_SCOPE**.

**B6 — agent evaluation against InferCept.**

- design response: withdrawn. The historical Discard simulation is not an
  InferCept result and the claim ledger forbids restating it as one.
- code path: n/a.
- obligation: none for the withdrawn claim. A real interactive/agent application
  with natural idle is still required by work-program item 4 — see the Phase A0
  status table row 22.
- artifact: n/a.
- permitted sentence: none; InferCept is discussed only in related work.
- status: **WITHDRAWN_BY_SCOPE** (the comparison), with the underlying
  application gap tracked separately as OPEN under item 4.

**B7 — scalability/density analysis.**

- design response: the density claim is withdrawn; what replaces it is a
  supported operating point with a crash-inclusive trial-level interval and one
  typed-overload observation.
- code path: `djinn/server/gpu_reservation.py`,
  `djinn/server/worker_supervisor.py`.
- obligation: met for the narrow statement — 20 independent fresh-worker N=34
  cohorts, 680/680 clients, 7,480/7,480 checkpoints, exact 95% interval
  `[0.8315665, 1.0]`.
- artifact: the 20 `a40_job2v7_sustained_n034_t*` directories plus the N=55
  overload artifact, all re-verified 2026-08-18.
- permitted sentence: "N=34 is a supported A40 operating point under the frozen
  v7 workload." Never "capacity", "maximum", or "density".
- status: **CLOSED** for the narrow statement; the density claim itself is
  **WITHDRAWN_BY_SCOPE**.

**B8 — serverless comparison (ServerlessLLM).**

- design response: not yet answered. The cold-start numbers exist but no
  serverless arm does.
- code path: `scripts/asplos_client_cold_start.py`.
- obligation: either build a serverless/cold-start arm that answers the same
  workload, or record an explicit written exclusion with a reason.
- artifact: `artifacts/asplos/a40_job6_coldstart_gpt2xl_t20_20260811_31ba3f0`
  is context, not a matched baseline.
- permitted sentence: none until the arm or the exclusion exists.
- status: **OPEN**.

**B9 — real trace evaluation, multi-request and multi-model.**

- design response: required by work-program items 4 and 6.
- code path: `scripts/asplos_fleet_fanout.py`, the v7 harness.
- obligation: a frozen protocol over an independently justified trace with
  trial-level units, plus the strongest cache-equivalent baseline.
- artifact: not yet produced. The v7 workload is synthetic and single-model.
- permitted sentence: none until produced.
- status: **OPEN**.

### Review #429C (Accept)

**C1 — define the SRG precisely: what information, why, who consumes it.**

- design response: see A1. The paper stops presenting a graph as the semantic
  authority and instead presents the wire units of B4 plus explicit ownership.
- code path: as A1/B4.
- obligation: shared with A1's audit, partly discharged.
- artifact: as A1.
- permitted sentence: as A1's narrowed sentence.
- status: **WITHDRAWN_BY_SCOPE**.

**C2 — "active frontier" is undefined.**

- design response: the term is retired. It appears nowhere in the current tree.
- code path: n/a — grep for `active frontier` returns no hit in `djinn/`.
- obligation: none.
- artifact: n/a.
- permitted sentence: n/a; the term must not appear.
- status: **WITHDRAWN_BY_SCOPE**.

**C3 — why a per-model lock instead of copy-on-write or concurrent read-only
access.**

- design response: the honest answer is now stronger than the OSDI one and is
  not about weights at all. On a single-GPU worker Djinn serializes *all* GPU
  work through one process-wide mutex for the race reason in B1. Read-only
  weight sharing is real — the model cache is shared across sessions — but it
  does not buy concurrent execution on one GPU.
- code path: `djinn/server/gpu_serialization.py`,
  `djinn/server/model_switch_coordinator.py`.
- obligation: met — `tests/test_gpu_serialization.py`. The N≥8 device-side
  assert carries the provenance caveat recorded under B1.
- artifact: as B1.
- permitted sentence: "Weights are shared read-only across sessions; GPU
  execution is serialized per worker for memory-safety reasons, not because
  weights require exclusion."
- status: **CLOSED**.

**C4 — "Memory-Compute Exchange" is really memory-vs-I/O.**

- design response: accepted. The term is retired and the tradeoff is described
  as HBM residency against PCIe movement.
- code path: n/a (naming).
- obligation: none.
- artifact: the state-baseline table already reports bytes moved, which is the
  honest axis.
- permitted sentence: "Parking exchanges HBM residency for host-device
  movement."
- status: **CLOSED**.

**C5 — related work is too sparse (MoE expert loading, activation
recomputation).**

- design response: accepted; a primary-source related-work pass is required.
- code path: n/a.
- obligation: read primary sources and compare boundaries and guarantees rather
  than feature checkmarks. Named-system claims still require this pass, as the
  historical stop/go memo already recorded.
- artifact: not yet produced.
- permitted sentence: none until the pass is done.
- status: **OPEN**.

**C6 — how should ring-buffer capacity be configured.**

- design response: withdrawn. The ring path is a sealed negative result: zero
  parameters were bound to the ring and zero placeholders were installed, so the
  ordinary resident model produced the matching output.
- code path: `djinn/server/ring_buffer_model_cache.py` (present, not on any
  reported path).
- obligation: none; the mechanism carries no performance bar.
- artifact: `a40_job6_ring_path_audit_gpt2xl_20260811_c3a651e`.
- permitted sentence: the negative result may be stated as a negative result.
- status: **WITHDRAWN_BY_SCOPE**.

**C7 — "semantic" is overstated; this is ELF text/data/stack; the real
contribution is doing it transparently at framework level.**

- design response: accepted in full, and it is the sharpest review comment
  received. The word "semantic" is removed from the system's self-description;
  Text/Data/Stack is presented as an explanatory ownership vocabulary with its
  ELF lineage acknowledged; the contribution is stated as the transparent
  framework-level boundary.
- code path: n/a (framing), but note the working title already reads
  "Transparent, Fail-Closed PyTorch GPU Disaggregation".
- obligation: a prose gate — no unqualified "semantic" in the manuscript.
- artifact: n/a.
- permitted sentence: "The lifecycle taxonomy is deliberately the classical
  text/data/stack decomposition; the contribution is enforcing it transparently
  below a PyTorch application."
- status: **CLOSED**.

### Review #429D (Weak reject)

**D1 — Rule 2 (Python refcount > 1 ⇒ persistent DATA) has no correctness
argument.**

- design response: withdrawn entirely. Reference counts are not lifecycle
  authority. Persistence is explicit (`djinn.persist`) and ownership is
  session-scoped and enforced on both client and worker.
- code path: `djinn/core/persistent_state.py`,
  `djinn/server/persistent_state_store.py`.
- obligation: **met, and this one is unconditional** — the audit finds zero
  `sys.getrefcount` call sites anywhere under `djinn/`, so Rule 2 is absent from
  the implementation rather than merely unused. No reported result on any
  workload can turn on a Python reference count. This is the only part of the
  A1/C1/D1 cluster that does not depend on workload coverage.
- artifact: `artifacts/asplos/a40_job5_streaming_state_64mib_20260811_b9509b0`
  exercises the explicit path.
- permitted sentence: "Persistence is declared by the application, not inferred
  from Python reference counts."
- status: **WITHDRAWN_BY_SCOPE**.

**D2 — §9.1 conflates caching gains with scheduling gains; the pinned baseline
has no cache; compare against Clockwork/AlpaServe or at least an LRU ablation.**

- design response: this is the single most load-bearing review comment for the
  ASPLOS repair, and it is accepted without qualification. Work-program item 5
  requires cache warmth, batching, correctness, isolation, restart, and cleanup
  to be equalized *before* any difference is attributed to Djinn.
- code path: baseline harnesses do not yet exist for this endpoint; see Phase A0
  status table row 21.
- obligation: a competent cache-equivalent Ray/PyTorch actor with a warm model
  cache, plus matched ablations. Ray 2.57.0 exists on this host only in
  `../.venv-g4-ray-20260817`, whose transformers version (5.15.0) does **not**
  match the Djinn arm (4.44.2); a matched environment must be built first.
- artifact: not yet produced.
- permitted sentence: none. No comparative performance sentence is permitted
  until this row closes.
- status: **OPEN** — and it gates the paper.

**D3 — "80 concurrent agents vs OOM at 48" appears in the abstract with no
supporting experiment.**

- design response: withdrawn. That number is not restated in any form.
- code path: n/a.
- obligation: none for the withdrawn number; B7's narrow statement replaces it.
- artifact: n/a.
- permitted sentence: only B7's.
- status: **WITHDRAWN_BY_SCOPE**.

**D4 — a listed "Serverless" baseline produced no results and no explanation.**

- design response: accepted as a process failure. Every arm named in the ASPLOS
  evaluation must either report results or carry a written exclusion with a
  reason, and every failure stays in the denominator.
- code path: n/a (protocol discipline, already enforced by the artifact
  recorder and manifest verification).
- obligation: the frozen A1.3 protocol must enumerate its arms and its exclusion
  rules prospectively.
- artifact: n/a.
- permitted sentence: n/a.
- status: **OPEN** — closes when the A1.3 protocol is frozen (see also B8).

### What this matrix says about the submission

Nothing here is fatal, and one row is decisive. Every `WITHDRAWN_BY_SCOPE` row
removes a claim the current evidence never supported, which is the intended
outcome of the repair. Of the six `OPEN` rows, three are exposition (A2, A4, C5)
and three are scientific gates: **D2** (cache-equivalent baseline), **B8/D4**
(named arms or written exclusions), and **B9/A3b** (a real trace and the causal
value result).

D2 is the earliest gate likely to be decisive, not the only one. Compatibility
(work-program item 2), a real natural-idle application (item 4), and the primary
causal endpoint (item 6) are independently load-bearing: any one of them can
force `NARROW` or `DEFER` on its own, and passing D2 does not discharge them.

If a competent cache-equivalent actor matches Djinn on the primary endpoint, the
frozen `NARROW`/`DEFER` rule applies and no additional mechanism may be
introduced to rescue the result.



## A1.1a Inferred-lifecycle audit, 2026-08-18 (reopened and corrected)

### Why this section was reopened

Its first version claimed that SRG-driven fusion "never runs" and that inferred
lifecycle is globally decision-inert. That claim was **not established**, and the
error is worth recording rather than editing out.

The audit behind it tracked a single attribute name,
`ServerState.optimization_executor`, found no reader, and generalised. It missed
`DjinnServer.executor` — constructed as an `OptimizationExecutor` at
`djinn/server/server.py:869` on the real worker startup path and invoked at
`djinn/server/server.py:5103`, where `OptimizationExecutor.execute` can reach
`SRGFusionCompiler.fuse_subgraph`. One unused handle never establishes a
system-wide property, and a static grep is the wrong instrument for a question
about what a running worker does.

The audit was rebuilt as a reachability analysis and paired with a dynamic probe
at the actual entry point. Both are reported below, with their limits.

### Which entry point the sealed A40 evidence uses

`djinn/server/worker_supervisor.py:129` launches each worker generation as
`python -m djinn.server`, which resolves through `djinn/server/__main__.py` to
`server_main.main`, which constructs `DjinnServer` at
`djinn/server/server_main.py:203`. `scripts/asplos_lifecycle_dynamic_probe.py`
boots that same `DjinnServer` class and drives it from a CPU-only client over
the real socket, so the probe observes the class the A40 artifacts observed.

### Static reachability (`scripts/asplos_inferred_lifecycle_audit.py`)

| fact | result |
|---|---|
| R1 `sys.getrefcount` call sites under `djinn/` | none |
| R2 `get_tensors_to_evict_after_node` call sites | none |
| R3 `fuse_subgraph` call sites | `optimization_executor.py:196`, inside `OptimizationExecutor.execute` |
| R3 `_handle_operation_request` call sites | none |
| R3 `_operation_callback` bindings | `server.py:845`, `coordinator.py:338` |
| R3 `_operation_callback` invocations | **none** |
| R4 `build_srg_view` call sites | `hybrid_executor.py:331` — live |

R3 is the corrected finding. `fuse_subgraph` is reachable only through
`OptimizationExecutor.execute`, which is reachable only through
`DjinnServer._handle_operation_request`, which is never called directly — it is
only *bound* to `transport._operation_callback`, and nothing in the tree ever
invokes that callback. The fusion path is unreachable through the shipped call
graph. That is a stronger and more specific statement than "never runs", and it
is the one the code supports.

### Dynamic probe (`artifacts/asplos/lifecycle_dynamic_probe_20260818`)

One representative measured path: distilgpt2 at pinned revision
`2290a626…`, a CPU-only client (zero CUDA devices), one registered-model forward
over `EXECUTE_MODEL`, and one LazyTensor materialization over
`EXECUTE_SUBGRAPH`. Both succeeded; the client reported logits of shape
`[1, 5, 50257]` and a finite materialized subgraph value.

| target | constructed | invoked | classification |
|---|---:|---:|---|
| `OptimizationExecutor` | 2 | 0 | `constructed_not_invoked` |
| `SRGFusionCompiler` | 2 | 0 | `constructed_not_invoked` |
| `LifetimeBasedEvictor.analyze_graph_lifetimes` | 1 | 0 | `constructed_not_invoked` |
| `get_tensors_to_evict_after_node` | — | 0 | `constructed_not_invoked` |
| `build_srg_view` | — | 1 | `invoked_output_ignored` |
| `DjinnServer._handle_operation_request` | — | 0 | not reached |
| `HybridExecutor.execute_with_lazy_outputs` | — | 1 | live path confirmed |
| `SubgraphExecutor.execute` | — | 1 | live path confirmed |

Two details matter more than the counts.

**`OptimizationExecutor` is constructed twice, not zero times.** The first audit
was wrong about this, and the probe says so directly. It is built and then never
used, which is exactly the state a reviewer would find suspicious.

**`build_srg_view` runs and returns zero nodes.** The probe records
`build_srg_view_node_counts: [0]`. This is not a property of distilgpt2. The
function only emits nodes for `LazyTensor` instances
(`djinn/frontend/core/srg_view.py`), `LazyTensor` is a client-side frontend
type, and `djinn/server/hybrid_executor.py` contains no reference to it — its
`execution_output` is either a dict of real tensors or the output of
`gpu_model(**gpu_inputs)`. The SRG view built on the worker is therefore
structurally always empty, which is why the guard at `hybrid_executor.py:334`
never lets `analyze_graph_lifetimes` fire. The traversal is real work that
cannot, by construction, produce anything.

### What is established, and what is not

Established: OSDI Rule 2 is absent from the implementation (R1, workload-
independent); the lifetime table has no reader (R2, workload-independent); the
fusion path is unreachable through the shipped call graph (R3, workload-
independent); and on one representative measured path nothing in this machinery
was invoked except an SRG traversal that returned nothing.

**Not established:** that every one of the 31 sealed artifacts' workloads
behaves this way. The probe ran one model, one client, one forward, and one
subgraph. It did not exercise GPT-2-XL, 34-client cohorts, parking, activation
capture and patching, or the streaming-state transform. Until it does, the
permitted sentence stays narrow:

> A static reachability audit found no call site for the SRG lifetime table's
> only reader, and a dynamic probe at the worker entry point observed the fusion
> and lifetime-analysis paths constructed but never invoked.

Djinn may **not** yet say that all reported results are independent of inferred
lifecycle. Reviewer concerns A1 and C1 are `WITHDRAWN_BY_SCOPE` — the paper does
not claim the classification is correct — and withdrawal is deliberately not
recorded as having closed the old mechanism concern.

### Obligations this creates

1. **Extend the probe to the sealed workloads** before any broader inertness
   sentence is written. This is cheap: the probe is a wrapper around the same
   `DjinnServer`, and the A40 harnesses already exist.
2. **Disclose the dead SRG traversal.** It runs on every non-decode phase of the
   measured campaigns, is timed as `timing_breakdown['srg_analysis']`, and
   cannot produce a node. Any latency figure that includes it should say so.
3. **`LifetimeBasedEvictor`'s docstring claims a capability the system does not
   have** — "Novel capability: Only possible with SRG!" — as does
   `OptimizationExecutor`'s construction of an unreachable fusion compiler.
   Dead-but-flattering code is what an artifact reviewer finds. Phase A2 must
   either build and evaluate these as real mechanisms with their own baselines,
   or remove them from the worker path.
4. **Decide prospectively, before the confirmatory campaign, whether to remove
   the dead SRG traversal.** Either choice requires fresh measurements, because
   removing it changes measured prefill latency. Historical sealed artifacts are
   unchanged either way and keep their recorded numbers.

## A1.2 Compatibility contract: measured, then repaired — 2026-08-18

Phase A0 recorded the gap as row 18: `RUNTIME_INTERFACE.md` states the
compatibility contract in prose, and no machine-readable matrix existed that an
oracle could enumerate or a gate could enforce. This section records the matrix,
what it found, the repairs it forced, and — importantly — two overstatements in
its own first draft.

Artifacts: `docs/asplos/compatibility_matrix_v1.json`,
`docs/asplos/capability_manifest_v1.json`,
`artifacts/asplos/exception_fidelity_20260818_v2`. Gates:
`tests/test_compatibility_matrix_gate.py` (13), `tests/test_exact_dispatch.py`
(17), `tests/test_capability_manifest.py` (7). Full suite: 1,253 passed.

### Two corrections to this section's first draft

**"Application code catching `RuntimeError` will not catch Djinn's
`NotImplementedError`" was wrong.** `NotImplementedError` is a subclass of
`RuntimeError` in Python, so a `except RuntimeError` handler always caught it.
The defect was real — the operator's diagnostic was destroyed and the fault was
misattributed to a nonexistent operator — but the uncatchability claim was not,
and it is withdrawn.

**"On the ordinary path the dispatch layer is faithful" was an
overgeneralization** from a sample. The defensible statement is the narrow one:

> In ten measured worker-dispatch cases, Djinn matched native values, shapes,
> dtypes and devices; the measured transpose and in-place-add cases also
> preserved their respective alias and mutation semantics.

### What the matrix found

Before repair: 10 `equivalent`, 4 `exception_type_divergent`, 3
`silent_substitution`, 1 `value_divergent`.

The cause was one design decision. `UniversalDispatcher.dispatch` received a
*collapsed* operator name — `_normalize_op_name` explicitly stripped the overload,
turning `torch.ops.aten.add.Tensor` into `aten::add` — and then tried
`torch.ops.aten.add`, `torch.add`, and `tensor.add()` in turn, each wrapped in
`except Exception`. Those three callables do not share schemas, overloads, alias
behavior, mutation behavior, or exceptions, so a genuine shape error from the
correct ATen operator was swallowed as evidence that the namespace was wrong.

A separate defect lived in the adapters. `view` was routed to the reshape
adapter, which looks for a parameter named `shape` and does not know `view`'s own
name `size`; when it could not find a shape it **reused the input's shape**, and
when the requested shape was incompatible it **guessed one**, including
hardcoded GPT-2 batch/sequence factorizations. A reshape that silently does not
reshape, or that reshapes to a model-specific guess, converts a caller error into
a wrong tensor that flows onward.

### The repair: capture-all, exact-dispatch

An allowlist was the wrong fix — narrowing capture discards Djinn's main
advantage. The implemented architecture separates the two questions that were
being conflated: *can Djinn intercept this operation* and *can Djinn execute this
exact operation with PyTorch-equivalent semantics*.

`djinn/frontend/core/operator_identity.py` preserves exact identity —
`aten::add.Tensor`, `aten::view.default`, `aten::transpose.int` — with the
canonical schema and a schema digest, and splits dispatch into two stages.
`resolve()` performs lookup only, so the sole error it can raise is
`UnsupportedOperatorError`; a declared schema digest that disagrees with the
worker's build is also a resolution failure. `invoke()` then calls the resolved
operator **exactly once**, with no `try` around it. Catching `TypeError` there
would recreate the original defect, because a resolved PyTorch operator raises
`TypeError` for genuine argument errors. A legacy collapsed name resolves to the
operator packet and lets PyTorch perform its own overload resolution — still
exact dispatch, never cross-namespace guessing.

Adapters are now registered with declared argument schemas. `reshape` and `view`
are separate, each reading its own parameter name and accepting the positional
form; when the argument is absent they forward to ATen without it so the caller
receives the *operator's* error rather than one Djinn invented. The `softmax`
adapter was deleted: its docstring claimed `torch.softmax` does not exist, which
is false, and routing to `F.softmax` silently accepted a missing `dim`.

After repair: **11 `equivalent`, 7 `both_raise_equivalent`, 1
`fail_closed_correct`, zero divergences.**

One methodological correction is embedded in that result. An operation captured
as `aten::X` must be compared against `torch.ops.aten.X`, not the Python-level
`torch.X` binding; they are different entry points with different argument-error
behavior. Comparing against the wrong one manufactured a softmax "divergence"
that belonged to PyTorch rather than to Djinn.

### End-to-end, because worker equivalence is not client equivalence

`scripts/asplos_exception_fidelity_probe.py` boots the real `DjinnServer` and
drives it from a CPU-only client submitting invalid operations. Three of four
cases classify as `type_changed_cause_preserved`: the client receives
`RemoteExecutionError`, which derives from `DjinnError(RuntimeError)` and is
therefore caught by PyTorch's own contract, and the native diagnostic survives
verbatim — *"mat1 and mat2 shapes cannot be multiplied (2x3 and 4x5)"*.

The probe also found a defect the worker-level matrix could not see.
**Remote division never worked.** `LazyTensor.__truediv__` named the operation
`truediv`, a Python dunder name that exists in none of `torch.ops.aten`, `torch`,
or `torch.Tensor`, while its siblings `add`, `sub`, `mul`, and `matmul` already
used ATen names. Every remote division failed to resolve, for every input. Fixed
to `div`, with a regression test; the probe now shows division producing the real
native shape diagnostic end to end.

**One case remains open.** `mm.dtype_mismatch` classifies as
`SILENT_SUCCESS_REMOTE`: native PyTorch raises *"expected m1 and m2 to have the
same dtype"* and the remote path returns a value. The probe's diagnostics
localize it — after `.to(torch.float64)` the remote tensor's Python type is
`Tensor`, not `LazyTensor`, so the conversion materialized and broke laziness
rather than staying on the remote path. This is recorded as an open Phase A2
defect, not repaired here, because the fix touches `to`'s adapter and materialization
policy and needs its own evidence.

### "Enforced subset" is not yet supportable, and the manifest says by how much

`docs/asplos/capability_manifest_v1.json` is generated from the operators
`torch.ops.aten` actually registers in the pinned build, classified by what each
schema declares about aliasing and mutation:

| class | count |
|---|---:|
| `EXACT_GENERIC` | 998 |
| `EXACT_WITH_MUTATION` | 855 |
| `EXACT_WITH_ALIAS_TRACKING` | 46 |
| `SPECIAL_ADAPTER` | 21 |
| **total resolvable** | **1,920** |
| **certified** | **0** |

Certification requires a per-overload measurement, and the matrix currently
exercises operator packets — correct dispatch, but it does not identify which
overload ran. Certifying `aten::add` because `aten::add.Tensor` was measured
would repeat exactly the identity collapse that caused the original defect, so
the manifest certifies nothing and says so.

The consequence for the paper is direct, and it is the user-supplied wording:
until a capability registry the dispatcher consults gates admission, the paper
must say **"measured compatibility set"**, not "declared and enforced subset".
The thesis sentence needs that edit now.

### Remaining Phase A2 work

1. Per-overload certification, so the manifest can carry a nonzero certified
   count and the dispatcher can offer a certified mode that refuses uncertified
   overloads.
2. The open `mm.dtype_mismatch` silent success, and `to`'s materialization
   behavior behind it.
3. Eleven adapters remain registered. Exact dispatch was verified equivalent to
   native for the standard call form of eight of them, so they are deletion
   candidates — but deleting them needs end-to-end evidence, because they may
   exist for argument forms the capture path produces that the standard form does
   not exercise. They are not deleted blind.
4. Extend the matrix beyond nineteen cases. Nineteen is a starting point, not a
   compatibility claim.

## A1.2a `.to()` repair and strict capability enforcement — 2026-08-18

Two dependencies had to close before application selection: the `.to()`
materialization escape, and capability enforcement with levels that do not
collapse into one another.

### The `.to()` escape was three nested defects

The end-to-end probe's one unexplained case — `mm.dtype_mismatch` succeeding
remotely where native PyTorch raises — turned out to sit on top of three
defects, each hidden by the one above it.

**First, `to` was a blanket materialization trigger.** It was matched by name in
`OperationClassifier.MATERIALIZATION_TRIGGERS` with no look at its arguments, so
*every* `.to(...)` pulled a LazyTensor off the remote path, including a
dtype-only conversion and a plain no-op. `djinn/frontend/core/to_semantics.py`
now classifies by argument across all of `to`'s overloads. A conversion with no
target device — dtype, `memory_format`, `copy`, `non_blocking`, or a no-op —
stays `REMOTE_LAZY`. An explicit host target, including `to(other)` where the
other tensor is on the host, is `MATERIALIZE_TO_HOST`. A third device such as
`cuda:0` from a GPU-free client is `UNSUPPORTED` and refused, because executing
it locally is precisely the silent local CUDA execution the contract forbids. An
unparseable device string is also refused rather than being treated as "no
device", which would have turned an unrecognized target into a silent
dtype-only conversion.

**Second, the now-lazy result carried wrong metadata.** `to` had no shape rule,
so the LazyTensor reported an empty shape; and `__new__` inferred the dtype to
build its wrapper while `__init__` overwrote `_dtype` with its own `None`, so
every conversion reported `float32`. Both are fixed, and `_infer_dtype` now
recognizes a dtype passed positionally — `x.to(torch.float16)` puts it in
`inputs`, not `kwargs`, which is the same argument-binding mistake the reshape
adapter made.

**Third, the conversion never reached execution.** With metadata correct, the
probe showed a LazyTensor reporting `float64` materializing as `float32`. The
`to` adapter read the dtype only from `kwargs` and carried a stale import
(`from ..factory_interceptor`) that raised `ModuleNotFoundError`. Exact dispatch
handles all four forms and matches native, so the adapter was removed rather
than repaired — adapters normalize transport representation; they do not
reimplement PyTorch semantics.

End-to-end after the repair (`artifacts/asplos/exception_fidelity_20260818_v5`):
all three `to` fidelity cases agree between what the LazyTensor reports and what
materializes, and **`mm.dtype_mismatch` no longer silently succeeds.** No case
classifies as `SILENT_SUCCESS_REMOTE`.

### Four capability levels, and strict mode

Certifying all 1,920 resolvable overloads before selecting applications would be
an unbounded PyTorch-compatibility project and would still not prove correctness
for every input. `djinn/frontend/core/capability_manifest.py` therefore keeps
four levels apart:

| level | meaning | count |
|---|---|---:|
| `RESOLVABLE` | exact overload and schema digest resolve on the worker | 57 |
| `TRANSPORT_ADMISSIBLE` | argument/result types and alias/mutation category are carried by the protocol | 1,863 |
| `DIFFERENTIAL_TESTED` | the exact overload passed frozen native comparisons over declared input partitions | 0 |
| `APPLICATION_CERTIFIED` | every overload reached by a selected application is admissible, tested, and enforced | 0 |

The 57 that stop at `RESOLVABLE` are the ones whose schemas reference types the
boundary cannot carry — `Generator`, `Storage`, `Stream`, `QScheme`. That the
count is nonzero matters: a zero would mean the admissibility check is vacuous.

`djinn/frontend/core/execution_mode.py` adds thread-local, scoped `broad` and
`strict` modes. Broad is the default and attempts anything resolvable. Strict
consults the manifest before resolution and refuses anything below the required
level with `OperatorNotAdmittedError` — deliberately distinct from
`UnsupportedOperatorError`, so "no such operator" and "exists but unvalidated"
are never conflated. Entering strict mode without a manifest raises, because
enforcing nothing while claiming enforcement is a vacuous gate.

### Qualifications that remain, stated rather than absorbed

- **The compatibility matrix is worker-side.** The `transpose` and `add_` rows
  establish alias and mutation semantics *at the dispatcher*. Client-visible
  alias topology and mutation publication across transport are **not** yet
  probed, and must be before either is claimed.
- **Exception identity is catch-compatibility, not equality.** The client
  receives `RemoteExecutionError`, which derives from `DjinnError(RuntimeError)`
  and is therefore caught by PyTorch's contract, with the native diagnostic
  preserved verbatim. The permitted phrasing is "catch-compatible with preserved
  native diagnostic", never "identical exception".
- **Strict mode currently admits nothing,** because the certified closure is
  empty. The mechanism exists; the coverage does not. No experiment may be
  described as strict-mode until a selected application's closure is traced and
  certified.
- **Eleven adapters remain.** Per the working order, only those reached by a
  selected application's closure will be audited; the rest are bypassed or
  excluded in strict mode rather than exhaustively reviewed now.

### Next

Application selection is now the gating item: it defines the endpoint, the
relevant baseline, and the overload closure that levels 3 and 4 are computed
over.

## A1.2b Worker-authoritative capability policy — 2026-08-18

Strict mode is now enforced by the worker, receipted by the worker, and isolated
across concurrent tasks. Artifacts: `artifacts/asplos/strict_mode_probe_20260818`.
Gates: `tests/test_capability_policy.py` (12). Full suite 1,297 passed.

### Async isolation

The first implementation used `threading.local()`. Concurrent asyncio tasks share
an OS thread, so a strict region in one task and a broad region in another saw
each other's policy and a measured region could execute under the wrong one.
State now lives in `ContextVar`s carrying **immutable** values. (`AsyncLocal` in
`djinn/common/async_local.py` is ContextVar-backed but stores a mutable dict that
child contexts share by reference — fine for its callers, not for this.)

The plant runs one strict and one broad task interleaved at `await` points and
requires neither to observe the other's policy.
`test_the_concurrency_plant_is_not_vacuous` runs the same interleaving against a
`threading.local()` holder and **requires it to leak**, so the isolation test
cannot pass for the wrong reason.

### Worker authority

`bind_worker_policy()` is called in `djinn/server/server_main.py` before the
server accepts work, binding execution mode, required capability level, manifest
digest, and the operator-schema digest of the PyTorch build the manifest was
derived from. It **refuses startup** when strict mode is configured without a
manifest, when the manifest file is absent, when its digest does not match a
declared one, when the operator-schema digest does not match, or when the
manifest's torch version differs from the worker's.

Client and worker policies combine by taking the **stricter** of the two: a
client may tighten, never loosen. A client that never enters strict mode at all
is still governed by the worker's policy, which is the property that makes a
measured claim meaningful.

### Receipts

`djinn/server/capability_receipts.py` authors one receipt per executed subgraph,
naming the exact overloads that ran, the admission decision for each, the
required level, the mode, and the manifest digest in force. Receipts go to
`$DJINN_CAPABILITY_RECEIPT_LOG` as JSONL and to a bounded in-memory ring.

**A protected record forced the placement.** The receipt initially went into
`djinn/server/server.py`, which is one of twelve hash-pinned sources in
`state_census/audit/inventory.py`; the change invalidated the frozen state-census
provenance and nine census probes refused to run. The edit was reverted rather
than the hash updated — a sealed scientific record is not amended as a side
effect of an unrelated repair — and the receipt now lives in
`djinn/server/subgraph_executor.py`, which is not frozen. The frozen tree
verifies clean.

### End-to-end result, including the blocker it exposed

The probe boots a real worker with a strict policy bound from the environment and
a certified closure of exactly `["aten::add.Tensor"]`, then drives it from a
CPU-only client that **never enters strict mode**. Results:

- the worker bound and reported its policy, digests included;
- the uncertified multiply was refused;
- two receipts were authored, both in `strict` mode, both carrying the policy's
  manifest digest;
- **and the certified add was refused too.**

That last line is the finding. The wire carries the *collapsed* operator name
`aten::add`, because `LazyTensor._normalize_op_name` still strips the overload —
the same identity collapse that caused the original dispatch defect, surviving one
layer further out. The manifest certifies exact overloads, so `level_of("aten::add")`
is `NONE` and strict mode refuses everything.

Strict mode is therefore **sound but currently vacuous**: it cannot admit any
operator, so it cannot yet be used for a measured run. Exact overload identity
must reach the worker before any closure can be certified. The design decision is
recorded rather than rushed: the operation string stays as-is and the exact
identity travels beside it as a separate field, so admission gets exact identity
without changing the wire's operation-name contract for every existing caller.
That is the next unit of work, and it precedes application selection only in the
sense that certification depends on it — the selection criteria below do not.

### Capability counts, stated unambiguously

The four levels are cumulative; earlier prose reported them as if disjoint.

| statement | count |
|---|---:|
| resolvable total | 1,920 |
| of those, transport-admissible | 1,863 |
| of those, resolution-only (schema references `Generator`/`Storage`/`Stream`/`QScheme`) | 57 |
| of those, differential-tested | 0 |
| of those, application-certified | 0 |

## A1.2c Exact-identity wire repair, and the capture-point finding — 2026-08-18

Gates: `tests/test_exact_identity_wire.py` (12), `tests/test_capability_policy.py`
(12). Full suite 1,309 passed. Frozen census tree verifies clean. The canonical
manifest still certifies **zero** operators — every test and probe builds its own
local manifest, so nothing temporary leaks into the paper's artifact.

### What was built

The legacy operation name is kept for routing and display; exact identity travels
beside it in its own field:

```text
operation:          "aten::add"          # legacy, non-authoritative when identity present
operator_identity:  {namespace, name, overload, schema, schema_digest}
```

Identity is derived from the real `OpOverload` via `identity_from_callable`, never
from argument types. It is recorded at the one point in capture that still holds
the overload and **consumed** once by the LazyTensor constructor; consumption
rather than a plain read is what makes staleness impossible, so
`aten::add.Scalar` can never inherit `aten::add.Tensor`'s identity. The subgraph
builder serializes it, and the worker prefers it over the legacy name.

Before invocation the worker verifies that the two descriptions agree on
namespace and operator, and that the declared schema digest matches the declared
schema. A disagreement means one description is wrong, so the request is refused
rather than executed under either.

Three refusal reasons are now distinct types, deliberately:
`UnsupportedOperatorError` (no such operator), `OperatorNotAdmittedError`
(resolves, but below the required level), and `MissingOperatorIdentityError`
(strict mode, no exact identity — Djinn will not infer an overload). Broad mode
accepts the legacy identity-less form; strict mode refuses it.

### The finding: exact identity is not available at Djinn's capture point

Instrumenting both hooks for an ordinary `a + a` on LazyTensors shows that
**neither `__torch_function__` nor `__torch_dispatch__` fires.** The operation is
handled by `LazyTensor.__add__`, one of a set of explicit dunder methods that pass
a hardcoded operation name — which is also how `__truediv__` came to emit the
nonexistent `truediv`. Where `__torch_function__` does fire, PyTorch hands it
Python-level callables (`torch.Tensor.__add__`, `torch.relu`) that carry no
schema. Only a direct `torch.ops.aten.*` call produces a real `OpOverload`.

So for ordinary application code, capture yields **no exact overload identity**,
and strict mode correctly refuses it rather than guessing.

This is load-bearing for the declared-subset thesis, and it is a scope fact rather
than a bug to patch quickly. Exact-overload strict mode over ordinary PyTorch code
requires capture to move to `__torch_dispatch__`, where overloads are real. That
is an architectural change to the frontend, not a wire fix, and it must be costed
against the deadline before it is attempted. The alternative — resolving overloads
from argument types — is explicitly rejected: an inferred overload is a guess, and
the manifest exists to eliminate guesses.

### Route coverage: admission does not govern every route

`test_route_coverage_partition_is_explicit` records the partition so it cannot
drift silently:

| route | governed by operator admission? |
|---|---|
| subgraph / `LazyTensor.materialize()` | **yes** — dispatches captured operators |
| registered-model `EXECUTE_MODEL` | **no** — runs a whole `nn.Module` forward natively on the worker |
| activation capture / patching | no — hooks, not captured operators |
| persistent-state store | no — state transport, not operator execution |

The model route is the one the sealed A40 results exercise most: GPT-2-XL
forwards, activation intervention, and the fleet workload all run through
`HybridExecutor`, which calls `gpu_model(**gpu_inputs)` directly. Operator
admission is *inapplicable* there rather than merely absent — there are no
captured operators to admit — and that route is governed by model identity and
pinning instead.

The consequence for the paper is a wording requirement: the declared-subset claim
must be stated **per route**. Strict-mode operator admission is a guarantee about
the per-operator capture route, not a system-wide property, and the manuscript may
not present it as one.

### Status against the preflight

Done: ContextVar isolation with a non-vacuity plant; worker-startup policy binding
with five refusal conditions; worker-authored receipts carrying overload,
decision, required level, and manifest digest; client-cannot-weaken asymmetry;
exact identity on the wire with pre-invocation verification; three distinct
refusal types; end-to-end worker refusal of an uncertified overload; route-coverage
audit; cumulative capability counts.

Deferred with a stated reason: replay/receipt-reuse binding (item 8) needs request
identity to carry the schema digest, which belongs with the capture-point decision
above rather than ahead of it; and the capture-point move itself.

Infrastructure work stops here. The next item is the application screen.

## T4 verdict — activation intervention is demoted, 2026-08-18

Sealed: `artifacts/asplos/t4_capability_sealed_20260818` (manifest
`f0c9ef8320fbcf6f`). Results: `experiments/asplos_t4_capability_results_v1.md`.
Claim ledger: `t4_adaptive_state_capability`. **T7/T8 were deliberately not run.**

The frozen positive result, verbatim:

> Djinn and a competent Ray actor support adaptive server-resident activation
> state across independent clients; NNsight/NDIF does not.

The frozen negative result, verbatim:

> This workload does not establish that Djinn provides a capability unavailable
> through a modest Ray composition.

### Why this stopped here rather than proceeding to measurement

T4 answered the load-bearing question. NNsight/NDIF lacks adaptive cross-request
persistence; Djinn provides it; a 169-line Ray actor also provides it, with a
*more* precise ownership error than Djinn's. The state whose transfer Djinn avoids
is small — a full 48-site gpt2-xl activation cache is 0.63% of weights at 128
tokens and 5.05% at 1024. Performance differences measured after that point would
reflect implementation quality rather than a distinctive architectural mechanism,
so the campaign was stopped instead of extended.

### What activation intervention is retained as

- a motivating example;
- a specialized-incumbent comparison against NNsight/NDIF;
- evidence that adaptive execution differs from a predeclared intervention graph;
- a correctness and ownership test.

**It is not the primary ASPLOS performance result.**

### Descriptive accounting, no concurrency campaign

| | Djinn | Ray actor | NNsight re-upload | NNsight recompute |
|---|---|---|---|---|
| B references A's server-side state | yes | yes | no | no |
| activation over the wire | none | none | 18,381 B each way | none |
| recomputation | none | none | none | full forward |
| ownership refusal | `StateNotFoundError` | `OwnershipError` | n/a | n/a |
| cleanup | lease + explicit close | explicit close, TTL expiry | client-side | n/a |
| arm implementation size | existing runtime | **169 lines** | — | — |

### Two differences preserved, and explicitly not promoted

1. Djinn reclaims state via a renewed session lease when a client dies abruptly;
   the Ray actor's TTL is coarser. Neither is claimed as an ASPLOS contribution.
2. Djinn's capture is ordinary PyTorch around a normal forward; the Ray arm
   requires restructuring into actor calls with explicit identifiers. Protocol
   v2.1 §5 already rules that syntactic resemblance to ordinary PyTorch is
   unlikely to carry ASPLOS on its own.

## Diffusion fallback demoted, and the workload search stops — 2026-08-18

Screen `experiments/asplos_diffusion_fallback_screen_v1_1.md`
(`dea1e8fd48bcc48b`). Results and correction:
`experiments/asplos_diffusion_native_characterization_results_v1.md`.
Claim ledger: `diffusion_fallback_screen_outcome`.
**Neither a Djinn arm nor a Ray arm was built for this workload.**

Interactive latent-space diffusion editing was demoted on two independent
measured grounds, before any implementation:

- **K1** — canonical Prompt-to-Prompt live state is **15.2 MB against a 2.13 GB
  model, 0.747%** — the same regime that had already been judged insufficient. An
  earlier internal figure of 3.39 GB was a **208× overcount**: it summed
  attention bytes across 50 steps when `AttentionStore` accumulates by addition
  and clears each step, and it ignored the canonical spatial filter
  (`attn.shape[1] <= 32**2`) that excludes 5 of 16 sites.
- **K2** — the canonical pipeline batches source and target prompts in **one
  call**, slicing `attn[:h//2]` and `attn[h//2:]`. The workflow contains no human
  boundary between producing the source maps and consuming them, so the adaptive
  boundary the thesis needs is not naturally present.

### The frozen stop rule is honored

Two independently selected applications have now lost the same comparison:
activation intervention to a 169-line Ray actor, and diffusion to its own
measured state size and absence of an adaptive boundary. Screen §7 anticipated
exactly this and forbids trying a third workload.

**Application-state persistence is therefore not the ASPLOS contribution.**

The paper returns to a direct evaluation of the original OSDI thesis —
transparent PyTorch GPU disaggregation — which requires broad compatibility, a
cache-equivalent Ray baseline, real remote execution and end-to-end performance,
rather than further lifecycle machinery.
