# Djinn Design and Research Plan

Status: historical research strategy for the current resubmission scope; hypotheses are not paper claims
Date: 2026-08-10 · historical amendments through 2026-08-22; authority/evidence clarification 2026-09-06
Scope: historical ASPLOS-first runtime strategy, then NSDI/Fabric and the possible ultimate Djinn system

## Resubmission authority clarification — 2026-09-06

For rebuilding the withdrawn/retracted OSDI '26 work, use
[DJINN_RESUBMISSION_MASTER_PLAN.md](DJINN_RESUBMISSION_MASTER_PLAN.md), its current
C1/C2/C3 claim definitions, and separately approved execution packets. This file's
dated overrides and sections 7–8 are historical strategy, not competing current
execution instructions. This clarification neither approves a GPU campaign nor
deletes or reverses the frozen evidence supporting earlier decisions.

`NO_DEFENSIBLE_ASPLOS_CORE` remains the dated salvage assessment of the assertions
and implementation evaluated there. Recent public-path correctness and ring-layout
results do not by themselves establish a new core; assess new evidence against the
resubmission claims rather than treating the old label as a timeless verdict.
Likewise, historical section 7.3's "secondary" classification is not a scientific
proof that capacity can never contribute. Changing the current paper's claim or
performance route still requires the scientific owner's decision.

## Historical current-decision page — 2026-08-22

**2026-08-22 prospective architecture decision:** read
`DJINN_TENSOR_PROCESS_ARCHITECTURE_V1.md` before implementing any new frontend,
compiler path, lifecycle mechanism, or physical deployment. Djinn is now framed as
a PyTorch-native Tensor Process runtime providing bounded location transparency
inside explicit session/program boundaries. The desired implementation composes an
exact `RemoteTensorV2`-derived eager correctness plane, a Dynamo/export-formed
native region plane, and the existing Tensor Process identity/transaction/RPC
substrate. Legacy `LazyTensor`, global factory patching, universal Python
transparency, inferred lifecycle, and compiler effects are not authorities or
novelty. This is a new falsifiable development hypothesis, not a reversal of
`NO_DEFENSIBLE_ASPLOS_CORE`, not a positive paper claim, and not permission for
two-host or performance work before its semantic, compiler, and Ray-substitution
gates pass.

**Live implementation handoff (2026-08-21):** the production vertical slice is
committed (`d1d4a52`–`299970e`). Resume from
`TENSOR_PROCESS_VERTICAL_SLICE_NEXT_SESSION.md` — do not re-implement. Controlling
spec:
`experiments/asplos_tensor_process_production_vertical_slice_protocol_v1.md`.
**2026-08-21 override:** compiler-derived effects failed the predeclared
investment gate (`KILL_EFFECTS_NOVELTY` on the frozen torchvision frame;
AdaBN density `ALL_BUFFERS_TIE`). Do **not** start physical two-host, an
effect scheduler, or a second catalog. Next research product is
`experiments/asplos_osdi_salvage_inventory_v1.md`
(`NO_DEFENSIBLE_ASPLOS_CORE`). `ASPLOS_NEXT_SESSION.md` is historical
density-hero memory, not this slice.

### Tensor Process implementation consolidation, 2026-08-21 — authoritative

The paired compiler/execution result does not replace the Tensor Process. It is the
corrected implementation of the Tensor Process's program and effect boundary. This
section supersedes later wording that makes universal `LazyTensor` interception, SRG
classification, or a compiler-independent StorageGraph the semantic authority.

The architectural abstraction remains the original OSDI destination:

> A Tensor Process is a remotely executed PyTorch program bound to shared immutable
> Text, versioned session-private Data and ephemeral Stack, with process, program,
> storage, runtime and generation identity governing every lifecycle transition.

The implementation assigns each responsibility once:

1. a strict raw PyTorch export is the **numerical execution authority** and executes
   native PyTorch kernels;
2. a functionalized/decomposed representation derived from that exact export is the
   **effect authority** and enumerates the storage groups that may change;
3. a lineage certificate binds the two representations, guards, runtime, model,
   configuration, state topology and registered update policy;
4. StorageGraph represents physical storage identity, aliases, views, versions and
   the Text/Data/Stack placement of the certified state;
5. the transaction layer stages effects and atomically publishes a new committed
   Data version with a request-bound receipt; and
6. the production session, transport and worker layers own fencing, residency,
   movement, replay, cleanup and resource accounting.

This separation is load-bearing. The raw export is not allowed to infer or expand
the writable set. The decomposed representation is not allowed to produce numerical
results. StorageGraph is not allowed to invent effects. Post-execution observation
cannot retroactively authorize a write. Unknown identity, lineage, guard, alias or
effect information rejects or enters an explicitly non-claim-bearing fallback.

`LazyTensor` remains an optional compatibility and batching frontend for a certified
functional closure. It is not storage authority, lifecycle authority or the paper's
novelty. Ordinary PyTorch transparency for claim-bearing mutable programs should
come from compiler capture at an explicit session/program boundary; unsupported
Python, custom kernels and external effects remain outside the transaction guarantee.

The current paired mechanism is still not a paper contribution. The frozen v2.3
design in `experiments/asplos_guarded_capsule_selective_slots_protocol_v2_3.md`
and `42251bc` established the single-session capsule. The production vertical
slice (`d1d4a52`–`299970e`) integrates that certificate with production RPC,
multi-session shared Text, Gate 4 ResNet-18 `R+2ND`, and a LOCAL_LOOPBACK
equal-information campaign. It is not two-host, not capacity/SLO, and not a
second application.

The submission-critical implementation remains that one production vertical slice:

```text
GPU-free client / declared PyTorch program
  -> strict capture and paired lineage certificate
  -> persistent binary request carrying session and generation identity
  -> shared immutable Text + per-session two-version Data + bounded Stack
  -> raw native execution under pre-write effect enforcement
  -> atomic Data publication, receipt/replay and handle or bounded output
  -> lifecycle movement and cleanup only over committed versions
```

For `N` active sessions, the primary physical invariant to test is steady-state
authoritative storage near `R + 2ND + W`: one shared immutable region `R`, two
versions of each session's writable state `D`, and bounded execution workspace `W`.
Construction peaks, allocator slack and unexplained device bytes must be reported
separately; equal-valued but distinct storage does not count as sharing.

The strongest Ray/PyTorch arm receives the same PyTorch/export information and trust
scope. Djinn is not required to possess information that Ray cannot access. The
candidate contribution is automatic derivation and end-to-end enforcement of the
contract across programs, storage, transactions and lifecycle. It must be judged by
semantic coverage, application integration burden, failure guarantees, memory
scaling, SLO-goodput/capacity and overhead. If a competent explicit service matches
that combination at comparable complexity and performance, the claim narrows or the
positive paper is deferred.

Immediate order:

1. freeze the production Tensor Process vertical-slice protocol and exact supported
   compiler/program boundary;
2. integrate the paired compiler certificate with StorageGraph and the existing
   production session/binary-RPC path—do not create another server;
3. pass native-equivalence, alias/mutation, identity, crash-cut, replay, isolation,
   cleanup and physical-storage plants before performance;
4. demonstrate multi-session physical Text sharing and the `R + 2ND + W` law on one
   neutrally justified real application;
5. validate the equal-information explicit/Ray substitute before reading comparison
   outcomes, then run local and physically remote causal experiments; and
6. confirm the same mechanism on a second structurally different application before
   generalizing it.

Automatic lifecycle inference, semantic batching, ring streaming, multi-GPU
placement, new workload searches and transport-only tuning remain outside the
critical path until this vertical slice passes. The original OSDI mechanisms may be
reintroduced only when they execute on this path and have a prospective causal
ablation.

### Public-trace + controlled-deployment override, 2026-08-20

The project will not wait indefinitely for Alibaba or Roboflow deployment access.
The external natural-observation branch remains unchanged and useful future work:
`INDETERMINATE_S_EVIDENCE` and `PUBLIC_TRACE_INSUFFICIENT` remain the correct
results for the operator-attested semantic question. They are neither promoted to a
positive result nor rewritten as evidence against Djinn.

The user has separately authorized the bounded controlled-public branch in
`experiments/asplos_public_trace_controlled_deployment_plan_v1.md`:

- **Path 2** uses pinned GenTD26 production-derived arrivals, component churn,
  loading, queueing and GPU-memory telemetry in a prospectively frozen open-model
  reconstruction. It supplies workload realism, not Alibaba semantic validation.
- **Path 3** evaluates Djinn and equal-information substitutes on infrastructure we
  operate, with a CPU-only client and physically separate GPU worker. It supplies
  controlled correctness and causality, not a natural operator observation.

These are one paper program. Path 2 drives Path 3; it is not an independent trace
paper. The submission hypothesis is that a transactional Tensor Process—shared
immutable Text, versioned mutable storage and ephemeral Stack—enables one safe
physical resource action with a crash-inclusive SLO-goodput or capacity advantage
over a cache-equivalent programmable Ray/PyTorch service. If the action reduces to
explicit component identity, size, load cost, recency or shape/profile metadata,
the semantic claim is defeated even if the trace is realistic.

The first Path 2 development/descriptive reduction is now recorded in
`experiments/asplos_gentd26_path2_opportunity_results_v1.md`. It finds consequential
explicit cache dynamics but zero joined semantic-action units and returns
`EXPLICIT_CACHE_ONLY`. Because its protocol and implementation were not separated
from the first result by an immutable commit, it is not a confirmatory prospective
result. Its schema finding still removes GenTD26 as a selector or validator of a
Djinn-only semantic policy. Retain it only as production-derived workload realism;
do not proceed to open-artifact mapping to rescue this screen.

The first controlled implementation gates are now also complete.  StorageGraph
M0 is repository-frozen and passes 23/23 post-commit CPU/A40 tests across real
loopback TCP for P1--P3, including alias/mutation, storage versions, staged atomic
Djinn-state publication, replay, fencing, RNG/topology refusal and planted
corruption.  This is a bounded registered-ATen-graph result, not arbitrary Python,
physical-network, crash-durability or performance evidence.  The equal-information
Ray/PyTorch substitute passes 27 post-commit tests, all 22 CPU plant records and a
real local Ray/A40 process-boundary check.  Its overall status remains
`INDETERMINATE_PHYSICAL_TRACE`: the two-host boundary, wire accounting, trace
replayer, real pinned component campaign and comparative endpoints are not run.

The subsequent guard-qualified integration slice is now implemented and measured
under `experiments/asplos_guard_qualified_storagegraph_results_v1.md`. It passes
45/45 focused CPU/A40 tests for P1--P3, including a distinct spawned CUDA worker
process, and repairs the failed LazyTensor mutation
case at an explicit compiled-session boundary. A resident mode retains committed
Data and returns only Stack payload plus typed resident views. On A40 loopback it
reduces the 1.05 MiB boundary median from 79.96 ms (persistent but materialized)
to 13.24 ms and framed reply bytes from 2,810,834 to 2,941. This is a causal local
mechanism ablation, not physical-network or Ray-comparative evidence. The same
study returns `EXPLICIT_MATCHES`: a controller receiving the same storage/guard
facts makes the same admission action, so policy uniqueness is defeated.

Performance is not yet optimal. Every transaction still reconstructs, hashes and
republishes a contiguous continuation. The next implementation gate is a
prospectively frozen storage-native incremental publisher that retains a live
unique-storage graph and stages only declared writable storages without weakening
alias, failure-atomicity, content/provenance or replay guarantees. Only after that
gate should the project add a separately launched deployment-catalog worker and
compare with the resident-handle Ray arm. Do not tune sockets further while
canonical state publication dominates.

That next gate has now been implemented and evaluated under
`experiments/asplos_storage_native_publication_results_v1.md`. The mechanism
retains a live unique-storage graph, automatically derives the captured ATen write
closure, stages/hashes only writable storage and publishes a 32-byte authority
record plus receipt. It passes 69/69 focused CPU/A40 correctness and adversarial
tests and passes exact write-locality. However, its frozen performance conjunction
fails: the complete-protocol A40 1.05 MiB reduction is 29.7%, below the predeclared
40% threshold, despite 53.5--59.7% CPU and 56.5% A40-at-4.20-MiB reductions.
Earlier larger A40 development reductions omit the separately required
materialization arm and are not substituted. Keep canonical publication as the
default. Profile the complete setup, then freeze any v2 optimization; do not tune
or rerun v1 toward a pass.

This authorization is a research decision, not an outcome of semantic gate S. The
old R2 branch remains closed on natural evidence; the new branch must freeze its own
hypothesis, trace reconstruction, strongest baseline, correctness protocol,
physical deployment, endpoints and stop rules before comparative results.

#### Submission-critical order

1. Freeze the GenTD26-to-open-artifact mapping, open-loop replay, SLO, statistical
   units, strongest equal-information baseline and practical/invalidating rules.
   The now-completed descriptive opportunity screen does not authorize a semantic
   policy; any mapping is evaluation infrastructure only and waits for a separate
   Path 3 mechanism to pass its correctness/causality gates.
2. Implement the baseline first and run the analytical opportunity bound. A pure
   component-cache problem does not authorize a semantic mechanism claim.
3. **Completed locally:** bounded StorageGraph M0 and the strongest actor-memory
   Ray substitute pass their post-commit correctness/plant gates.  Preserve their
   exact scope; neither result is physical-remote or comparative evidence.
4. Secure a physically separate client/worker pair. Loopback correctness cannot be
   promoted to physical deployment evidence.  Until a second host is available,
   physical Path 3 and the positive September paper gate remain blocked.
   data only. One GPU supports node-local sharing, not multi-GPU or cluster claims.
5. Run the load-bearing semantic-versus-explicit-metadata, shared/unshared,
   capture/program-submission, transactional/explicit and local/remote ablations.
6. Confirm the same causal mechanism on at least two structurally different real
   applications. Fixtures certify semantics but do not establish impact.

At the current day-5 gate, the September positive system paper is **DEFERRED**:
P2/P3 are exact locally and the substitute is locally credible, but no physical
pair exists and the only production trace exposes explicit cache dynamics rather
than a semantic action.  Reopen only with a physical pair and a neutrally selected
real application whose storage/effect/validity information changes a consequential
action.  The standing rule remains to defer if the strongest substitute is unavailable or
guarantee-inequivalent, semantic metadata changes no consequential action, the
trace exposes only immutable component caching, or no real application exercises
the claimed mechanism. Prior OSDI acceptance does not override these gates.

All later text saying that local implementation must wait for operator access is
historical for the natural-observation branch. It does not block this separately
authorized controlled-public branch. No inherited ring, SRG, density, automatic-
lifecycle, physical-network, multi-GPU or Ray-replacement claim is revived.

### ASPLOS Reviewer #2 execution override, 2026-08-19 — one transactional Tensor Process slice

This section is the authoritative order for the next work. It refines, rather
than withdraws, the post-H-LT1 decision below. The ASPLOS project retains the
original OSDI destination—PyTorch-level GPU disaggregation—and retains lifecycle
management, transactions, LazyTensor and Text/Data/Stack. The negative results
change their roles:

- persistence or parking by itself is infrastructure functionality that a competent
  Ray actor can reproduce;
- LazyTensor is one frontend and currently preserves only a certified functional
  closure, not general PyTorch storage semantics;
- the continuation protocol contains useful transactional mechanisms, but is not a
  simpler standalone abstraction than the tested Ray composition; and
- a resource mechanism has paper value only when PyTorch-derived information changes
  a safe lifecycle decision and that decision produces a causal deployment benefit.

The candidate ASPLOS contribution is therefore the **integration**, not any one of
those components in isolation:

> Djinn represents remote PyTorch execution as a transactional Tensor Process:
> immutable artifacts, versioned mutable tensor storage and ephemeral execution are
> bound to process, program and runtime identity. Paired compiler representations
> separate native numerical execution from effect authorization, and the runtime
> enforces that contract across storage, transactions and lifecycle. The resulting
> combination must provide useful coverage or a causal deployment benefit over an
> equal-information, guarantee-equivalent Ray/PyTorch composition.

This is a hypothesis, not a permitted result sentence. Any advantage in coverage,
integration burden, guarantees, capacity or SLO must be shown by a frozen comparison;
it may not be inferred from architecture or from access to PyTorch metadata.

#### Ordered work program

Work on exactly one numbered phase at a time. A later phase is unauthorized until
the preceding gate has a written verdict. Administrative eligibility (R0) proceeds
in parallel because it does not change the science.

**R0 — venue eligibility, external blocker.** Obtain the official OSDI withdrawal,
rescission or invalidation record, or a written ASPLOS/program-chair determination
that resubmission is allowed. The repository currently proves acceptance,
shepherd assignment and entry into camera-ready; it does not contain the later
administrative disposition described by the user. Technical work may continue, but
manuscript submission may not.

**R1 — freeze Tensor Process contract v0 before implementation.** Specify:

1. process, session and authoritative worker-generation identity;
2. immutable model/weight/buffer and compiled-artifact identity;
3. remote storage identity plus tensor dtype, size, stride, offset and alias graph;
4. committed mutable-storage version and ephemeral execution epoch;
5. applicable program/overload, guard, runtime and configuration identity;
6. ownership, sharing and trust scope;
7. lifecycle states and legal transitions;
8. transaction linearization, publication, replay, recovery and cleanup; and
9. external effects explicitly outside the state-publication guarantee.

For every field, record whether PyTorch supplies it, Djinn declares it, measurement
estimates it, or it is `Unknown`. `Unknown` must reject or fall back conservatively;
it must never silently authorize a claim-bearing action. Map each field to existing
code and tests before proposing new code. R1 passes only when the contract has an
executable reference state machine and every transition names its required identity
coverage. It does not require a full new runtime.

**R2 — select one semantic lifecycle/resource action.** Before measuring Djinn
performance, compare candidate actions analytically and select at most one. Current
admissible candidates are:

- generation-correct weight/artifact residency or streaming for a non-LLM PyTorch
  population; and
- transactional relocation/parking of versioned aliased mutable state when an
  independently established application boundary makes the resource action useful.

Selection requires all of the following: a named user/operator problem; an action
whose safety depends on at least one R1 field unavailable from coarse actor resource
labels; a credible application population rather than a constructed anecdote; a
physical resource or SLO endpoint; a strongest incumbent; and a cheap causal plant.
The existing ring M0 is a feasibility subgate for the first candidate, not an
automatic selection. The earlier lifecycle census and application screens prevent
selecting the second candidate without new independent population evidence. If no
candidate passes, record `DEFER` and do not search for a third convenient workload.

**R3 — implement the minimum vertical slice.** Reuse the current repository. Build
only the R1 fields and transitions needed by the selected R2 action:

```text
begin from committed version v
  -> bind process/generation/artifact/program/storage identity
  -> execute and stage tensor effects
  -> validate guards, ownership and expected versions
  -> atomically publish v+1 and a request-bound receipt
  -> permit residency/parking/movement only for committed versions
  -> reject stale workers, stale storage, unknown semantics and invalid replay
```

LazyTensor may feed this slice only for its certified closure. If the chosen action
needs aliases or mutation, implement a real storage/effect representation: storage
ids, view descriptors, versions and effect ordering. Do not add operator- or
workload-specific P2/P3 patches. If the action does not need those semantics, strict
mode must reject them and the paper scope must say so. Ray remains the process and
cluster substrate; Djinn does not become a new cluster manager.

**R4 — pass correctness and causality before performance.** Freeze and execute a
plant matrix covering at least:

- wrong model/weight/buffer, program, request, runtime and configuration identity;
- stale worker generation and stale committed-storage version;
- retry after acknowledgement loss and conflicting request reuse;
- alias/view/mutation fidelity when admitted;
- crash cuts before staging, before publication, after publication and before ack;
- ownership, adoption, expiry and cleanup;
- resource-action causality: disabling or corrupting the selected action must break
  its oracle or remove its predicted capacity/SLO effect; and
- absence of unmanaged duplicate GPU allocations when residency is claimed.

The guarantee is exactly-once publication/replay inside Djinn's state protocol, not
exactly-once arbitrary Python or external effects. Any consequential unplanted row,
silent fallback, or unexplained device memory makes R4 indeterminate.

**R5 — freeze and validate the strongest substitute first.** The baseline is not
bare Ray. It receives a programmable one-request actor, warm shared model/artifact
cache, explicit lifecycle metadata, generation fencing, receipts, cleanup,
NVML/PyTorch accounting, and the strongest manual/profile policy allowed by the
same trust model. Add Accelerate for generic offload, vLLM/SGLang for LLM serving,
and NNsight/NDIF for intervention when in scope. Validate its guarantee matrix and
plants before reading comparative outcomes. The decisive ablation replaces
PyTorch-derived Tensor Process evidence with shape/profile/manual metadata while
holding the controller and policy constant.

**R6 — run one confirmatory physical-remote experiment.** Freeze applications,
arrivals, SLO, practical-significance threshold, exclusions and stop rules before
results. Use separate physical client and GPU worker hosts. Report crash-inclusive
goodput/capacity, p50/p95/p99 latency, transport bytes, queueing, warmup, failures,
cleanup, device-total HBM and unexplained bytes. Required ablations are mechanism
on/off, semantic/profile metadata, shared/unshared residency and local/remote
client. Trials or workload traces—not pooled requests—are the statistical units.

**R7 — breadth and paper authorization.** Confirm the same causal mechanism on at
least two structurally different applications from the selected population; keep
unsupported applications in coverage accounting. A positive ASPLOS paper is
authorized only when correctness is intact and the lower confidence bound over the
strongest substitute exceeds the prospectively frozen practical threshold. A
single-domain result narrows the claim. A matched baseline, failed semantic
ablation, unsafe admission, noncausal mechanism, or failed M0 produces `DEFER`.

#### Historical R2 authorization boundary

The following was the authorization boundary before the controlled implementation
and paired-compiler work above. Preserve it as the scientific record; it no longer
describes the current implementation order.

**R1 is repository-tracked; operator gate O passed under the 2026-08-20
late-source reopening, but corrected semantic gate S returned
`INDETERMINATE_S_EVIDENCE`. R2 selects
no action and R3--R6 remain unauthorized.**
The frozen contract, reference model and source audit are in
`experiments/asplos_tensor_process_contract_r1_v0.md`. The v1 analytical selection
in `experiments/asplos_tensor_process_r2_action_selection_v1.md` selected neither
candidate at its evidence boundary. The later v2 screen reopens only immutable
residency's opportunity premise; the current decision is recorded in
`experiments/asplos_tensor_process_r2_action_selection_v2.md`. The original
12-source corpus validly returned `DEFER_O` for that corpus. The reopening result in
`experiments/asplos_r2_operator_evidence_reopening_results_v2.md` finds one
qualifying Alibaba public production trace and a second phase-relevant Roboflow
operator unit, yielding `PASS_O_PHASE`. Mutable-state placement remains deferred.
The prospective result in
`experiments/asplos_r2_semantic_differential_results_v1.md` then found that exact
content/version identity is matched by the strongest explicit controller in both
units and that no source-supported storage/effect/guard distinction changes the
natural physical action. Do not begin a ring rewrite, mutation repair, scheduler or
comparative performance run.

The bounded evidence instrument specified in
`experiments/asplos_semantic_telemetry_implementation_plan_v1.md` is now
implemented and adversarially tested; see
`experiments/asplos_semantic_telemetry_implementation_results_v1.md`. It binds
complete artifact/runtime/configuration identity, alias-aware storage topology,
expected-versus-observed effect/guard identities and physical outcomes through a
sealed observation ledger. This is measurement infrastructure, not a positive
mechanism result. No natural operator observation has been collected, so S remains
`INDETERMINATE_S_EVIDENCE` and the authorization boundary above is unchanged.
The prospectively frozen acquisition protocol and GenTD26 schema audit are recorded
in `experiments/asplos_semantic_telemetry_natural_observation_protocol_v1.md` and
`experiments/asplos_semantic_telemetry_natural_observation_results_v1.md`. The
public trace supplies explicit component/load/queue/GPU telemetry but lacks the
framework-internal identities and independent attestation needed for a natural
semantic observation. A minimal operator-owned recorder is ready; current status is
`BLOCKED_OPERATOR_ACCESS`, not a negative semantic verdict.
The portable detached-attestation package and synthetic rehearsal are recorded in
`experiments/asplos_semantic_operator_package_results_v1.md`; operator-specific
collaboration drafts are in `experiments/asplos_semantic_operator_outreach_v1.md`.
The rehearsal remains synthetic and indeterminate. Local acquisition engineering
is complete; advancing S now requires user/advisor-authorized external operator
coordination.

#### Separate storage/effect batching investigation — closed locally

The user authorized H-SEB as a separately frozen feasibility branch, not as R3 and
not as a rescue of the deferred R2 action. Its corrected result is
`experiments/asplos_semantic_effect_batching_results_v1_1.md`:

- `PASS_SE`: exact ATen identity plus runtime storage evidence represents P1--P3
  reads, writes, aliases, view layout and committed versions. This includes the P2
  view mutation and P3 weight effects that LazyTensor failed to preserve.
- `FAIL_B_COVERAGE`: explicit functionalization plus `vmap` executes P1 and P2 with
  native values/topology after explicit scatter-and-rebind, but rejects P3's
  dynamic-shape boolean-mask indexing.
- `OBSERVED_D`: ordinary program/guard buckets admit the shared-storage P2 conflict,
  so storage/effect information changes a real safety decision.
- `BASELINE_MATCHES_D`: a separately implemented explicit owner/version/read/write
  classifier reproduces all E1--E9 decisions. The semantic fact is real; it is not
  a unique Djinn capability.

H-SEB therefore authorizes no Ray wrapper, server integration, application search
or performance campaign for this submission. Retain the storage/effect oracle as
research infrastructure and a possible future Tensor Process correctness layer.
Do not treat functionalization as alias authority: it is a staged-computation
lowering, while publication must reconstruct authoritative storage and views.
Reopening batching requires both consequential transform coverage and independent
application/operator evidence that automatic derivation changes a physical SLO or
capacity endpoint beyond an RW-TTT-style explicit contract.

**The corrected v2 immutable-residency population gate is `PASS_P`, but this is not
a Djinn win or implementation authorization.** V1 remains formally
`INDETERMINATE_P`: it observed Q1=0, Q2=2 and Q3=0 under an asymmetric harness and a
hard-coded reducer. V2 froze an architecture-neutral public-module frontier, nonzero
inputs, required per-entry fields, a mechanical reducer and verdict plants before
outcomes. All 18 entries ran; Q1=0, Q2=12 and Q3=0. The 12 qualifiers span nine
non-diffusion domains and six maintainers. See
`experiments/asplos_r2_residency_population_results_v2.md`. This establishes a
public-reference phase opportunity only. The original O result in
`experiments/asplos_r2_operator_evidence_results_v1.md` found none among its 12
frozen sources. Its explicit reopening route subsequently found Alibaba GenTD26 and
the independent Roboflow incident; v2 records `PASS_O_PHASE`. S was then frozen and
run. V1's negative verdict was withdrawn because unobserved fields were coded as
irrelevant; corrected v1.1 returns `INDETERMINATE_S_EVIDENCE`. Ring and scheduler
implementation remain unauthorized.

### Post-H-LT1 override, 2026-08-19 — correctness first, value mechanism next

H-LT1 changes the execution order but does **not** abandon the original GPU-
disaggregation destination. Under the prospectively frozen v1.3 programs,
LazyTensor is bit-exact on the tested functional DAGs and fails a mutation through
a view. The structural audit in
`experiments/asplos_lazytensor_alias_mutation_root_cause_v1.md` identifies the
reason: the frontend is an ancestor-traversed value DAG with synthetic contiguous
metadata, not a storage/effect graph. H-LT1's measured marginal code is also in
Ray's direction; its numerical condition is supporting evidence, while the formal
F2 baseline verdict remains indeterminate because the complete planted prerequisite
matrix was not sealed.

This produces four binding decisions:

1. **LazyTensor is a frontend, not the paper's architectural novelty.** Retain its
   functional batching and ordinary-PyTorch surface where certified. Do not claim
   view/mutation transparency. Enforced mode must reject uncertified aliasing or
   mutation before execution.
2. **Do not repair P2/P3 locally.** A legitimate repair needs remote storage
   identity, view descriptors, storage versions and effect ordering. Prototype it
   only behind a frozen bounded-repair gate. It cannot rescue the paper by itself.
3. **The next ASPLOS gate is system value, not more frontend coverage.** Audit the
   original OSDI mechanisms and select at most one mechanism that is implemented,
   exercised on the measured path, and capable of outperforming a cache-equivalent
   programmable Ray/PyTorch service on a real remote capacity or SLO endpoint.
4. **Defer rather than search for flattering workloads.** Activation persistence
   was matched by Ray and diffusion lacked the required state/boundary. New
   application selection follows from the selected resource mechanism; it may not
   be used to revive persistence or LazyTensor as the contribution.

Work now proceeds through the following gates:

- **G-A, semantic safety:** freeze the functional application closure; prove native
  equivalence; reject every alias/mutation schema not backed by a storage/effect
  implementation. Broad exploratory mode is not paper evidence.
- **G-B, OSDI mechanism audit:** for weight/artifact reuse, VMU/ghost loading,
  streaming, placement and lifecycle control, record implementation status,
  measured-path invocation, causal ablation, strongest equivalent baseline and
  target endpoint. SRG is currently decision-inert and cannot be selected.
- **G-C, one causal winner:** select no more than one mechanism before comparative
  results. Require a practically significant advantage over warm cache-equivalent
  Ray/PyTorch after equalizing model residency, batching, trust and failure scope.
- **G-D, deployment reality:** repeat the winner over a physical client/worker
  network with local-versus-remote and shared-versus-unshared ablations. Loopback
  and one constructed eager request-per-op control cannot support the claim.
- **G-E, application breadth:** confirm on a fixed set of real applications whose
  resource structure exercises the selected mechanism. Unsupported applications
  remain in the coverage accounting.

If G-B finds no implemented causal mechanism, or G-C is matched by the competent
Ray composition, the positive ASPLOS system paper is deferred. A correct frontend,
small CPU client, or collection of microbenchmarks does not override this rule.

### Near-term priority override, 2026-08-18 — make the ASPLOS version first

The active project is now the **ASPLOS-publishable repair of the accepted-but-
unpublished OSDI'26 Djinn work**. This priority overrides the older research order
below and the resource-control-first wording in §§0.3–0.5. Those sections remain the
post-ASPLOS roadmap and must not be deleted, presented as implemented, or allowed to
delay the paper unless a bounded piece is required by the frozen ASPLOS thesis.

The ASPLOS candidate is not merely a client-footprint note. It retains the original
system insight: a GPU-free PyTorch-facing process executes a declared PyTorch subset
as a Tensor Process on shared remote GPUs, while compiler-derived effects and
worker-side storage, ownership, isolation and explicit lifetime signals enable
sharing below model-specific serving APIs. `LazyTensor` is one optional frontend,
not the execution or storage authority. The repair is scientific, not cosmetic:

- keep and harden LazyTensor where it demonstrably works; define its compatibility
  envelope and fail closed outside it rather than claiming universal transparency;
- retain Text/Data/Stack as a useful ownership and lifetime vocabulary, but do not
  use operation names or reference counts as authoritative lifecycle proofs;
- make every headline result exercise the named mechanism end to end;
- close the accepted-paper reviews with real applications, a stated concurrency and
  ownership model, strong cache-equivalent baselines, prospective protocols, and
  causal ablations; and
- withdraw or remeasure every inherited density, latency, network, automatic-
  lifecycle, exact-planning, and general-PyTorch claim that current artifacts do not
  support.

Until the ASPLOS submission is complete or explicitly deferred, work in this order:

1. freeze one OSDI-faithful, declared-subset disaggregation thesis and a reviewer-
   closure/claim ledger;
2. make the paired-compiler/StorageGraph/transaction/worker path correct,
   reproducible, integrated and fail-closed; retain LazyTensor only for its certified
   functional closure;
3. evaluate nonredundant real applications against native local PyTorch, a competent
   cache-equivalent Ray/PyTorch actor, explicit RPC/offload, and specialized engines
   where applicable;
4. obtain one causal, practically important sharing or deployment result—not a
   bundle of unrelated microbenchmarks—or defer the submission;
5. assemble and internally red-team the 11-page ASPLOS manuscript and artifact; then
6. resume automatic lifecycle, semantic batching, ring streaming, multi-GPU and the
   broader resource-control roadmap recorded in §§0.3–0.5.

Do not start a new scheduler or rewrite the runtime from scratch during steps 1–5.
Reuse the current repository, replacing components only when an invariant, baseline,
or measured-path audit shows that repair is less credible than replacement.

### Enduring north star

Djinn remains a **PyTorch GPU-disaggregation project**. Its destination is to let a
CPU-side application execute a declared subset of PyTorch remotely on shared GPUs
without reducing the application to a model-specific completion endpoint. Stateful,
interactive, and multi-phase applications were the principal candidate population.
The prospectively frozen Phase 1 census has now found **insufficient population for
the continuation/lifecycle thesis**: competent live actors sufficed for 8/9
candidates, incumbent systems already owned the relevant state in 62%, the required
parking joint distribution was unobtainable, and no candidate required aliased
exchange across an untrusted boundary. Those findings do not evaluate the later
guard-qualified resource-control mechanism, but they forbid using a broad,
underserved state-lifecycle population as its assumed motivation. That mechanism
needs its own positive population and user-value gate.

The corrected long-term thesis is:

> GPU disaggregation for general PyTorch applications requires preserving the
> validity relationship among program variants, resource requirements, reusable
> model artifacts, and—where present—persistent application state. Djinn exposes
> that relationship as guarded semantic resource contracts and uses it to share
> remote GPUs safely among a declared application class that must be established
> prospectively.

This is the project direction, not a current result. The present research task is to
test whether PyTorch-derived semantic evidence creates a material advantage over the
strongest Ray/PyTorch composition. Failure of that mechanism would narrow Djinn; it
would not retroactively make remote PyTorch execution nonexistent or validate a
different mechanism.

### Claim hierarchy

Keep these levels separate:

| level | current status | permitted interpretation |
|---|---|---|
| **Vision** — transparent, state-aware PyTorch GPU disaggregation | retained | motivates the research program; cannot rescue a failed hypothesis |
| **Active ASPLOS hypothesis** — paired native-execution/effect authority implements a transactional Tensor Process whose shared Text, versioned Data and ephemeral Stack provide useful coverage or a causal deployment benefit over an equal-information explicit/Ray composition | paired single-session mechanism implemented; production integration and publishability unestablished | first priority: integrate and test the vertical slice prospectively |
| **Post-ASPLOS hypothesis** — calibrated resource contracts plus cross-tenant compile-policy control | unimplemented and unmeasured | preserved, but deferred until submit/defer unless required by the ASPLOS thesis |
| **Continuation/lifecycle population** | prospectively screened; insufficient at the frozen scope | cannot motivate the new mechanism without a distinct positive population result |
| **Existing runtime** — GPU-free client, remote worker, explicit state and selected model/tensor operations | implemented for a declared narrow subset | reusable artifact and possible separate paper candidate |
| **Continuation ABI** | substantial prototype; G4 marginal-code condition defeated and overall verdict indeterminate | internal/reference mechanism where useful; not the headline abstraction |
| **Original OSDI Text/Data/Stack + LazyTensor/SRG/meta-simulation realization** | mixed: the abstraction is retained; universal LazyTensor interception, SRG authority and exact meta-simulation are unsupported | implement the abstraction through paired compiler authority, StorageGraph and transactions; retain LazyTensor only for its certified closure |

### Corrected system boundary

```text
PyTorch application on a CPU-side client
    explicit session/quiescence boundaries where application lifetime matters
                         |
                         v
Djinn PyTorch disaggregation interface
    declared compatibility subset; model/program/state/request identity
                         |
                         v
PyTorch evidence and compilation layer
    module structure, aliases, guards, graphs, mutation signatures,
    compiled variants, allocator/runtime calibration
                         |
                         v
Djinn semantic resource control
    validate contract / admit / route / select memory-compute policy /
    retain or move state when justified / fall back to Unknown
                         |
                         v
Ray process and cluster substrate
    actors, supervision, coarse placement, autoscaling, deployment
                         |
                         v
Djinn GPU worker
    PyTorch eager/compiled execution, immutable weight/artifact cache,
    private session state, bounded node-local execution authority
```

vLLM/SGLang/NVIDIA Dynamo retain ownership of tokens, KV and prefix-cache behavior
for ordinary LLM serving. Djinn may compose with those engines but does not claim
their state domain. Ray remains the preferred production substrate rather than a
competitor. A standalone Djinn runtime remains useful as a reference/control and a
narrow deployment option.

### What is retained and what is retired

Retain:

- LazyTensor as the transparent frontend for the declared, tested compatibility
  subset, with explicit capability negotiation and fail-closed escape handling;
- remote execution of model/tensor behavior richer than a completion API;
- independently selected applications with materially variant-dependent PyTorch
  resource behavior; persistent state is included only where the workload requires it;
- framework-level information as the possible advantage over a generic scheduler;
- immutable model/artifact reuse, explicit private-state ownership, node-local
  admission, locality, and conditional state movement;
- the Text/Data/Stack analogy as an explanation of derived policies;
- scientific gates, oracles, identity/provenance discipline, and adversarial tests.

Retire as general or authoritative claims:

- support for any unmodified PyTorch program;
- LazyTensor interception as a complete program/lifecycle observer outside the
  declared and tested subset;
- reference count or operation name as proof of persistence;
- Text/Data/Stack as the primary correctness type system;
- exact deployed memory prediction from meta-simulation alone;
- unproven VMU control of ordinary PyTorch activations;
- competition with vLLM/SGLang for KV/token serving;
- replacement of Ray as a general cluster manager; and
- the continuation ABI as a demonstrated developer-abstraction advantage.

### Research order

The authoritative execution procedure is
`DJINN_GPU_DISAGGREGATION_RESEARCH_NEXT_SESSION_20260817.md`. Older prompt and
handoff files are historical snapshots, even when retained for provenance.

The 2026-08-18 near-term override above is authoritative: execute the ASPLOS phases
first. After submit/defer, resume the following preserved research sequence:

1. establish a positive application population whose resource-control need survives
   strong incumbent screening;
2. establish the PyTorch/Dynamo guard, artifact, resource, and invalidation seam;
3. build an isolated semantic-resource path rather than retrofitting unsupported SRG
   authority into LazyTensor;
4. test node-local safety and causal SLO value against competent profile/bucket and
   Ray/PyTorch controllers;
5. expand to real multi-GPU/multi-host placement only after a node-local win; and
6. update the later paper from sealed evidence.

### Paper boundary as of 2026-08-18

There are two research horizons and they must not be silently merged:

- `ASPLOS_PAPER_SKELETON.md` is the **active OSDI-faithful ASPLOS candidate**. It
  starts from the implemented GPU-free client and A40 evidence, retains transparent
  declared-subset PyTorch disaggregation and LazyTensor, and must add the missing
  application, baseline, concurrency, causal-value, and reviewer-closure evidence.
- §0.3–§0.4 define the **future semantic-resource-contract paper candidate**. It is
  preserved as the next research program, not the current implementation priority.

The original OSDI manuscript supplies effective motivation and conceptual language,
not reusable truth. It may inspire the mainframe/OS framing, remote-PyTorch boundary,
and need for time/space/state sharing. Claims about universal transparency,
automatic lifecycle, exact planning, density, or performance may be reused only if
new evidence establishes them under the current implementation.

ASPLOS'27's September-cycle deadline is 2026-09-09 AoE. **Correction, 2026-08-18:**
the claim that the submission "was administratively invalidated" is not supported by
any record in this repository. The located official record, `OSDI_Paper/reviews.txt`,
shows the opposite: paper #429 was accepted, assigned a shepherd, and asked for
camera-ready plans. See the corrected prior-submission box in
`ASPLOS_PAPER_SKELETON.md`. Treat eligibility as an open blocker, not a formality.
Preserve the official disposition and disclose the prior submission exactly wherever
ASPLOS requires it; prepare the required resubmission/change note. Because the public
ASPLOS wording also mentions work previously "accepted for publication," seek a
written chair ruling only if the official OSDI record leaves the eligibility status
ambiguous. This is an administrative check, not a reason to postpone the scientific
repair. No paper is authorized until one thesis, one causal mechanism, the strongest
baselines, and every first-two-page quantitative statement are auditable.

## 0. Amendment, 2026-08-17 — layered architecture and substrate neutrality

This is item 1 of the reconciliation plan in
`DJINN_INFRASTRUCTURE_INTEGRATION_DECISION_20260816.md` §14. It amends this plan
for the layered architecture without rewriting §§1–13, which remain the record of
how the direction was reached.

**The layered architecture and the substrate-neutral core.** Djinn's core is a
substrate-neutral transactional tensor-continuation and state-placement layer. The
preferred stack is: provisioning (Kubernetes/cloud/Slurm) → **Ray** for processes,
actors, placement groups, supervision and autoscaling → **Djinn Fabric** for the
continuation ledger, ownership, versions, epochs, receipts and park/move/recompute
decisions → Djinn tensor workers for non-KV continuation state, **beside**
vLLM/SGLang engines for tokens, batching, KV and prefix/encoder caches. Layers may
be co-located; co-location does not merge their correctness or resource-ownership
domains.

**Ray is the preferred production substrate.** Not a competitor. Djinn Fabric may
beat Ray's generic policies at the narrow problem of placing computation around
explicitly described versioned tensor state; that is a domain-specific scheduling
contribution.

**Standalone Djinn is preserved as reference implementation, correctness oracle,
deployment option and experimental control** — not as the production
recommendation. Kill criterion #11 applies: an advantage that comes only from
omitting production features Ray supplies is not an advantage.

**The generic cluster-manager claim is rejected.** Djinn does not claim to replace
Ray's cluster membership, provisioning, actor/task framework, autoscaling,
deployment, observability or ecosystem; nor to replace vLLM/SGLang where the
consequential state is tokens, KV, or an engine-native encoder cache.

**Substrate neutrality is an intention with partial enforcement, not a realised
property.** `tests/test_core_substrate_neutrality.py` enforces what is enforced;
two live strict xfails record that importing `djinn.core` still pulls in frontend
modules and still triggers process-wide PyTorch factory interception. State it as
partial until those close.

### 0.1 Status of this plan's own hypotheses

The review at
`DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md` §2.2
records **H1 (§2, below) and H3 as unmet** against the thresholds this plan itself
froze, and replaces them prospectively with H-TC1…H-TC4 in its §11. §§2 and 7.1
below are retained as the historical statement of the candidates, **not** as live
claims. Current status: `DJINN_THESIS_EVALUATION_20260817.md`.

Two measurements since, both bearing on this plan's thresholds:

- **Adapter cost is no longer unmeasured** — 41 SLOC (word LM) and 126 (DQN) of
  contract-facing code, ~3× each workload's native transition
  (`DJINN_ADAPTER_COST_RESULTS_V1.md`). H-TC1's "≥50% less than the strongest
  practical alternative" still needs that alternative built.
- **The parking value screen is a boundary-interval criterion**, and it binds on a
  **state-byte-weighted harmonic** population statistic, not on a per-session or
  plain-mean interval: `T_eff = ΣS_i / Σ(S_i/T_i)`, feasible only when
  `T_eff ≥ 2·ΣS_i/(u·B)` (`DJINN_PARKING_VALUE_SCREEN.md` §9, which supersedes §8's
  form). The 9–12 s figure is the **floor at minimum useful parked volume**, not a
  universal threshold: it rises with parked volume. This is the quantitative form of
  §6.2's kill instruction.

## 0.2 Amendment, 2026-08-17 (later) — G4 has been run

`DJINN_G4_RAY_SUBSTITUTION_RESULTS.md` reports the Ray-actor substitution test that
the review's §5.1 named as the abstraction claim's own defeater. Two levels, kept
apart and enforced by `docs/CLAIM_LEDGER.json`:

- **H-TC1's marginal-code threshold failed numerically on both tested workloads.**
  Workload-specific trusted SLOC: `rnn_word_lm` 41 (Djinn) against 26 (Ray),
  `emformer_online_asr` 33 against 12. The hypothesis required Djinn to need at most
  half the alternative's; it needed 1.6× and 2.75× more.
- **H-TC1 overall remains formally `indeterminate`**, because the deciding
  experiment's own frozen preconditions — equal coverage on every load-bearing row,
  and a planted defect per load-bearing row — were not met. That is a limit on what
  G4 may conclude, not a reprieve for the claim.

Consequences for this plan:

1. **The ABI thesis has insufficient positive evidence and receives no further
   thesis-defending experiments.** RNG carriage, parking, copy-on-write, transport
   optimisation and distributed placement **may not be invoked to rescue it**. Each is
   a separate falsifiable question with its own baseline; all five are screened, with
   prospective kill criteria, in
   `experiments/djinn_post_g4_direction_screen_v1.md`.
2. **Four differentials this plan leaned on are reproducible by a competent
   composition at low marginal cost**, and are withdrawn as ABI-level differentials:
   alias-topology fidelity (a single `torch.save` call preserves the partition,
   strides and offsets exactly, including Emformer's varying-storage-count graph);
   complete request identity; producer provenance; and receipts with ack-loss replay
   and duplicate suppression.
3. **Both G4 arms implement authoritative logical-generation fencing; identity
   derivation was not the issue.** Once generation `g+1` is authoritative, both
   arms can reject publication carrying `g`; PID or boot-ID derivation would matter
   only under a Byzantine-worker threat model that G4 did not claim. Djinn's actual
   defect is a wiring and default-safety defect: the registered-transition path has
   no fenced caller anywhere in the tree, `publication_guard` defaults to `None`,
   and publication then falls through to `nullcontext()`. Arm D was representative,
   not misconfigured. The wire server is wired but was not tested end to end;
   cross-restart authority remains unproved. See
   `DJINN_THESIS_EVALUATION_20260817.md` §0e and
   `tests/test_registered_transition_fencing.py`.
4. **Bounded pre-parse decoding survives as a narrower mechanism, not a thesis.**
   `safetensors` already bounds before parsing and is externally audited but refuses
   shared storage by design; `torch.load(weights_only=True)` carries sharing and
   bounds nothing meaningfully. Djinn's residual differential is that intersection,
   one property wide, and it is screened in the same document §A — which recommends
   **against** pursuing it as research.
5. **The implementation is preserved, not deleted.** The continuation contract, the
   registered-transition path and `experiments/g4/`'s harness are retained as a
   research artifact and reference implementation. The harness is the principal asset
   if the negative-result study in §B of the screen goes ahead.
6. **§0's "Djinn Fabric may beat Ray's generic policies at the narrow problem of
   placing computation around explicitly described versioned tensor state" is
   untested and stays untested.** It is a *placement* claim; G4 tested an *ABI* claim
   and nothing about placement. It may not be cited as a survivor of G4.

## 0.3 Amendment, 2026-08-17 (latest) — PyTorch-native semantic control hypothesis

This amendment records the post-G4 architectural discussion without promoting it to
evidence. It does not reverse §0.2: the continuation-ABI abstraction claim remains
unsupported, G4's marginal-code condition remains defeated on both measured
workloads, and the original OSDI vision cannot rescue either result.

Relationship to `experiments/djinn_post_g4_direction_screen_v1.md` §C: that screen
correctly rejected running a **placement** experiment on one A40 and found no
immediately justified experiment among its five listed OSDI mechanisms. This
amendment poses a different prerequisite question — guard-qualified contract
feasibility and node-local compile-policy/admission control — that the screen did not
evaluate. It supersedes no measurement or kill criterion in the screen. A positive
single-A40 result still cannot answer §C's placement question.

### 0.3.1 Implementation decision: fresh path, not fresh repository

Do **not** rewrite Djinn from nothing and do **not** extend the old LazyTensor/SRG
path into the new claim. Build a new, isolated semantic-resource path inside this
repository. Reuse only components whose contracts remain applicable:

- claim/document gates, sealed-artifact discipline, workload drivers, six-axis
  correctness oracles, planted-defect practice, and measurement infrastructure;
- content/producer/request identity lessons, provenance, receipts, epochs/leases,
  and selected worker/control-plane utilities after independent contract review;
- boundary observation and storage/alias census machinery as retrospective evidence;
- the standalone runtime as a reference/control where it remains a matched arm.

The new path must not depend for correctness on:

- `LazyTensor` as universal capture, the old SRG, or the old meta-simulator as an
  exact resource authority;
- the old cost estimator or broad semantic scheduler;
- per-operation RPC, the VMU's unproven control of ordinary PyTorch activations, or
  the continuation ABI as the headline abstraction; or
- any historical OSDI performance number.

The intended source layout is a separate package such as
`djinn/semantic_runtime/{identity,evidence,contract,pytorch_capture,calibration,
admission,compile_policy,enforcement,ray_adapter}.py`. Existing components enter
that package only through explicit adapters and tests. This is a strangler path:
fresh mechanism, current repository, selective reuse.

### 0.3.2 Refined falsifiable hypothesis

The generic proposition "a compiler can estimate memory for a scheduler" is prior
art and is **not** a Djinn contribution. The prospective hypothesis is narrower:

> For a prospectively selected population of trusted, `torch.compile`-compatible
> PyTorch services with materially guard-dependent resource envelopes—including
> stateful or multi-phase services only where independently justified—
> guard- and compiler-artifact-keyed resource envelopes, calibrated against runtime
> allocation and bound to explicit persistent-state identity, allow a node-local
> controller to select PyTorch execution policies and admit co-resident work with
> better SLO-qualified goodput and no more unsafe oversubscription than the strongest
> manually bucketed Ray composition; unsupported or invalidated executions fall back
> conservatively.

A second, separable hypothesis is:

> A cross-tenant controller that chooses PyTorch activation-memory/recomputation
> budgets using global pressure and SLOs achieves a better aggregate
> memory--latency--throughput frontier than default or independently fixed budgets.

These are hypotheses, not current capabilities or results. The first must not be
claimed unless the resource contract's validity domain includes at least program,
parameter/buffer content or authoritative version, Dynamo/export guards, compiled
artifact, compiler configuration, memory-policy variant, allocator configuration,
hardware/runtime identity, calibration provenance, and unexplained-allocation
margin.

### 0.3.3 Proposed differentiator

The possible novelty is the **combination**, not any component alone:

1. PyTorch-guard-qualified, versioned resource contracts tied to the exact compiled
   artifact and invalidated with it;
2. cross-tenant selection among compiler-generated memory/compute policies rather
   than only placement of a fixed execution plan;
3. a guarded bridge from graph-local liveness and functional mutation signatures to
   explicit boundary-persistent state ownership;
4. evidence-carrying admission decisions with reason codes, uncertainty, and a safe
   `Unknown` fallback; and
5. a node-local PyTorch admission/control service integrated **with** Ray rather than
   another cluster manager.

No surveyed system was found to establish this complete combination. That is not a
novelty proof: adjacent systems implement substantial subsets and are mandatory
threats and baselines. In particular, Salus covers consolidated execution plus
persistent/ephemeral memory; compiler-guided GPU sharing covers compiler-generated
resource probes and safe scheduling; Quilt covers compiler liveness, peak-memory
analysis and multi-tenant inference scheduling; Clockwork covers predictable
centralized SLO admission and model caching; Gandiva covers framework introspection,
time-slicing and migration; Rubick jointly chooses training execution plans and
cluster resources; and G10 uses compiler-characterized tensor behavior for proactive
migration. PyTorch itself supplies guards, compile variants, caches, and activation
memory budgets. Ray plus manual/automatic profiling remains the practical defeater.
Specialized LLM state remains owned by vLLM/SGLang/NVIDIA Dynamo.

### 0.3.4 Architectural constraints

- A compiled graph boundary is not an application/session/quiescence boundary.
  Application persistence remains explicit until prospective observation proves a
  safe inference for a declared class.
- A scalar peak is initially acceptable as a conservative prototype, but the final
  contract must account for temporal overlap, reserved versus allocated memory,
  fragmentation, CUDA graphs/workspaces, streams, opaque custom/native allocations,
  and non-PyTorch consumers such as NCCL.
- "PyTorch knows" does not imply a stable public interface. Every field records
  whether it came from a stable public API, provisional API, version-pinned private
  instrumentation, explicit declaration, or empirical observation.
- Admission prediction is not enforcement. Fractional Ray GPU resources do not
  isolate VRAM. The initial system either uses trusted workloads through a
  node-local serialization/multiplexing authority or states that it supplies advice,
  not a hard resource guarantee. Untrusted co-process isolation is out of scope.
- Improving admitted concurrency is insufficient if compute, bandwidth, copy-engine,
  or communication interference reduces SLO-qualified goodput.
- Compiler/export functionalization does not by itself preserve a map back to the
  original Python/storage alias topology; that mapping must be checked explicitly.

### 0.3.5 First vertical slice and gates

Before Fabric, migration, or multi-GPU work, implement only:

1. a versioned `ResourceContract`/identity schema;
2. an observation-only PyTorch evidence collector, using public interfaces wherever
   possible, for a declared full-graph/exportable subset;
3. runtime calibration keyed by guards, compiler artifact, allocator policy, and
   hardware/runtime identity;
4. conservative invalidation and `Unknown` fallback on guard failure, graph break,
   opaque allocation, or identity mismatch;
5. two or more execution variants, including default/fixed activation-memory
   budgets where supported; and
6. single-A40 node-local admission evaluated on held-out shapes/variants before any
   cluster claim.

Mandatory baselines are reactive eager/OOM handling, static worst-case admission, a
state-blind high-water mark, PyTorch default and manually fixed memory budgets,
Ray with strong manual and automatically profiled shape buckets, the closest
Salus/compiler-guided/Quilt-inspired policy, and an oracle. Primary endpoints are
crash-inclusive SLO-qualified goodput, OOM/oversubscription failures, p95/p99 latency,
peak allocated/reserved/device-total HBM, unexplained bytes, contract coverage, and
prediction error on held-out variants.

Provisional kill conditions, to be numerically frozen before implementation, include:

- strong manual/automatic Ray buckets or a one-threshold controller are within the
  frozen practical-equivalence band;
- any consequential unsafe underprediction survives the safety margin;
- opaque or unexplained allocations make useful coverage too low;
- the mechanism requires extensive unstable compiler patches without a credible
  upstream/stability path;
- adaptive memory-policy selection gives no SLO-goodput advantage over fixed policy;
- a few explicit annotations capture the benefit at lower complexity;
- useful workloads collapse into an engine-native KV/token domain; or
- enforcement/multiplexing complexity is not repaid by the measured benefit.

The A40 can test contract feasibility, calibration, invalidation, adaptive policy,
and node-local admission. It cannot establish placement, migration, topology, or
multi-host value. Those claims remain gated on real multi-GPU/multi-host resources
and measurable headroom over Ray locality baselines.

## 0.4 Amendment, 2026-08-17 — disaggregation direction is retained

Section 0.3 changes the candidate mechanism, not the project destination. Djinn began
as GPU disaggregation: remote execution of PyTorch applications on shared GPUs, with
stateful applications as candidates expected to benefit from time, space, model-data,
and persistent-state sharing. The census has now screened against that population as
a broad thesis premise; the GPU-disaggregation direction remains active only through
the independently gated propositions below.

The scientific correction is to decompose the old narrative into independently
falsifiable propositions:

1. **Interface value:** a consequential application population needs remote
   PyTorch/model/tensor behavior below model-specific serving APIs.
2. **Semantic differential:** PyTorch-derived evidence enables a decision that
   explicit annotations, profiling, Ray, and specialized engines cannot obtain as
   safely or economically.
3. **Node-local value:** the decision improves crash-inclusive SLO-qualified goodput
   or safety on shared GPUs after all compilation and enforcement costs.
4. **Disaggregation value:** locality and state movement improve end-to-end operation
   on real remote/multi-GPU resources after network, queueing, double-buffering,
   failure, and cleanup costs.

Successively passing these propositions yields the broader disaggregation system.
Failure at one level narrows the next claim; the broad vision cannot be cited as
evidence that a failed level works.

Implementation entanglement is not itself disqualifying. A research prototype may
contain rough APIs, version pins, duplication, or specialized instrumentation. It is
disqualifying when the named mechanism is absent from the measured path, does not
control the outcome, violates its invariant, or wins only against an avoidably weak
baseline. Every paper result therefore requires this causal chain:

```text
named mechanism
    -> invoked by the measured execution
    -> changes the intended decision
    -> preserves the declared invariant
    -> causes the measured effect
    -> survives the strongest practical baseline and ablation
```

The long-term framing may remain ambitious and OS-like. The implementation and
evaluation must be explicit about the supported subset, fallback, trusted boundary,
and which mechanisms are actually live.

## 0.5 Amendment, 2026-08-18 — Phase 1 census reconciled

The prospectively frozen census in `experiments/djinn_phase1_census_v1.md` completed
after §§0.3–0.4 were written. Its sealed result is **insufficient population** for
the continuation/lifecycle thesis: K2, K3, K4's missing-joint-distribution
alternative, and K7 fired. K5 did not fire—the lifecycle need is real in a
minority—but competent incumbents already met it in the sampled population. K6 and
K8 remain indeterminate. The result is authoritative at that protocol's scope.

This does **not** constitute a test of guard-qualified semantic resource control:
the census did not measure guard/artifact identity, resource-envelope prediction,
compile-policy selection, co-resident admission, or SLO-qualified goodput. It does,
however, change the burden of proof. The new mechanism may not inherit “stateful ML
applications are broadly underserved” as a premise, and persistent-state machinery
may not be included merely because it already exists.

Before scheduler implementation, the new direction therefore has two independent
prerequisites:

1. identify a positive population whose problem is **variant-qualified PyTorch
   resource control**, selected independently of Djinn compatibility; and
2. show with minimal probes that PyTorch exposes a usable guard/artifact/resource
   identity and that this evidence enables a decision unavailable to strong
   profiling, explicit-annotation, and Ray/PyTorch baselines.

If either prerequisite fails, stop or narrow the semantic-resource direction. Do
not reopen the continuation thesis, bounded decoding, parking, or a negative study
as a fallback. If both pass, prospectively freeze the node-local experiment in
§0.3.5. Multi-GPU disaggregation remains downstream of a node-local causal win.

## 1. Purpose and north star

This memo records the design direction and scientific decision process developed
after reviewing the original OSDI Tensor Process proposal, the current ASPLOS
runtime, the NSDI ownership/migration work, the classifier mini-audit, the state
census plan, and measured weight-streaming behavior.

It is a design hypothesis, not a frozen implementation specification or a statement
that every mechanism below is implemented or justified. The team must review the
paper-specific theses, and measurements must be allowed to narrow, redirect, or
reject the ultimate design.

> Djinn preserves tensor-level PyTorch semantics across a remote execution boundary
> and uses evidence about identity, ownership, lifetime, mutability, and locality to
> avoid unnecessary movement across CPU, GPU, storage, and network boundaries.

Djinn is not primarily:

- a remote CUDA API;
- a replacement for vLLM or SGLang token-serving engines;
- a claim that weight streaming matches resident execution;
- a claim that all Python/PyTorch state can be inferred automatically;
- a three-arena allocator whose names alone create a systems contribution.

## 2. Independent scientific hypotheses

### H1: Tensor-level transparency is useful

There is a consequential class of stateful, interactive ML programs for which a
CPU-only PyTorch client preserving model- and tensor-level operations is materially
more useful than a completion/prediction API or ordinary application RPC.

Candidate classes include activation capture and patching, notebooks and debugging,
agent loops with long tool waits, streaming ASR and multimodal pipelines, temporal
and recurrent models, iterative scientific ML, online adaptation, and RL.

H1 fails or narrows if strong serving APIs express the selected applications with
little model-specific work and substantially better efficiency.

Before inspecting pilot outcomes, freeze an H1 decision rule. The provisional
candidate is:

- at least three successfully reproduced applications across at least two workload
  classes require tensor-level behavior that a strong completion/prediction API
  cannot express without a server-side or model-specific extension;
- Djinn completes the native task with at most one engineer-day of integration per
  application and reduces median workload-specific remote-execution/adapter code by
  at least 50% relative to the strongest practical alternative;
- at least 75% of reproduced applications complete their declared execution
  contract through Djinn; and
- the supported applications meet a prospectively declared class-specific latency
  or throughput SLO, rather than receiving a usability pass from correctness alone.

These are provisional thresholds to be approved or replaced before the pilot. Code
volume is supporting evidence, not a substitute for task completion or engineering
time.

### H2a: Explicit and known-structure contracts cover useful state

For a useful supported program class, explicit declarations and reviewed
known-structure adapters identify enough consequential storage identity, aliasing,
mutation, lifetime, ownership, and escape information to manage state safely and
improve placement or movement decisions.

H2a permits an `Unknown` outcome and workload-specific adapters, but their annotation
and engineering burden is part of the result. It fails if the contract cannot cover
the state required for correct future execution, or if obtaining that coverage costs
roughly as much as writing and maintaining a conventional application-specific RPC or
checkpoint path.

### H2b: Automatic lifecycle evidence adds sound, material coverage

For a useful supported program class, dispatch capture, exported graphs, and runtime
boundary observation add sound lifecycle evidence beyond H2a with acceptably little
workload-specific annotation.

H2b fails as a general claim if consequential state normally remains `Unknown`
without workload-specific lifecycle labels, if graph breaks or opaque effects erase
most coverage, or if the added evidence does not change a safe management decision.
An H2b failure narrows or stops automatic Tensor Process claims; it does not invalidate
the explicit-state runtime or Fabric supported by H2a.

### H3: Semantic evidence changes system economics

Lifecycle and locality evidence causes different placement or movement decisions
that improve an end-to-end metric over strong nonsemantic and specialized
baselines: SLO goodput, useful session density, tail latency, GPU-hours, or bytes
moved.

H3 fails if model locality plus explicit state management captures essentially all
benefit, or if sessions lack the pressure, idle duration, transfer feasibility, or
reuse needed to produce an advantage.

Before running the movement comparison, select one primary H3 outcome and freeze
its decision threshold. A provisional minimum is:

- the lower 95% confidence bound is greater than no improvement and the point
  estimate is at least `1.25x` for SLO goodput, or at least a 25% reduction in
  prospectively selected bytes moved or GPU-hours;
- p95 and p99 latency remain within the frozen SLO and no more than 20% worse on a
  protected secondary latency metric;
- the result holds across at least two independent workload lineages in the scoped
  class, not only one constructed example; and
- there are zero silent ownership, state, output, or cleanup divergences.

Where `docs/STATE_CENSUS_RESEARCH_PLAN.md` imposes stronger Gate 1B, Gate 2, or
deployment thresholds, those stronger thresholds control. The provisional H3 rule
must not be used to weaken the preregistered census protocol.

The explicit-state Djinn runtime and Fabric are justified if scoped versions of H1,
H2a, and H3 survive. Extending them into a generally automatic Tensor Process also
requires H2b to survive and to provide incremental value over H2a.

## 3. Evidence vector first, segments second

Text/Data/Stack is a useful explanation, but should not be the primary type system.
Real storage has independent properties:

- stable identity and aliases/views;
- immutable versus mutable;
- global, model, tenant, or session sharing scope;
- persistent versus graph-local lifetime;
- owner and ownership epoch;
- clean versus dirty extent;
- recomputable versus irreplaceable;
- expected next use and confidence;
- legal placement and device affinity;
- evidence strength and coverage limitations.

A future descriptor should conceptually resemble:

```text
TensorStateDescriptor
    storage_identity
    alias_group
    size_bytes
    share_scope
    owner_id
    owner_epoch
    mutability
    dirty_extent
    boundary_lifetime
    graph_last_use
    recomputation_contract
    next_use_estimate
    legal_placements
    evidence
    reason_codes
```

Text/Data/Stack are derived policies:

- **Text-like:** immutable, shareable at a validated scope, content-authoritative
  identity, and stable enough to cache or replicate.
- **Data-like:** boundary-live and owned state whose value must survive, whether
  mutable or immutable.
- **Stack-like:** graph-local storage with complete consumer information, no escape,
  no unsafe alias, and event-safe last use.
- **Unknown:** insufficient evidence; retain conservatively through an ordinary
  supported allocation path.

Counterexamples to a rigid three-way type include immutable session-private
embeddings, mutable shared adapters, recomputable KV state, escaped short-lived
outputs, mutable model buffers, and opaque native workspaces.

## 4. What program visibility can and cannot prove

Djinn should combine four evidence sources.

### 4.1 ATen dispatch capture

ATen capture supplies producer/consumer edges, operations, shapes, dtypes, and the
captured graph prefix up to materialization. With complete capture it can help prove
last use for graph-internal values.

It does not observe ordinary Python effects such as assigning a tensor to an object
field or appending it to a list. Operation names must never be translated directly
into persistence.

### 4.2 Source/bytecode and exported graphs

`torch.export`/Dynamo can provide a guarded normalized ATen graph, lifted parameters
and buffers, mutation signatures, outputs, and functionalization for a supported
subset. This is the preferred source for prospective Stack proofs and bounded
memory planning.

Graph breaks, unsupported custom/native operations, unobservable side effects, or
guard changes invalidate the proof and yield Unknown or a fallback path.

### 4.3 Runtime boundary observation

The existing census collector observes storage identity, aliases/views, content
changes, and root reachability at declared boundaries. A value that survives and is
later consumed supplies retrospective Data-like evidence. This can guide later
executions of the same guarded structure, but cannot optimize the first transition
retroactively.

### 4.4 Explicit and known-structure contracts

The following remain authoritative:

- model parameter registration and content identity;
- explicit `djinn.persist(...)` state;
- known KV and encoder-state adapters;
- explicit session boundaries, ownership, and epochs.

Automatic analysis augments these contracts; it does not make them obsolete.

### 4.5 Safety rule

Unknown never defaults to Stack or shareable Text. A speculative prediction may
change prefetch order or generate a recommendation, but must not become a
correctness-critical drop/share action without sufficient evidence and replay
validation.

## 5. Ultimate architecture

### 5.1 Evidence-producing program layer

The client/runtime produces storage-level descriptors using dispatch capture,
exported graphs, boundary observation, and explicit contracts. Classification
receipts state why a decision was made and which guard/program version it depends
on.

### 5.2 Semantic state ledger

The distributed system records:

- which workers hold each content-addressed Text image;
- which session owns each Data object;
- its ownership epoch and state (`resident`, `parked`, `moving`, `failed`);
- current execution borrows and leases;
- HBM, pinned-host, storage, and network reservations;
- evidence provenance for lifecycle-derived actions.

This ledger bridges the ASPLOS runtime and NSDI Fabric.

### 5.3 Correctness-first worker runtime

Each worker provides:

- content-addressed, conflict-refusing Text caching;
- private epoch-owned Data storage;
- execution-local temporary allocation through PyTorch or a proven compiled arena;
- lazy output references;
- bounded admission and explicit fallback;
- event-safe transfers and reuse;
- complete process, port, GPU, state, and lease cleanup.

The VMU Stack must not be described as controlling model activations until execution
actually routes those allocations through it. Ordinary PyTorch allocation is a
legitimate fallback.

### 5.4 Reuse- and SLO-first Fabric

The hierarchy below is a conservative default, not an unconditional preference for
resident Text. Queueing, topology, hot private state, cache externalities, and the
requested SLO may reverse an individual decision.

Preferred movement hierarchy:

1. reuse resident Text;
2. route a session to a worker holding its Text;
3. park cold Data under actual HBM pressure;
4. move Data toward reusable Text when cheaper;
5. replicate hot Text when future reuse repays the load;
6. partition execution and move smaller activations when topology permits;
7. batch work around stable weights to amortize unavoidable loads;
8. stream weights only as a capacity fallback;
9. reject or wait when no bounded plan can meet the SLO.

### 5.5 Movement planner

The planner compares legal alternatives rather than fixed segment ratios:

```text
A. Execute where Text is resident; move or restore Data.
B. Execute where Data is resident; load or replicate Text.
C. Execute across stable model stages; transfer activations.
D. Recompute Data from a validated checkpoint/source.
E. Stream the nonresident Text fraction.
F. Wait for a better-locality worker.
G. Reject because no plan satisfies capacity, correctness, or SLO constraints.
```

Each candidate accounts for queue delay, source drain/freeze, serialization and
transfer, target admission, compute, result movement, eviction externality, future
cache value, and failure risk.

Start with a conservative hierarchical policy. Introduce a more complex online
optimizer only if trace replay shows material headroom.

### 5.6 Authentication, isolation, and trust

Correct ownership epochs do not authenticate a tenant. Logical session IDs, worker
addresses, and unforgeable state transitions solve different problems and must not
be conflated.

An ultimate multi-tenant system requires independently reviewed contracts for:

- authenticated client, session, worker, and coordinator identities;
- capability-scoped authorization for Text, Data, and output references;
- tenant isolation for mutable state, temporary memory, caches, logs, and metrics;
- integrity and confidentiality in transit and, where required, at rest;
- safe content-addressed sharing that cannot expose another tenant's model or
  mutable buffer;
- replay protection, key rotation, revocation, and version negotiation;
- audit records that do not leak tensor contents or sensitive access patterns.

Until those exist, experiments may prove logical ownership and fencing only. They
must not claim adversarial multi-tenant security.

## 6. Physical regime boundaries

### 6.1 Weight streaming

For streamed bytes `W_s`, effective bandwidth `B`, and resident compute time `C`:

```text
T_streamed >= max(C, W_s / B)
```

Dense autoregressive decoding revisits essentially all weights per token. At small
batch size, streaming a large nonresident fraction is a bandwidth-limited capacity
mode, not a resident-performance substitute.

Historical capacity rebase examples (2026-08-02; original units retained):

- OPT-30B capped: `44.8 GB / 10.2 GB/s ~= 4.39 s`; measured decode about
  `4.41 s/token`.
- OPT-66B capacity point: `82.4 GB / 18.4 GB/s ~= 4.48 s`; measured decode about
  `4.47 s/token`.

**2026-09-06 evidence correction:** the earlier interpretation said these points
"support execution beyond HBM and competitiveness with offload systems." They
are historical leads, not validation of today's public service or current
competitiveness. Numerical agreement with `W_s / B` is not an independent test
when `B` was derived from the same bytes and latency. An independent prediction
needs separately measured bandwidth, aligned work/intervals, actual transfer
counts, and reconciled GB/GiB units. Batching may improve aggregate throughput
while request latency remains high; identify the objective rather than comparing
different endpoints.

Current evidence and remaining comparisons are recorded in the master plan's
section 6 and [ring-layout record](OSDI_Evaluation/capacity_rebase/RING_LAYOUT_RESULTS_20260906.md).
The latter establishes a bounded within-Djinn optimization, not a new FlexGen
ratio, a resident-fraction phase diagram, or retroactive validation of the old
capacity artifacts. Historical measurements and negative records remain intact.

Provenance: these values come from the 2026-08-02 capacity rebase recorded at
`integration/pillar2-wire:OSDI_Evaluation/capacity_rebase/RESULTS_SUMMARY.md`:
OPT-30B FP16 on an A100-40GB and OPT-66B FP16 on an A40-48GB. The current
cross-paper status that retained these results and retired the earlier L4/fixed
23-GB/s claims is `DIRECTION_MEMO.md`, capacity-rebase item. Before publication,
copy the immutable raw artifact paths, exact commit, software environment, trial
counts, and uncertainty into this memo or the paper evidence ledger. These two
points are measured examples, not a general bandwidth model.

### 6.2 Data parking and migration

Parking helps only when HBM pressure makes released capacity useful, idle time is
long enough, restore tails meet the SLO, queues remain stable, resumption is
predictable/tolerant, and base/version/dirty-state contracts are correct.

Persistent-state existence alone does not imply disaggregation value.

### 6.3 Move-state versus move-weights

Moving the smaller object is an intuition, not a policy. Effective cost includes
queueing, end-to-end paths, caches, drain, future Text reuse, and destination
capacity. A one-time Text replication can repay itself across many sessions; moving
Data benefits one owner.

### 6.4 Pipeline partitioning

Stable stage ownership can replace repeated weight movement with activation
movement. Batch, sequence length, number of boundaries, synchronization, and
network topology determine whether this wins.

## 7. Historical pre-override ASPLOS scope

This section records the plan before the 2026-08-18 ASPLOS-first decision. It remains
useful as a source of mechanisms, non-claims, and candidate experiments, but it is not
an execution order or submission gate. `ASPLOS_PAPER_SKELETON.md` and the near-term
priority at the top of this file are authoritative. In particular, resident-fraction,
weight-streaming, lifecycle-Inspector, and NSDI work below are not automatically on
the ASPLOS critical path.

### 7.1 Proposed thesis, pending paper-team freeze

> A GPU-free client can preserve a declared, consequential subset of PyTorch
> model- and tensor-level behavior, including explicit persistent state, through a
> remote runtime below model-specific serving APIs.

"Preserve" is scoped to the published compatibility matrix and its exact failure
semantics. It does not mean arbitrary PyTorch, arbitrary Python effects, unsupported
model classes, training, custom native code, or every `from_pretrained` option.

### 7.2 Load-bearing contributions

- CPU-only PyTorch client with no local CUDA runtime/driver requirement.
- Remote execution and output equivalence on real supported models.
- Tensor-level capabilities such as activation capture/patching and custom stages.
- Runtime-scoped model identity: revision-bearing fingerprints, verified content
  digests, conflict-refusing registration, and shared Text reuse within the validated
  runtime scope.
- Explicit/known persistent-state ownership, parking, restoration, and cleanup.
- Lazy/selective output materialization.
- Fail-closed errors rather than silent state loss or substitution.

The runtime identity above is not Fabric's canonical content-derived model manifest.
Fabric manifest registration is a separate cluster contract covering canonical bytes,
metadata, and resource accounting; it remains unsupported on the production adapter.
A runtime fingerprint must never be relabeled as that manifest. Until the Fabric
contract is implemented, NSDI may use only a narrowly verified pinned-revision/full-
digest binding and must report the broader capability as unsupported.

### 7.3 Secondary mechanisms

- Weight streaming as a bandwidth-limited capacity fallback.
- Observation-only lifecycle inspector.
- Conservative Stack proofs for fully captured graphs.
- Recommendations for explicit persistence candidates.

### 7.4 ASPLOS non-claims

- No arbitrary automatic Python/PyTorch state inference.
- No claim that current Stack controls ordinary PyTorch activations.
- No claim that current MetaSimulator gives an exact peak plan.
- No claim that streamed execution matches resident execution.
- No claim of vLLM/SGLang token-throughput superiority.
- No claim that segment names alone cause the measured benefit.

### 7.5 Required evaluation

1. Local PyTorch equivalence and resource cleanup.
2. CPU-only client packaging and isolation.
3. Several tensor-level applications, not one activation-patching example.
4. Application-change/adapter-code comparison with the best practical alternative.
5. Explicit-state correctness and parking under failures.
6. Resident-fraction versus latency/throughput phase diagram.
7. Strong offload baselines for capacity.
8. Causal ablation of mechanisms that actually control the measured execution,
   including validated Text reuse, explicit/known Data handling, phase-directed
   parking, and lazy outputs. Report current Stack and automatic lifecycle paths as
   inactive, observation-only, or future work unless they are independently proven to
   control allocation or scheduling; do not manufacture an ablation for a mechanism
   that is not on the execution path.

Automatic lifecycle must not become a critical dependency for the current ASPLOS
submission.

## 8. Historical NSDI scope — post-ASPLOS only

### 8.1 Proposed thesis, pending paper-team freeze

> Stateful tensor sessions can move safely between GPU workers, with execution
> scheduled toward immutable model locality and mutable state moved only under a
> fenced ownership protocol.

### 8.2 Foundational N1 correctness contract

The same-host two-GPU job must prove:

- exact worker-ID/address binding;
- execution/output equivalence on both workers;
- explicit-state movement A to B;
- atomic ownership commit;
- stale-source rejection after the epoch fence;
- target-failure abort and source unfreeze;
- retry/ack-loss idempotence;
- no awaited runtime RPC while holding the Fabric reference lock;
- clean process, port, GPU, and state cleanup.

This is necessary infrastructure, not by itself the whole NSDI contribution.

### 8.3 Distributed contribution

After N1, compare move-Data-to-Text, load/replicate-Text-near-Data, cold or
least-loaded placement, waiting for locality, streaming, recomputation, and an
oracle. Evaluate realistic arrivals, idle/resume intervals, state/model sizes,
reuse, contention, host pressure, and failures.

### 8.4 Correctness boundary

Djinn may claim exactly-once ownership and fenced tensor-state execution within its
protocol. It must not claim exactly-once external effects such as tool calls,
database writes, or arbitrary native state without an effect log or transaction
protocol.

### 8.5 Required result

NSDI needs an end-to-end gain attributable to locality/ownership: improved SLO
goodput, reduced bytes, reduced cold-start/resume tail, fewer Text replicas, higher
useful session density, or lower GPU-hours. Correct migration without placement
advantage requires a narrower story.

## 9. Lifecycle census and Inspector

### 9.1 Near-term artifact

Build an observation-only Tensor Process Inspector reporting:

- unique storage rather than tensor-object bytes;
- aliases/views and escape roots;
- parameters and buffers separately;
- mutation and dirty extent across boundaries;
- graph-local last use where proven;
- explicit and known state;
- Text-like/Data-like/Stack-like/Unknown with evidence;
- prediction versus differential-replay discrepancies.

It does not change allocation by default.

### 9.2 Pilot questions

- How much naturally persistent non-KV state exists?
- Is it large and idle enough to matter under HBM pressure?
- What fraction changes between boundaries?
- Can it be identified without workload-specific lifecycle labels?
- How many annotations are otherwise required?
- Do developers omit or misidentify it?
- Does discovery improve correctness or only convenience?

### 9.3 Go/no-go logic

- Rare state: retain transparent runtime; narrow state claims.
- State without pressure/idle time: pursue checkpoint/debug/local tooling.
- One winning class: specialize around that class.
- Multiple classes and high coverage: consider conservative automation.
- Unknown dominates consequential bytes: retain explicit placement and Inspector;
  stop the general automatic claim.

The Gate 0B, 1A, 1B, and 2 criteria in `docs/STATE_CENSUS_RESEARCH_PLAN.md`
remain the controlling protocol.

## 10. Decisive falsification experiments

### E1: Workload need

For each pilot application compare local PyTorch, Djinn, and the best practical
serving/RPC alternative. Record code changes, adapter code, unsupported operations,
equivalence, and performance.

Falsifier: nearly all useful workloads fit existing APIs with little work and better
efficiency.

### E2: Lifecycle coverage and soundness

Measure by unique bytes and consequential transitions: graph-local,
boundary-live, explicit, known-adapter, Unknown, unsafe drop/share/retain, graph
breaks, and opaque allocations.

Falsifier: consequential non-KV state remains Unknown without workload-specific
roots, or any unsafe automatic drop/share survives the firewall.

### E3: Movement phase diagram

Sweep weight size, Data size, dirty fraction, resident fraction, bandwidth, queue
delay, batch size, and idle duration. Compare all legal movement alternatives.

Falsifier: Text-local routing plus explicit state offload captures nearly all gain.

### E4: Strong baselines and oracle gap

Include resident PyTorch, explicit RPC/state management, relevant vLLM/SGLang,
FlexGen/ZeRO-Inference for capacity, reactive/LRU paging, locality scheduling, and
an oracle.

Falsifier: transparency overhead exceeds its engineering/execution value, or the
oracle shows negligible headroom over a simple baseline.

### E5: Long-horizon operation

Run repeated migration, cache churn, prediction errors, admission pressure,
failures, and cleanup for hours rather than a few turns.

Falsifier: short-run gains disappear under transfers, unstable queues, leaks, or
cache churn.

### E6: Causal semantic ablation

Compare identity only, explicit state only, lifecycle only, locality only, phase
hints only, and complete semantic policy.

Falsifier: semantics changes no outcome beyond ordinary caching plus explicit state.

## 11. Historical execution order — superseded 2026-08-18

Do not execute this numbered list as the current plan. It is retained to preserve the
origin of later hypotheses. The near-term priority at the top of this file and the
active workflow in `DJINN_GPU_DISAGGREGATION_RESEARCH_NEXT_SESSION_20260817.md`
supersede it.

### Preserve current papers

1. Keep ASPLOS narrow and finish its existing evidence.
2. Preserve the completed same-host N1 evidence, promote its reviewed shared-runtime
   repair through the north-star gate, and advance to the two-physical-host correctness
   rung.
3. Keep speculative automatic lifecycle off both critical paths.

### Gather architecture-changing evidence

4. Complete the 8--10 application pilot through Gate 0B.
5. Run a same-model resident-fraction phase diagram, including fully resident
   smaller models and artificially capped configurations.
6. Build and trace-drive the NSDI planner over explicit and known-structure state:
   move-Data, replicate-Text, wait, stream, and validated recomputation. This work is
   part of the NSDI core and does not wait for automatic-lifecycle Census Gate 1B.
7. Quantify annotation burden and below-serving-API application value.

### Conditional expansion

8. Add guarded export analysis to the observation-only Inspector.
9. Automate only decisions surviving differential replay and showing application
   value.
10. Add compiled Stack/sound admission only for a declared graph subset.
11. Extend the explicit-state planner with automatically observed or inferred
    lifecycle evidence only after Gate 1B shows paired state, pressure, idle-time,
    migration feasibility, and sufficient H2b coverage. A Gate 1B failure forbids that
    automatic extension but does not invalidate the explicit-state planner.

## 12. Claim and artifact discipline

Every claim identifies:

- supported application/program class;
- whether evidence was explicit, structurally known, observed, or inferred;
- Unknown and unsupported denominators;
- physical transfer path and measured bandwidth;
- latency, throughput, capacity, or cost objective;
- strongest relevant baseline;
- duration and failure model;
- whether the named mechanism actually controlled the outcome.

Do not promote:

- retrospective classification into prospective correctness;
- capacity into resident-performance parity;
- a synthetic example into prevalence;
- a correctness test into a performance contribution;
- a short run into long-horizon stability;
- model caching into general lifecycle management;
- tensor ownership into exactly-once external effects.

## 13. Historical working decision summary

The working design intuition that survives critical examination is:

> Keep immutable reusable state near compute; move private persistent state only
> when pressure, idle duration, bandwidth, and SLOs justify it; construct temporary
> state locally; transfer only demanded outputs; retain uncertainty.

Current evidence does not establish that a general automatic Tensor Process is
required. It does justify:

- a transparent GPU-free PyTorch runtime for ASPLOS;
- a fenced ownership and locality Fabric for NSDI;
- an evidence-carrying lifecycle Inspector to determine the ultimate system.

The census and movement experiments must choose the ultimate architecture. They
must not merely validate one chosen in advance.

## 14. Related repository documents

When this memo is copied into `/home/jhong/Djinn_nsdi`, consult:

- `DIRECTION_MEMO.md`
- `ASPLOS_HERO_RESULTS.md`
- `ASPLOS_TABLE1_POSITIONING.md`
- `NSDI_INTEGRATION_SESSION_PROMPT.md`
- `NSDI_NEXT_SESSION.md`
- `docs/STATE_CENSUS_RESEARCH_PLAN.md`
- `state_census/audit/DECISION_MEMO.md`
