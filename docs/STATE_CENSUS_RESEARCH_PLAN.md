# Djinn State Census Research Plan

## Document Status

- Status: Proposed research protocol
- Protocol version: 0.4
- Freeze state: Draft; freeze only after the pilot instrumentation gate
- Scope: Workload discovery and thesis validation before a tensor-capsule runtime
- Primary decision: Determine whether lifecycle-aware tensor checkpoints solve a
  consequential problem within a frozen, mechanically enumerated workload frame
- Current authorization: F0, F1, Gate 0A, and the 8-10 application pilot only.
  Corpus expansion, confirmation sampling, temporal replay, and prototype work
  require a documented pilot decision under Gate 0B.
- Expected full-protocol duration: 18-20 wall-clock weeks with three coordinated engineering
  workstreams; 22-28 weeks with one researcher. Parallel work does not shorten
  protocol freezes, confirmation sampling, or decision review.
- Current hardware: Two NVIDIA A100-PCIE-40GB GPUs (40,960 MiB each) with
  PyTorch 2.9.0+cu128. This host is sufficient for Gate 0A fixtures and bounded
  pilot cases whose declared peak footprints fit one 40 GB device. Capacity-limited
  pilot attempts receive a structured infrastructure-capacity result; they are not
  silently reclassified as unsupported applications.
- Later hardware: The current host is not presumed to be the final reference
  deployment. Larger-workload inclusion, portability, topology, and economic
  claims require the separately frozen reference/stress hardware and measured
  memory hierarchy after the pilot authorizes expansion.

## 1. Purpose

Djinn currently assumes that intermittent PyTorch applications retain substantial
GPU state that can be divided into:

- **Text:** immutable program state and weights that can be shared.
- **Data:** mutable state that must survive an invocation boundary.
- **Stack:** temporary state that can be discarded at a safe boundary.

The project does not yet have sufficient workload evidence for this assumption.
The primary census will determine whether the assumed state structure occurs in
real or realistic applications and whether it can be represented by a declared
execution contract. A separate paired temporal study will determine whether the
same workloads create GPU-memory pressure and whether moving only required state
can improve resource efficiency without unacceptable latency.

This is a falsification study. A negative result is useful: it prevents a costly
runtime rebuild around an uncommon workload.

## 2. Decision To Be Made

The work has four serial decision points. A pre-freeze pilot first decides whether
the collector and study are executable. The state census then chooses exactly one
next direction:

1. **Proceed:** Collect paired temporal/deployment evidence for the supported
   workload classes.
2. **Narrow:** Target one application class with strong evidence, such as
   streaming inference or interactive model debugging.
3. **Pivot:** Retain useful Djinn components but abandon semantic checkpointing
   as the core thesis.
4. **Stop:** The measured state structure or execution contract does not justify
   further investment.

Only a same-workload temporal/deployment study and subsequent prototype evaluation
may authorize a distributed capsule runtime. Marginal timing distributions from
one population must not be spliced with state distributions from another to pass
a feasibility gate: doing so destroys the state/idle-time and state/concurrency
correlations that determine migration feasibility. A hybrid trace-driven
projection may explore sensitivity or reject a design, but cannot establish
end-to-end latency, failure atomicity, or production value. Every decision must
use the preregistered thresholds in Section 15, not the most favorable benchmark.

The census separates three evidence axes that must not be collapsed into a single
claim:

1. **Structural yield:** whether consequential non-KV tensor state exists at
   natural application boundaries within a frozen enumerated frame.
2. **Mechanism tractability:** whether that state is representable by the declared
   exported-program and explicit-state contract.
3. **Deployment opportunity:** whether a named hardware, workload, and SLO
   configuration benefits from migration or checkpoint compression.

An application may establish that the problem exists even if the current export
toolchain cannot support it. Conversely, an easily exported application is not a
deployment opportunity unless its state creates pressure and can be moved within
its latency budget.

## 3. Research Questions

### RQ0a: Structural yield

Within a frozen, mechanically enumerated sampling frame, what fraction of unique
implementation/framework lineages have a preregistered index application with
consequential, naturally persistent non-KV tensor state at repeated quiescent
boundaries using only implementable boundary information? This is structural
yield within the named frame and does not estimate all notebooks or PyTorch
applications. It is independent of GPU capacity, concurrency, and link bandwidth.

### RQ0b: Execution-contract tractability

What fraction of sampled lineages have a preregistered index application that can
express the measured transition under the frozen exported-program and
explicit-state contract and restore with differentially equivalent state and
outputs?

### RQ0c: Deployment opportunity

Conditional on structural eligibility and contract tractability, under which
frozen deployment configurations and arrival traces does lifecycle-aware
placement increase feasible concurrency or reduce GPU-hours while satisfying
latency, host-memory, and queue-stability constraints? Deployment opportunity is
configuration-specific; it is not an intrinsic application property or a
frame-level structural-yield attribute. A confirmatory deployment estimate
requires state and temporal events observed for the same workload executions.

### RQ1: State composition

At explicit application boundaries, what fraction of unique accelerator storage
is immutable, persistent mutable, or ephemeral?

### RQ2: Mutation behavior

How much persistent state changes between consecutive invocations, and at what
granularity?

### RQ3: State lifetime

How long does persistent state remain unused, and how predictable is its next
use?

### RQ4: Memory pressure

At realistic concurrency, does persistent state exceed available HBM after
accounting for shared weights, runtime reservations, and active scratch space?

### RQ5: Migration feasibility

Are idle intervals long enough to move persistent state through the measured
memory hierarchy without violating interactive latency objectives?

### RQ6: Semantic compression

Is a logical tensor checkpoint materially smaller or faster than a physical GPU
checkpoint, explicit application checkpoint, or whole-workload swap?

How much of that advantage remains when classification uses only information
available at the boundary, rather than future-use knowledge from the completed
trace?

### RQ7: Compatibility

What fraction of applications can be represented by a restricted exported ATen
program with explicit tensor state and no hidden Python or custom-operator state?

### RQ8: Non-KV generality

Do at least two important non-KV application classes exhibit the target state
structure, or is the opportunity effectively limited to LLM KV caches?

### RQ9: Current-classifier validity

On held-out natural transitions, how often do Djinn's current lifecycle rules
misclassify required state as ephemeral, mutable state as shareable, or dead state
as persistent? Which observable program properties explain those failures?

## 4. Estimands And Hypotheses

The sampling frame, exclusion rules, analysis code, and thresholds must be frozen
before the confirmation corpus is executed. Pilot data may change this protocol;
discovery data may select a target class but may not change the confirmation
analysis. Post-freeze analyses are labeled exploratory.

### 4.1 Primary estimands

- **Intent-to-measure structural yield (`pi_structure_itm`):** fraction of sampled
  implementation/framework lineages in one named, frozen frame whose
  preregistered index application reproduces and meets the non-KV state-structure
  rule under implementable-conservative classification. Reproduction and
  unmeasurable-state failures count as not established. Report worst/best-case
  missingness bounds separately. This is frame-specific yield and is not
  extrapolated beyond the enumerated frame.
- **Conditional structural yield (`pi_structure_cond`):** fraction meeting the
  state-structure condition among lineages whose index application successfully
  reproduces. Because reproduction is unlikely to be missing at random, this is
  a conditional description, not an unbiased population rate.
- **Execution-contract tractability (`pi_contract`):** fraction of all sampled
  lineages whose index application's transition exports, restores, and passes
  differential validation under the declared contract. Reproduction, export, and
  validation failures remain in the denominator.
- **Operational intersection (`pi_candidate`):** fraction meeting both
  `pi_structure_itm` and `pi_contract`. Report it as an intersection, not as a
  substitute for either component. Pressure and migration are configuration-level
  endpoints and are not folded into structural yield.
- **Universal tensor-state gain (`G_universal`):** paired ratio of bytes in the
  semantics-matched universal tensor-state checkpoint to implementable
  warm-capsule bytes under identical Text-cache, program-cache, and failure-domain
  assumptions. This baseline covers supported, boundary-reachable PyTorch tensor
  storage plus declared tensor metadata and RNG only; it is not a universal
  process, Python, native-library, or device checkpoint.
- **Physical-checkpoint gain (`G_physical`):** corresponding paired ratio against
  CUDA/CRIUgpu/GCR or whole-workload swap on their supported subset. Report the
  additional semantics captured by the physical baseline.
- **Expert-checkpoint ratio (`R_expert`):** implementable capsule bytes divided by
  bytes in a validated expert application checkpoint. This is a noninferiority and
  automation comparison, not a required 2x compression claim. Also record
  application-specific annotations, checkpoint code, setup effort, and recovery
  contract.
- **Latency ratio (`L_p95`):** for each application, its p95 interaction latency
  divided by its dedicated-execution p95 under paired inputs, measured only after
  a prototype exists. Reduce nested applications before reporting the distribution
  across lineages; never obtain the headline by pooling all invocations.
- **Export contract coverage (`C_export`):** fraction of reproduced lineages whose
  index application's state transition exports, restores, and passes differential
  validation.
- **Retrospective gap (`G_retrospective_gap`):** implementable capsule bytes
  divided by `retrospective_validated_bytes`. The latter includes only state
  whose removal or reconstruction passes paired replay; it is not claimed to be
  a global minimum. The ratio quantifies dependence on unavailable future
  knowledge.
- **Retained opportunity (`R_opportunity`):** `(baseline_bytes -
  implementable_bytes) / max(baseline_bytes -
  retrospective_validated_bytes, 1)`. This is the fraction of validated
  retrospective byte savings retained by the deployable classifier; report
  negative values rather than clipping them when implementation is worse than
  the baseline.

The implementation/framework lineage is the primary sampling, clustering, and
inferential unit. Applications and invocation boundaries are nested observations;
neither increases the independent sample size. Each sampled lineage has exactly
one preregistered index application for the primary estimand. Additional variants
within a lineage are descriptive and enter only a preregistered lineage-level
sensitivity aggregation. Report point estimates and 95% confidence intervals
with lineage-clustered or design-based uncertainty. Estimate structural yield
separately for the executable open-workload frame and every external-validation
frame. Do not pool them into a synthetic "real application" percentage. Section 7
designates the executable open-workload corpus as primary.

Before confirmation, encode the structural, contract, and intersection rules as
separate functions in analysis code. An application contributes to the structural
rule only if it reproduces and has at least five natural transitions. It contributes
to the contract rule only if export, restore, and differential validation complete.
Unless a workload-specific summary is preregistered, first reduce boundaries
within an application, then reduce nested applications to the frozen lineage
outcome. Unknown or
unmeasurable required conditions fail the intent-to-measure rule but remain visible
in missingness bounds and the failure table. Pressure and migration gates are
evaluated only from a frozen same-workload event replay or deployment trace, not
by multiplying applications by arbitrary concurrency or joining unrelated timing
marginals to the state census.

### 4.2 Confirmatory hypotheses

Gate 1A tests H1-H2 and H7 from census evidence. H3-H4 are exploratory until a
paired same-workload temporal dataset exists and are then eligible for Gate 1B.
H5-H6 are specified here to prevent threshold drift, but are tested only after
Gate 1B authorizes the minimal prototype.

- **H1 (structural yield):** the lower 95% confidence bound for
  `pi_structure_itm` is at
  least 20% in the frozen enumerated frame. This is a provisional project
  go/no-go threshold, not an extrapolation or a claim about all
  PyTorch programs.
- **H2 (state structure):** at least two confirmed non-KV classes have a median
  implementable 64 KiB dirty fraction below 50%, and at least 50% of universal
  tensor-state checkpoint bytes are implementably immutable-shareable,
  replay-validated reconstructible, externally reloadable, or boundary-dead.
- **H3 (pressure; exploratory until paired):** a same-workload temporal trace
  produces at least 1.5x HBM demand relative to usable capacity while the
  concurrent active working set fits.
- **H4 (migration):** after reducing resumptions within each application, at least
  75% of sampled lineages have an implementable-conservative median migration
  ratio of at least one in the target configuration, with state bytes and idle
  intervals observed in the same execution. Invocation-weighted results are
  secondary. This hypothesis is exploratory until such paired traces exist.
- **H5 (semantic advantage):** median `G_universal` is at least 2x and its lower
  95% confidence bound is above 1x. On the physical-checkpoint-supported subset,
  report `G_physical` separately. Against the expert checkpoint, test a frozen
  noninferiority margin for `R_expert` and report annotation/setup reduction; do
  not require a 2x byte win over the semantic lower bound.
- **H6 (interaction):** after the minimal prototype exists, at least 75% of
  confirmation lineages have `L_p95 <= 1.20` for the preregistered index
  application and meet their absolute p95 latency SLO.
- **H7 (compatibility):** the lower 95% confidence bound for `pi_contract` meets a
  preregistered target-class threshold, provisionally 70%, using an
  intent-to-measure denominator that includes reproduction, export, and
  validation failures; report `C_export` separately to isolate the execution
  contract from environment reproducibility.

Every numeric decision value in this draft, including 20%, 50%, 1.5x, 75%, 2x,
70%, and 1.20, is provisional and is ineligible to pass a gate. Before
preregistration, instantiate the concrete reference configuration in Section 7,
then derive and document each decision threshold from its usable HBM, measured
transfer distributions, host/storage budget, queue policy, dollar cost model,
failure contract, and absolute latency SLO. Freeze a threshold-derivation
worksheet, including sensitivity and the false-proceed/false-stop loss, before
observing discovery or confirmation outcomes. Measurement-quality thresholds in
Gates 0A/0B must similarly be derived from the supported-observation contract and
an explicit error/overhead budget. Values retained after that derivation become
project resource-allocation thresholds, never universal constants.

### 4.3 Sample size and decision precision

Choose the confirmation sample size prospectively from the Gate 1A decision rule,
expected reproduction rate, and desired false-proceed/false-stop risks. For
orientation, with a two-sided 95% Wilson interval, 40 independent confirmation
lineages give about 87% probability that the lower bound exceeds 20% when the
true frame yield is 40%. This illustration is not an approved sample size or
threshold and must be rerun for the actual stratified estimator and anticipated
design effect.

The primary frame must contain at least 40 confirmation lineages unless the
preregistered calculation justifies another number. Determine class-level sample
sizes prospectively from the H2 decision rule; a class with effective sample size
below 12 is descriptive unless a simulation justifies adequate power. Fix the
sample size before opening confirmation outcomes. If the budget cannot support
the required precision, weaken the decision claim rather than silently accepting
an underpowered gate.

The sample-size calculation must cover `pi_structure_itm` and `pi_contract`
separately, incorporate expected reproduction failure and stratification design
effect, use lineage as the independent unit, and state the family of class-level
comparisons.
Simulate the actual stratified estimator and decision rule: false-proceed
probability must be at most 5% when structural yield is at most 20%, and
power should be at least 80% at the preregistered worthwhile alternative.
Decision gates use one-sided lower confidence bounds; two-sided intervals remain
the default for descriptive estimates.

Freeze the class taxonomy and null hypotheses before confirmation. For the broad
two-class claim, use an intersection-union test within each class and Holm-adjusted
one-sided tests or simultaneous family-wise lower intervals across candidate
classes. At least two adjusted class tests must pass. A single class selected
using discovery data is tested only on its untouched confirmation members and
supports a Narrow outcome, not a broad frame-yield claim.

## 5. Operational Definitions

### 5.1 Invocation boundary

An invocation boundary is an explicit quiescent point at which:

- all relevant GPU work and DMA are complete;
- the application can name the state required by a future invocation;
- no external side effect is partially complete; and
- execution can resume through a declared entry point rather than a captured
  Python stack.

Examples include a notebook-cell boundary, end of a streaming chunk, completion
of an inference turn, diffusion editing step, or RL environment step.

### 5.2 Storage object

The census counts unique storage, not tensor objects. A storage object records:

- collector-issued record identifier for a live PyTorch storage implementation
  token within one observation run;
- byte length;
- device and memory tier;
- dtype-independent storage metadata and a diagnostic address;
- tensor views referencing it;
- content or sampled-content digest;
- mutation/version observations; and
- roots that keep it live at a boundary.

A pointer is not a durable identity. Address reuse must never merge two observed
storage lifetimes, and continuity after a storage disappears is Unknown even if a
later object has the same address. CUDA allocator snapshots are a separate
occupancy source. Blocks that cannot be mapped to registered tensor roots are
reported as unmatched/runtime bytes and are not assigned a lifecycle class.

The version-0 completeness claim is explicitly bounded to PyTorch-managed tensor
storage reachable through supported roots and adapters. It does not claim to
enumerate arbitrary CUDA allocations, extension-owned memory, library workspaces,
driver allocations, Python state, or native handles. For each boundary, report
supported rooted storage bytes, bytes matched to an allocator snapshot, PyTorch
allocated/reserved bytes, device-level used bytes where available, and every
resulting unmatched delta as separate quantities. A detected opaque allocation
may be labeled Unknown with its detection provenance; an allocation the observer
cannot detect is a coverage limitation, not an observed Unknown byte. Lifecycle
fractions use only the declared observation universe and must be accompanied by
these coverage ratios and limitations.

### 5.3 Tensor view

A tensor view is represented as:

```text
view = (storage_id, storage_offset, shape, stride, dtype, layout)
```

This prevents aliases and tied storage from being double-counted or silently
destroyed by independent serialization.

### 5.4 Classification modes

Every result is computed in three modes. They must not be combined into one
headline number.

- **Retrospective validated bound:** Uses later reads, later mutations, and paired
  replay interventions to remove state proved unread before overwrite or replace
  state through a validated reconstruction recipe. It is an unattainable bound
  on observed opportunity, not a globally minimal checkpoint.
- **Boundary declared:** Uses only explicit application roots, exported-program
  signatures, registered state, and immutable declarations available at the
  boundary.
- **Implementable conservative:** Uses only information that a deployable runtime
  can know at the boundary. Anything not proved disposable or immutable becomes
  Unknown and is retained.

Runtime and economic claims use the implementable-conservative result. The
retrospective result is reported only to bound opportunity. The ratio between
them is the retrospective gap.

Every state-class and capsule metric is indexed by mode. For example,
`D_retrospective`, `D_declared`, and `D_implementable` are different
measurements, not
three labels on one value. A reconstruction recipe, external source, immutability
contract, or dead-state proof may affect the implementable result only if it is
available and validated at that boundary. Later trace behavior may affect only the
retrospective result. One-at-a-time removal does not establish joint redundancy.

### 5.5 State classes

- **Global Text:** Declared immutable storage eligible for sharing across the
  relevant security domain, such as verified public model weights.
- **Scoped Text:** Immutable storage shareable only within a tenant, application,
  or session. Observed non-mutation alone is insufficient to declare immutability.
- **Durable Data:** Explicit mutable state required by a future invocation.
- **Reconstructible Data:** State whose removal and reconstruction have been
  validated by replay. Record its reconstruction inputs, latency, and bandwidth.
- **External Cache:** State reproducible from an authoritative external object or
  dataset. Record reload cost and required data locality.
- **Stack:** Storage compiler-proven or contract-proven dead at the boundary.
- **Unknown:** State that cannot be classified safely. Unknown bytes are retained
  in every deployable analysis.

Retrospective later-use observations may relabel state for retrospective analysis,
but never for the implementable analysis. A storage object becomes immutable only
through a declared contract plus mutation validation over the observation run.

## 6. Primary Metrics

For application `a`, boundary `k`, and classification mode `m`, record:

```text
Wg[m,a,k] = unique globally shareable immutable bytes
Ws[m,a,k] = immutable bytes shareable only within a declared scope
D[m,a,k] = persistent mutable bytes
R[m,a,k] = reconstructible or externally reloadable bytes
E[m,a,k] = peak ephemeral bytes during the invocation
U[m,a,k] = unknown bytes at the boundary
changed_chunk_bytes[a,k,b] = bytes in chunks whose content changed since k-1
dirty_D[m,a,k,b] = transfer bytes charged to persistent Data at block size b
C[a,k] = GPU compute-burst duration
I[a,k] = idle interval before the next invocation
Q[a,k] = client/server payload bytes
Fdrop[a,k] = required bytes classified ephemeral by current Djinn
Ftext[a,k] = mutable or improperly scoped bytes classified shareable by current Djinn
Fkeep[a,k] = boundary-dead bytes classified persistent by current Djinn
```

Dirty-state results must state the tracking granularity, with at least tensor,
64 KiB block, and whole-storage sensitivity where feasible. At 64 KiB,
`changed_chunk_bytes` counts each entire changed chunk and is a
granularity-dependent transfer upper bound, not exact kernel-written bytes.
Sampled hashes may be used for exploratory profiling but not for correctness or
dirty-byte headlines.

Derived metrics:

```text
warm_capsule_bytes[m] = D[m] + U[m] + capsule_metadata[m]

cold_capsule_bytes[m] = required_Text[m] + D[m] + U[m] + program_artifacts
                     + environment_artifacts + capsule_metadata

incremental_capsule_bytes[m] = dirty_D[m] + conservatively_dirty_U[m]
                            + commit_metadata

durable_capsule_bytes = bytes written and replicated before acknowledgement

G_universal = matched_universal_tensor_state_bytes
              / warm_capsule_bytes[implementable]

G_physical = matched_physical_checkpoint_bytes
             / warm_capsule_bytes[implementable]

R_expert = warm_capsule_bytes[implementable]
           / matched_expert_checkpoint_bytes

cold_compression = cold_baseline_bytes
                   / cold_capsule_bytes[implementable]

dirty_fraction[m,b] = dirty_D[m,b] / max(D[m], 1)

migration_ratio = I / (evict_bytes / B_out + resume_bytes / B_in
                       + queue_delay + fixed_overhead)

HBM_demand(t) = unique_resident_Text(t)
                + sum(resident_session_state_i(t))
                + sum(active_scratch_i(t)) + runtime_reserve(t)

pressure_ratio = max_t(HBM_demand(t) / physical_HBM)

rpc_overhead_fraction = fixed_rpc_latency /
                        max(end_to_end_invocation_latency, 1)
```

Report cold-worker, warm-worker, incremental, and durable costs separately.
Text-cache hits, compilation, autotuning, storage reads, replication, and queued
transfers are charged to the configuration that incurs them.

Every paired byte comparison freezes identical assumptions about cached Text,
compiled artifacts, external datasets, host state, and survived failure domain.
A warm capsule may not exclude cached weights while charging those same weights to
its baseline. Ratios against universal, physical, and expert checkpoints remain
separate; selecting the smallest denominator after observing results is forbidden.

Pressure and migration metrics are confirmatory only when `HBM_demand(t)`, state
size, active scratch, idle intervals, and resumptions come from the same workload
execution or a prospectively validated joint model. Joining independent state and
timing marginals is permitted only as exploratory sensitivity analysis and cannot
pass Gate 1B.

For any serverless or portability claim, also record application-side annotations
and code changes, worker-side packages and shared libraries beyond the standard
Djinn image, custom kernels, environment-artifact bytes, image-build time, and
cold-worker setup latency. "No package installation on the GPU worker" is valid
only for applications whose exported dependency closure is already supplied by
the standard worker image.

Report distributions, not only means. Required percentiles are p50, p75, p90,
p95, and p99 where the sample size supports them.

## 7. Evidence Sources

No single source will be described as representative of all PyTorch workloads.
The study will triangulate four evidence sources.

### 7.0 Mechanical frame enumeration and confirmation split

Before collection, publish a frozen sampling manifest containing:

- source snapshots or commit hashes and snapshot date;
- repository and notebook discovery queries;
- strata, target counts, and preregistered reserve lists;
- deduplication and lineage rules;
- inclusion and exclusion reason codes;
- random seed and within-stratum selection procedure; and
- the intended population to which each estimate applies.

The candidate universe is not considered frozen until a second researcher can
regenerate it without judgment calls. Semantic eligibility such as whether a
transition is natural may require review, but must use a frozen source-only rubric
with reviewers blinded to tensor-state outcomes. The versioned frame-enumeration
specification must:

1. name every source endpoint, snapshot identifier/date, literal query string,
   pagination rule, and maximum result depth;
2. retain the complete ordered raw result list before filtering;
3. apply machine-checkable license, environment, public-data, and PyTorch/GPU
   predicates using only repository metadata and source code, before any state
   outcome is observed;
4. evaluate natural repeated-transition eligibility with a fixed decision form,
   two independent source-only reviewers, and a prespecified adjudication rule;
5. assign exclusion reason codes in a fixed precedence order and retain excluded
   records plus reviewer decisions in the audit table;
6. derive an implementation/framework lineage key from upstream repository,
   implementation module/package provenance, tutorial ancestry, and a frozen
   code-similarity rule, with blinded dual adjudication only for unresolved ties;
7. select exactly one index application per lineage by a frozen deterministic
   ranking plus seeded tie-break, and mark all other applications as nested
   variants; and
8. generate discovery, confirmation, and reserve lineage lists using the frozen
   seed before workload execution.

Literal source endpoints and queries belong in the F0 frame-enumeration artifact,
not prose placeholders. If they are absent, or if eligibility requires inspecting
the tensor-state result, frame-level yield claims are not authorized.

Within every stratum, assign sampled lineages to discovery and confirmation
sets using a preregistered stratified random split sized by Section 4.3. Execute
discovery first. It may select a target class and refine engineering procedures,
but confirmation lineages, thresholds, and analysis code remain untouched.
Constructed scenarios and pilot fixtures are never used for structural-yield
estimates.

Sampling fractions may differ by stratum to obtain enough examples of rare
classes. Use inverse-probability or other preregistered design weights for
frame-level structural yield, and report unweighted stratum estimates alongside it.
Never pool the executable-corpus and public-notebook frames unless a target
population and sampling weights connecting them were defined before collection.
The split fraction may be changed before Gate 0B to meet Section 4.3's confirmation
size; thereafter it is fixed.

Report lineage and nested-application denominators separately: all sampled
lineages, lineages whose index application reproduced, lineages whose index
application was successfully instrumented, and all attempted nested applications.
The primary intent-to-measure compatibility estimate uses all sampled lineages.
Conditional state-structure estimates use the reproduced-lineage denominator and
are labeled as such.

#### Primary enumerated frame

Version 0 targets publicly reproducible PyTorch applications that expose at
least five natural, repeated, GPU-backed transitions in interactive, iterative,
or streaming use. Conventional token-serving sessions whose only retained
application state is an LLM KV cache, isolated single-forward benchmarks, and
researcher-constructed workflows are excluded from the primary structural-yield
frame. They remain compatibility, comparator, or fixture strata. The executable
open-workload corpus is the primary frame; notebook replay, the Hugging Face
architecture census, and the campus study are external-validation frames.

The sampling manifest must translate this scope into executable source
queries, snapshot dates, inclusion rules, and a complete candidate list. Claims
apply only to that enumerated frame. They must not be extrapolated to all
notebooks, all PyTorch programs, or all GPU applications.

#### Reference deployment configuration

Before Gate 0B, freeze one candidate reference configuration for threshold
derivation and H3-H4 planning, then revalidate it before Gate 1B against the
hardware actually used for the paired temporal study. Record the exact GPU and
usable-HBM policy, host-memory budget, local and remote transfer paths and
measured bandwidth distributions, worker cache contents, concurrency and arrival
trace, idle-timeout policy, durability and failure-domain assumptions, and
absolute latency SLOs. Also freeze one stress configuration and at most one
sensitivity configuration. A blank or retrospectively selected configuration
makes deployment-opportunity gates ineligible to pass.

The present two-A100-40GB host may supply pilot calibration measurements but is
not automatically the reference deployment. If the eventual target differs in
HBM capacity, topology, link behavior, worker image, or cost, all dependent
thresholds must be re-derived and frozen before confirmatory outcomes are opened.

The reference-configuration artifact must include a threshold-derivation
worksheet that maps each proposed gate value to an economic or SLO consequence.
Until that worksheet is reviewed and frozen, all numerical gate values in this
draft are provisional examples and no deployment gate is eligible to pass.

### 7.1 Pre-freeze real-application pilot

Before freezing the sampling protocol, run the collector end to end on 8-10
named public applications spanning at least six non-KV classes and at least five
natural transitions per application. Select them for reproduction and mechanism
diversity before observing state results. They are engineering cases, not random
samples, and are permanently excluded from discovery and confirmation estimates.

The pilot may change instrumentation, schemas, supported-state contracts,
adapters, reproduction budgets, and this protocol. It must establish that:

- every attempted application produces a structured terminal result, including
  unsupported, reproduction failure, or Unknown, rather than disappearing;
- boundary roots and natural transitions can be declared without rewriting the
  workload into a Djinn-specific benchmark;
- storage identity, aliases, views, boundary mutation, and reconstruction are
  validated against an independently implemented replay oracle;
- authoritative coverage and Unknown-byte rates can be computed per evidence
  field, with the minimum thresholds frozen before pilot outcomes are inspected;
- instrumentation perturbation is measured against a matched uninstrumented run;
- privacy scanning finds no tensor contents, source text, paths, credentials, or
  other prohibited fields in emitted artifacts; and
- a fresh operator can reproduce each run within the preregistered setup and
  execution budget.

Gate 0B fails if the collector requires workload-specific lifecycle labels,
silently loses supported rooted tensor state, or cannot distinguish unsupported
observed state from dead state. Native/custom state outside the supported
observation universe must be disclosed as a coverage limitation and, when
detected, quantified separately. Repair and repeat the pilot, narrow the supported
contract, or stop; do not proceed by excluding the failing applications after
seeing their results.

### 7.2 Executable open-workload corpus

Conditional on Gate 0B authorization, target 84-108 independent lineages across
the following provisional allocation, with applications nested within lineages.
This is a planning range, not a substitute for Section 4.3's prospective
calculation. The final sample must include at least 40 confirmation lineages and
enough untouched lineages to achieve effective sample size 12 in at least two
candidate classes if the project intends to make the broad H2 claim.

| Class | Target lineages | Example sources |
|---|---:|---|
| Diffusion and image/video editing | 14-18 | Diffusers examples and artifacts |
| Streaming or recurrent inference | 14-18 | ASR, forecasting, recurrent models |
| RL and branching workloads | 14-18 | TorchRL or reproducible paper artifacts |
| Scientific, 3D, or iterative workloads | 14-18 | Public research artifacts |
| Stateful multimodal or video workflows | 14-18 | Public examples and paper artifacts |
| Iterative inference or model adaptation | 14-18 | Public examples and paper artifacts |

Each application must expose at least five naturally occurring state transitions.
A single forward pass is useful for compatibility testing but is not a stateful
workload. General model suites, transformer architectures without a natural
stateful workflow, and researcher-constructed scenarios are reported in separate
compatibility or fixture frames.

Sampling must occur before observing tensor-state results. Failed applications
are not replaced ad hoc; any reserve application is selected in advance and the
original failure remains in all intent-to-measure tables.

### 7.3 Public notebook replay

Conditional on Gate 0B authorization, discover 100-300 GPU-oriented notebooks
using the literal frozen queries required by Section 7.0, deduplicate them by
implementation/framework lineage, and randomly select a preregistered attempt set
of 40-60 lineages, or at least 60 when this is the primary frame. The sampling
unit is a lineage, not a notebook file or repository count; applications and
notebooks are nested within it.

Inclusion criteria:

- a public license permits research execution;
- dependencies or environment information are present;
- required data are public and reasonably sized;
- at least two cells perform GPU-backed computation;
- stored outputs or documentation indicate intended behavior; and
- no private credentials or services are required.

Exclusion and failure reasons must be recorded. Failed reproduction attempts are
part of the result and must not be silently removed.

Do not select the executable subset after attempting every candidate. Attempt the
randomly chosen set in order, record failures, and use only the preregistered
reserve list when a failure is caused by study infrastructure rather than the
workload.

To reduce clone bias:

- deduplicate exact and near-exact cell sequences;
- limit one tutorial derivative per source lineage;
- stratify by repository and application class; and
- report both raw and deduplicated counts.

### 7.4 Published trace-driven replay

Published notebook or interactive-workload distributions for task duration, idle
interval, and concurrency may be combined with state measurements from the
executable corpus only for exploratory sensitivity and rejection analysis.

This result must be labeled **trace-driven replay**. It is not a trace from a
deployed Djinn system, does not preserve unknown cross-population correlations,
and cannot pass Gate 1B or support a migration-feasibility headline.

NotebookOS is a useful temporal reference because it reports production notebook
task and interarrival distributions. Its trace granularity is insufficient for
tensor-lifecycle classification, which this study will supply separately.

### 7.5 Small opt-in campus deployment

Recruit approximately 10-20 researchers for a 2-4 week pilot if feasible.

Collect metadata only:

- allocation sizes and storage relationships;
- operator identifiers;
- timing and synchronization events;
- state-version changes or non-reversible hashes;
- application category selected by the participant; and
- explicit invocation boundaries.

Do not collect tensor values, prompts, source code, filenames, dataset rows,
credentials, or notebook output. Consult the university IRB before collection.

The campus sample is ecological validation, not a population estimate. Campus
results must not be pooled with public-corpus observations for structural yield or
confirmatory hypothesis tests.

### 7.6 Privacy and data governance

Hashes, tensor shapes, operator sequences, and allocation timelines are derived
application data and may fingerprint models or reveal low-entropy values. They
are not assumed anonymous merely because tensor contents are omitted.

For public-corpus correctness runs, retain full or chunk hashes only when the
source license permits it. For the campus pilot, compute keyed per-participant
HMACs locally, export only aggregates needed for mutation detection, discard keys
after the retention period, and bucket shapes and sizes where exact values are not
necessary. Do not measure cross-participant content deduplication from private
telemetry. The IRB submission must define retention, deletion, access control,
participant withdrawal, and incident procedures.

## 8. Hugging Face Architecture Census

### 8.1 Purpose

The Hugging Face study answers compatibility and state-structure questions. It
does not establish user idle behavior, cluster concurrency, or economic demand.

### 8.2 Sampling

Sample by implementation architecture and task, not by checkpoint count or
download count. Many Hub checkpoints reuse the same model code.

Strata should include:

- causal and encoder-decoder language models;
- vision and multimodal transformers;
- speech and streaming ASR;
- diffusion components;
- recurrent or state-space architectures;
- quantized implementations;
- adapter-based models; and
- models requiring custom or remote code.

Record the number of unique implementation classes and operator sets separately
from the number of weight checkpoints.

### 8.3 Scenarios

Use stateful scenarios rather than isolated forward passes:

| Task | Transition |
|---|---|
| LLM | Decode turn, tool interval, next turn |
| Streaming ASR | Audio chunk to next chunk |
| Video | Frame window to next window |
| Diffusion editing | Retained latent to edited branch |
| Multimodal interaction | Reuse visual features across turns |
| Recurrent forecasting | Hidden state advanced by an observation |
| Personalized inference | Shared base with private adapter/state |
| Activation debugging | Pause, inspect or modify, and resume |

### 8.4 Questions answered

- Does strict or non-strict `torch.export` succeed?
- Which graph guards and dynamic-shape constraints are required?
- Are custom operators or fake kernels required?
- What persistent tensors exist across scenario steps?
- What fraction of storage is aliased or tied?
- How much state changes per step?
- Which state is KV-specific versus general tensor state?

## 9. Instrumentation Design

The collector should be independent of Djinn's current lifecycle classifier so
that it does not validate its own assumptions.

### 9.1 Components

1. **Boundary API:** Marks invocation begin, commit, and idle start/end.
2. **Operator observer:** Uses `TorchDispatchMode` or equivalent supported hooks
   to record operator schemas and schema-declared alias/mutation behavior where
   observable. Schemas are evidence about possible reads and mutations, not
   ground truth for dirty bytes inside kernels.
3. **Storage tracker:** Assigns run-local records to live PyTorch storage
   implementation tokens and records view metadata, roots, and version changes.
   A pointer is diagnostic only; PyTorch does not expose a public callback that
   establishes reliable epochs for every CUDA allocation.
4. **Allocator sampler:** Records peak allocated/reserved HBM and allocation
   timelines using supported PyTorch/CUDA memory tools, without claiming that
   allocator occupancy is rooted application tensor state.
5. **Export probe:** Runs `torch.export` separately and records diagnostics.
6. **Replay validator:** Runs paired suffixes in isolated, reset processes to
   validate explicit reconstruction recipes and audit proposed discard/share
   decisions against uninterrupted execution.
7. **Privacy filter:** Emits metadata and hashes only.

Run eager, `torch.compile`, and custom-operator configurations as distinct
coverage strata. A compiled region or opaque operator that prevents reliable
tracking marks affected storage Unknown; it is not silently treated as read-only.

The minimum version-0 support contract is explicit boundary and root adapters;
eager, dense, strided CPU/CUDA tensors; registered PyTrees and modules; aliases
and views; synchronized boundary chunk hashes; allocator summaries; and explicit
RNG declarations. Compiled regions, opaque native or custom operators, sparse or
quantized layouts, background-thread mutation, and distributed state are
diagnostic strata or Unknown until independently validated. Supporting them is
not a prerequisite for the census, but their incidence is reported.

At every boundary, the collector emits a coverage reconciliation rather than a
false completeness claim:

```text
supported_rooted_tensor_bytes
allocator_matched_rooted_bytes
pytorch_allocated_bytes
pytorch_reserved_bytes
device_used_bytes_if_available
unmatched_pytorch_allocated_bytes
unmatched_device_bytes
```

Only `supported_rooted_tensor_bytes` is eligible for lifecycle composition. The
other fields diagnose framework/runtime/native occupancy. Negative or internally
inconsistent deltas are measurement failures. Undetected extension or native
allocations remain an explicit limitation of the observation contract.

Before a capsule implementation exists, replay does not establish generic
checkpoint restoration. It compares outputs, complete declared state,
storage/view relationships, and declared RNG state under a frozen numerical
policy. Python, NumPy, library-specific generators, files, services, and native
state require explicit adapters or become Unknown.

### 9.2 Correctness validation

Before the real-application pilot, test the collector on programs containing:

- contiguous and non-contiguous tensors;
- views with offsets and unusual strides;
- overlapping aliases;
- tied model weights;
- in-place operations;
- module-buffer mutations;
- deterministic and explicit RNG;
- dynamic shapes;
- sparse and quantized layouts; and
- unsupported custom operators.

The collector must fail closed or mark state Unknown when it cannot determine a
classification. Compute boundary mutation from synchronized snapshots or chunk
hashes in the correctness run; dispatcher events alone cannot establish which
bytes changed. Property-based fixtures should vary alias topology, shapes,
mutation order, allocation reuse, and hidden state rather than testing only ten
hand-written examples.

### 9.3 Boundary state roots

For notebook replay, roots should include:

- tensor values in the user namespace;
- parameters and buffers of reachable modules;
- tensors reachable through supported PyTrees and containers; and
- explicitly registered application state.

Python reachability alone is not treated as a sound distributed persistence
oracle. The study records both observed reachability and actual later use.

Root traversal supports a documented set of Python containers and registered
PyTrees. Custom classes, extension-owned tensors, background threads, and objects
hidden behind native handles are reported as coverage failures unless an explicit
adapter registers their state.

### 9.4 Field-wise evidence contract

A single per-storage observability grade is unsound: storage identity may be
authoritative while its future use or mutation remains unknown. Every storage
therefore carries separate evidence and provenance fields for:

| Field | Required evidence examples |
|---|---|
| Root/reachability | Explicit registration, supported root traversal, or Unknown |
| Identity/view | Allocation epoch plus authoritative storage, offset, size, and stride metadata |
| Boundary mutation | Synchronized byte/chunk comparison, conservative whole-storage dirty, or Unknown |
| Future requirement | Replay intervention; completed-trace evidence is retrospective-only |
| Reconstructibility | Successful declared reconstruction followed by differential validation |

Use field-specific values rather than forcing unlike observations into one grade:

```text
root_evidence: explicit | supported_traversal | adapter | unknown
identity_evidence: authoritative | unknown
view_evidence: authoritative | partial | unknown
mutation_evidence: content_compared | version_observed | schema_possible | unknown
future_use_evidence: declared | eager_trace_observed | opaque | unknown
reconstruction_evidence: differential_replay_validated | declared_only | unknown
```

Every value records its producing mechanism. `eager_trace_observed` future-use
evidence is valid only for retrospective analysis. Only `content_compared`
supports dirty-byte headlines; `schema_possible` is conservative evidence, not a
dirty-byte observation. A storage can enter implementable analysis only when
every field needed for that decision meets the frozen evidence rule; an
authoritative identity cannot upgrade unknown mutation or liveness.

Report byte-weighted and object-weighted evidence coverage for every field within
the supported rooted-storage universe, plus the allocator/device reconciliation
above.
Before the real-application pilot, freeze minimum coverage and maximum Unknown
rates for each primary decision rather than one aggregate percentage. Report a
worst-case sensitivity analysis that retains all Unknown bytes. Hashing and
synchronization are performed in a classification run; performance timing uses
an uninstrumented run with the same inputs and boundary sequence.

### 9.5 Audit of Djinn's current classifier

Freeze the Djinn commit before corpus execution and run its existing lifecycle
classifier after the independent collector has recorded each transition. The
current classifier must not supply ground-truth labels, exclusion decisions, or
application selection.

Report object-weighted and byte-weighted confusion matrices against validated
boundary requirements, including `Fdrop`, `Ftext`, and `Fkeep`. Stratify failures
by eager/compiled execution, aliases and views, Python container ownership,
tensor escape, mutation, custom operators, allocation reuse, and exception paths.
Replay every proposed discard or sharing decision and report full post-restore
state and output validation.

Observed zero unsafe classifications is not a proof of correctness; report a
one-sided upper confidence bound for the application-level unsafe-failure rate.
Any observed `Fdrop > 0`, `Ftext > 0`, or silent divergence means the current
transparent classifier is not eligible for the prototype. The project must first
replace it with a fail-closed contract or sound analysis and present that as a
design change.

## 10. Experimental Procedure

For every executable application:

1. Build a pinned environment and record dependency versions.
2. Run one functional validation pass against expected output or invariants.
3. Warm up the model and runtime separately from measured transitions.
4. Execute at least 20 natural transitions, or the application's complete natural
   sequence. Applications with fewer than five transitions contribute only to
   compatibility and descriptive state results, not mutation distributions.
5. Run a separate instrumented classification pass and uninstrumented timing pass
   with identical inputs and boundary order.
6. Record boundary state, active-set scratch, timings, payloads, classifier mode,
   and observability coverage.
7. Choose paired timing repetitions from a preregistered tail-precision target.
   Require at least 200 effectively independent observations to report p95 and
   1,000 to report p99; otherwise omit that percentile. Use block resampling when
   transitions are temporally correlated.
8. Validate uninterrupted versus paired intervention suffixes under a declared
   numerical policy, including complete declared state, view relationships, RNG,
   and final outputs.
9. Measure one bounded universal tensor-state byte baseline for every supported
   application and physical checkpoint or whole-workload baselines on a labeled
   supported subset. Defer generic capsule restore latency to Gate 2.
10. Measure explicit application checkpoint and recomputation baselines.
11. Randomize or counterbalance paired baseline order and reset allocator/cache
    state according to the cold or warm condition being measured.
12. Record failures and unsupported behavior with structured reason codes.

Timing repetitions reduce measurement noise but do not increase the workload
sample size.

Reconstructibility validation must record the retained source inputs and replay
cost. A replay that depends on unavailable input, an external side effect, or an
unrecorded RNG state fails validation and remains persistent or Unknown.

## 11. Baselines

Use one universal tensor-state baseline across the supported corpus and the strongest
applicable specialized baseline for each application class. Missing specialized
artifacts must not change which applications enter the primary analysis.

For byte comparisons, "strongest" means the smallest validated checkpoint. For
latency comparisons, it means the fastest validated method under the same warm,
cold, incremental, or durable condition. Freeze baseline eligibility before
looking at Djinn's result and report every eligible baseline, not only the one
used in the ratio.

Every comparison records its recovery contract: captured CPU state, captured GPU
state, external artifacts assumed present, failure domain survived, worker-cache
state, and supported resume point. Compare bytes or latency only when the baseline
and capsule pass the same post-restore state-and-output validation.

### Checkpoint baselines

- NVIDIA CUDA checkpoint/restore or CRIUgpu where available.
- GCR or another artifact-available incremental GPU checkpoint system.
- Explicit `state_dict` or application checkpoint.
- **Universal tensor-state baseline:** serialize every unique supported,
  boundary-reachable PyTorch storage object, its complete view graph, declared RNG
  state, and required tensor/program metadata without semantic elimination. It
  does not claim to checkpoint arbitrary Python, OS, extension, or device state.
- Recompute from the last durable input.
- Manual pinned-memory tensor migration.

Physical C/R and GCR results form a supported-subset analysis because they may
capture CPU/runtime state outside the tensor-capsule contract. A comparison must
not attribute those additional semantics to inefficiency without reporting them.

An expert application checkpoint may be close to the minimum byte count. Djinn is
not required to beat that lower bound in bytes. Instead report performance
noninferiority, application annotations, code changes, alias correctness, and
unsupported state. Automation or portability benefits remain separate from byte
compression.

### Notebook and scheduling baselines

- Dedicated GPU reservation.
- NVIDIA MPS or Kubernetes GPU time slicing.
- A warm LRU weight cache with full per-session state swapping, so weight-cache
  reuse is not attributed to lifecycle classification.
- Whole-workload memory swap such as Run:ai where accessible.
- NotebookOS artifact or trace-driven policy reproduction.

After a prototype exists, ablate immutable sharing, ephemeral-state elision,
incremental dirty tracking, prefetch, and meta-simulation independently. Report
session density, throughput, and latency for each ablation under the same arrival
sequence.

### LLM/KV baselines

- vLLM native KV management or offload.
- SGLang HiCache.
- NVIDIA Dynamo/LMCache where applicable.

Djinn should not claim generality from beating a weak baseline in a specialized
KV-cache workload.

## 12. Statistical Analysis

The primary independent unit is the implementation/framework lineage.
Applications, model variants, boundaries, and repeated invocations are nested
observations.

For boundary-level metrics, apply the preregistered within-application summary
first, then the frozen within-lineage aggregation, then estimate class or frame
statistics across lineages. Weighting every boundary, application variant, or
tutorial clone equally would create pseudoreplication.

The discovery corpus is descriptive and may be used to select one target class.
The confirmation corpus provides the confirmatory estimates. Do not pool the two
for hypothesis tests. If confirmation is underpowered after reproduction
failures, report the uncertainty rather than moving discovery applications into
the holdout.

Required reporting:

- per-lineage results and nested per-application raw results;
- per-class medians and distributions;
- design-based or hierarchical confidence intervals clustered by lineage;
- intent-to-measure, reproduced, and instrumented denominators;
- retrospective-validated, boundary-declared, and implementable-conservative results;
- sensitivity analyses with Unknown state counted as persistent;
- results with and without duplicated notebook lineages;
- results separated by inference, training, and unsupported scope; and
- all failures and exclusions.

Avoid pseudoreplication. Ten thousand invocations or ten wrappers around one
implementation remain one lineage for workload-diversity claims.

Do not use download count as statistical weight. Popularity is not an independent
sample and may amplify architecture duplication.

Gate decisions use confidence bounds defined in Section 4. Report p95 and p99
only with their confidence intervals and effective sample sizes. Compute latency
quantiles within application or within one defined deployment trace before
aggregating lineage-level results; do not pool requests across applications.
The primary endpoint is `pi_structure_itm`; `pi_contract` is the ordered
tractability endpoint. Their intersection and tensor-state compression are
ordered secondary census endpoints. Migration feasibility and latency belong to
the later paired temporal/deployment study. Exploratory
subgroup searches are clearly labeled and do not create a new confirmatory target.

## 13. Trace-Driven Feasibility Model

For each replay configuration, enforce:

```text
capacity pressure:  max_t(
                      unique_resident_Text(t)
                      + sum_i resident_state_i(t)
                      + sum_i active_scratch_i(t)
                      + runtime_reserve(t)
                    ) > physical_HBM

necessary queue condition for a homogeneous serialized case:
                    rho = N * C / P < 1

migration hiding:   I >= evict_bytes / B_out + resume_bytes / B_in
                         + observed_queue_delay + O

bandwidth safety:   queued transfer demand remains stable under the replayed
                    arrival sequence and shared-link service discipline
```

For Gate 1B, the simulator operates on state and per-session temporal events
collected from the same workload executions, including heterogeneous state sizes, Text
content-equivalence groups, cache state, and correlated resumptions. The `rho`
formula is a diagnostic, not a substitute for event replay or a sufficient tail
latency condition.

Report results over a parameter grid:

- session count;
- active fraction and correlation of resumptions;
- persistent-state size;
- dirty fraction;
- idle duration and prediction error;
- PCIe, NVLink-C2C, and network bandwidth;
- HBM and host-memory capacity; and
- latency objective.

For each point, report warm- and cold-worker behavior, Text-cache hit rate,
compilation/autotuning assumptions, host and storage occupancy, transfer-queue
depth, rejected sessions, and p95/p99 queueing delay.

The simulator must include host-memory capacity and transfer queues. Infinite
host memory and independent instantaneous swaps are invalid assumptions.

Same-workload simulation may authorize at most a minimal prototype. A hybrid
simulation made by joining state and timing marginals from different sources may
reject a design or map sensitivity, but cannot pass Gate 1B. Neither establishes
actual checkpoint latency, correctness, failure recovery, or end-to-end product
value.

## 14. Threats To Validity

### Selection bias

Open and reproducible workloads may be cleaner than private production code.
Mitigation: report reproduction failures and include the campus pilot.

### Hugging Face duplication

Many checkpoints share one implementation. Mitigation: sample architectures and
operator sets, and report checkpoint and architecture counts separately.

### Notebook clone bias

Public notebooks frequently copy tutorials. Mitigation: lineage deduplication and
lineage-level sampling with applications nested.

### Observer effects

Instrumentation may alter timing and memory usage. Mitigation: measure collector
overhead and use uninstrumented timing runs for performance results.

### Classification uncertainty

Automatic state classification can be unsound. Mitigation: retain an Unknown
class, use conservative sensitivity analysis, and validate by replay.

### Retrospective leakage

Later use and full-trace replay reveal information unavailable at a live boundary.
Mitigation: report retrospective, declared, and implementable modes separately; use only
the implementable mode for gates and system projections.

### Target-selection bias

Choosing the strongest class and validating it on the same applications inflates
the estimated effect. Mitigation: stratified discovery/confirmation split and a
frozen confirmation analysis.

### Instrumentation blind spots

Compiled regions, native extensions, custom kernels, and hidden Python or C++
state may bypass framework observation. Mitigation: report byte-level
observability coverage and allocator/device deltas, separate execution modes, and
require adapters. Mark detected opaque state Unknown; disclose potentially
undetected native/custom state as a coverage limitation rather than pretending it
was observed.

### Temporal synthesis

Combining one corpus's state with another trace's timing may miss correlations.
Mitigation: label hybrid replay exploratory, prohibit it from passing Gate 1B,
and collect paired state/temporal traces on the same workloads for confirmatory
deployment conclusions.

### Hardware dependence

Migration results depend strongly on bandwidth and topology. Mitigation: publish
measured bandwidths and a phase diagram rather than one hardware headline.

### Telemetry privacy

Hashes, shapes, and operator traces may identify models or low-entropy data.
Mitigation: apply the governance rules in Section 7.6, complete IRB review, and
exclude private cross-participant deduplication from the study.

## 15. Go/No-Go Gates

Each gate is evaluated against its preregistered estimand and confidence interval,
not against a favorable point estimate. A failed gate may justify a narrower claim,
but it cannot be waived by adding constructed demonstrations or retrospective
subgroups. Numerical values printed in this draft are provisional; no gate using
one may pass until its threshold-derivation artifact is frozen as required by
Sections 4.2 and 7.0.

### Gate 0A: Synthetic collector validity

Run this gate after freezing the supported observation contract but before the
real-application pilot. Pass only when:

- unique storage bytes, aliases, offsets, shapes, strides, and layouts match an
  independent fixture oracle for every supported fixture;
- at least 100 seeded property-generated cases per fixture family produce zero
  storage-identity, byte-accounting, or view-graph errors;
- every planted mutation is detected at tensor, 64 KiB, and whole-storage
  granularity, with changed chunks labeled as transfer upper bounds;
- address reuse never merges storage lifetimes;
- unsupported layouts, hidden handles, native mutation, and opaque operators
  produce detected Unknown, a structured unsupported result, or an explicit
  coverage-limitation record, never a supported classification;
- deterministic repeated runs give equivalent records after normalizing run-local
  identifiers and timestamps;
- instrumentation causes zero state or output divergence from the matched
  uninstrumented fixture; and
- the separate uninstrumented timing path is operational.

Gate 0A validates measurement correctness. It does not validate generic
checkpoint restoration or Djinn's current classifier.

### Gate 0B: Real-application and protocol readiness

Run Section 7.1's 8-10 application pilot, including at least six of streaming
ASR, recurrent forecasting, diffusion editing, video memory/tracking, RL,
scientific iteration, multimodal interaction, and a real notebook workflow.
Include one compiled or custom-operator case expected to expose blind spots.
Freeze these pass criteria before running the pilot:

- at least six applications reproduce and expose at least five natural
  boundaries, and at least four execute 20 or more boundaries;
- at least 75% of reproduced applications can declare boundaries, an entry point,
  roots, and RNG within one engineer-day after environment reproduction;
- identity, byte count, and view metadata are authoritative for 100% of explicitly
  registered supported tensor bytes;
- at least 95% of non-Text boundary bytes in at least 75% of successful eager
  applications receive full content-comparison mutation evidence;
- at least 90% of non-Text bytes in those applications receive usable declared or
  trace-observed future-use evidence;
- every byte in the supported rooted PyTorch-storage universe is accounted for,
  with zero silent omission or divergence in that universe;
- rooted/matched, PyTorch allocated/reserved, and device-used bytes are reconciled
  separately at every boundary; detected opaque allocations are Unknown, and
  native/custom allocations that may evade detection are listed as coverage
  limitations with an incidence bound where one can be measured;
- a 20-boundary classification run completes within four hours, does not OOM,
  adds at most `max(512 MiB, 5% HBM)` temporary HBM, and uses bounded streamed
  host staging; and
- instrumented and uninstrumented runs pass the same state-and-output policy.

After Gate 0B passes, the research lead makes an explicit expand, repair, narrow,
or stop decision. Only an expand/narrow authorization permits the 84-108-lineage
corpus, notebook replay, or confirmation phase. Then freeze the primary frame,
sampling manifest,
discovery/confirmation split, reserve lists, reference deployment, hypotheses,
analysis code skeleton, and multiplicity policy. Complete open-corpus privacy and
license review. The campus source remains closed until separate IRB approval.
Failure means repair and repeat the pilot, narrow the supported contract, or
stop. Pilot applications never enter discovery or confirmation estimates.

### Gate 1A: Census state existence, composition, and contract

Authorize a paired same-workload temporal/deployment study only if the untouched
confirmation set supports all of the following:

- the lower 95% confidence bound for `pi_structure_itm` is at least 20% in the
  frozen primary enumerated frame;
- at least two non-KV workload classes contain confirmed, naturally persistent
  tensor state;
- those classes have median implementable 64 KiB dirty fraction below 50%, and
  at least half of bounded universal tensor-state checkpoint bytes are
  implementably shareable, replay-validated reconstructible, external-cache, or
  dead after first reducing boundaries within applications and then lineages;
- the lower 95% confidence bound for `pi_contract` meets the frozen target-class
  threshold, provisionally 70%, with `C_export` reported separately; and
- median `R_opportunity` is at least 50%, with a lower 95% confidence bound above
  zero, so the predicted state-composition benefit does not depend mainly on
  future-use knowledge.

Outcome interpretation:

- **Proceed:** the conditions hold in at least two non-KV classes.
- **Narrow:** the conditions hold in exactly one coherent class; rewrite the
  thesis around that class.
- **Pivot:** useful state exists but the dominant benefit is checkpoint tooling,
  debugging, or local memory management rather than GPU disaggregation.
- **Stop:** the lower-bound structural yield, state-composition, or contract
  condition fails.

Constructed workloads and the discovery set may explain mechanisms, but they
cannot cause Gate 1A to pass.

The Gate 1A memo must separately state whether Djinn's frozen current classifier
passed Section 9.5. A failed classifier does not negate workload existence, but it
does invalidate the current transparency mechanism and requires a design change
before Gate 2.

Gate 1A makes no claim that the observed state creates HBM pressure, has useful
idle intervals, can be migrated within an SLO, or improves GPU economics.

### Gate 1B: Same-workload temporal and deployment feasibility

Authorize a minimal local capsule prototype only after Gate 1A and only if a
prospectively collected same-workload dataset supports all of the following:

- state size/composition, active scratch, idle intervals, arrival/resumption
  events, and concurrency are paired at the application-session level;
- the selected class has a lower 95% confidence bound of at least 1.5x on the
  preregistered HBM-pressure estimand under the frozen reference configuration;
- at least 75% of sampled lineages have an implementable-conservative median
  `migration_ratio >= 1` after measured queueing, reducing applications and
  resumptions within lineage before inference;
- host-memory and transfer queues remain within the frozen capacity and stability
  limits; and
- the conclusion survives the frozen stress and sensitivity configurations
  without using retrospective future-use knowledge.

H3-H4 and every pressure/migration result remain exploratory until these paired
data exist. Published timing marginals, including NotebookOS distributions, may
provide priors and sensitivity ranges but cannot satisfy a Gate 1B condition.

Outcome interpretation is Proceed, Narrow, or Stop for the deployment thesis. A
Gate 1A pass followed by a Gate 1B failure supports only the measured local
state/checkpointing contribution; it does not support GPU-disaggregation value.

### Gate 2: Implementable semantic mechanism

After Gate 1B, build only enough local mechanism to test the selected class.
Authorize trace-driven system design only if paired experiments show:

- median universal tensor-state gain `G_universal` of at least 2x, with its lower
  95% confidence bound above 1x;
- at least 75% of confirmation lineages have p95 local suspend-plus-resume
  latency for their index application no more than 20% worse than the universal
  tensor-state baseline and within their absolute SLO;
- the result survives cold, warm, incremental, and durable accounting, including
  Text cache misses, compilation, storage, and reconstruction;
- the Gate 1A execution contract is implemented without weakening its semantics,
  exclusions, or intent-to-measure denominator;
- zero silent divergence, with unsupported aliases, mutations, custom objects,
  and native state rejected explicitly; and
- p99 modeled host occupancy no more than 80% of the frozen host-memory budget,
  with stable transfer queues and no retrospective future knowledge.

Claims of serverless portability additionally require a published standard worker
image and measurements showing the fraction of intent-to-measure applications
that need no application-specific worker package, shared-library, or custom-kernel
installation. Worker image cold start and environment transfer are included in
the cold-path result.

Report `G_physical` on the preregistered supported subset and test `R_expert`
against its frozen noninferiority margin. Djinn need not be smaller than an expert
application checkpoint, but must show a material reduction in annotations,
application-specific code, setup effort, or correctness risk while preserving
the same recovery contract.

Failure outcome: narrow the contract, present the result as checkpoint tooling,
or stop. Do not begin a distributed runtime.

### Gate 3: End-to-end disaggregation value

Only a working multi-client prototype on real hardware can authorize the full
distributed runtime thesis. In held-out or prospectively collected workloads it
must show:

- at least 2x useful session density or an equivalent reduction in GPU-hours,
  with a confidence interval excluding 1x;
- p95 end-to-end latency within 20% of a dedicated baseline and within an
  application-specific absolute SLO;
- stable transfer and admission queues at the claimed load, including correlated
  resumptions;
- lower total resource cost after host memory, durable storage, network,
  compilation, and control-plane overhead; and
- correct fail-closed behavior under GPU loss, process loss, storage loss,
  cancellation, and version mismatch.

Trace replay may reject a design or identify a feasible region, but cannot pass
Gate 3 by itself. Failure outcome: do not claim end-to-end GPU disaggregation
value; retain any validated local mechanism as the narrower contribution.

## 16. Work Packages And Schedule

The full conditional protocol is an 18-20 week project with three coordinated engineering
workstreams. Multiple coding agents shorten implementation and environment setup;
they do not shorten scientific review, pilot observation, confirmation sampling,
exclusive-GPU measurements, or gate decisions. The minimal capsule and
distributed runtime remain post-census projects governed by Gates 1B and 2.
At protocol version 0.4, only Weeks 1-5 through the pilot decision are authorized.

### 16.1 Serial freeze points

| Freeze | Earliest point | Decision that becomes immutable |
|---|---|---|
| F0: scientific scope | Week 1 | Evidence axes, estimands, fixture truth, Gate 0A/0B criteria, supported v0 contract |
| F1: telemetry ABI | Week 1 | Record identifiers, schemas, enums, reason codes, artifact layout, adapter interface |
| F2: synthetic readiness | Week 2 | Gate 0A result and collector version used in the real-app pilot |
| F3: census protocol | Week 5-6 | Gate 0B result, enumerated frame, sampling manifest, reference configuration, thresholds, split |
| F4: confirmation lock | Week 11 | Selected class, estimators, multiplicity procedure, untouched confirmation manifest |
| F5: census decision | Week 15 | Gate 1A proceed, narrow, pivot, or stop decision |
| F5b: deployment-study decision | Post-census | Gate 1B proceed, narrow, or stop decision from paired traces |
| F6: mechanism authorization | Post-Gate 1B | Gate 2 decision after a separately planned local prototype |

F0, F1, F3, F4, and all gate decisions require the research lead's review. An
autonomous agent may prepare evidence but may not approve a freeze, change an
estimand after seeing outcomes, or reclassify an application to make a gate pass.

### 16.2 Parallel workstreams and ownership

After a two-day F0/F1 interface freeze, run these workstreams concurrently:

1. **Schema and methods:** record models, JSON Schema, reason codes, sampling
   manifests, design-weight calculations, estimators, and privacy redaction.
2. **Collector:** boundary API, supported root walker, live-storage records,
   view/alias accounting, synchronization, chunk comparison, and allocator
   summaries.
3. **Independent oracle and validation:** golden fixtures, property generation,
   paired replay, allocation-reuse tests, opaque-state tests, numerical policies,
   and divergence detection.
4. **Reproduction and adapters:** pin pilot environments, identify natural
   boundaries, document native state contracts, and implement thin adapters.

Use separate owners for collector implementation and correctness oracles. The
methods owner may consume collector artifacts but must not import Djinn lifecycle
labels or completed-trace fields into implementable-mode analysis. Do not modify
Djinn's existing classifier before its commit is frozen and the independent audit
in Section 9.5 is complete.

Suggested directory ownership, once implementation begins:

```text
state_census/schema/       research lead / schema owner
state_census/collector/    collector owner
state_census/oracles/      validation owner
tests/state_census/        validation owner
state_census/harness/      reproduction owner
state_census/adapters/     reproduction owner
state_census/analysis/     methods owner
state_census/manifests/    methods owner
state_census/simulator/    created only after Gate 1A
```

One integration owner reviews cross-directory changes. Parallel agents use small,
reviewable commits against F1; they do not edit this protocol concurrently.

### 16.3 Artifact and adapter contracts

Every attempt writes an immutable application/run directory containing:

```text
application.json
run.json
boundaries.parquet
storages.parquet
views.parquet
mutations.parquet
validation.json
privacy_report.json
```

Every record includes `schema_version`, `application_id`, `run_id`, and, where
applicable, `boundary_id` and `storage_record_id`. A schema migration is explicit;
collectors and analysis reject unknown incompatible versions.

The adapter API is limited to `prepare`, `validate`, `warmup`,
`enumerate_transitions`, `run_transition`, and `cleanup`, plus declarative roots,
entry points, RNG, and state schema. Adapters may expose application semantics but
may not supply lifecycle classifications, dirty-byte labels, or expected Djinn
benefit.

Before F2, integration tests cover golden alias/view/tied-storage cases, planted
mutation and RNG cases, reconstruction, allocator-address reuse, opaque custom
operations, failed-reproduction denominators, schema compatibility, repeat-run
determinism, privacy scanning, and a single-command fixture pipeline. Before F3,
add a leakage test proving implementable analysis cannot read future-trace fields,
plus an end-to-end pilot run from a fresh environment.

### 16.4 Execution schedule

**Weeks 1-2: interfaces and Gate 0A.** Complete F0/F1, implement the minimum
collector in parallel with schemas and independent fixtures, integrate, and run
Gate 0A.

**Weeks 2-5: real-application reproduction and Gate 0B.** Reproduce pilot
applications while collector validation continues; then implement adapters,
execute the integrated pilot, measure perturbation/privacy, and run Gate 0B.

**Week 6: protocol and sample freeze.** Revise the protocol from pilot evidence,
enumerate the primary frame, run the prospective power simulation, freeze the
sampling and reserve manifests, choose the deployment configuration, and complete
F3. Pilot results remain excluded from census estimates.

**Weeks 7-9: discovery.** Execute isolated pinned environments in parallel,
preserving every attempt and reason code. GPU timing jobs receive exclusive
measurement windows; CPU environment builds and non-timing probes may run
concurrently.

**Weeks 10-11: discovery analysis and F4.** Estimate the structural, contract,
and retrospective gaps; measure baselines; select up to three candidate classes
under a frozen discovery-only rule; and freeze their confirmation tests without
opening confirmation outcomes. Two adjusted class passes are required for the
broad result; one can support only Narrow.

**Weeks 12-14: confirmation.** Run the untouched sample, audit artifacts and
denominators, and execute the frozen estimators. Collection can fan out across
isolated workers, but retries follow preregistered rules and each application's
outcome is immutable.

**Week 15: Gate 1A.** Reconcile independent analysis reproduction, document
contradictory evidence, and sign the proceed, narrow, pivot, or stop decision.

**Weeks 16-18: conditional paired feasibility.** Only after a Gate 1A
proceed/narrow decision, collect paired state and temporal events on the selected
workloads, calibrate the actual memory hierarchy, run same-workload replay,
publish the phase diagram, and evaluate Gate 1B. Hybrid published-trace replay is
exploratory only. Write a separate Gate 2 prototype plan only after Gate 1B.

**Weeks 19-20: release and review buffer.** Reproduce headline tables from clean
artifacts, complete StateBench v0.1 and the decision memo, and absorb environment
or confirmation delays. This buffer cannot be used to add favorable post hoc
applications.

The optional campus study may proceed in parallel during Weeks 1-20 after IRB
approval and Gate 0B, but cannot delay or alter the open-corpus gates. The likely
critical path is application reproduction and exclusive GPU validation, not code
generation; add workers only when environments, storage, and GPU scheduling keep
their measurements isolated.

## 17. Reproducibility Requirements

Release, subject to licenses and IRB restrictions:

- collector source code;
- environment locks and container recipes;
- the frozen population, discovery, confirmation, and reserve manifests with
  selection probabilities and source references;
- inclusion, exclusion, and failure tables;
- anonymized metadata schemas;
- raw per-application measurements;
- the frozen confirmatory analysis code, exploratory analysis notebooks, and
  plotting scripts, clearly separated;
- trace-replay simulator;
- preregistration, timestamped protocol versions, and amendments; and
- hardware/software configuration reports.

Every headline number must be reproducible from released raw measurements with
one documented command or workflow. The release must preserve application-level
units, frame and stratum identifiers, denominator status, field-wise evidence,
classifier mode, and baseline recovery contract. When raw records cannot be
released, provide a public synthetic schema fixture and an independently audited
aggregate analysis.

## 18. Claim Policy

Permitted claims must match the evidence source:

- Named benchmark-frame results support state-structure and compatibility claims
  only for their frozen enumerated frames.
- Probability-sampled public notebook results support structural-yield claims only
  for the eligible lineages returned by the frozen query and snapshot.
- Published-trace replay joined to a different state corpus supports exploratory
  sensitivity and rejection analysis only. Confirmatory scheduling and cost
  projections require same-workload paired temporal/state evidence.
- Campus results support limited ecological validation.
- Only a probability-grounded deployed operational trace supports production
  population-rate claims.
- Retrospective-validated classification supports an opportunity bound, not
  a deployable byte, latency, or cost claim.
- Only an implemented mechanism supports checkpoint latency and correctness
  claims; only a multi-client hardware prototype supports end-to-end
  disaggregation claims.

Do not use any source to claim that all notebooks, agents, or PyTorch programs
share the observed behavior. A result that passes only after class selection or
in a constructed scenario is exploratory and cannot be promoted to a
confirmatory headline.

## 19. Immediate Action Items

Only the following items through Gate 0B are currently authorized. Later census,
simulation, and prototype items remain conditional on the written pilot decision.

- [ ] Complete F0: approve the primary enumerated-frame scope and literal query
      specification, supported v0 contract,
      field-wise evidence rules, and Gate 0A/0B criteria.
- [ ] Instantiate the reference, stress, and sensitivity configurations with
      actual hardware, measured links, cache/failure assumptions, traces, and SLOs.
- [ ] Complete F1: freeze the record schemas, reason codes, artifact layout,
      adapter API, privacy policy, and retrospective/implementable data firewall.
- [ ] Select and preregister 8-10 diverse pilot applications without inspecting
      their state outcomes; exclude them from the census frame.
- [ ] Assign separate schema/methods, collector, validation-oracle, and
      reproduction-adapter owners using Section 16's directory boundaries.
- [ ] Implement alias-aware live-storage accounting independently of current SRG
      code and build the uninstrumented timing path.
- [ ] Freeze the Djinn commit and specify the current-classifier confusion-matrix
      audit before changing lifecycle rules.
- [ ] Build property-based and adversarial fixtures for identity reuse, views,
      aliases, mutations, RNG, reconstruction, hidden native state, and failure.
- [ ] Run Gate 0A, integrate the independently validated collector, and execute
      the real-application pilot and Gate 0B before freezing the sample.
- [ ] After Gate 0B, enumerate source snapshots and queries; generate discovery,
      confirmation, and reserve manifests without hand-picking starter cases.
- [ ] Write the prospective sample-size simulation, including reproduction,
      design effect, lineage, class multiplicity, false-proceed, and power.
- [ ] Measure local D2H, H2D, device-to-device, and serialization bandwidth.
- [ ] Contact the NotebookOS authors about artifact and trace availability.
- [ ] Request an IRB determination for metadata-only campus collection.
- [ ] After an explicit Gate 0B expansion decision, run Gate 1A before the paired
      temporal study, Gate 1B before implementing any capsule, and Gate 2 before
      implementing a distributed state store.

## 20. References And Starting Corpora

- NotebookOS, ASPLOS 2026: <https://arxiv.org/html/2503.20591v2>
- TorchBench paper: <https://arxiv.org/abs/2304.14226>
- PyTorch compiler benchmark suites:
  <https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_performance_dashboard.html>
- Hugging Face notebooks:
  <https://huggingface.co/docs/transformers/main/notebooks>
- PyTorch export API:
  <https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/export/api_reference.html>
- Public notebook clone study: <https://arxiv.org/abs/2007.10146>
- Gandiva, OSDI 2018:
  <https://www.usenix.org/conference/osdi18/presentation/xiao>
- GCR, FAST 2026:
  <https://www.usenix.org/conference/fast26/presentation/zeng>
- Arca, OSDI 2026:
  <https://www.usenix.org/conference/osdi26/presentation/srivatsan>
