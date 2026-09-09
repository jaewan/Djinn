# Deep-research brief: Does a real application need Djinn's Tensor Process?

**Purpose:** Paste or attach this entire document to a web-enabled GPT Deep
Research session.

**Date:** 2026-08-22

**Research posture:** Independent application discovery and thesis evaluation,
not advocacy for Djinn. The current project verdict is
**`NO_DEFENSIBLE_ASPLOS_CORE`**. A correct final answer may be that no sufficiently
important application needs this abstraction.

---

## 1. Your role

Act as a skeptical, world-class research team combining expertise in:

- operating systems and distributed systems;
- PyTorch internals, compilation, dispatch, autograd, and tensor storage;
- GPU disaggregation and model serving;
- interactive and adaptive ML workflows;
- confidential and multi-tenant computation;
- programming systems and restricted execution; and
- ASPLOS/OSDI paper evaluation.

Your task is **not** to make Djinn publishable. Determine objectively whether
important, naturally occurring 2026 workflows need the abstraction described
below, whether Djinn is uniquely well matched to them, and whether the opportunity
is large enough to justify a new systems project.

Use extensive web research and your trained knowledge. Prefer primary sources:
papers, official documentation, public source code, issue reports containing actual
episodes, production reports, benchmarks, and operator-authored postmortems. Use
secondary sources only to locate primary evidence. Pin versions, dates, and URLs.

Reason deeply and iteratively in private. Do **not** output hidden chain-of-thought
or a stream-of-consciousness transcript. Instead, expose the parts another
researcher can audit:

- assumptions;
- evidence and citations;
- compact causal arguments;
- competing explanations;
- counterfactual results;
- uncertainty;
- disconfirming evidence; and
- explicit decision rules.

Do not ask the sponsor what applications they hope will win. Do not select a
workflow because Djinn happens to support it.

---

## 2. The high-level idea

Existing remote GPU systems usually expose one of these abstractions:

1. **Fixed model-serving APIs:** efficient and governable when the operation
   surface is known in advance.
2. **Explicit actor methods:** persistent GPU state behind methods written by the
   service or application author.
3. **Generic program shipping:** functions, closures, containers, or arbitrary
   Python run near persistent state.
4. **Remote notebooks/environments:** move the whole interactive Python process to
   the GPU host.
5. **Stateless compiled jobs:** submit a complete program and state boundary known
   before the job starts.
6. **Specialized deferred graphs:** for example, NNsight/NDIF for model
   interventions.

These systems cover most workloads. Djinn does **not** claim that persistent state,
changing programs, remote execution, lifecycle, caching, or weight sharing are
individually new.

Djinn explores a narrower middle point:

> How can an application execute changing PyTorch tensor programs over persistent
> remote GPU state without manually building a model-specific service, while
> retaining a declared subset of native tensor-storage semantics and a precise
> distributed failure contract?

The proposed abstraction is a **Tensor Process**:

> A location-independent execution context containing persistent tensor storage,
> executable PyTorch regions, and transactional identity. Ordinary PyTorch tensor
> programs execute near that state while preserving a declared subset of PyTorch
> value, metadata, view, alias, mutation, synchronization, and failure semantics.

Placement and transaction boundaries are explicit. Transparency is bounded to
admitted tensor computation inside a Tensor Process; it is not arbitrary Python or
an invisible remote CUDA device.

---

## 3. Intellectual lineage from Sprite

Sprite is an intellectual ancestor, not a novelty claim.

The Sprite Network Operating System attempted to make a network of workstations
behave like a single system: shared naming, a network file system, remote execution,
and process migration allowed storage and computation to be used across machines
without every application becoming a distributed application. Its migration work
used idle workstations and evicted migrated work when workstation owners returned.
In practice, migration commonly occurred at `exec`, a useful semantic boundary
because the old virtual-memory image did not need to move.

Primary Sprite sources:

- J. Ousterhout et al., *The Sprite Network Operating System*, UCB/CSD-87-359,
  1987: https://www2.eecs.berkeley.edu/Pubs/TechRpts/1987/6229.html
- F. Douglis and J. Ousterhout, *Transparent Process Migration: Design
  Alternatives and the Sprite Implementation*, 1991:
  https://web.stanford.edu/~ouster/cgi-bin/papers/migration-spe.pdf
- J. Ousterhout, *A Brief Retrospective on the Sprite Network Operating System*:
  https://web.stanford.edu/~ouster/cgi-bin/spriteRetrospective.php

Djinn transfers the following design lessons—not Sprite's implementation or its
novelty:

1. Put distribution in a reusable abstraction rather than every workload-specific
   RPC adapter.
2. Give resources stable, location-independent identities.
3. Account explicitly for every state class: transfer it, forward it, reconstruct
   it, or reject it.
4. Execute near state rather than forwarding every fine-grained operation.
5. Initially relocate only at committed semantic boundaries.
6. Transfer authority atomically; copying bytes is not ownership transfer.
7. Avoid residual dependencies on abandoned clients and old workers.
8. Separate mechanism from placement, eviction, and scheduling policy.
9. Measure whether a resource opportunity exists before building policy.
10. Extend the native ecosystem instead of reimplementing it.

For Djinn, Principle 10 means delegating tensor semantics, kernels, autograd, graph
capture, and compilation to PyTorch. Djinn should provide distributed identity,
state ownership, execution boundaries, and failure semantics—not maintain a second
PyTorch.

The analogy has limits. A Tensor Process is not a migrated Unix process, does not
move arbitrary Python or an active CUDA context, and does not promise a cluster-wide
single-system image. GPU pointers, streams, events, and CUDA graphs are local and
must be reconstructed or declared nonportable.

---

## 4. The prospective architecture

### 4.1 State model

The historical Text/Data/Stack names are retained as operational categories, not
automatically inferred novelty:

| Segment | Meaning | Initial treatment |
|---|---|---|
| **Text** | Immutable weights and artifacts | Content-addressed, shared and worker-cached; sharing alone is not novel |
| **Data** | Process-owned mutable tensor storage, optimizer state, RNG, and persistent intermediates | Versioned, transactionally published, optionally parked or relocated |
| **Stack** | Transaction-local activations and staged effects | Ephemeral; not authoritative until commit |

Views and aliases are descriptors over one authoritative storage identity:

```text
tensor ID, storage ID, view ID, storage version,
shape, stride, storage offset, dtype, logical device, layout
```

CUDA pointers and `_cdata` are never distributed identities.

### 4.2 Execution planes

Djinn proposes two complementary planes:

1. **Exact eager correctness plane.** A `RemoteTensor` wrapper uses exact
   `OpOverload` dispatch, executes native PyTorch once on the worker, and returns
   authoritative metadata, alias, mutation, version, and error receipts. This is a
   semantic oracle and graph-break fallback; per-operator network RPC is not the
   intended steady state.
2. **Compiled remote-region plane.** `djinn.compile` captures an ordinary
   function/module with PyTorch Dynamo/export/FakeTensor, binds exact schemas,
   aliases and guards, registers the region on the worker, and executes it in one
   request over remote handles. Native PyTorch/Inductor remains the execution
   engine. Graph breaks are explicit synchronization, continuation, materialization,
   or refusal points.

Training should initially execute forward, loss, backward, optimizer update, and
publication in one worker-side transaction rather than implement per-operation
distributed autograd.

### 4.3 Identity and failure model

A request should bind:

```text
process ID, authorization domain, generation, placement epoch,
transaction ID, request ID and content digest,
program/schema/guard identity, runtime and hardware identity,
input storage IDs and expected versions, and retained outputs
```

A receipt should bind inputs, written versions, output descriptors, exception
classification, commit/replay status, and worker identity.

The intended narrow guarantee is exactly-once **publication** of committed tensor
state under reply loss: an identical retry returns the committed receipt; reuse of
the same request ID with different content is refused. Arbitrary Python effects,
database writes, files, or external I/O are outside this guarantee unless separately
admitted.

A fresh authorized client should be able to attach after the original client exits.
Old generations and workers are fenced. Worker-process restart durability is not
currently claimed.

### 4.4 Trust branches

Evaluate these separately:

- **Trusted-program branch:** arbitrary Python could be shipped to a Ray actor or
  remote notebook. Djinn must therefore win on material integration cost,
  semantics, or performance—not merely syntax.
- **Admitted-program branch:** the provider accepts a bounded structured tensor
  program but forbids arbitrary client Python and complete containers. A real
  design would require a non-pickle wire format, exact schema admission, allocation
  and shape bounds, controlled RNG/custom operators, no callbacks or external I/O,
  bounded compilation, tenant authorization, and adversarial tests. FX/export is
  not automatically a security sandbox.

The admitted-program branch is the more distinctive hypothesis, but only if a real
workflow has that trust requirement.

---

## 5. Current implementation—not the aspirational system

Do not evaluate an imaginary finished Djinn.

The repository contains:

- a frozen executable Tensor Process reference state machine joining process,
  session, worker generation, program, artifact, runtime, configuration,
  capability, storage version, transaction, request, and receipt identities;
- a production vertical slice using `TensorProcessRuntime`, existing session and
  persistent-state machinery, `StorageGraph`, and a compiler-selective capsule;
- content-bound shared immutable Text;
- per-session versioned mutable Data with double-buffered staged execution and
  atomic publication;
- request-digest collision refusal and effect-free receipt replay;
- generation/session fencing, lease cleanup, and fresh-client attachment plants;
- native worker-side execution for a narrow exportable training capsule;
- local-loopback tests on an NVIDIA A40, including Tiny and ResNet-18 cases; and
- an exact contract/reference suite plus numerous failure plants.

The production slice has demonstrated some valuable engineering facts: shared Text
tokens across sessions, `R + 2ND` storage accounting on its construction, native
agreement on its admitted cases, atomic publication, and reply replay. It is not a
general Tensor Process implementation.

Important limitations:

- the historical `LazyTensor` frontend does not preserve view mutation and alias
  topology correctly;
- the exact eager `RemoteTensor` plane described above is not complete;
- current compiled execution covers a narrow declared/exportable subset;
- many identities exist in separate components rather than one universal
  authority path;
- persistent aliased storage graphs, autograd/RNG/custom-operator scope, graph
  breaks, and relocation are incomplete or prospective;
- no claim-bearing two-host deployment exists;
- sessions do not survive CUDA worker restart;
- arbitrary Python and external effects are outside exactly-once publication; and
- current CUDA-graph support is a local optimization, not portable process state.

The current implementation should be treated as a strong prototype and executable
specification, not as proof of application value.

---

## 6. Adverse evidence that must constrain the search

The project has already explored and rejected many attractive stories. Do not erase
or rename these negatives.

1. **Programmable Ray baseline.** On selected ASR and word-LM workloads, competent
   Ray implementations used less workload-specific trusted code than Djinn: 26 vs
   41 and 12 vs 33 lines under the frozen rule.
2. **H-LT1 canonical PyTorch programs.** Djinn's historical LazyTensor matched
   functional programs but failed mutation/view semantics. Ray matched native on
   all programs. On semantically valid programs, Ray also used less application
   code: 17 vs 20 at request sites and 18 vs 23 for complete integration.
3. **Activation intervention.** NNsight/NDIF is a strong specialized incumbent; a
   competent Ray actor retained adaptive state. The private retained state was too
   small to support a density thesis.
4. **Prompt-to-prompt diffusion.** The original 3.39 GB retained-state estimate was
   a 208x overcount. Canonical live state was about 15.9 MB, roughly 0.75% of the
   model, and the source/target work was pre-bundleable rather than naturally
   adaptive.
5. **AdaBN.** Privatizing `named_buffers() union requires_grad` exactly matched
   Djinn's derived writable set, isolation, and `R + 2ND` density slope. Compiler
   effects were unnecessary on that application.
6. **Effect-opportunity census.** A frozen 16-transaction torchvision population
   yielded zero material storage opportunities and zero scheduling-eligible
   boundaries; 13/16 were unsupported and remained in the denominator.
7. **Secure-model auditing.** A frozen population of 39 documented transactions
   across five sources produced 0/39 survivors. Adaptivity was common, but program
   variation, persistent named intermediate state, rejection of compact APIs, and a
   ban on Python/containers were absent.
8. **Protected-data workflows.** A frozen 12-transaction population across
   federated learning, clean rooms, and trusted research environments produced
   0/12 survivors. Typed computations, approved jobs, containers, notebooks, and
   artifact stores covered the documented workflows.
9. **Semantic residency/cache path.** Public Alibaba/Roboflow evidence showed real
   cache pressure but not a PyTorch-semantic action beyond explicit component
   identity. vLLM issue #40038 is a real stale CUDA-graph-address bug, but it is
   intra-worker capture hygiene, does not cross the Tensor Process boundary, and is
   better fixed with stable buffers, capture exclusion, or recapture. It is closed
   as unrelated to Djinn.
10. **Original OSDI claims.** Claims such as universal interception, 2,000+
    operators, arbitrary Python transparency, automatic SRG Text/Data/Stack
    classification, 70B on 24 GB, 80 agents, 3.21x TTFT, 3.1x switching,
    zero-overhead dormancy, and 99.7% skeletonization are withdrawn or unsupported
    on the current measured path.

What remains true but is not unique: GPU-free clients, persistent handles,
lifecycle and retry machinery, shared immutable weights, explicit parking, bounded
remote execution, and a precise reference failure contract.

Current project verdict:

> **No defensible ASPLOS core has been demonstrated.**

Your research may identify a new candidate worth prospectively testing. It may not
reinterpret these negative results as positive evidence.

---

## 7. Exact research question

Determine whether, in 2026, there are important naturally occurring workflows for
which a Tensor Process offers a **materially better total tradeoff** than the
strongest incumbent under equal trust, information, correctness, persistence, and
failure requirements.

The unit is a transaction:

```text
remote state S[i] + submitted program P[i]
    -> observed result R[i]
    -> independently selected next program P[i+1]
```

A strong opportunity requires all of these:

1. **Real adaptive boundary:** `P[i+1]` cannot be fully selected until `R[i]` is
   observed.
2. **Real program variation:** the operator graph, mutation behavior, or admitted
   effects change—not merely prompts, values, feature IDs, scales, shapes,
   datasets, or hyperparameters.
3. **Material persistent mutable/intermediate tensor state:** not merely immutable
   model weights or checkpointed values.
4. **No reasonable fixed/parameterized method surface:** explain why a compact API
   cannot cover the workflow.
5. **Load-bearing PyTorch storage semantics:** values alone are insufficient;
   views, aliases, mutation, storage versions, autograd/RNG state, or related
   semantics materially affect correctness or efficiency.
6. **Load-bearing distributed process semantics:** client exit/reconnect, request
   replay, ownership, cleanup, relocation, or failure behavior matters beyond an
   ordinary job.
7. **Concrete trust gap:** arbitrary remote Python and a complete approved
   container are unacceptable for this exact transaction, with primary policy or
   operator evidence.
8. **Enough work per admitted region:** execution can amortize a physical-network
   request without returning to per-operator RPC.

“Changing program + persistent state” is insufficient: a programmable actor already
provides that combination.

Use preliminary materiality guidance, not as a way to delete correctness cases:

- persistent state is material if it is at least 16 MiB, costs at least 50 ms to
  recompute/reload, or has a demonstrated correctness property that value
  checkpointing cannot preserve;
- a region is plausibly network-amortizable if device execution is at least 50 ms
  or approximately `1e11` operations, unless measured networking establishes a
  different threshold.

---

## 8. Search methodology

This is an **exploratory external study**, not a confirmatory paper experiment. Its
job is to identify candidates for a later prospective freeze, not to manufacture a
positive result.

### Phase 1: independently construct the landscape

Before scoring individual workflows, define a broad source frame from official
catalogs, recent systems/application papers, production platforms, and public
workflow documentation. Cover at least six independently motivated application
classes and at least 30 concrete transactions if the evidence permits.

Do not search only for Djinn-shaped phrases such as “persistent activation” or
“remote tensor process.” Start from application taxonomies and enumerate their
documented transactions. Preserve fixed, stateless, unsupported, and clearly
negative cases in the denominator.

Potential classes to investigate—without presuming any will survive—include:

- interactive scientific and differentiable simulation;
- adaptive optimization, inverse problems, and experiment steering;
- online learning, continual learning, and test-time adaptation;
- reinforcement-learning analysis or policy improvement loops;
- model editing, mechanistic interpretability, and model auditing beyond the
  already scored methods;
- privacy-governed code-to-data or code-to-model execution;
- robotics/perception pipelines with persistent learned state;
- personalized models or adapters with interactive mutation;
- differentiable rendering, geometry, and design tools;
- distributed training/debugging and optimizer-state inspection;
- autonomous systems that synthesize tensor programs rather than prompts; and
- provider platforms exposing controlled user-defined tensor computation.

Do not re-admit activation intervention, canonical prompt-to-prompt, AdaBN, or the
already scored audit/protected-data methods unless genuinely new primary evidence
changes a frozen fact.

### Phase 2: reconstruct transactions

For every serious candidate, reconstruct:

- who chooses `P[i]` and `P[i+1]`;
- the observed result that crosses the adaptive boundary;
- representative operator/effect differences between programs;
- exact persistent tensor identities, sizes, aliases, ownership, and lifetime;
- whether state can be egressed, recomputed, checkpointed, or represented by
  values/IDs;
- region compute and synchronization points;
- trust owner and prohibited execution mechanisms;
- reconnect, retry, replay, cleanup, and failure requirements; and
- what engineers do today.

Silence is `UNKNOWN`, never positive evidence. A candidate with one load-bearing
unknown does not survive.

### Phase 3: strongest-incumbent substitution

For each candidate, test all relevant alternatives:

- fixed API;
- parameterized method or DSL;
- registered algorithm/plugin;
- stateful Ray/Monarch-style actor;
- remote notebook or development environment;
- approved job or complete container;
- model-serving cache/session API;
- NNsight/NDIF or another specialized system;
- distributed tensor/remote-object interface;
- checkpoint plus object store; and
- a restricted-program service with the same admission policy.

Do not compare a restricted Djinn arm only with arbitrary-code Ray and call the
trust difference a win. Compare equal-trust systems.

### Phase 4: architecture fit

For every apparent survivor, classify each required mechanism as:

- already implemented and tested in current Djinn;
- present only in the reference model;
- prospective but naturally part of the architecture;
- application-specific addition;
- unrelated new subsystem; or
- contradiction of the architecture.

Reject a candidate as a Djinn opportunity if serving it would turn the project into
a model server, arbitrary Python sandbox, CUDA-graph cache, distributed database,
workflow engine, or another unrelated system. Prefer an elegant small composition
over a Frankenstein architecture.

---

## 9. Mandatory thought experiments

Apply these adversarially to every top candidate. Report the outcome, not private
deliberation.

1. **Bundle test:** Could all candidate programs and branches be submitted in one
   job before execution? If yes, the adaptive boundary is not load-bearing.
2. **Ten-method test:** Could approximately ten stable operations plus parameters
   express the workflow? If yes, explain why a fixed API is unreasonable—or reject.
3. **Actor test:** Give a competent actor persistent state and one generic admitted
   `execute(program, handles)` method. What remains unique?
4. **Notebook/container test:** If the whole Python process runs near the GPU, what
   concrete trust, governance, deployment, or usability requirement remains unmet?
5. **State-removal test:** Delete the live remote intermediate and replace it with
   egress, recomputation, or checkpoint/load. What measured or documented property
   breaks?
6. **Semantic-erasure test:** Preserve tensor values but erase views, aliases,
   storage identity, and mutation versions. Does the real application become wrong
   or materially worse?
7. **Client-death test:** Kill the submitting client between `R[i]` and `P[i+1]`.
   Does a fresh client genuinely need to resume the same tensor state?
8. **Explicit-metadata test:** Give the incumbent model ID, version, content hash,
   configuration, state key, and all application-visible metadata. Does PyTorch
   storage identity still change an action?
9. **Local-fix test:** Can a small application- or framework-local repair solve the
   problem more directly than a Tensor Process?
10. **Network test:** Place client and worker on separate hosts. Does the useful
    region remain coarse, or does Python control force fine-grained synchronization?
11. **Sprite residual-dependency test:** After the client or old worker disappears,
    what hidden “home machine,” callback, pointer, file descriptor, or Python object
    is still required?
12. **Scale-consequence test:** If the mechanism works, what changes at system
    scale—correctness, bindable sessions, copied bytes, recovery, goodput, p99, or
    developer effort? A pleasant API alone is insufficient.

For the strongest candidate, also conduct a red-team thought experiment in which a
reviewer is allowed to redesign the incumbent competently rather than accept its
current accidental limitations.

---

## 10. Decision standard

Classify each transaction using:

- `VERIFIED_YES`
- `VERIFIED_NO`
- `INDETERMINATE`
- `NOT_APPLICABLE`

A transaction survives only when all eight requirements in Section 7 are
`VERIFIED_YES` from direct evidence or a tightly supported inference clearly marked
as such.

Overall conclusions:

- **`STRONG_OPPORTUNITY`**: at least two workflows from different independently
  motivated classes survive, at least one needs the admitted-program trust model,
  the current architecture fits without becoming a different system, and a
  competent incumbent leaves a material gap.
- **`NARROW_OPPORTUNITY`**: one workflow survives or the opportunity is confined to
  one organization/specialized setting. Worth a focused prototype, not a broad
  Tensor Process claim.
- **`HYPOTHESIS_ONLY`**: plausible constructed episodes exist but direct external
  workflow evidence is missing.
- **`NO_APPLICATION_CORE`**: no candidate survives; recommend stopping rather than
  expanding the search until something favorable appears.
- **`INDETERMINATE`**: evidence gaps genuinely prevent a conclusion; identify the
  smallest decision-changing artifact and who could provide it.

Do not resolve an inconclusive case by which way the numbers or intuition lean.

---

## 11. Required output

Produce a rigorous report with these sections.

### A. Executive verdict

State one overall conclusion, confidence, and the three most decision-relevant
facts. Say directly whether Djinn should be developed, narrowed, redesigned, or
stopped.

### B. Djinn thesis reconstruction

In your own words, explain:

- the Sprite-to-Tensor-Process lineage;
- the problem Djinn is trying to solve;
- what is and is not claimed;
- the current architecture;
- the implementation gap; and
- why the negative evidence is consequential.

Correct any conceptual error in this brief using cited primary evidence.

### C. 2026 ecosystem map

Give a table of application classes, sources, concrete transaction counts, dominant
incumbents, and why each class is promising or structurally unlikely.

### D. Transaction scorecard

For every serious candidate, report all eight criteria, evidence status, strongest
incumbent, first failure, and disposition. Keep rejected cases visible.

### E. Deep reconstructions

For the five strongest candidates—or all if fewer than five—provide:

```text
S[i] + P[i] -> R[i] -> P[i+1]
```

with actual program differences, state identity/topology/size, ownership, trust,
failure behavior, region size, and present-day engineering practice.

### F. Incumbent and novelty analysis

Compare Djinn with the strongest systems actually applicable to each workflow.
Distinguish:

- computational coverage;
- trust and admission;
- programming effort;
- tensor semantic fidelity;
- persistence and failure semantics;
- performance and resource consequences; and
- deployment maturity.

### G. Thought-experiment results

Provide a compact matrix for the twelve mandatory tests. Highlight candidates that
survive only because an incumbent was artificially weakened.

### H. Architecture-fit and elegance review

For each survivor, map requirements to current/prospective/unrelated Djinn
mechanisms. State whether supporting it strengthens the Tensor Process or creates a
Frankenstein.

### I. Impact assessment

Estimate realistic beneficiaries, deployment settings, frequency, scale, adoption
barriers, and what the community gains. Separate a useful open-source runtime from
an ASPLOS-scale intellectual contribution.

### J. Next experiment—or stop

If a candidate survives, propose exactly one cheapest decisive experiment:

- prospectively selected application and pinned source;
- precise hypothesis and falsifiers;
- strongest equal-information/equal-trust baseline;
- semantic oracle;
- material metrics and thresholds;
- required implementation only;
- stop conditions; and
- evidence that must precede GPU rental or external collaboration.

If none survives, say **stop**. Do not recommend another generic catalog, broad
runtime repair, two-host benchmark, scheduler, or paper polish.

### K. Claim ledger

List:

- claims permitted by the evidence;
- claims forbidden by the evidence;
- unresolved hypotheses; and
- exact primary citations supporting every load-bearing conclusion.

---

## 12. Quality controls

Before finalizing, perform these checks:

1. Did you mistake parameter variation for program variation?
2. Did you mistake immutable weights for persistent application state?
3. Did you assume “proprietary” means Python/containers are forbidden?
4. Did you compare against a toy actor rather than a reusable facade/service?
5. Did you count shared mathematical work differently between arms?
6. Did you invent an idle interval or adaptive boundary?
7. Did you select a proposed optimization rather than a documented workflow?
8. Did you infer materiality from tensor size without a systems consequence?
9. Did you treat unsupported coverage as permission to redraw?
10. Did you turn a local framework bug into a Djinn opportunity without
    architecture fit?
11. Did you claim prevalence from a GitHub issue or anecdote?
12. Did you hide negative candidates or prior Djinn failures?
13. Would a skeptical ASPLOS reviewer accept the strongest incumbent?
14. If Djinn disappeared, could ordinary PyTorch plus an actor, job, API, or
    notebook solve the workflow with comparable guarantees?

If any answer reveals bias or missing evidence, revise the score rather than add
supporting rhetoric.

---

## 13. Optional repository reading, if available

Treat documents in this order:

1. `DJINN_TENSOR_PROCESS_ARCHITECTURE_V1.md` — canonical prospective architecture.
2. `experiments/asplos_osdi_salvage_inventory_v1.md` — current
   `NO_DEFENSIBLE_ASPLOS_CORE` decision.
3. `experiments/asplos_lazytensor_hlt1_results_v1_3.md` — mutation/alias and Ray
   comparison.
4. `DJINN_G4_RAY_SUBSTITUTION_RESULTS.md` — competent actor comparison.
5. `experiments/asplos_tensor_process_vertical_slice_results_v1.md` — implemented
   production slice.
6. `experiments/asplos_tensor_process_ei_all_buffers_results_v1.md` — AdaBN
   all-buffers tie.
7. `experiments/asplos_tensor_process_effect_opportunity_census_results_v1.md` —
   effects novelty kill.
8. Secure-audit branch `research/g0-secure-model-audit` at `e4107b0` — 0/39.
9. Protected-data branch `research/g0-protected-data` at `e4ce777` — 0/12.
10. External-evidence branch `research/external-workload-evidence` at `a467937` —
    H6 unrelated, crawl cancelled.
11. `djinn/core/tensor_process.py`, `djinn/server/tensor_process_runtime.py`, and
    `djinn/core/tensor_process_wire.py` — reference and vertical-slice code.

Historical OSDI prose is not current claim authority. Legacy `LazyTensor`, SRG,
ring, and automatic lifecycle documents are historical unless the canonical
architecture explicitly retains an idea.

---

## Final instruction

Be willing to conclude that the Tensor Process is elegant but unnecessary. Be
equally willing to identify a narrow real opportunity if primary evidence survives
every incumbent and thought experiment. Optimize for a decision that prevents the
research team from spending another year on a mechanism without a workload—not for
an exciting narrative.
