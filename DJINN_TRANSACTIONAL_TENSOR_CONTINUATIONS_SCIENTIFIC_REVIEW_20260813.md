# Djinn after the A40 campaign: scientific review and research decision memo

Date: 2026-08-13 UTC  
Status: research decision memo; not a frozen protocol, paper claim ledger, or
substitute for the sealed artifacts  
Evidence cutoff: repository HEAD
`97687ee7a071af92c4c7852f461955406c2b1eb6`, plus the sealed artifacts named
below. Older experiments retain their own recorded commits. The working tree
was already dirty when this memo was created, so an unsealed source edit is not
treated as experimental evidence.

## 1. Purpose and rules of interpretation

This memo records the critical review that followed the A40 campaign. Its
purpose is to prevent a future session from converting narrow observations
into broad claims, forgetting the strongest alternatives, or investing in a
mechanism before establishing that a consequential workload needs it.

The discussion uses the following evidence labels:

- **Observed (O):** directly recorded in a sealed artifact, a frozen protocol,
  or inspected source code.
- **Derived (D):** arithmetic or logical consequence of stated observations
  and assumptions. A derivation is not a new measurement.
- **Interpretation (I):** the most defensible explanation of the evidence, but
  not uniquely entailed by it.
- **Hypothesis (H):** a prospective claim that still needs a frozen test.
- **Planning assumption (A):** an illustrative parameter used to decide which
  experiment is worth running. It must be replaced by a workload census.
- **Falsifier (F):** an outcome that narrows or kills the associated claim.

All future summaries should preserve these distinctions. In particular:

1. A successful mechanism test is not evidence of application prevalence.
2. Reclaimed allocator bytes are not automatically schedulable HBM.
3. A supported concurrency point is not a capacity boundary.
4. A one-trial application demonstration is not a population result.
5. A weaker baseline cannot establish value over the strongest practical
   alternative.
6. Failure-closed behavior is valuable correctness evidence, but it is not a
   successful application.
7. Preprints and open RFCs establish that a problem is active and that a
   competing direction exists; their reported results are not independently
   validated here.

## 2. Executive decision

### 2.1 What the current work is

**O:** The A40 campaign produced unusually strong provenance, failure
retention, exact checkpointing, cleanup evidence, and claim discipline. The
working paper ledger is `ASPLOS_A40_CLAIM_EVIDENCE_LEDGER.md`, but it is
untracked at this cutoff and its C2b/C3 wording is superseded by Sections 4 and
15 of this memo until amended and sealed. Its automatic-lifecycle addendum is
superseded by the terminal result now recorded in
`ASPLOS_A40_AUTOMATIC_LIFECYCLE_RESULTS.md` at HEAD. The terminal experimental
commit is `a2ce67d`, described in Section 3.

**I:** The defensible current description is:

> Djinn is a carefully engineered, GPU-free client and stateful tensor-RPC
> runtime for a declared PyTorch subset, with explicit worker-resident state,
> phase-directed parking, scoped ownership, fail-closed boundaries, and typed
> overload behavior.

That is real engineering and useful evidence. It is not yet evidence for a new
general Tensor Process abstraction, transparent PyTorch execution, automatic
lifecycle management, secure multi-tenancy, transactional recovery, maximum
density, or favorable GPU economics.

### 2.2 What the current work is not yet

The original research plan said an H1 rule must be frozen before outcomes were
inspected. Its stated provisional candidate required at least three successful
applications across at least two workload classes, at least 75% application
completion, at most one engineer-day of integration per application, at least
50% less workload-specific adapter code than the strongest practical
alternative, and a class-specific SLO
(`DJINN_DESIGN_AND_RESEARCH_PLAN.md:46-62`). No later frozen replacement was
located in the reviewed evidence. The present application matrix has two
supported cells and one fail-closed CLIP cell: two of three, or 66.7%.

**D:** The plan's stated prospective H1 candidate is therefore not met. Failure
closure is scientifically useful, but counting the unsupported CLIP cell as a
success would violate that candidate. The absence of a clearly recorded final
freeze is itself a protocol gap; it is not permission to choose a weaker rule
after seeing the matrix.

The H3 candidate also remains unmet. It requires either at least 1.25x SLO
goodput or at least a 25% reduction in prospectively selected bytes moved or
GPU-hours, a lower
95% confidence bound above no improvement, protected tail latency, two
independent workload lineages, and zero silent divergence
(`DJINN_DESIGN_AND_RESEARCH_PLAN.md:89-114`). No current experiment establishes
that end-to-end economic result.

**I:** The narrowed paper package may be appropriate as an honest engineering,
artifact, or workshop contribution. As a high-impact ASPLOS systems thesis it
is at substantial risk: the current activation example overlaps a direct
system, the explicit-state example is synthetic and static, and no strong
alternative or end-to-end economic win has been defeated.

### 2.3 Decision precedence and two work streams

This memo is a critical reassessment of the evidence, not a claim that the
existing paper assets vanished. It **supersedes the strategic confidence** in
`ASPLOS_A40_STOP_GO_20260813.md` but does not invalidate its narrow measurements
or authorize silent changes to the paper.

Use two explicit work streams:

1. **Current narrow paper:** preserve and, if desired, finish the honest
   GPU-free-client/stateful-tensor-RPC paper with the corrections in Section 4.
   Treat it as a scoped engineering/artifact submission; do not wait for a
   multi-month transactional program unless the submission strategy is changed.
2. **Successor research program:** treat versioned tensor-state transitions and
   eventual COW fork as a new, prospectively gated project. Reassess an ASPLOS-
   scale abstraction claim only after the natural-state census, semantically
   equivalent actor baseline, and one positive end-to-end pressure pilot.

Thus the old memo's operational “GO for assembling the narrowed paper” may
continue, but its implication that the current evidence is already a strong
ASPLOS systems thesis is not the recommendation of this review.

### 2.4 The research hypothesis that survives the review

The most promising direction is narrower than “remote PyTorch” and stronger
than “persistent handles”:

> **Transactional tensor continuations:** explicit, versioned, non-KV tensor
> state that evolves atomically on a worker across application waits, can be
> parked and resumed under pressure, and can later be forked through explicit
> copy-on-write snapshots, with generation-, epoch-, and operation-scoped
> receipts.

This is a **hypothesis**, not a present contribution. The term “continuation”
must initially mean a versioned tensor-heap continuation—not an arbitrary
Python process snapshot, program counter, external side effects, or transparent
recovery of all aliases.

The irreducibly tensor-specific candidate is a transition of the form:

```text
T(program_digest, state_version, input, RNG_state)
  -> (new_state_version, output_handles, commit_receipt)
```

It executes over worker-owned GPU storage, publishes the new immutable state
version, outputs, and receipt at one CUDA-event-safe linearization point,
retains old versions until all device borrows complete, and may change
placement without state egress to the client. “Transactional” initially means
a **generation-scoped linearizable conditional update of one mutable state**.
It does not mean ACID durability, multi-object serializability, or exactly-once
external effects. If a frozen actor plus an ordinary transactional metadata
service and `torch.compile` implements this with comparable code and economics,
the abstraction claim fails.

### 2.5 Why this direction matters in the 2026 landscape

**O:** Current primary sources independently point toward session- or
workflow-level state as a first-class systems problem:

- SAGA frames an entire agent workflow, rather than each inference call, as
  the scheduling unit.
- Leyline proposes policy-directed mutation of agentic KV state.
- An open vLLM RFC proposes `session_id` and content-derived
  `continuation_id` coordinates for session-centric KV orchestration. It is an
  open proposal, not established vLLM behavior.
- FlashRT represents persistent-state scopes in real-time multimodal
  deployment IRs.
- the Persistent Computational State preprint argues for session-centric
  snapshot/restore in generative world models.

**I:** These sources validate the problem while increasing novelty pressure.
KV-specific agent state is becoming crowded. Djinn should not compete as
another KV-cache manager. The possible opening is a general, restricted, and
transactional contract for **non-KV state spanning heterogeneous tensor
programs and application waits**, with stronger semantics than a hand-written
actor.

## 3. Current evidence ledger: what is actually established

The entries below deliberately state the experimental unit and the strongest
qualification beside every result.

| Result | Direct evidence | What it establishes | What it does not establish |
|---|---|---|---|
| CPU-only client footprint | `artifacts/asplos/a40_job6_client_footprint_20260811_31ba3f0/` | **O:** one offline census measured 1,047,279,528 client bytes versus 7,066,923,082 server bytes under `site-packages`, a 6.748x ratio; the client used PyTorch `2.8.0+cpu`, saw zero CUDA devices, and loaded no `djinn.server` module. | A matched advantage over HTTP, Ray, NNsight, or another CPU client; image download size; deployment cost; a population estimate. Much of the difference is CUDA PyTorch and NVIDIA library closure. |
| Warm-worker join | `artifacts/asplos/a40_job6_coldstart_gpt2xl_t20_20260811_31ba3f0/` | **O:** 20/20 sequential fresh CPU processes joined one warm GPT-2-XL worker and completed a forward; p50 was 1,220.454 ms and interpolated p95 1,236.559 ms. | Worker/model cold start; independent host-cache trials; a matched alternative; load sensitivity. The 20 processes share a worker and OS page cache and are not 20 worker generations. |
| Activation capture and patch | `artifacts/asplos/a40_job5_activation_intervention_20260811_b9509b0/` | **O:** one pinned DistilGPT-2 trial captured a 7,680-byte activation; capture and identity-patch errors were 0; cross-prompt patched logits were within the declared fp16 tolerance with matching top-5; a foreign session was refused and the handle closed. | General activation tooling, multi-model breadth, a population error distribution, security, or novelty over NNsight/NDIF. |
| Explicit-state transform and parking | `artifacts/asplos/a40_job5_streaming_state_64mib_20260811_b9509b0/` and `artifacts/asplos/a40_job6_state_baselines_t{00..04}_20260811_c3a651e/` | **O:** the explicit 64 MiB state was consumed worker-side; phase-directed parking changed the minimum sampled, store-accounted state-resident bytes from 64 MiB to zero. Across five paired fresh-worker trials, the median of arm trial-medians was 12.739 ms for Djinn restore and 684.536 ms for client re-upload; the client-offload state-management counter was 738,197,504 bytes (704 MiB). The harness used the same fixed arm order—resident, Djinn park, client offload—in every trial, so these timing contrasts are paired descriptive observations and remain order-confounded. | Evolving recurrent state; complete remote-output exactness; total wire traffic; advantage over a competent server-local pinned-host actor; extra admitted work; goodput or GPU-hour savings; an order-randomized causal performance contrast. |
| Supported concurrency point | `artifacts/asplos/a40_job2v7_sustained_n034_t{00..19}_seed*_83d844b/` | **O:** the frozen N=34 A40 workload passed 20/20 fresh-worker cohorts: 680/680 clients, 7,480/7,480 exact checkpoints, clean termination and cleanup. Conditional on a common-probability binomial model in which fresh-generation trials are independent and identically distributed Bernoulli draws from the declared trial population, the exact trial-success 95% Clopper-Pearson lower bound is 0.8315665. | Maximum capacity, density, economics, other models/GPUs, or a competitive serving result. The trial—not each correlated client—is the inferential unit; the interval does not imply reliability outside the declared trial population. |
| Typed overload observation | `artifacts/asplos/a40_job2v7_overload_n055_seed2026081099_83d844b/` | **O:** in one N=55 cohort, all 55 clients received typed `RESOURCE_EXHAUSTED` with reason `physical_hbm_reservation`; the worker survived and cleanup was quiescent. | A stable rejection boundary or failure probability. It is one observation. |
| Ring/weight-streaming audit | `artifacts/asplos/a40_job6_ring_path_audit_gpt2xl_20260811_c3a651e/` | **O:** zero expected parameters were bound to the ring and zero placeholders were installed. | Any weight-streaming or resident-fraction benefit. This negative result correctly removed the mechanism from the paper. |
| Bounded automatic lifecycle | frozen v1 protocol; historical `5b6dedc` diagnostic; terminal `artifacts/asplos/a40_auto_lifecycle_*_20260813_a2ce67d/` | **O:** at `5b6dedc`, an isolated executor produced five exact receipts on one known alias-free graph, reporting 536,936,448 bytes reclaimed and 268,435,456 bytes reused. Later review showed that strict export cannot prove absence of Python effects and that attempting export can itself perform them. Commit `31cb1f0` stopped public preparation before export; `a2ce67d` also closed direct-construction bypasses. Its final mechanism gate is intentionally failed (`managed=false`, zero reclamation/reuse, `python_effects_unprovable`). The selected MLP has 452,984,832 bytes (432 MiB) of graph-local candidate storage: 0 proven, all Unknown. The 12 MiB output escape root explains why the candidate denominator is not the 444 MiB of all call-produced storage. All six final artifact manifests pass. | The `5b6dedc` result is a rejected exact-graph diagnostic, not evidence of a sound admitted program class. The terminal outcome is proof-and-coverage failure. There is no automatic-lifecycle paper claim or comparative result. |

The earlier automatic-lifecycle suites genuinely ran 100 generated cases per
family, but a newly added Python-retention family exposed a missing firewall
condition. They remain useful diagnostics of the known cases, not authoritative
evidence that the old managed subset was sound. The terminal `a2ce67d` artifacts
instead establish conservative refusal: the managed path is disabled, the
mechanism gate fails, fallback is exact, and the tested cases make zero unsafe
managed decisions.

### 3.1 Evidence lineage and retained invalid results

The final v7 concurrency result is credible partly because red-team review
invalidated and retained the earlier result instead of rationalizing it.

**O:** the Job 2 v1 campaign at commit `4e14a18` checked only client `c00`'s
initial prefill signature, created approximately `2N` KV sessions through an
execution-based preregistration path, discarded typed overload metadata, and
allowed restore OOMs before admission. Its N=144 hard stop remains useful
negative evidence of failure, but v1 cannot establish a clean operating
envelope or full-cohort post-restore equivalence.

**O:** the repair sequence found an additional semantic defect: the
`HybridExecutor` silently trimmed cached multi-token continuations and their
attention masks to one token. Commit `c69033d` removed that mutation. The
prospective v7 protocol then checked eleven resident-reference signatures for
every client and used one real KV session per client before the 20-trial N=34
campaign. The full lineage is in `ASPLOS_A40_JOB2_RESULTS.md:72-120`.

This history is scientifically important: a plausible-looking completion ACK
and one client's prefill signature did not rule out silent state loss. Future
state campaigns must make complete oracle coverage an explicit denominator.

The transfer provenance also retains one bounded caveat. The supplementary
`Djinn_additional_worktrees_20260810.tar.gz` and its sidecar were verified, and
the restored Git bundle/overlay were checked. The original main-transfer
archive and sidecar were unavailable during the first audit, so their checksum
was not independently repeated. Do not describe that missing archive link as
verified; see `ASPLOS_A40_CONTINUATION_20260813.md:180-199`.

## 4. Corrections required in the current narrative

### 4.1 The explicit-state correctness oracle is sampled remotely

**O:** `scripts/asplos_state_baselines.py:205-220` materializes all 16,777,216
float32 result elements but checks only `result[:1024]` against the expected
value. The independently constructed local reference hashes the full result at
`scripts/asplos_state_baselines.py:309-320`; it does not hash or compare the
full remote result.

**I:** “All 15 remote results were exact” is stronger than the recorded oracle.
The evidence supports “all 15 sampled 1,024-element checks passed, with the
reported full shape.” Because every full output already crosses the boundary,
full hashing would require no additional network transfer and could be placed
outside the timed interval, although it still has CPU and wall-time cost.

Required correction:

- amend C2b/C3 prose in `ASPLOS_A40_CLAIM_EVIDENCE_LEDGER.md` before using it
  in a paper;
- rerun with a full native-task oracle (`torch.equal` when exactness is expected,
  otherwise a prospectively justified tolerance plus full-tensor error/hash
  evidence);
- treat a missing full-result signature as a failed checkpoint.

### 4.2 The current byte counter is not total traffic

**O:** `client_state_bytes` is incremented for state creation, client reads,
and re-persistence (`scripts/asplos_state_baselines.py:146-201`). It excludes
the full 64 MiB result materialized in every one of five rounds
(`scripts/asplos_state_baselines.py:205-210`).

**D:** Counting lower-bound tensor payloads and excluding protocol framing,
serialization overhead, and TCP retransmission:

- resident: 64 MiB initial upload + 5 x 64 MiB results = **384 MiB**;
- Djinn park: 64 MiB initial upload + 5 x 64 MiB results = **384 MiB**;
- client offload: 704 MiB reported state-management payload + 5 x 64 MiB
  results = **1,024 MiB**.

These are derived payload totals, not measured wire bytes. The present claim
must say “state-management bytes,” not “total bytes crossing the client
boundary.” Future trials must instrument bytes in both directions at the
transport layer and report framing separately from tensor payload.

The corresponding lower-bound **internal** host/device payload is different.
Under the five-round implementation, resident execution incurs approximately
384 MiB of bidirectional host/device payload: 64 MiB initial H2D placement plus
320 MiB of result D2H payload. Both Djinn parking and client offload incur
approximately 1,024 MiB across host/device directions: five 64 MiB parks, five
restores/uploads, five results, and the initial placement. These are source-
derived payload counts, not DMA measurements, and exact staging paths may add
copies. Djinn therefore saves client/network state traffic relative to client
offload; it does not eliminate the fundamental PCIe movement. A competent
server-local pinned-host actor should have comparable fundamental copy volume.

### 4.3 The “streaming state” workload is static

**O:** every round applies `state * 2` to the same persisted seed tensor. The
worker result is returned to the client but is never transactionally installed
as the next state (`scripts/asplos_state_baselines.py:155-223`). Current
`borrow_for_execution` returns the live mutable tensor and requires callers to
treat it as read-only; immutability is not technically enforced. `.write()` is
a separate replacement operation (`djinn/server/persistent_state_store.py:234-312`).

**I:** This proves parking and worker-local consumption of explicit static
state. It does not prove recurrent evolution, streaming state, or a persistent
computation. Rename it “explicit-state transform” until a worker-computed
result can atomically become version `v+1` without egress.

### 4.4 Activation intervention is not a unique application claim

**O:** NNsight/NDIF officially documents remote execution without a local GPU,
selective result transfer, remote sessions, multi-step traces, and the exact
cross-prompt activation-capture/patch pattern. Its ICLR 2025 paper predates this
campaign.

**I:** A completion-only endpoint is a straw comparison for this application.
NNsight/NDIF is the strongest direct baseline. Activation intervention can
remain a compatibility test or a study of isolation/traffic, but it cannot be
the headline novelty absent a direct comparison.

Required direct comparison:

- identical model, prompts, layers, positions, and numerical oracle;
- CPU-client and server dependency footprint;
- client code, server customization, integration time, and trusted code;
- result and activation traffic, p50/p95/p99 latency, and supported model
  breadth;
- persistence across independent invocations, quota/ownership behavior,
  failure semantics, and cleanup.

### 4.5 Footprint and cold-start results are descriptive

The footprint ratio compares two complete environments, so it largely measures
the absence of CUDA PyTorch and NVIDIA libraries. Rebuild matched, locked
clients for Djinn, NNsight, Ray, and a conventional HTTP/gRPC client. Report
wheel/container download size, installed unique bytes, dependency closure, and
SBOM; do not imply that all 6.748x is caused by the Djinn abstraction.

The warm-worker join result is useful for UX but has no matched baseline and
shares one warm worker and OS cache. A future study should use nested
fresh-worker cohorts, randomize client arms within each worker generation, and
separate import, connection, registration, first operation, and actual model
load. Do not treat correlated processes as independent infrastructure trials.

### 4.6 N=34 is repeatability, not density or economics

The N=34 campaign is strong crash-inclusive repeatability evidence for one
fixed workload. It has one model, one A40, one scheduler design, and a loose
120-second SLO relative to observed completion. Without vLLM/SGLang, resident,
or application-server baselines it cannot establish competitive density,
goodput, or cost. Continue to say “supported point N=34.”

### 4.7 Automatic graph-local lifecycle is compiler territory unless shown otherwise

**O:** the v1 comparative study first stopped prospectively after realistic
coverage failed. Subsequent red-team review found a stronger soundness problem:
strict export can execute and cannot prove the absence of Python side effects
such as retaining a tensor in a list. Commit `31cb1f0` stops public preparation
before export, and `a2ce67d` seals the direct-construction path; both emit
`python_effects_unprovable` rather than admitting managed execution.
Therefore no eager/manual/automatic performance result or sound admitted
program class exists.

If this line is revisited, the frozen v2 baseline set must include:

1. ordinary eager execution with application references scoped normally;
2. the unmodified exported program or FX `GraphModule`;
3. `torch.fx.Interpreter` with dead-value garbage collection;
4. a manually last-use-released implementation;
5. `torch.compile(fullgraph=True, backend="inductor")`, reporting cold compile
   separately and comparing warmed execution;
6. the bounded executor, only after it is on the production Djinn path.

The historical `5b6dedc` `sin/sum/cos` diagnostic reported exact output plus
allocator-local reference release and reuse for that exact known graph. It was designed to
expose retained eager Python locals, and it did not establish that arbitrary
submitted modules were side-effect free. A compiler can fuse operations,
eliminate values, or plan buffers, so eager alone would also manufacture an
easy win. Any future positive result requires a different, audited functional-
program boundary and matters only if Djinn adds a remote-specific
admission/resource certificate, ownership guarantee, or cross-invocation state
decision beyond ordinary compiler liveness.

Per the original plan, automatic lifecycle must not become a critical
dependency for the ASPLOS submission (`DJINN_DESIGN_AND_RESEARCH_PLAN.md:438-439`).

## 5. Strongest-alternative substitution tests

The abstraction is credible only if it survives replacement by the most
competent nearby system, not by a completion API chosen because it lacks the
needed feature.

### 5.1 Ray actor or ordinary application RPC

**O:** Ray defines actors as stateful workers/services, schedules them with GPU
resource requirements, and supports direct tensor transport between actors.
RDT is currently alpha and documents mutation/aliasing limitations, but it is
a real tensor-aware alternative.

A hostile reviewer can construct:

```python
@ray.remote(num_gpus=1)
class TensorSession:
    def persist(self, x): ...
    def execute(self, exported_program, handles): ...
    def park(self): ...
    def restore(self): ...
    def fork(self, version): ...
```

This thought experiment does not claim Ray supplies every method automatically.
It shows that a competent application author can compose a CPU client, opaque
actor references, GPU-resident state, resource reservation, and suspend/resume
without inventing a new distributed abstraction.

**F:** The broad Tensor Process claim fails if a frozen generic Ray/gRPC
implementation supports held-out applications with comparable or lower total
application/server code, engineering time, and latency, or if Djinn needs a
runtime edit for most new applications.

The baseline must receive semantic parity, not a deliberately weaker API. It
must implement the same expected-version conflicts, fence/close behavior,
worker-local program execution, acknowledgement-loss receipts, retention,
failure injections, correctness checks, and cleanup. Use an actor with the
same exported/compiled program where legal, the same kernels and admission
budget, and the same phase/next-use information.

Include both (a) a per-session serialized actor with an operation-ID receipt
cache and (b) concurrent versioned CAS. Serialization can avoid lost updates
without speculative conflicts. If it meets the SLO with less code or wasted GPU
work, the need and novelty of concurrent CAS narrow. Report conflict/abort rate
and GPU work discarded after stale-version detection.

An equally strong counterexample is “large immutable tensor blobs plus a CAS
version pointer in a conventional transactional metadata service.” Djinn must
show that CUDA-event-safe publication, storage/view semantics, HBM placement,
and zero-egress tensor execution make the problem materially more than blob
storage plus metadata transactions.

Evidence that would reverse the hostile verdict:

- freeze both APIs before revealing the independently reserved held-out
  applications;
- meet the original minimum of three successful applications/two classes and,
  for a bold abstraction claim, preferably at least four held-out applications
  across three nonredundant classes;
- make no Djinn runtime change after the freeze;
- retain the original at-most-one-engineer-day and at-least-50%-less
  workload-specific-code thresholds;
- compare server code, deployment changes, and trusted code—not client LOC
  alone;
- show that the verified Djinn program subset accepts tenant tensor programs
  without admitting arbitrary tenant Python into the server TCB; and
- establish a semantic or economic result the generic actor lacks.

### 5.2 NNsight/NDIF

NNsight is the direct activation/intervention baseline. If it expresses the
same task with no more code and broader model support, activation does not
differentiate Djinn. A possible Djinn advantage would instead have to be
long-lived non-interpretability state, explicit transactional evolution,
resource admission, or a materially smaller verified effect surface.

**F:** Demote activation to a compatibility example if NNsight matches the
task and Djinn cannot show a meaningful isolation, state-lifetime, traffic, or
integration advantage.

If NDIF is externally hosted on unmatched hardware, do not interpret raw
latency as an abstraction comparison. Use a controlled/self-hosted deployment
for performance, or restrict the comparison to expressiveness, client/server
code, traffic, persistence/failure semantics, and security surface.

### 5.3 vLLM and the KV ecosystem

**O:** the vLLM community is actively proposing session- and
continuation-coordinates for agentic KV state. Other current vLLM work targets
activation observation and agent/RL integration. An open RFC is direction
evidence, not a completed baseline result.

**I:** If a hero “agent state” workload reduces to token prefixes, KV, or
encoder cache, a modern vLLM/SGLang stack is the correct baseline and likely
the correct product. Djinn needs at least two real workload lineages whose
consequential state is substantially non-KV.

**F:** The general tensor-state story fails if all useful state in selected
applications is KV-like, or if a session-aware vLLM baseline stays within
10-20% of Djinn's state benefit while preserving much higher token throughput.

### 5.4 PyTorch compiler and FX runtime

For graph-local temporaries, `torch.export`, FX, `torch.compile`, and Inductor
are the natural competitors. The scientific question is not whether Djinn can
delete a Python reference. It is whether a remote runtime can use sound
lifecycle evidence to improve a production scheduling or admission decision
that the compiler alone cannot make.

**F:** Stop the automatic-lifecycle performance claim if Inductor or an
unmodified FX/exported execution matches the memory result, if reserved/NVML
HBM does not become schedulable, if ordinary scoping removes the effect, or if
the mechanism remains outside the production request path.

### 5.5 Domain-native runtimes

Baselines are conditional on the selected workload but mandatory once the
domain is selected. A KV/encoder-dominated application requires vLLM/SGLang and
its cache/connector ecosystem. An activation contribution requires NNsight.
A world-model/video application requires the strongest native snapshot/runtime
available, including a reproducible PCS/FlashRT comparison if their systems or
code support the task. A baseline may be “inapplicable” only after the same
native semantics are shown to be inexpressible; it may not be weakened merely
because Djinn exposes a different API.

## 6. Quantitative parking model

Parking should be evaluated before implementation using a simple screening
model.

Let:

- `S` be boundary-live state bytes per session;
- `N` be total admitted sessions and `A` simultaneously active sessions;
- `H` be the total usable physical HBM budget after only a safety margin;
- `C_h` be total usable host capacity for this service;
- `M_host_base`, `M_host_peak`, and `M_host_margin` be, respectively, fixed
  host demand, incremental peak staging/version demand, and reserved headroom;
- `B_D2H` and `B_H2D` be measured effective directional transfer rates;
- `lambda_p` and `lambda_r` be park and restore event rates;
- `D_p` and `D_r` be bytes moved per park and restore;
- `Q` be queue delay before restore/compute;
- `L` be the resume latency SLO;
- `epsilon` be the allowed visible restore fraction of `L`; and
- `u <= 0.5` be a conservative fraction of the host link assigned to state
  movement.

For the narrow question “does parking make this session population fit when
private state is the only changing demand?”, a useful first screen is:

```text
M_host_base + (N-A)*S + M_host_peak + M_host_margin <= C_h
M_base + A*S + DeltaM_peak_update <= H < M_base + N*S
lambda_p*D_p/B_D2H + lambda_r*D_r/B_H2D <= u
DeltaQ + T_restore <= epsilon*L
```

Here `M_base` includes fixed model/runtime memory. `DeltaM_peak_update` is
**incremental** peak device demand above the authoritative states already
counted in `A*S`: a newly computed state version, workspace, outputs, staging,
and any additional versions retained by borrows or receipts. The corresponding
host terms explicitly include fixed host demand, staging and retained versions,
allocator granularity, and safety margin. `lambda_p,D_p` and `lambda_r,D_r` are
park/restore rates and bytes; `DeltaQ` is the queue-delay increase relative to
a strong baseline. Omitting the host terms and writing only `(N-A)*S <= C_h`
is at best a coarse lower bound, not a safe admission rule.

These are screening constraints, not universal necessary conditions. Parking
can also matter when all current sessions fit but the freed HBM admits another
model, larger batch, transient workspace, or other tenant. The confirmatory
condition is dynamic:

```text
M_base(t) + sum(M_resident_i(t)) + sum(M_update/workspace_i(t)) <= H
```

For an atomic `S -> S` update, transient state demand may approach `2S` plus
workspace and output because the old version cannot be released before the new
version commits and all old borrows drain. This double-buffering can erase the
parking benefit and must be measured.

The directional traffic equation permits asymmetric sizes/rates and links; if
D2H and H2D share no bottleneck, enforce separate directional constraints.
For bursty resumes, aggregate bytes in each burst window must also fit; average
rates are insufficient. Finally, total latency still must satisfy
`Q + T_restore + T_compute + T_egress <= L`; the incremental expression isolates
the causal parking penalty.

### 6.1 What the A40 result implies

**D:** The observed 64 MiB / 12.739 ms restore gives an effective restored-
payload rate of approximately **5.27 GB/s decimal** (about 4.91 GiB/s). The
12.739 ms includes RPC, allocation, H2D copy, synchronization, accounting, and
response handling. It is derived from one size and the median of trial-medians;
it is not physical PCIe bandwidth or a measured size/latency curve.

Using the 5.27 GB/s effective restored-payload rate on both directions solely
as an illustrative zero-intercept planning assumption, with `u=0.5`:

| State `S` | Zero-intercept restore projection `R` | Minimum resume SLO for `R <= 5%` | Modeled steady-state resumes/s ceiling at 50% shared link |
|---:|---:|---:|---:|
| 8 MiB | 1.6 ms | 32 ms | 157 |
| 32 MiB | 6.4 ms | 127 ms | 39 |
| 64 MiB | 12.7 ms | 255 ms | 20 |
| 256 MiB | 51.0 ms | 1.02 s | 4.9 |
| 512 MiB | 101.9 ms | 2.04 s | 2.45 |
| 1 GiB | 203.8 ms | 4.08 s | 1.23 |
| 4 GiB | 815 ms | 16.3 s | 0.31 |

These are optimistic zero-intercept projections, not measurements. Fixed RPC,
allocation, synchronization, tensor count, direction asymmetry, capacity
nonlinearity, compute/link contention, synchronized resumes, and allocator
fragmentation can change the curve. Before using it as a protocol threshold,
measure 1 MiB through 1 GiB, one tensor versus many tensors, D2H park and H2D
restore separately, cold and warm allocation, isolated and contended paths, and
median plus tails.

The third column is a **resume-SLO budget**, not an idle-wait threshold. If both
park and restore copy time must be at most 5% of an inter-resume cycle, the
minimum cycle/wait budget is `40R` (twice the table values) unless park is
provably overlapped. Prefetch may hide visible restore when next use is
predictable, but cannot remove bandwidth, staging, or host-capacity cost.

Current `IO_WAIT` acknowledgement is a completion barrier, so park occurs
before the benchmark's sleep. End-to-end cycle time includes
`T_park + W + Q + T_restore + T_compute + T_egress` unless a future asynchronous
park safely overlaps it. Future trials must isolate D2H park latency and test
whether it delays the external tool/action.

### 6.2 Opportunity cost is the actual outcome

Reclaiming 64 MiB on an otherwise idle GPU has zero economic value. The primary
causal chain must be:

```text
semantic idle declaration
  -> completed state movement
  -> schedulable HBM headroom
  -> additional useful work admitted
  -> improved crash-inclusive SLO goodput or lower GPU-hours
```

Every arrow requires an on-path measurement. `torch.cuda.memory_allocated`,
allocator reuse, or a low NVML sample alone cannot substitute for the final
useful-work outcome.

### 6.3 Workload thought experiments

These are screening arguments, not workload measurements.

#### Ordinary image diffusion

**D:** An illustrative batch-one, Stable-Diffusion-style 1024 x 1024,
four-channel, fp16 latent at 1/8 spatial resolution is only
`4*128*128*2 = 131,072` bytes, or 0.125 MiB. That latent alone is unlikely to
bind one A40 at plausible concurrency. Modern architectures, batches, temporal
caches, and reference features differ, and sufficiently many small branches
can still create aggregate pressure. Measure the native state; do not infer it
from one latent formula or the model's total HBM use.

#### Streaming video and world models

This is a prioritized candidate hypothesis if a census finds large
boundary-live temporal state, long enough waits, sparse/staggered resumes, and
expensive recomputation. It is also a direct novelty battleground because
the PCS preprint already advocates session-centric snapshots for world models.
Djinn would need broader program semantics, transactional update/fork, stronger
isolation, or a better end-to-end result—not merely snapshot/restore.

Continuous frame production with large state is a likely losing regime: it
turns parking into constant PCIe traffic. Episode boundaries, user pauses,
planner branches, and asynchronous tool waits are more plausible.
The hypothesis also fails if the measured state is mostly KV/encoder cache,
cheaply recomputable, continuously active, or already handled by the strongest
native video/world-model runtime; output/playout buffers may dominate instead.

#### Streaming ASR and recurrent perception

Whether short audio/video chunk intervals make restore tax dominant depends on
the measured state size, fixed RPC cost, and cadence. Active streams should
normally remain resident and batch; explicit parking may help across
semantically declared silence, disconnection, or longer tool/user pauses. The
experiment must measure state-size quantiles, cadence, silence semantics, and
resume bursts, then separate active and idle policies rather than applying one
policy to every stream.

#### RL and VLA actors

Token-only RL generation is crowded and unlikely to differentiate Djinn.
Non-token world-model or vision/action state is more relevant. Fast robot
control loops are a poor remote parking target because tens of milliseconds of
restore can consume the control budget; slow datacenter simulation, long action
chunks, and tool-using embodied planning may fit. The discriminator is sparse
duty cycle and large non-recomputable state, not the label “RL.”
Evaluate datacenter simulation separately from physical control. Network
latency, CPU-resident environment state, action-launch delay, batching/control
safety, actor synchronization storms, and prediction errors can dominate
before parking helps.

#### Activation monitoring and steering

The measured activation was 7,680 bytes. Parking is not the useful mechanism.
Worker-side reduction and selective egress may be valuable for large or
continuous observations, but that is an observability/data-movement result and
must be compared directly with NNsight and vLLM's emerging observation path.

## 7. Transactional semantics: hostile schedules the current API does not survive

### 7.1 Current semantic facts

- **O:** `PersistentStateStore.write` serializes replacement under one entry
  lock but has no expected version or compare-and-swap
  (`djinn/server/persistent_state_store.py:275-312`). It is a last-writer-wins
  replacement API.
- **O:** worker-side `borrow_for_execution` returns the live tensor and requires
  callers to treat it as read-only
  (`djinn/server/persistent_state_store.py:234-273`). There is no atomic
  “compute from version v and publish result as v+1” operation.
- **O:** request epochs are optional; an epochless request bypasses the check
  (`djinn/server/server.py:2162-2167`). The check happens at admission before
  `_run_with_qos`, not at result publication
  (`djinn/server/server.py:3852-3917`).
- **O:** `QUERY_RESULT` is not a read-only lookup: it invokes
  `_accept_request_epoch`, whose current path can create a missing session and
  advance its epoch (`djinn/server/server.py:2113-2127`,
  `djinn/server/server.py:2181-2184`). A query for an unknown/expired receipt
  must not create, renew, resurrect, or fence a session in the future contract.
- **O:** asynchronous deduplication is keyed only by
  `(session_id, execution_id)` (`djinn/server/server.py:3865-3890`). The key
  does not bind request digest, epoch, state version, or worker generation.
- **O:** async results expire and all state/results are process-local. Worker
  restart loses registrations, state, and receipts
  (`RUNTIME_INTERFACE.md:65-70`).
- **O:** the lease/ownership contract is cooperative and keyed by a logical
  session ID, not an authenticated capability (`RUNTIME_INTERFACE.md:67`).

These observations do not mean the implementation is randomly unsafe. They
mean its contract is scoped lifecycle and fail-stop behavior, not a
transactional continuation.

### 7.2 Lost update

Initial state is version-like value `v7` but the API exposes no version:

```text
A reads value 7
B reads value 7
B computes and writes 9
A computes and writes 8
```

Each individual write can be internally atomic while the logical read-modify-
write loses B. “Last arrival wins” is not a defensible default for a tensor
process. A stateful update must name `expected_version=7` and atomically publish
exactly one `7 -> 8`; the other writer receives a typed version conflict.

### 7.3 Fence is not yet a publication barrier

```text
old-epoch operation is admitted
new owner advances the fence
old GPU operation finishes
old result publishes after the fence
```

An admission-only epoch check cannot rule this out. Strict stateful mode needs
a mandatory epoch/incarnation, operation pins, a drain or cancellation rule,
and a final epoch/liveness check at the linearization point. Session tombstones
must prevent a delayed equal-old-epoch request from recreating a cleaned
incarnation.

### 7.4 Retry collision and acknowledgement loss

```text
request A with execution_id=x commits; reply is lost
request B reuses x with a different payload
server returns A's retained result
```

Because the current dedupe key lacks a request digest, identity collision is
not detected. After retention expiry, a retry can execute again. The required
contract is:

- same operation ID + same digest + same epoch/generation returns the same
  queryable receipt;
- same operation ID + different digest returns a typed conflict;
- a stale expected version never publishes;
- an ambiguous transport outcome is explicitly `OUTCOME_UNKNOWN`, never
  guessed success or failure.

### 7.5 Crash cuts

Separate transport/reply loss from worker-generation failure:

| Cut | Transport/reply loss while generation survives | Worker generation fails |
|---|---|---|
| Before compute | queryable known abort or pending state | `GENERATION_LOST`; caller reconstructs |
| After compute, before atomic publication | pending/ambiguous until query resolves to an atomically published receipt or a durable known-abort record; an aborted allocation must eventually be reclaimed | `GENERATION_LOST`; process-local value/receipt unavailable |
| After atomic state+output+receipt publication, before reply | retry/query returns the committed receipt | `GENERATION_LOST`; current runtime loses committed process-local state and receipt |
| After reply | repeat returns the receipt during promised retention | `GENERATION_LOST` for later use of that state |

The honest near-term contract is generation-bound fail-stop handles and typed
`GENERATION_LOST`, with caller reconstruction. Linearizability is claimed only
inside a live generation/session incarnation. Durable effectively-once
recovery would require an external WAL/checkpoint and atomic state-plus-receipt
commit; it is a separate distributed-systems project.

### 7.6 Lease expiry and close during execution

A client can pause longer than a lease while GPU work still uses its state.
Cleanup racing that work needs operation pins, a drain barrier, and final
liveness/epoch validation. A network pause is indistinguishable from death, so
the correct promise is bounded cleanup under a lease model—not perfect failure
detection. Session-wide renewal also needs an explicit policy so one live
handle cannot accidentally preserve unrelated dead-owner state forever.

## 8. Minimum formal tensor-continuation contract

### 8.1 Identity and operation records

A logical state identity should bind:

```text
(logical_principal,
 session_id,
 incarnation_epoch,
 state_id,
 version)
```

An operation identity should bind:

```text
(logical_principal,
 session_id,
 incarnation_epoch,
 operation_kind,
 op_id,
 request_digest,
 program/model_digest,
 expected_state_version,
 epoch,
 deadline,
 RNG_key_and_counter_if_used,
 input_and_output_contract)
```

A separate physical binding should record:

```text
(worker_generation,
 device/tier,
 allocation_or_storage_incarnation,
 lease)
```

Parking or migration changes physical binding without changing the logical
state value. Authentication can later replace the Tier 1 logical principal
with a verified principal/capability.

Tier 1 has exactly one mutable state root; model weights and ordinary inputs
are immutable identity-bound roots for the operation. If future programs read
multiple mutable states, every read version must be validated at commit or the
system must implement a stronger transaction.

The transition must run through an enforceable functional/allowlisted program
boundary: computation writes only fresh storage that does not alias the old
state, model roots, or input roots. The old state version and immutable roots
remain byte-identical until atomic publication. Initially reject output/state
views and aliases; a later design may represent them as one immutable storage
alias group with event-safe reference counts. A CAS loss, timeout, fence, CUDA
error, or close cannot be a true abort if an in-place operator already corrupted
the borrowed old version. Strict export alone is not this purity proof: the
automatic-lifecycle study showed that it cannot exclude Python effects.

### 8.2 Required linearization points

- read: selection of one immutable state version;
- update: one atomic publication of the new state version, output handles,
  receipt, and commit status after all required CUDA completion events;
- fence: epoch advance plus drain/commit exclusion for older operations;
- close: tombstone publication after every admitted update, read/borrow,
  output/receipt publication, fork, and migration has drained or has been made
  permanently unable to publish;
- fork: selection of one immutable parent version and publication of child
  identity;
- migration, if pursued: target publication before idempotent source commit.

At update publication, revalidate the epoch, worker generation, expected state
version, session liveness/tombstone, deadline policy, program/request digest,
and CUDA completion event. Freeze whether a deadline forbids a late commit or
only bounds client waiting; it cannot be left implementation-defined.

A successful fence means that, at its linearization point, new older-epoch
borrows are blocked and every previously admitted older-epoch operation has
either committed before the fence or is permanently prevented from publishing
after it. The acknowledgement follows drain/cancellation disposition, not just
an epoch counter update.

Close/fence must block and drain all admitted updates, reads/borrows,
output/receipt publications, forks, and migrations—not only tensor borrows.
Cancellation/deadline tests must cover precompute, GPU-complete/precommit, and
postcommit/prereply races.

### 8.3 Core invariants

1. Each state/version names exactly one logical value.
2. A stale epoch or worker generation never publishes.
3. Same `op_id` plus same digest returns the same receipt within the promised
   scope.
4. Same `op_id` plus a different digest conflicts.
5. A successful update increments the state version exactly once.
6. A stale expected version fails rather than overwriting.
7. A tombstoned incarnation cannot be resurrected by a delayed request.
8. Fork siblings remain isolated after either writes.
9. Storage is retained until every borrow's completion event is safe.
10. Every ambiguous failure is reported as known abort, known commit with a
    receipt, generation loss, or `OUTCOME_UNKNOWN`.

Receipt retention and ID reuse need a frozen rule. The canonical request digest
must cover program/model identity, input and expected state versions,
parameters, RNG state, and output contract. After the full receipt expires,
retain a compact operation tombstone for at least the maximum retry/lease
window, or prohibit operation-ID reuse within the session incarnation; otherwise
a delayed retry can execute again.

### 8.4 Feasible scope by tier

**Tier 1: foundation, feasible now**

- generation-bound fail-stop handles;
- mandatory strict-mode epochs with commit-time fencing;
- single-state versioned CAS updates;
- operation ID + digest + bounded queryable receipts;
- close/lease drain barriers and tombstones.

Tier 1 linearizability is scoped to one live worker generation and one session
incarnation. It is a conditional single-state transition, not a durable or
multi-state transaction.

**Tier 2: high research value**

- transactional worker-side `update/persist_result` with atomic output receipt;
- explicit immutable tensor-state fork with storage-level copy-on-write;
- authenticated, rights-scoped capabilities.

**Tier 3: separate distributed-systems expansion**

- durable cross-generation recovery;
- migration with external persistence;
- multi-state serializable transactions;
- coordinator-issued global epochs.

Do not promise general cross-generation bitwise replay, exactly-once arbitrary
external tools/database/network effects, or transparent recovery of arbitrary
Python/PyTorch aliases. External effects require a cooperating idempotency key,
transactional outbox, or two-phase protocol outside Djinn.

## 9. Fork/copy-on-write thought experiment

Fork is valuable only when the workload naturally branches large state and
modifies a small fraction.

Let `S` be the parent state size, `k` the number of child branches in addition
to the retained parent, and `d` the average fraction of unique allocation
granules dirtied per child. Ignoring metadata and allocation granularity:

```text
full-copy memory ~= (k+1)*S
COW memory       ~= S + k*d*S
```

**D:** for `S=1 GiB`, `k=8`, and `d=5%`, full copies require approximately
9 GiB while ideal COW requires 1.4 GiB, a 6.43x reduction. At `d=50%`, ideal
COW requires 5 GiB, a 1.8x reduction. Small or cheaply recomputable state also
removes the case for COW.

This is an ideal byte/page-granular oracle, not a property of the current state
store. Current writes replace whole tensors, so tensor-object-granular COW makes
`d=100%` for an ordinary whole-tensor update. A 5% result requires chunk/page-
granular backing, write interception or functional updates that expose dirty
regions, or naturally partitioned tensors.

The initial contract should be an explicit immutable tensor-heap fork:

- fork exactly one committed version, never pending mutable work;
- record RNG key/counter where deterministic continuation matters;
- track storage alias groups, not just tensor objects;
- initially reject mutation through views or copy the whole backing storage;
- parent close must not invalidate children;
- child update and discard must be atomic and idempotent; merging a child into
  its parent is a separate conflict-resolution problem and is initially out of
  scope;
- `copy.copy`/`deepcopy` of a handle must be rejected or defined explicitly;
- prove exact sibling isolation under concurrent update/close.

Call this “tensor-state snapshot/fork,” not “process fork,” until RNG, hooks,
mutable buffers, program position, external effects, and pending asynchronous
work have a complete contract.

## 10. Security and capability thought experiment

Current session IDs enforce cooperative logical ownership. They are not
secrets or authenticated capabilities. A client that learns an ID can attempt
to read, write, renew, or fence it; a very large epoch can become a denial of
service. `SecureSerializer` avoids arbitrary pickle/code loading but does not
provide authentication, confidentiality, or tenant isolation.

A future capability would bind:

```text
(authenticated tenant, session incarnation, state/version,
 rights, worker generation/fabric, expiry, nonce)
```

Rights should distinguish execute, update, fork, read/export, close, and
delegate, as well as fence, renew, import, export, and migrate. Epoch issuance
must be restricted to an authorized coordinator/principal; an authenticated
session member with arbitrary epoch authority can still fence its peers. The
system would also need TLS, quotas, revocation/replay rules,
audit-log hygiene, and allocator reuse/zeroization tests. GPU timing/cache side
channels may remain explicitly out of scope.

**F:** Any successful foreign read/write, stale-capability use, unauthorized
execute, update, fork, close, fence, renew, import, export, migrate, or delegate,
arbitrary epoch issuance, quota escape, or post-close resurrection is a hard
failure. A passing test suite establishes tested robustness, not general
information-flow confidentiality. Do not use “capability-safe” as a headline
before this exists.

## 11. Revised prospective hypotheses

These hypotheses do not retroactively alter the original working-plan
candidates. They define the next research program and must be frozen before
their outcomes are inspected.

### H-TC1: differentiated expressiveness and integration

A frozen transactional tensor-continuation interface supports the original
minimum of at least three successful applications across two classes; for a
strong abstraction paper, target at least four held-out applications across
three nonredundant classes. At least two lineages must have consequential
non-KV state. Development applications may shape the interface, but no runtime
changes are allowed after the held-out application set is disclosed. Any
application-specific repair informed by a held-out application makes that
application development data: retain its first outcome, refreeze, and draw a
fresh untouched hold-out for confirmatory evidence. Applying the repair to all
arms does not restore held-out status. Only infrastructure invalidations whose
criteria were frozen before outcomes may be excluded.

Success also retains the original thresholds: at most one engineer-day per
application, at least 50% less workload-specific remote/server adapter code
than the strongest practical alternative, at least 75% completion, and a
prospectively frozen SLO.

### H-TC2: transactional correctness

For the declared single-state, live-generation contract, the implementation
refines a frozen formal state machine and every recorded completed history is
accepted by a linearizability checker; stale writers/epochs/generations never
publish; duplicate operations obey digest identity; close/expiry drains or
prevents publication by every admitted update, read/borrow, output/receipt
publication, fork, and migration; and every crash cut yields only an allowed
typed outcome. The threshold
is zero silent state, ownership, receipt, or cleanup divergence. Random testing
does not prove all possible histories, so use a small TLA+/PlusCal (or
equivalent) model, executable reference model, runtime history recorder, and an
explicit refinement map in addition to stress/fault injection.

### H-TC3: economic value under natural pressure

Compared with the strongest competent baseline, lifecycle/state evidence
improves the **primary endpoint, crash-inclusive SLO goodput**, by at least
1.25x with the lower 95% paired confidence bound above no improvement. p95/p99
remain inside the frozen SLO and the protected secondary latency is no more
than 20% worse. GPU-hours per successful SLO-qualified task and host/network
bytes per successful task are prespecified secondary outcomes; they must not be
combined into a post-hoc “bytes/GPU-hour” metric. The result must hold in at
least two independent workload lineages.

### H-TC4: branch efficiency, conditional on a natural branch workload

If the census finds a real workload with large branchable state and small dirty
fractions, explicit immutable COW fork preserves exact branch isolation while
materially increasing SLO-feasible branches per HBM or reducing snapshot bytes
over a competent full-copy/recompute baseline. Do not implement fork merely to
create this hypothesis's workload.

### H-AUTO: remote-specific lifecycle value, optional and noncritical

Only revisit automatic graph-local lifecycle if an audited functional-program
boundary excludes Python effects, an alias-aware executor covers real graphs,
and it is integrated on the production path. It must beat or add a
remote-specific admission/scheduling guarantee beyond FX and Inductor. This
hypothesis remains outside the critical ASPLOS path.

## 12. Prospective experimental program

### Phase 0: repair the scientific record

1. Amend the explicit-state claims to say sampled correctness and
   state-management traffic.
2. Rerun the state experiment with full-output hashes/equality, measured
   bidirectional transport bytes, and the exact same state/result semantics in
   every arm.
3. Rename the workload “explicit-state transform” unless output becomes next
   state atomically.
4. Add the direct NNsight/NDIF comparison or demote activation from the value
   claim.
5. Record the working plan's H1 candidate as unmet rather than interpreting two
   supported cells plus one refusal as sufficient; also record that the plan
   never clearly froze a replacement threshold.

### Phase 1: census before choosing a hero workload

Select 8-10 candidate applications by a rule frozen before measuring support.
Include candidates from streaming video/world models, multimodal audio/video,
iterative scientific ML, recurrent perception, non-token VLA/RL, and streaming
ASR. Activation may remain a calibration cell, not the only differentiated
class.

For every candidate, measure the native application's:

- boundary-live state roots and storage aliases;
- natural state-size distribution, not total model memory;
- mutation and versioning pattern;
- active/idle duty cycle and inter-resume distribution;
- burst size and predictability of next use;
- recomputation cost and whether recomputation is semantically legal;
- branching frequency and dirty fraction;
- native correctness/quality metric and SLO;
- strongest practical baseline and integration effort.

Kill the state-economics direction early if no natural candidate enters the
feasible region of Section 6.

Use the census applications as development data for interface construction.
Separately, reserve an independently selected held-out set under a sealed rule
before implementation, but keep its identities and task details blinded from
the implementers through Phases 2–4. Record engineering time contemporaneously;
commit timestamps are not a substitute. Apply the stronger gates in
`docs/STATE_CENSUS_RESEARCH_PLAN.md` wherever they exceed this memo. The best
census-qualified application used to develop the mechanism is a pilot and does
not count as held-out H-TC1 evidence. The API, runtime, baseline, protocol, and
implementation hash are frozen before the reserved set is revealed in Phase 5.

### Phase 2: implement only the Tier 1 transactional foundation

Enter Phase 2 only if the frozen census gate identifies at least one natural
workload with meaningful aggregate HBM pressure, legal and expensive state,
sufficient idle duration, acceptable measured movement tails, and a
differentiated strongest baseline.

Add versioned state, CAS update, mandatory strict epochs, commit-time fences,
operation digests/receipts, drain barriers, and generation loss. Do not add
durable recovery, general multi-state transactions, or fork yet.

Freeze the Tier 1 nondeterminism policy as part of the program boundary. The
initial implementation should admit only deterministic transitions under
pinned algorithms plus an explicit RNG key/counter. If a later version admits
nondeterministic execution, it must atomically commit the concrete output,
state, and receipt once and replay that receipt after an ambiguous transport
outcome; it must never recompute the same operation and call the new sample a
retry.

The decisive falsification suite must include:

- randomized/model-checked concurrent histories;
- delayed old retry after a newer update;
- same operation ID with same and different payloads;
- fence during in-flight CUDA work;
- rejection of epochless strict requests;
- cleanup followed by equal-old-epoch resurrection attempt;
- close/expiry during borrow and update;
- crashes before compute, before commit, after commit/before reply, and after
  reply;
- ID reuse across epoch, generation, and receipt-retention boundaries;
- deterministic RNG replay and an explicit nondeterministic negative test;
- CUDA racecheck/synccheck where applicable and poisoned allocator-reuse tests;
- in-place mutation followed by CAS loss, timeout/fence, CUDA error, and close;
- output handles attempting to retain old/new aliased storage; and
- byte-identity checks of the old version and immutable roots on every abort.

Build the formal state machine, executable reference model, history recorder,
linearizability checker, and runtime-to-model refinement map before interpreting
randomized histories.

### Phase 3: one decisive natural-state pilot

Choose the best census-qualified workload, preferably a real streaming
video/world-model or heterogeneous multimodal pipeline with application-
produced state. Freeze these arms:

1. resident custom server or Ray actor;
2. competent server-local pinned-host offload;
3. Djinn explicit transactional phase-directed state;
4. validated discard/recompute, if legal;
5. client offload/re-upload only as a weak additional arm.

Use one untouched, within-pilot native trace/configuration split that was not
used for mechanism development, one prospectively chosen offered-load sweep,
and a small number of sensitivity points around the modeled parking boundary.
This is a held-out trace/configuration **within the selected pilot**, not a
held-out application and not an H-TC1 breadth replicate. Preserve joint
correlations among state size, wait, burst membership, action type,
predictability, and compute duration. A full cross-product phase diagram is
permitted only after a positive pilot.
The primary outcome is crash-inclusive SLO goodput. Secondary outcomes are
peak schedulable HBM, GPU-hours, all network/PCIe bytes, p50/p95/p99 resume and
task latency, correctness/quality, adapter code, and measured engineering time.

Define the observation horizon, warm-up, open- versus closed-loop arrivals,
coordinated-omission treatment, timeouts, rejection/failure denominator, drain
policy, goodput numerator, task-quality threshold, and GPU-hour accounting
boundary before the run. The strongest server-local/Ray arm receives the same
phase information, host/NUMA capacity, pinned/asynchronous copies, prefetch
opportunity, admission budget, batching engine, kernels, and failure oracles.

### Phase 4: fork only if the workload naturally demands it

If branching is frequent and the measured dirty fraction is favorable, freeze
a separate fork/COW protocol and compare against full copy, recomputation, and
the strongest application's native snapshot. Otherwise, omit fork.

### Phase 5: breadth and replication

After a positive pilot, freeze the API/runtime/baselines/protocol and reveal the
previously reserved held-out applications. Run the full H-TC1 and H-TC3 program
without runtime repair across at least two independent state lineages, retaining
every acquired and unsupported outcome in the denominator. A repair learned
from a held-out app makes it development data and requires a fresh untouched
hold-out after refreezing; rerunning the same set cannot recover confirmatory
status. A single hero workload can motivate a mechanism; it cannot establish a
general abstraction.

## 13. Experimental design requirements

### 13.1 Units, randomization, and uncertainty

- Use a fresh worker generation plus one complete workload cohort as the trial
  unit for crash/capacity claims.
- Pair arms within comparable generations or blocks, randomize arm order, and
  preserve identical workload traces/seeds.
- Do not compute confidence intervals by treating clients inside one shared
  cohort as independent.
- Freeze primary endpoint, thresholds, exclusions, sample size/power rationale,
  and stopping rules before inspection.
- Report every failed trial in the denominator; separate infrastructure
  invalidation using prospective rules.
- Use paired bootstrap or another justified paired procedure for continuous
  outcomes and exact binomial intervals for independent trial success.

Define crash-inclusive goodput so failed, rejected, and timed-out requests
contribute zero successful work. Prospectively specify timeout/censoring for
latency rather than dropping failures. P99 needs enough independent cohort-
level information; bootstrap fresh-worker/cohort blocks, not requests, and
state the tested schedule/model-checking bounds rather than implying universal
coverage.

### 13.2 Correctness

- Compare the complete native output/state, not a prefix sample.
- Hash full tensors and record shape, dtype, stride/layout, version, and model
  revision; use exact equality when the same-device deterministic oracle permits.
- For tolerant comparisons, freeze `atol/rtol`, report max/mean error and
  task-level outcomes, and include same-device resident references.
- Check every post-restore and post-update result; missing oracle coverage is a
  failure.
- Include ownership, close, lease, retry, fence, and cleanup invariants in the
  same trial outcome.

### 13.3 Resource measurement

- Record PyTorch allocated and reserved bytes, allocator snapshots/events,
  NVML process/device memory, logical reservations, host/pinned memory, and
  whether reclaimed bytes admitted useful work.
- Measure state payload and actual transport bytes in both directions.
- Use an external sampler or boundary instrumentation with a stated cadence;
  label any minimum as sampled.
- Record CPU/NUMA, RAM/swap, GPU UUID, clocks/power/thermal/throttle state,
  driver/CUDA, process generation, lock ownership, and preflight/cleanup while
  locks remain held.
- Record park latency, restore latency, old/new state overlap, output/receipt
  retention, pinned-host page-lock/NUMA capacity, CPU-memory bandwidth, and
  PCIe/root-complex contention with NICs, model loads, other GPUs, and output
  egress.
- Measure compute/batching stability, prefetch prediction errors and wasted
  restores, routing-to-resident-state alternatives, compression/quantization/
  delta/recomputation arms, fragmentation/safety reserves, fairness/starvation,
  and failure reconstruction cost. Freed HBM alone does not reduce cloud cost
  or power unless it changes consolidation or completion time.

### 13.4 Artifact discipline

Continue the strongest parts of the A40 campaign:

- exact commit, full dirty-tree baseline hashes, command, environment/model
  closure, RNG implementation and per-client schedule;
- exclusive atomic output-directory creation;
- complete stdout/stderr and process identity;
- exact file-set SHA-256 manifest, immutable publication, and retained failures;
- no silent reuse of A100 thresholds or cross-platform splicing.

## 14. Kill criteria

Stop or sharply narrow the transactional tensor-continuation thesis if any of
the following holds after a prospective test:

1. A frozen generic Ray/application-RPC baseline supports the held-out apps
   with identical required semantics, comparable total code/engineering, and a
   prespecified equivalence test showing crash-inclusive SLO goodput within a
   10% margin with its confidence interval inside that margin.
2. Fewer than the original three applications/two classes succeed, completion
   is below 75%, or the integration/code thresholds fail.
3. At target offered load, aggregate naturally idle non-KV state neither binds
   schedulable HBM nor enables the frozen minimum amount of additional
   SLO-qualified work. A 128 MiB/session or 20%-of-HBM screen may be used only
   as an explicitly arbitrary triage heuristic.
4. Measured restore plus incremental queue cost exceeds the frozen restore
   fraction of the resume SLO, or measured park+restore cost exceeds the frozen
   fraction of the inter-resume cycle, after accounting for prefetch errors and
   bandwidth.
5. Park+restore traffic exceeds 50% of measured host-link bandwidth or burst
   resumes violate the link budget.
6. Total p95/p99 misses the SLO or paired protected latency is more than 20%
   worse than the strongest baseline.
7. Reclaimed memory admits no additional useful work.
8. H-TC3 fails to reach 1.25x crash-inclusive SLO goodput with a lower 95%
   paired confidence bound above no improvement across two lineages.
9. Any silent state, version, ownership, receipt, output, or cleanup divergence
   occurs: stop, repair, and re-freeze before further confirmatory trials. A
   discovered prepublication bug invalidates that campaign; it need not
   permanently kill the research question.
10. The only positive application is selected or constructed around the
    mechanism after implementation.
11. All consequential state is KV/encoder cache and vLLM/SGLang reproduces the
    benefit.
12. Inductor/FX matches automatic graph-local lifecycle or the latter does not
    change production schedulable memory.
13. Transactional old/new-version double-buffering, retained borrows/receipts,
    or CAS-conflict waste eliminates the useful work enabled by parking.

The 10%, 20%, and 50% values are prospective go/no-go heuristics, not facts
learned from the present workload population. Freeze or replace them before the
next census/pilot.

## 15. Claim language at the evidence cutoff

### Allowed now

- “GPU-free CPU client for a declared PyTorch subset.”
- “Explicit worker-resident tensor state with cooperative session ownership,
  phase-directed host parking, worker-local lazy consumption, and bounded
  cleanup.”
- “In one static 64 MiB explicit-state transform, the store/accounting metric
  reported the minimum sampled state-resident bytes changing from 64 MiB to
  zero; five fixed-order paired trials measured the stated restore medians and
  are order-confounded. Each remote result checked its first 1,024 elements;
  704 MiB is state-management payload, not total traffic.”
- “N=34 is a supported point for the frozen A40 v7 workload over 20 fresh-worker
  trials.”
- “One N=55 trial produced typed bounded overload without worker loss.”
- “A superseded executor produced allocator reclamation/reuse receipts on one
  known synthetic graph. Red-team review then found Python effects unprovable
  at the export boundary. The terminal `a2ce67d` experiment seals both public
  construction paths; its mechanism gate records `inactive_mechanism_failure`
  and its coverage audit certifies zero bytes as safe for managed reclamation;
  all 432 MiB of graph-local candidate storage remained Unknown."

### Forbidden or premature

- general Tensor Process, transparent PyTorch, or arbitrary module support;
- automatic lifecycle management for real Djinn workloads;
- capability-safe or adversarially secure multi-tenancy;
- transactional, linearizable, exactly-once, or durable state evolution;
- process fork, general continuation replay, or session survival across worker
  restart;
- activation-intervention novelty without NNsight/NDIF comparison;
- total-traffic savings from the current state byte counter;
- exactness of all 15 full state results from a 1,024-element sampled oracle;
- maximum density/capacity, GPU-hour savings, or economic advantage;
- weight streaming, reactive paging, or resident-fraction benefits.

## 16. Immediate prioritized actions

1. Correct C2b/C3 wording and rerun the explicit-state oracle/traffic
   measurement.
2. Freeze and implement the generic Ray/application-RPC baseline before adding
   another Djinn feature.
3. Run the NNsight/NDIF comparison and demote activation if it does not
   differentiate.
4. Conduct the prospective natural-state census; do not choose the hero app
   after observing which one looks good.
5. If and only if the census identifies a feasible regime, implement Tier 1
   transactional update semantics and its adversarial suite.
6. Run one end-to-end pressure pilot that demonstrates additional useful work,
   not merely reclaimed bytes.
7. Add fork/COW only after observing natural branching and dirty fractions.
8. Keep automatic graph-local lifecycle off the critical path unless a new
   audited functional boundary plus alias-aware, compiler-controlled protocol
   is prospectively approved.
9. Revisit the ASPLOS go/no-go decision after the strongest-alternative and
   natural-state pilot, not from the current two-example package alone.

## 17. Bottom line for future researchers

The A40 campaign should be remembered as a successful narrowing exercise. It
proved several mechanisms and boundaries, withdrew a false weight-streaming
path, retained failed evidence, and avoided turning one A40 into an A100 claim.
That scientific discipline is an asset.

The next leap is not more concurrency points or a broader list of intercepted
PyTorch calls. The central question is:

> Does a real 2026 AI workload have large, private, non-KV, expensive-to-
> recompute tensor state; sparse enough duty cycle that parking helps; and
> transactional or branching semantics that a competent actor/KV system does
> not provide economically?

If the answer is yes, transactional tensor continuations may become a strong
systems contribution. If a frozen Ray/NNsight/vLLM/compiler baseline answers
the workload just as well, or if the break-even inequalities fail, the correct
scientific outcome is to narrow or stop—not to add mechanisms until a positive
benchmark appears.

## 18. Evidence and primary-source index

### Repository evidence

- Original hypotheses and thresholds:
  `DJINN_DESIGN_AND_RESEARCH_PLAN.md:35-118`,
  `DJINN_DESIGN_AND_RESEARCH_PLAN.md:422-439`.
- Working claim ledger (untracked at this cutoff and superseded for C2b/C3 by
  Sections 4 and 15 until amended and sealed):
  `ASPLOS_A40_CLAIM_EVIDENCE_LEDGER.md`.
- Corrected concurrency-result lineage and exclusions:
  `ASPLOS_A40_JOB2_RESULTS.md`.
- Restoration/provenance caveat and completed-job handoff:
  `ASPLOS_A40_CONTINUATION_20260813.md:180-199`.
- Current paper decision:
  `ASPLOS_A40_STOP_GO_20260813.md`.
- Automatic-lifecycle frozen protocol and historical `5b6dedc` interpretation
  (superseded for terminal disposition by the `a2ce67d` artifacts and the
  results recorded at repository HEAD `97687ee`):
  `experiments/asplos_a40_automatic_lifecycle_protocol_v1.md` and
  `ASPLOS_A40_AUTOMATIC_LIFECYCLE_RESULTS.md`.
- Machine-derived aggregates and source manifests:
  `docs/asplos/a40_paper_assets_20260813/aggregates.json`.
- Runtime contract and explicit limits:
  `RUNTIME_INTERFACE.md:60-72`, `RUNTIME_INTERFACE.md:150-165`.
- State benchmark implementation and oracle:
  `scripts/asplos_state_baselines.py:140-223`,
  `scripts/asplos_state_baselines.py:287-322`.
- Current persistent-state borrow/write semantics:
  `djinn/server/persistent_state_store.py:219-312`.
- Current epoch and async receipt behavior:
  `djinn/server/server.py:2113-2185`, `djinn/server/server.py:3852-3917`.
- Exact sealed artifacts are named in the table in Section 3. Their manifests,
  rather than this memo, are authoritative for experimental contents.

### External primary sources

All links were checked on 2026-08-13 UTC. Documentation and open RFCs can
change; record the exact version/commit when implementing a baseline.

- Ray, [Key Concepts: actors as stateful workers/services](https://docs.ray.io/en/latest/ray-core/key-concepts.html).
- Ray, [Actors and GPU resource requirements](https://docs.ray.io/en/latest/ray-core/actors.html).
- Ray, [Direct Transport](https://docs.ray.io/en/latest/ray-core/direct-transport.html).
- NNsight/NDIF, [Remote Execution](https://nnsight.net/features/13_remote_execution/).
- Fiotto-Kaufman et al., [NNsight and NDIF: Democratizing Access to Open-Weight Foundation Model Internals, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e6c65eb9b56719c1aa45ff73874de317-Abstract-Conference.html).
- vLLM, [open RFC: session-centric KV-cache orchestration over typed session identity](https://github.com/vllm-project/vllm/issues/48501).
- vLLM, [open RFC: observation plugin for intercepting and routing on activations](https://github.com/vllm-project/vllm/issues/36998).
- vLLM, [2026 Q2 RL roadmap](https://github.com/vllm-project/vllm/issues/41733).
- PyTorch, [`torch.compile`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html).
- PyTorch, [`torch.fx`](https://docs.pytorch.org/docs/stable/fx.html).
- Guo et al., [SAGA: Workflow-Atomic Scheduling for AI Agent Inference on GPU Clusters](https://arxiv.org/abs/2605.00528), preprint.
- Ma et al., [Leyline: KV Cache Directives for Agentic Inference](https://arxiv.org/abs/2606.01065), preprint.
- Agarwal et al., [FlashRT: Agent Harness for Guiding Agents to Deploy Real-Time Multimodal Applications](https://arxiv.org/abs/2607.18171), preprint.
- Lin, [Persistent Computational State: A Session-Centric Runtime for Generative World Models](https://arxiv.org/abs/2607.21686), preprint.
