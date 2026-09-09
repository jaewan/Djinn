# ASPLOS public-trace + controlled-deployment execution plan v1

**Status:** active working plan; not a frozen confirmatory protocol and not evidence

**Date:** 2026-08-20

**Current Path 2 status:** the deterministic development/descriptive screen in
`experiments/asplos_gentd26_path2_opportunity_results_v1.md` returns
`EXPLICIT_CACHE_ONLY`. GenTD26 has consequential explicit-ID cache dynamics, but
its timestamped units expose no joined storage/effect/guard fact and therefore no
semantic-dependent physical action. Protocol and implementation lacked a
prospective repository commit boundary, so this is not a confirmatory result; the
missing-field inventory and zero semantic-action fraction nevertheless stop using
this trace to select a Djinn-only scheduler. Path 2 remains workload realism only.

## 1. Decision and relationship to prior gates

Waiting indefinitely for Alibaba or Roboflow deployment access is not an ASPLOS
prerequisite. The external natural-observation branch remains scientifically
unchanged: its current result is `INDETERMINATE_S_EVIDENCE`, the GenTD26 public
release is `PUBLIC_TRACE_INSUFFICIENT` for constructing an operator-attested
PyTorch-semantic decision, and no natural semantic differential has been observed.

The user has separately authorized a controlled-public evaluation branch:

1. **Path 2 — public production-trace reconstruction.** Use the pinned Alibaba
   GenTD26 trace for observed arrivals, component popularity/churn, loading,
   queueing and GPU-memory pressure. Map anonymized components prospectively to
   pinned open artifacts. This is a trace-driven reconstruction, not a reproduction
   of Alibaba's deployed system and not evidence that Alibaba used Djinn semantics.
2. **Path 3 — investigator-controlled physical deployment.** Run Djinn and the
   strongest equal-information substitutes on a deployment we operate, with a
   CPU-only client and GPU worker on separate physical hosts. This may establish
   causal mechanism, correctness and performance within the reconstructed workload;
   it cannot be called a natural operator decision.

This branch is authorized by an explicit research decision, not by promotion of the
indeterminate S result. The external recorder remains useful future validation but
is no longer on the critical path.

## 2. One paper hypothesis, not two contributions

Paths 2 and 3 are useful only as one causal chain:

> Under production-derived multi-model workload dynamics, Djinn represents remote
> PyTorch execution as a Tensor Process—shared immutable Text, versioned mutable
> storage and ephemeral Stack—and uses that representation for one safe physical
> resource action that improves crash-inclusive SLO-goodput or capacity over a
> cache-equivalent, equal-information programmable Ray/PyTorch service.

This is a hypothesis. It is defeated if an explicit component/profile controller
makes the same physical decisions with practical-equivalent results. Trace realism
cannot substitute for a semantic differential, and storage/effect correctness alone
cannot substitute for a consequential deployment endpoint.

## 3. Current evidence boundary

Reusable implementation and evidence include a GPU-free client, TCP worker,
remote model registration/execution, model caching, persistent handles, ownership,
leases, cleanup, request identity, receipts, alias-preserving continuation bundles,
an executable Tensor Process reference model, exact operator identity, fail-closed
capability machinery and sealed semantic telemetry.

The following are not established:

- physical-remote performance—the inherited experiments use TCP loopback;
- a production refinement of the complete Tensor Process contract;
- remote view/mutation fidelity—H-LT1 observes a lost mutation and wrong topology;
- a nonempty application-certified strict closure;
- a strongest cache-equivalent Ray/PyTorch comparison on the disaggregation
  endpoint;
- a PyTorch-semantic fact that changes a useful physical action in GenTD26; or
- multi-GPU placement, cluster management or replacement of Ray.

SRG lifetime inference, ring streaming, automatic lifecycle, density and inherited
network-reduction claims remain outside the paper unless new measured-path evidence
independently establishes them.

## 4. Submission-critical mechanism

The first correctness milestone is a bounded production StorageGraph slice, not an
operator-specific patch:

1. mint durable logical storage identities;
2. represent views by storage id, dtype, shape, stride and offset;
3. bind committed storage versions and execution epochs;
4. retain exact ATen overload plus schema/runtime read, write and alias evidence;
5. execute natively on the worker and stage changed storages;
6. validate ownership, generation, guard and expected versions;
7. atomically publish the storage graph and a request-bound receipt; and
8. reconstruct output and input aliases against authoritative committed storage.

Unknown custom, Python, RNG or external effects must reject or use an explicitly
non-claim-bearing fallback. LazyTensor remains an optional certified capture
frontend; it is not the storage authority.

The minimum M0 is exact remote execution of frozen P1--P3 fixtures. P2 must preserve
transpose/narrow layout and mutation through the view. P3 must preserve parameter
updates and the relevant view relationships. Local reference-model success is
insufficient.

## 5. Path 2 protocol to freeze before comparison

Freeze in repository history:

- GenTD26 revision, tables, fields, filters and time windows;
- temporal scaling and open-loop replay policy;
- the mapping from anonymized base-model/LoRA/ControlNet identifiers to pinned open
  artifacts, including observed versus reconstructed fields;
- component sizes, load costs, GPU-capacity scaling and sensitivity ranges;
- workloads, seeds, arrival order, warm/cold state and trial boundaries;
- independently chosen SLOs and practical-significance thresholds;
- exclusion, missing-data, invalid-run and stop rules; and
- a reducer with positive, negative and indeterminate plants.

Preserve trace locality and popularity; do not claim absolute Alibaba model sizes or
deployment behavior that the release does not expose. Use trace windows or trials,
not pooled requests, as statistical units.

Before building a policy, run an analytical opportunity screen. If all useful
actions depend only on explicit component identity, size, load cost and recency,
Path 2 remains evaluation realism but cannot support semantic novelty.

## 6. Strongest substitute, implemented first

The primary substitute is not bare Ray. It receives:

- a programmable one-request PyTorch actor/service;
- the same open artifacts and GPU-resident component cache;
- the same trace, batching opportunities, capacity and physical network;
- explicit component/version/size/profile metadata;
- ownership, authoritative generation, request identity, idempotent replay, expiry
  and cleanup matching Djinn's claimed guarantee scope; and
- the same controller and policy except for the semantic-evidence ablation.

Also report static residency, LRU/component caching, a trace/profile-prefetch
controller and an offline oracle. Add Accelerate or a specialized diffusion server
when it answers the same endpoint. Validate the baseline guarantee matrix and its
plants before reading comparative outcomes.

Two systems named by the GenTD26 release are mandatory positioning threats:

- MLoRA in *Understanding Diffusion Model Serving in Production* (SoCC '25)
  already combines global cache coordination, dynamic scaling, heterogeneous fast
  instance templates, optimized I/O and hierarchical cost-aware prefetching on the
  production workload lineage; and
- Rock (CLUSTER '25) already combines heterogeneous queues with multilevel LoRA
  placement under production-derived multimodal load.

If their explicit component/DAG abstractions cover the useful Path 2 action, a
Ray-only win is insufficient. Reproduce the relevant policy class when feasible and
position unsupported full-system comparisons explicitly. GenTD26 cannot be treated
as an unevaluated workload whose component-cache opportunity Djinn discovered.

## 7. Physical controlled deployment

The confirmatory setup requires a CPU-only client host and a physically separate
GPU-worker host. Record NIC, topology, driver, runtime, package locks and clock
authority. Measure application bytes at the transport boundary rather than inferred
payload size.

One GPU worker can establish remote execution and node-local sharing only. Any
multi-GPU placement, failover or cluster-manager claim requires at least two GPU
workers and a separate protocol. Ray remains an admissible process/cluster
substrate.

Primary endpoint: paired, crash-inclusive SLO-goodput or safe capacity. Required
secondary endpoints are p50/p95/p99 latency, queueing, warmup, component
loads/evictions, transport bytes, allocated/reserved/device-total HBM, unexplained
bytes, OOM/unsafe admissions, retries, cleanup and unsupported/Unknown coverage.

## 8. Load-bearing ablations

Hold workload, controller and policy constant while varying:

1. Djinn versus the cache-equivalent Ray/PyTorch substitute;
2. PyTorch-derived semantic evidence versus explicit ID/shape/profile metadata;
3. shared versus unshared immutable Text;
4. transactional Data enabled versus a correctness-equivalent explicit path;
5. capture enabled versus explicit program submission;
6. local loopback versus physical remote client; and
7. mechanism enabled versus disabled or causally corrupted.

A semantic ablation that does not change an admission, placement, residency,
movement or publication action defeats the semantic-resource claim even if some
unrelated implementation difference changes latency.

## 9. Breadth and claims

Confirm the same mechanism on at least two structurally different real applications.
The trace-derived diffusion reconstruction supplies workload realism. At least one
application must exercise the PyTorch-specific contract claimed by the mechanism;
microfixtures certify semantics but do not establish impact. Unsupported programs
remain in closure accounting.

Permitted descriptions before confirmation:

- GenTD26 supplies public production-derived workload dynamics and explicit
  component/load/queue/memory telemetry.
- The controlled branch evaluates a reconstructed workload on investigator-operated
  infrastructure.
- The external semantic-observation result remains indeterminate.

Forbidden before confirmation:

- “Alibaba/Roboflow validates Djinn”;
- “production deployment of Djinn”;
- “PyTorch semantics improve scheduling”;
- “transparent arbitrary PyTorch”;
- “cluster manager,” “multi-GPU,” or “Ray replacement”; and
- any inherited density, streaming or physical-network number.

## 10. Immediate gates and schedule

### 2026-08-20 execution checkpoint

The local correctness portion is complete: StorageGraph M0 passes 23/23
post-commit CPU/A40 loopback-TCP tests, while the strongest equal-information
Ray/PyTorch arm passes 27 post-commit tests, all 22 CPU plant records and a real
local Ray/A40 process-boundary probe.  The trace opportunity result is
`EXPLICIT_CACHE_ONLY`.  Physical two-host execution, measured wire traffic, trace
replay and a real application causal action remain absent.  Therefore the current
management result is `DEFER_PHYSICAL_CAUSAL`; this is not a failure of M0
correctness and not authorization for comparative performance.

The September ASPLOS deadline leaves no room for an open-ended rebuild.

**Days 0--2:** freeze the unified hypothesis, Path 2 reconstruction, strongest
baseline, endpoints, mapping and stop rules. Secure a second physical host.

**Days 3--5:** run the trace opportunity bound; validate the baseline; implement
the remote StorageGraph M0 for P1--P3; and demonstrate one candidate physical action
under both semantic and explicit metadata.

**Day-5 submission gate:** defer the September positive system paper if any of the
following holds:

- P2/P3 are not exact remotely;
- no physical remote client/worker pair is available;
- the explicit controller makes the same action and is practically equivalent;
- the trace supplies only an immutable component-cache problem;
- the strongest baseline is unavailable or guarantee-inequivalent; or
- no real application exercises the claimed semantic mechanism.

**Days 6--12:** only after the gate passes, finish the bounded mechanism and run
matched experiments.

**Days 13--16:** confirmatory trials, statistical analysis, sealing and figures.

**Days 17--20:** assemble and red-team the eleven-page paper and artifact. The first
two pages must state one OS/PL/architecture insight, exact scope, the strongest
baseline and one supported causal result; they must not enumerate nine loosely
connected subsystems.

## 11. Paper decision rule

A positive ASPLOS result requires:

- exact declared-subset correctness, including every admitted storage/effect class;
- zero unsafe confirmatory actions and bounded Unknown/unexplained bytes;
- a physical-remote result;
- a guarantee-equivalent strongest substitute;
- a semantic ablation that changes a consequential physical action;
- a prospectively meaningful improvement whose lower confidence bound exceeds zero
  and whose point estimate clears the frozen practical threshold; and
- the same causal mechanism on at least two structurally different applications.

One-domain success narrows the paper. Baseline equivalence, a failed semantic
ablation, unresolved correctness, loopback-only evidence or a missing real
application yields `DEFER`; prior OSDI acceptance does not override these gates.
