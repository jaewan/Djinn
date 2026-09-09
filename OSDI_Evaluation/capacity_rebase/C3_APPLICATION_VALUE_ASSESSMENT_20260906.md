# C3 reuse and application-value decision — 2026-09-06

Status: **reuse exists; useful differentiation and C2 remain unestablished**.
This assessment uses the executed code paths and bounded evidence, not reviewer
votes. It does not change the owner's performance-route choice into a semantics
paper or authorize another application campaign.

## Red-team follow-up (2026-09-06; separate build)

The owner subsequently authorized the repairs recorded in
`REDTEAM_REPAIR_RECORD_20260906.md`. Allocation-site checks now cover persistent
copies (including implicit borrow restoration) and activation capture/patch
temporaries. These use a common preflight helper; they do not predict complete
model workspace, enforce one host quota, or provide atomic admission for
arbitrary concurrent callers. The table below records the **R4 baseline** and
must not be read as a current implementation census after those repairs.

The follow-up also qualifies small streamed activation composition on the GPU
against an independent resident hook oracle. This is separate from the CPU test
below, and still not an oversized public application or an affordable-reuse
comparison. Model retirement remains explicitly unsupported for ring-backed
cache entries; slab ownership is now distinguished from logically loaded bytes.

Current LMCache documentation is stronger prior art than the R4 discussion
captured. Its HiddenStateStore retains per-token intermediate activations with
KV chunk identities; separate pinned pools and coupled eviction have documented
semantics. That is not a universal owner-controlled state ABI, but defeats a
claim based only on supporting non-KV tensors.
[Primary hidden-state documentation](https://docs.lmcache.ai/non_kv_cache/hidden_states.html).
Its SDK also exposes KV retrieval/edit/store workflows; editable state alone
does not distinguish Djinn.
[Primary SDK documentation](https://docs.lmcache.ai/mp/sdk.html).

NNsight remote sessions remain the appropriate alternative for interventions
that can be bundled into one job. A needed cross-completed-request lifetime
is a candidate distinction, not a fact established by the composition test.
[Primary session documentation](https://nnsight.net/features/13_remote_execution/).

**Decision unchanged:** no C2 pass and no demonstrated affordable C3 reuse.
Known allocation-site checks improve validity; neither a GPU composition nor
separate storage classes determine novelty by themselves.

## What is shared, and what is not (R4 baseline)

| Operation | Shared execution/lifecycle infrastructure | Specialized part / qualification gap |
|---|---|---|
| KV continuation | client serializer, ModelCacheV23, HybridExecutor, authoritative session close | KVSessionManager and HostSwapPool maintain their own format, placement and flags |
| Activation capture | same service/model/executor; ActivationSession calls PersistentStateStore.persist | module resolution and activation selection are adapter-specific; allocating captured state is not automatically exact-byte admission |
| Later activation patch | same service/model/executor; store borrow restores parked state and pins lifetime | borrow restoration can directly allocate device state; it is not the explicit COMPUTE path's exact-byte reservation |
| Close | server._close_session_resources coordinates KV close, persistent-state release, pending work and references | shared close orchestration is not proof of one unified storage manager |
| Weight streaming | both operations can execute modules using ring parameter hooks | fractional registration is now exclusive to one checkpoint; it is not safe multi-model ring scheduling |

Primary local sources: `djinn/server/activation_hooks.py` (`_install_capture`,
`_install_patch`), `persistent_state_store.py` (`persist`, `borrow_for_execution`,
`_begin_borrow_locked`, `park_session`, `release_session`),
`djinn/handlers/agent_handler.py` (COMPUTE/IO_WAIT), and `server.py`
(`_close_session_resources`, `_execute_model_impl`, `_run_with_qos`).

This is meaningful implementation reuse, not merely similar function names.
It does not establish lower integration/maintenance cost than an equally capable
worker, acceptable service overhead, or universal tensor-process admission.

## New bounded composition test

`tests/test_c3_streamed_activation_custody.py` uses the real ring, streamer,
weight hooks, ActivationSession and PersistentStateStore together:

1. Capture an output of a genuinely streamed layer.
2. Park the owning session's activation using the existing store.
3. Execute an unrelated input using the same model while that state stays parked.
4. Restore implicitly by borrow and patch one position in a later request-shaped
   invocation; match an independent resident-module hook oracle exactly.
5. Reject a foreign borrow; release the state; reject use after release; check
   the patch does not remain installed on subsequent execution.

The altered output differs from the unpatched result (non-degenerate numerical
intervention). The combined CPU test/state-store/activation-hook suite passed
47 tests in the first run; subsequent verification is recorded in the closure
artifacts. This tests lifecycle composition on CPU, **not real clients, GPU
reclamation, an oversized application, task quality, admission or performance**.
Its synthetic inputs are not presented as a practitioner workload.

## Prior art that constrains the claim

NNsight's documented `model.session(remote=True)` already places multiple
forwards in one remote request, retaining variables across traces without
returning intermediate activations to the client. Its practical patching guide
also optimizes saved data, batching and skipped modules. A baseline that sends
every activation back to the client is therefore inadequate.
[Primary guide, April 2026](https://nnsight.net/blog/2026/04/30/how-to-make-your-ndif-experiment-130x-faster/).

NNsight also documents a vLLM backend with intervention support. Do not write
that intervention interfaces and optimized inference services are categorically
disjoint. The actual supported operation, backend, version and limitations must
be compared. [Primary backend documentation](https://nnsight.net/features/15_vllm_support/).

The narrower candidate distinction is **state retained across completed,
separately admitted requests while its device allocation is reclaimable**.
This is not a verified absence claim about every NDIF deployment. A shared actor
can also retain CPU tensors and restore them; that is the primary defeater.
Cross-request reuse normally remains inside an authorized session. Arbitrary
cross-session access is not the intended capability.

The pinned NNsight cache documentation also defaults activation storage to CPU
and supports selecting modules. This independently defeats any premise that a
competent intervention baseline must retain all captured activations in HBM.
That cache API's save/return behavior is a separate issue from device placement
and must not be silently equated with worker-local cross-request custody.
[Pinned cache documentation](https://raw.githubusercontent.com/ndif-team/nnsight/87f4dadaae254c6d36e8820cc83a251623b8dda7/docs/usage/cache.md).

A bounded check for practitioner demand found a concrete report that repeatedly
starting a large-model vLLM instance slows NNsight iteration, with a request for
a persistent standalone server. This is evidence that retained-model service
is useful, not that Djinn's additional cross-job private-state boundary is
needed. Do not infer absence of a current solution from the issue's open label.
[User report, July 2025](https://github.com/ndif-team/nnsight/issues/493).

## Historical evidence corrections relevant to C3

- The located T4 Djinn probe (`scripts/asplos_t4_djinn_probe.py`) performs
  adoption/read and checks shape/finite values; its captured summary is not an
  independently verified adaptive patch operation with no activation egress.
  Do not use that summary to establish the stronger table description.
- `experiments/t4/ray_actor_arm.py` is a real retained-model/state alternative,
  not a strawman. However, its current implementation lacks parking/admission,
  hook removal in a finally block, and complete receipt cleanup on close.
  Its line count is not the cost of all Djinn obligations.
- Conversely, do not burden the actor with every Djinn feature if the selected
  application does not need those semantics. Compare the actual required job,
  and separately state any stronger semantics Djinn offers and their cost.
- The existing local-document candidate remains closed: the repaired probe did
  not establish a useful retained-history advantage or a representative state
  residency opportunity. Short lookup time is not a universal parking theorem.

## Thought experiments and decisions

| Scenario | Strong alternative | Decision |
|---|---|---|
| A predeclared causal patch map | One server-side NNsight session; retain only selected activations and batch where supported | Meaningful ML task, but it does not itself justify separately admitted requests or idle-state capacity. Do not select it as C2 just because the hook works |
| A researcher decides the next intervention after a completed result | Shared actor retaining CPU state; or a long-lived remote session with streaming interaction | Candidate only if real workflow requirements favor completed jobs and reclamation. No trace or user requirement presently establishes that benefit |
| Long idle intervals but no memory pressure or competing demand | Leave state resident | Parking provides no demonstrated application gain |
| Tight memory and useful competing work, including queueing beyond tool time | Competent offload/recompute/admission policy with the same information | This could favor managed residency, but requires joint demand/state/return observations and an application outcome comparison |
| Many colleagues share one popular model | Ordinary retained-model worker with a session-state dictionary | Sharing the immutable checkpoint is useful but not the distinguishing contribution |
| Oversized model plus retained activation | Offloaded model with worker-local CPU activation storage | Joint mechanism qualification alone does not establish a new capability over that composition |

## Research acceptance decision

**Do not fund a new activation-capacity campaign or a uniform-state-manager
rewrite on this evidence.** The existing capacity and memory questions now have
bounded answers in `NCAP_RESULTS_20260906.md` and `NMEM_RESULTS_20260906.md`;
retain the composition test as C3 mechanism evidence. No selected C2 instance
or defensible top-tier core follows from those results.

One genuinely missing input remains: an independently motivated practitioner
operation or existing trace that requires retained state across completed jobs,
with useful competing demand under a resource limit. A CPU-only trace study can
analyze existing observations; it cannot invent live KV bytes, reclaimability,
an idle distribution, or an application's service requirement.

A bounded check of the already-local GenTD26 dataset README found real request,
queue, loading and container-memory observations for a diffusion/LoRA service.
Those schemas do not identify a session's live private state across completed
requests or its reclaimable bytes. Container GPU utilization is not that missing
measurement. No new trace extraction or diffusion workload campaign was started.
Local source: sibling `clusterdata-gentd26/cluster-trace-v2026-GenAI/README.md`.

If that input arrives, the next scientific experiment is an equal-task
comparison against the strong actor/session alternative, with useful completed
work and quality preserved. If it does not, keep C2-dependent development paused
and discuss a different paper scope explicitly. This is a decision about the
current evidence, not a proof that no valuable Djinn workload can ever exist.

## Paper argument after the closure packet

**Problem hypothesis:** in interactive model work, a tensor can remain useful
after the execution job that created it has completed. Its logical lifetime,
GPU residency and right to execute need not have the same duration. The
interesting research question is whether a reusable service boundary for those
lifetimes makes important workflows materially easier or cheaper to support.
Neither saving tensors nor moving them to CPU is the new claim.

**Implemented distinction:** the public Djinn worker combines ordinary model
execution with explicit state ownership, borrowing, placement and session
cleanup, while retaining model-specific mechanisms for KV and interventions.
The activation adapter really uses the generic store; the service really can
execute a model larger than HBM. The observed safety/accounting gaps prevent
describing every allocation route as uniformly admitted or the entire service
as a certified tensor-process abstraction.

**Closest alternative:** an optimized NNsight remote session when the job can
be bundled, or an equally capable retained-model worker when state must survive
completed jobs. Let that alternative use CPU state, the same offload layout,
minimal retained slices and the same idle information. Djinn need not perform
an operation that is impossible to program with an actor; it must show a
materially useful reusable implementation boundary and its measured cost.

**What the present results establish:** bounded oversized public execution,
specific safety repairs, bounded observed memory behavior, and a CPU stateful
composition. N-CAP answers one configuration's cost against a qualified
offloader, not why the general service boundary is worth having. The missing
experiment is an equal-task integration/outcome comparison for a justified
cross-job stateful operation. Until that operation is supplied, the responsible
research action is a scope decision, not further ring tuning or a fabricated
application workload. A revised original paper must make this distinction
explicit rather than replace withdrawn headlines with mechanism milestones.

The completed capacity estimate is a 13.0–13.9% warm-request latency cost
against the selected offloader configuration, with similar observed whole-GPU
peaks. That is more informative than the earlier unpaired comparisons. It does
not establish that the extra service boundary is useful enough to pay for,
especially when the relevant actor/session alternative has not been evaluated
on a justified application operation.
