# R9 reuse assessment — source audit and completed comparison

This is an implementation map, not owner scientific acceptance. The two meaningful
uses are ordinary incremental generation/KV and immutable recipient continuation.
Two donor interventions on one checkpoint are not two applications. Paths below
are repository-relative; acquisition manifests preserve the exact source.

| Responsibility | Actually shared | Specialized work / remaining boundary |
|---|---|---|
| GPU-free model declaration and identity | `djinn/core/model_execution_serializer.py` and ordinary server registration/model cache; both operations arrive through `EnhancedModelManager.execute_model` | Continuation adds one validated request field and a JSON handle contract. It does not introduce a second model loader or transfer weights to clients. |
| Model execution and GPU admission | `server.py:_execute_model_impl._run_forward`, `gpu_execution_guard`, `GpuReservationController.reservation`, `HybridExecutor.execute_with_lazy_outputs` | Generation runs `run_generation_loop`; continuation runs its named adapter. Handle-only execution skips the meta-input estimator, not the GPU guard. Explicit working-copy bytes have their own allocation preflight. |
| Session identity / explicit phase entry | Public coordinator, `signal_phase_async`, `handlers/agent_handler.py` | IO_WAIT invokes KV eviction and explicit-state `park_session` separately. COMPUTE invokes explicit-state restore and KV restore separately. This is shared orchestration, not one atomic move spanning both stores. |
| Private-state storage | No common physical representation | `multi_tenant/kv_session_manager.py` with `host_swap_pool_v2.py` versus `PersistentStateStore`. KV has a growing cache/pending-token contract; continuation has immutable tensor members and saved per-layer arguments. The baseline needs neither a universal tensor heap nor KV support for this one operation. |
| Restore admission and completion | Both use the process GPU guard/reservation infrastructure | KV owns its swap transitions; explicit-state borrows restore members and retain CUDA completion events. Different locks, metadata and failure paths remain. No crash-durable or automatic-retry guarantee is inferred. |
| Continuation ownership / reuse | Existing `PersistentStateStore.persist`, `borrow_many_for_execution`, `park_session`, `release_session` | `ContinuationExecutor` adds handle/model/role validation, closed context encoding, immutable working copies and metadata cleanup. KV does not use this borrow representation. |
| Weight scheduling | Same model cache and ring implementation; R9 regions feed actual pass/slot/prefetch consumers | Explicit GPT-2/Llama/OPT schedules and tail rules are architecture adapters. This is neither arbitrary Python continuation nor automatic ATen lifecycle inference. |
| Completed explicit close | `server.py:_close_session_resources` routes both stores and session cleanup | KV cleanup and explicit-state cleanup are separate. The continuation branch fences its backing plus records with the existing GPU guard. CLEANED session tombstones remain intentional. Bounded explicit-close qualification does not qualify arbitrary expiry races. |

## Integration delta and maintenance burden

R9 reused model registration, transport, execution serialization, admission,
phase dispatch and explicit backing rather than building another service for the
new operation. New production work is the request/handle contract, the named
continuation adapter/store binding, bounded server/executor plumbing, and region
selection in existing ring hooks/streamer. A standalone comparator can implement
one operation with much less surrounding machinery; that is not a defect in the
comparison and its conveniences must not be taken away.

The comparator therefore receives the optimized ring backend as reusable code,
but retains its independently implemented checkpoint/context/suffix logic. It is
permitted a 37-GiB private weight window under the common 40-GiB allocation ceiling,
instead of being forced into Djinn's smaller VMU-selected window. Its transport is
a real GPU-free socket client with TCP_NODELAY, and its bundled endpoint performs
the same known-in-advance analysis. This controls against calling a weaker
offloader a framework advantage. It is a specialized shared-code worker, **not**
an unmodified branded SOTA system. The independent Accelerate oracle remains a
separate numerical and composition qualification.

## Scientific interpretation to apply after timing

- Resident GPT-2 comparisons can expose fixed endpoint costs with both models
  fully resident. Oversized OPT comparisons also include the consequences of
  placement policy and usable weight capacity; their ratio is not pure RPC tax.
- Suffix versus full recomputation tests a mechanism available to both systems.
  It cannot prove Djinn differentiation. Known-in-advance analysis must also be
  compared against the bundled retained worker, not only stepwise RPCs.
- Bundling here coalesces RPCs; it does not batch the three intervention copies
  into a single GPU forward. Such batching could further amortize weight traffic
  for this known-in-advance operation, but is not qualified or measured here.
  These are capable batch-one controls, not proof of the best achievable
  incumbent performance. A positive superiority claim would need that alternative
  addressed; losing to the present worker cannot establish superiority over it.
- If the common service infrastructure costs acceptably little at a useful
  complete operation, that supports an integration/abstraction argument. It does
  not establish lower application code complexity or an unavailable competitor
  capability. Report specialized/duplicated responsibilities even if timing wins.
- Both sessions fit in this fixture. Physical reclamation is qualified separately;
  useful sharing capacity, throughput under pressure and an agent-density headline
  are not established. No gratuitous tensors or invented idle times will be added.
- Existing KV behavior must be rechecked on the combined build if an affected seam
  changed. The old KV application feasibility negative is not being reopened as a
  search for a favorable tool delay.

No automatic PROCEED follows from this map. The R9-5 complete-episode results,
all-case task effects and the existing competing-system capabilities determine
whether to recommend PROCEED, NARROW, INCONCLUSIVE or no differentiated result.

## Completed R9-5 assessment

`RESULTS_R9_20260907.md` records all cuts, raw block ranges and resource costs.
Across three blocks, Djinn/retained-stepwise complete-cost ratios are 2.725–2.992
for resident GPT-2 and 1.150–1.192 for oversized OPT-30B. Bundling does not
reverse this finding. The late OPT suffix/recompute ratio of about 1.41 is a
benefit available to the capable worker, not evidence that Djinn is faster.
The resident VMU eagerly allocates a Text slab: peak live allocation is about
21.26 GiB versus 0.259 GiB in the specialized worker. No memory-efficiency
advantage follows. The old public KV workflow passes 13/13 on the combined build.

Recommendation: **NARROW**. Integration reuse is real and traceable; acceptable
cost, broad generality and novelty are not established by this map. Keep the
qualified architecture as a bounded candidate argument, with the negative costs
visible, rather than promote a recomputation result as a Djinn advantage.

## R9-E cost clarification

The historical costs above remain valid for their configurations. The completed
`RESULTS_R9E_20260907.md` separates placement from the surrounding service: matched
OPT placement leaves a 0.54–2.75% complete-episode gap versus retained stepwise
(0.61–2.38% versus bundled), across three descriptive blocks. This materially
improves the cost case for the existing reuse map. GPT-2's cap reduces physical
allocation to 0.529 GiB but leaves roughly 2.6–2.9× complete-operation cost.
No new shared abstraction or application was added in R9-E; C3's specialized
stores/adapters remain. More OPT weight residency also reduces other-state
headroom. Keep NARROW pending author scientific acceptance, not a new generality,
useful-density or latency-superiority verdict.

## External capability check (read 2026-09-07)

NNsight documents GPU-free remote intervention and sessions that share intermediate
values across traces within one bundled request, returning selected results.
[Official remote execution/session documentation](https://nnsight.net/features/13_remote_execution/).
It also documents replacing a module's computation with a supplied result.
[Official skip API](https://nnsight.net/features/11_skip/).
These capabilities rule out claiming that remote analysis necessarily transfers
every activation or recomputes every prefix. They do not, by themselves, qualify
this exact oversized offload composition or independent cross-request lifetimes.
No NNsight performance ratio is claimed by the shared-code baseline campaign;
its actual selected composition needs separate qualification before such a claim.

## R9-D executed differentiation (2026-09-07)

The prerequisite above is now executed; preserve the historical wording as the
state before R9-D, not an outstanding capability uncertainty. Actual NNsight 0.7
with Accelerate matches all 96 original reference case/cut combinations across
GPT-2 and oversized OPT. A named custom CPU-state/socket wrapper qualifies the
same independent-request operation; this is not hosted NDIF. Remote intervention,
retained activation reuse and skipped computation are not exclusive to Djinn.

`RESULTS_R9D_20260907.md` records the prospective 18-arm/324-episode pilot.
Djinn takes 0.301–0.306× this stock-offload composition's oversized complete cost,
but 1.001–1.021× the capable shared-ring worker's cost. GPT-2 remains slower than
both. NNsight's recorded host VmHWM-sum peak is much lower (36.568 versus 96.350
GiB for OPT); this includes loading, not warm-only unique RAM. These results are
policy-specific integration tradeoffs, not superiority over optimized reuse or
a quantified intrinsic framework tax. The shared-ring control prevents the stock
offload gap from becoming a novel-abstraction claim.

Actual three-copy batching now has 96/96 exact same-checkpoint full-replay cases.
Original batch-one full logits differ, including three sign reversals among weak
early OPT effects. This does not make batching an incapable baseline. Its task
resolution and application-equivalent timing remain open. The current operation
also deliberately computes B on the donor's prompt; minimum-cost offline analysis
may reuse that output. The lifecycle timing is not the cheapest analysis endpoint.

A CPU probe in the newer environment further shows why simply composing hooks
is insufficient: raw projected-OPT order fails even full-forward controls with
two/three slots; an existing explicit full schedule restores exactness but still
copies skipped-prefix weights. This motivates execution/placement composition
obligations, not an assertion that only Djinn can implement them.

C3's source map is unchanged: shared registration, ownership, admission, phases
and model execution coexist with specialized continuation/KV stores and named
architecture adapters. Recommendation remains **NARROW**. Next is an explicitly
defined analysis-outcome/numerical comparison, not more ring tuning, a unique-
capability headline or manuscript promotion. Owners still decide scientific value.

## R9-F3: incremental integration and the correct control interpretation

The shared-ring worker is **an extraction/control of Djinn's weight engine**, not
independent prior art against that engine. Its own recipient/context/suffix logic
is independently implemented, but its weight storage, hooks, streamer and region
consumer import Djinn. Near parity therefore measures the surrounding service's
cost for this operation. It neither disproves an engine contribution nor establishes
one. Conversely, a slow default Accelerate placement policy cannot establish a
new lifecycle abstraction. The R9-F1 independent policy comparison addresses that
separate explanation; do not replace it with the shared-code control.

The actual incremental integration is bounded and identifiable:

| Existing responsibility | What continuation reused | What it still added |
|---|---|---|
| Declaration and model identity | Existing client serializer, registration and cached physical model | An allowlisted `continuation` field, schema/role/handle validation and fingerprint/model/adapter checks |
| Admission and execution | The same server `gpu_execution_guard` and reservation around `_run_forward` | A working-copy preflight; the handle-only branch bypasses only an inapplicable input estimator |
| Persistent backing | `PersistentStateStore` publication, versioned borrow, CUDA completion and session release | Immutable recipient/donor records, context encoding, model-specific suffix adapter and capture rollback |
| Placement phases and explicit close | Existing coordinator/phase handler and store operations | Metadata cleanup alongside backing close; no new transport or independent parking allocator |
| Weight execution | Existing ring, resident bindings, slots and streamer | A declared full/suffix execution region and consumers that stop prefetching outside it |

KV remains a separate growing-cache representation with a pending-token protocol,
`KVSessionManager` and `HostSwapPool`; continuation uses immutable tensor members
and saved layer arguments. Common orchestration does not make the two stores one
atomic heap or automatically infer their lifetimes. The current server also has
stale commentary about fresh per-request streams and serialization having no
throughput cost; the executor now reuses its compute stream, and the no-cost
assertion is not evidence. This follow-up does not change runtime code.

`20260907_r9f_cpu_v2` reruns the 36 existing continuation runtime tests together
with follow-up reducer/precision controls. `20260907_r9f3_mutation_v1` replaces
only the production method **in a disposable CPU process**, bypassing its call to
the common working-copy admission helper. The named refusal test then fails
because the expected refusal never occurs. The normal method passes. That is
discrimination for this dependency, not a general proof of admission or concurrency.
The earlier physical KV/continuation qualifications remain separate evidence;
they were not rerun or relabeled as new GPU-sharing results here.

The incumbent wrapper has a different, legitimate decomposition: NNsight provides
capture/intervention/skip; Accelerate provides placement; a named socket wrapper
adds owner-scoped CPU dictionaries, handles and explicit cleanup. Its selected
single-model, serialized operation does not need Djinn's entire policy framework
to be competent. Adding KV to that wrapper would require a cache representation
and lifecycle integration; merely observing that work is needed does not prove
it costs more than Djinn's integration. No developer-hours, lower-LOC or unique-
capability advantage follows from this source map.

The scientifically supportable reuse claim is therefore **one service reuses
specific identity/admission/lifecycle/weight-execution components across two
different state contracts**, with their specialized work disclosed. Its useful
memory-sharing advantage and differentiation remain unestablished. Do not count
two interventions as two applications, or use the tiny retained state in this
fixture as evidence of meaningful pressure.

The corrected stage reconstruction is `20260907_r9f3_reuse_v2`. It cross-checks
tracked files reconstructed from each saved HEAD+patch against executed-source
copies where both exist. R9-2 changes the existing serializer (+1), hybrid
executor (+38/−4) and server (+42/−5); the new contract/executor are present in the
later copy but their pre-stage file contents are not reconstructible from the
earlier capture/HEAD, so no zero-line baseline is invented. R9-3 changes the
existing hooks (+62/−3), streamer (+22/−4) and continuation adapter (+79/−10).
The other recovered common components are unchanged between those stages.
These numbers identify integration boundaries, **not productivity or novelty**.
The v1 inventory is superseded: its empty substitutes for uncaptured files made
existing components look added/deleted despite explicit missing-capture flags.

R9-F is now executed (`RESULTS_R9F_20260907.md`). The policy attribution narrows
the old default-composition interpretation: OPT NNsight's ordinary forward drops
from 3.510 s to 1.127 s with qualified pinned host backing/cache policy, while
native HF changes similarly. This is not yet an improved end-to-end lifecycle
measurement. The local two-copy analysis removes one suffix weight pass and lowers
OPT cost, but unresolved weak-effect numerics preclude an equal-quality speedup
claim. Neither finding changes the concrete reuse map above. They redirect the
next comparison to the improved independent composition and a declared analysis
resolution, rather than a novelty argument from a slow default or from code reuse
alone. No production runtime was changed in R9-F; final focused CPU coverage is
`20260907_r9f_cpu_v4` (62 tests and 80 subtests, not a full repository qualification).

## R9-G: improved complete lifecycle comparison

`RESULTS_R9G_20260907.md` closes the improved-incumbent measurement recommended
above. Both improved NNsight request-by-request and bundled implementations match
the complete original operation. Three fresh-process timing blocks give Djinn
1.3–2.9% lower OPT latency under the fixed 37-GiB weight target, not the earlier
approximately 3.3× default-policy gap. Djinn uses about 1.47 GiB more peak live GPU
and substantially higher host counters (loading-inclusive HWM sum 96.36 versus
56.74 GiB; warm worker RSS about 39.19 versus 28.2 GiB). The resident case remains
slower for Djinn. These are tradeoffs, not Pareto superiority or a causal proof of
an intrinsic architecture advantage. The incumbent's legal remaining headroom
was not exhaustively optimized.

The concrete reuse map survives; no new shared abstraction was implemented here.
The comparison supports competitive oversized service cost at this fixed target,
not unique capability, a memory-density benefit, lower integration effort or a
strong paper core by itself. Keep NARROW and the explicit application/resolution/
state-demand question. Further latency promotion needs a matched-actual-resource
control; a broader pressure campaign still needs a selected demand question.
