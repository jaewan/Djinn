# Request and lease lifetime: implementation decision

Date: 2026-09-14. Status: **design selected after review; implementation and new qualification remain to be done**.

The user asked for an expert panel, a decision after critical review and thought experiments, and a prompt for a new implementation agent. Three AI reviewers examined concurrency safety, implementation fit, and evidence/acceptance. Root reconciled their recommendations and challenged the self-finalization ordering twice. This is an implementation decision for the existing plan, not an external human audit or a claim of tested correctness.

Start implementation from [START_REQUEST_LEASE_AGENT.md](/home/anna_yoon/Djinn_document_cleanup_20261030/before-repo/START_REQUEST_LEASE_AGENT.md). Research scope remains master plan §14.41; this package advances implementation plan §10. The earlier [generic ownership proposal](../artifacts/remaining_work_20260914/lifecycle/qos_followup/default_scope/generic_ownership_design.md) supplies background. This document resolves its open policy choices and supersedes its ordering where they differ.

## 1. Evidence and scope

Reviewed checkout: branch work/h100-integration-20260910, HEAD 78234babcbe6d03cda9b732e859c8e62b12bf17d plus substantial dirty/untracked integration. [Source-review receipt](../artifacts/request_lease_design_20260914/source_review.json) records selected hashes and worktree status. HEAD is not a complete source identity. Another agent's placement fix and registration phase instrumentation are present and must survive this work. No runtime edit, test, model execution, or GPU job was performed by this panel.

The [H1 incident](../artifacts/remaining_work_20260914/lifecycle/h1_expiry_review/post_acquisition_addendum.md) records arena reclamation about 648.5 seconds before the first model execution finished, followed by late KV/activity publication and a success response. No actual arena reuse or invalid memory access was observed. Later stale-publication containment detects invalid authority but does not prevent early reclamation. The earlier H1 numerical PASS and Tiny_v4 normal PASS remain source- and scope-specific.

Existing off-loop controls qualify a selected owned path. Some replace the close body or use no real arena. They do not establish the complete monitor → server → scheduler → GPU → state → arena-release ordering.

**Selected scope:** one explicitly enabled worker profile, provisionally named DJINN_REQUEST_LIFETIME_V1=1, supporting known-model ordinary forward/generation and semantic prefill/decode with explicit sessions, in blocking and async-result forms. Use concrete outputs and existing supported precision/resource policies. Ownership must work independently of DJINN_OFFLOOP_MODEL_LAUNCH; validate inline and the existing supported off-loop configuration. Thread placement/stream policy remains governed by the existing off-loop profile.

V1 admits at most one distinct mutating logical request per session; duplicate async submission observes the existing record. Different sessions retain the existing scheduler behavior. Keep a set of request records internally so close does not depend on a single task identity. FENCE and phase changes require quiescence and their own owned mutation/cleanup boundary. Background phase handlers must not escape that boundary; unsupported phase behavior refuses before mutation. Breakpoints, lazy/activation protocols, arbitrary continuations, tensor-process/storage-graph execution and implicit sessions remain unsupported in this profile until separately controlled. Refuse bypass routes before they touch a protected session. Do not claim generic default-service repair from a V1 pass.

## 2. Decisions

### D1. Heartbeat expiry and request deadlines are different authorities

- Heartbeat freshness authorizes new admission and starting queued work.
- Admit a request record and exact-lease resource hold before the first tenant-admission, queue, or other asynchronous resource-use boundary. Admission/close/expiry must have a defined atomic winner.
- Grant STARTED under SessionManager.lock at the actual QoS callback entry, before any KV/restore/session-resource operation. The no-scheduler route uses the same helper. Validate exact lease, epoch, admission-open state, heartbeat freshness and total request deadline.
- Expiry winning that transition refuses the callback without model execution. STARTED winning permits that request to finish despite later heartbeat staleness, subject to its separate request deadline and hard revocation.
- STARTED is a logical execution boundary, not first CUDA launch. A STARTED callback waiting for the GPU guard may proceed after soft expiry. Recheck hard revocation and request deadline immediately before device launch and publication.
- Soft expiry closes admission, prevents queued/prestart callbacks from starting, and initiates graceful drain. A heartbeat that wins before the expiry cutoff may refresh the lease; a late heartbeat cannot resurrect an expiry-draining incarnation.
- Explicit CLOSE, request-deadline expiry, server shutdown, or a hard request cancellation revokes future uncommitted publication and drains owned work. Explicit CLOSE can upgrade a graceful expiry drain. Per-request cancellation must not revoke an unrelated request or replacement incarnation.

Use a finite server-owned monotonic total deadline established at admission, including queue time. A client may request a duration within a configured server maximum; choose and record the exact setting and request field before tests/acquisition. A server default is required. Reject invalid/nonfinite durations. Do not repurpose _deadline_ms silently: the current path uses it principally for queue/guard waiting, not a total lifecycle deadline. Retries do not renew the same request's budget. Heartbeats do not extend its request deadline.

The deadline bounds permission to execute/commit success, not guaranteed resource-release time. An inline model can block the loop, and already-issued CUDA work cannot be safely abandoned. Recheck the monotonic deadline even if a timer callback was delayed. Mandatory join, cleanup and terminal recording may outlive it. Unknown completion requires quarantine/restart, not a longer timeout or forced reuse.

### D2. Session incarnation, epoch, and request identity stay separate

- Require a nonempty explicit session ID and a nonnegative integer epoch on V1 session mutations. Reject booleans as epochs. Normalize session_id and _session_id once; reject conflicting values.
- Initial explicit admission establishes an epoch. Ordinary EXECUTE, heartbeat, CLOSE and phase operations require the exact current epoch; they cannot implicitly advance it. Only an idle FENCE may advance it.
- A CLEANED public ID may be reopened only with an epoch strictly greater than its retained high-water mark. Preserve high-water information independently of result payload retention. Do not evict it in a way that permits stale replay; use bounded admission if necessary.
- CLOSE of an unknown/old incarnation must not create, renew, fence or revive a session. Repeated CLOSE may acknowledge already completed cleanup for that exact identity. It must not act on a replacement.
- Bind every internal callback, resource hold, cleanup ticket, result record and finalizer to the exact lease/group instance in addition to the epoch. A mutable epoch alone is not an incarnation token.
- Validate V1 dispatch before the existing _accept_request_epoch helper can create/advance/revive state. It is unsuitable for historical queries or nonmutating close validation.

This contract is process-local. After a worker restart, use a fresh client session namespace. Do not claim protection against delayed messages across restarts; that requires a worker/session incarnation token in the wire protocol and is deferred. Existing epoch fields provide the bounded same-worker discriminator without adding that protocol now.

### D3. One registry connects existing owners

Introduce a small logical request/group record rather than another scheduler or replacement memory manager. The request contains unique internal identity, captured lease and epoch, parent/delegates, total deadline, lifecycle state, resource-drained signal, candidate/outcome ownership, terminal signal and finalizer role. Preserve existing GPU guard, placement incarnation/borrow, KV ownership, tenant reservation and host/output accounting.

Atomically publish async duplicate lookup, retained task and request ownership. A QUEUED transport response does not end the retained request. For V1, replace the short-lived off-loop request registry as authority; do not nest competing owner maps. Reuse the completion-safe scheduler child/slot join independently of thread offload. Preserve ContextVars and delegated ownership.

Use _task_lock → SessionManager.lock only for short, non-awaiting bookkeeping transitions. Never wait for the loop, GPU guard, CUDA, callbacks, tensor destruction, I/O or other async locks while holding the manager threading lock. The monitor does not acquire _task_lock. A reservation/registration rollback must release exactly its own hold; a provisional record must either be visible to close or refuse without resource use. Specify these linearization points before implementing them.

### D4. One close coordinator, two completion phases

Use one coalesced, exact-incarnation coordinator for soft expiry, explicit close, self-finalization and shutdown. State names can fit existing enums, but these semantic states must remain distinguishable:

| State | New work | Existing STARTED authority | Resource/reuse rule |
|---|---|---|---|
| OPEN | Fresh epoch/heartbeat/deadline checks | Valid until deadline/revocation | Holds remain charged |
| EXPIRY_DRAINING | Refuse; cancel queued/prestart | May finish under captured capability | No reuse; await resource drain |
| CLOSE_DRAINING | Refuse | Revoke uncommitted work, except elected finalizer's mandatory outcome-only completion | No reuse; cancel/join safely |
| STATE_DRAINED | Refuse | No session-state access | Arena may be released; logical outcomes still owned |
| CLEANED | Only strictly newer incarnation | None | Mark only after full close completion |
| FAILED/QUARANTINED | Refuse | No new launch/publication | Retain unknown/unreleased owners; never report cleanup success |

Phase 1 waits for resource-drained signals and zero session-memory borrows, then runs destructive resource cleanup and releases the arena. It must not wait for a self-finalizing logical parent's terminal future. Resolve session_state_drained only after successful resource cleanup. Phase 2 waits for terminal outcomes, retained-result insertion, required child/slot/quota finalization, then marks CLEANED and resolves external close. A failed phase 1 resolves a failure, not a successful drain; record the request error without cyclically waiting for phase 2. The incarnation remains non-reusable.

Queue submission is not cleanup acknowledgement. The monitor submits an exact-instance ticket outside its lock. Callback return, a Future being created, or a queue being empty does not authorize resource release. Repeated monitor passes coalesce onto the same ticket. A dead/stopped loop, missing coordinator, failed callback or timeout cannot fall back to direct arena free. Bounded shutdown may return incomplete while retaining owners.

### D5. Self-finalization runs in the logical owner

For V1, move _session_finalize orchestration out of _execute_model_impl's child-level finally. Run it in the logical owner after _run_with_qos joins its real child, slot finalizer and tenant cleanup. Before releasing an execution/tenant reservation that covers the returned object, transfer its surviving output charge to the retained owner, or retain that covering reservation until transfer completes. This handoff belongs inside the owned return/finalization path; parent-level output preparation afterward cannot retroactively close an accounting gap. Existing child-level error swallowing must not turn failed finalization into SUCCESS. A delegated model callback may not independently await close of its own parent; route a supported finalization request to the owner or refuse the unsupported direct path without a join cycle.

Selected ordering:

1. Finish GPU/session operations, establish the surviving returned-object owner/charge before releasing its covering execution charge, and join QoS/tenant finalization. Prepare a detached candidate response under that owner before releasing the session-memory borrow. Any detachment copy must admit overlapping old/new storage within the budget. There may be no uncharged interval. This is not yet terminal SUCCESS.
2. Elect the self-finalizer atomically while its session-memory borrow still exists. It may join a pre-existing soft-expiry coordinator. A hard external close winning first prevents election; the request unwinds with a terminal cancellation/error without awaiting its own close.
3. Release the session-memory borrow explicitly. Do not implement an exception that merely ignores a still-active borrow. The logical record and candidate output remain owned.
4. Await phase 1 cancellation-safely. The coordinator waits resource-drained signals, never the initiating parent's terminal future. Later external CLOSE callers join phase 2 and cannot cancel/reclassify the elected finalizer.
5. After phase 1 succeeds, atomically select terminal SUCCESS if deadline/authority still permit it. Cleanup failure selects ERROR; deadline/cancellation winning before commit selects cancellation. Mandatory cleanup and error recording are not abandoned.
6. Insert the retained outcome/tombstone and resolve logical terminal completion. Only then may phase 2 mark CLEANED and acknowledge external close.

Separating a session-memory borrow from a logical request record avoids the original circular wait. Moving self-finalization after QoS joining avoids needing a child/slot that remains alive awaiting phase 1. Do not generalize the latter to arbitrary child-initiated close without its own contract.

For ordinary non-self-finalizing requests, define the same atomic terminal-outcome commit against deadline/hard-close revocation. Before commit, revocation can select cancellation; after commit, repeated cancellation/late close cannot erase the chosen detached outcome. Result insertion and final bookkeeping remain finally-owned. Semantic mutations already committed before cancellation are not rolled back; retain an unambiguous terminal disposition and never silently replay the operation.

### D6. Async results outlive session resources without reviving them

- Use (session_id, captured_epoch, execution_id) for public async dedup/query identity, plus exact internal request/lease identity. Duplicate lookup precedes new admission, epoch mutation, renewal or resource reservation. Return the existing pending/outcome record; never re-execute it.
- QUERY_RESULT reads retained records without creating, renewing, fencing or reviving session state, including after close/replacement. It uses the supplied historical epoch, not current session metadata.
- Record cancellation and failure tombstones, including cancellation during result insertion. Terminal resolution occurs after finally-owned insertion and accounting cleanup. Do not infer completion from Task.done alone.
- Preserve payloads for the existing configured result-retention interval. After payload expiration, keep a compact replay-prevention tombstone while that epoch can still admit requests. Bound metadata and refuse new unique IDs at the limit; do not evict replay protection to admit work. Reclaim compact markers only once their epoch is permanently inadmissible. A retained historical payload may still be queried until its own expiry.
- Expiry compares the exact outcome-record identity and removes only that outcome payload/record as permitted. It never deletes a pending task. High-water marks survive payload expiry.
- Detached outputs must actually be independent of released session storage, with complete GPU/copy fences. Reuse existing output ownership/accounting where available; do not add per-request model hashing or unconditional tensor copies merely for bookkeeping. Retained results and pending response delivery remain charged to their surviving owner. Slow-client transport completion is separate from session arena release.

### D7. No destruction bypasses

Audit all current kill_session, free_session_data, cleanup_all and register_cleanup_callback call sites before coding. Specific source hazards found by the panel:

| Path | Required treatment |
|---|---|
| SessionManager.kill_session / monitor | Capture exact ticket, revoke/drain according to cause, acknowledge actual cleanup before CLEANED |
| SessionManager.close / cleanup_all | No unconditional arena free or registry clear while protected owners or acknowledgements remain |
| DjinnServer.stop | Stop admission and drain protected groups before unregistering cleanup service; report incomplete shutdown on failure |
| StateCache.cleanup_session | Registered destructive callback currently frees VMU arena itself; move destructive action after drain and avoid duplicate arena finalization |
| PersistentStateStore, ContinuationExecutor, storage_graph_m0, tensor_process_runtime callbacks | Preserve exact incarnation and run destructive work only in the owned post-drain phase, or refuse these protocols on protected sessions |
| UnifiedVMU.free_session_data / DataSegment.free_session | A CUDA synchronize fences issued work but does not prevent later launches by a still-live request; protect arena release with lifetime authority as well |

The exact-incarnation cleanup adapter is shared infrastructure even though request execution is opt-in. Legacy callback users must have explicit synchronous-complete versus acknowledged-async semantics. Never silently treat None/queue return as proof of asynchronous completion. Keep the manager/coordinator as the single authority for final arena release. Protected arenas must reject or route unauthorised direct free; do not fix one monitor call while leaving another callable bypass. Initialization rollback may release only its own unpublished reservation.

Ordinary cleanup failure may retry the same exact ticket with idempotent per-resource progress; preserve accounting and avoid double release. Unknown GPU completion is a permanent worker fault: quarantine all potentially live owners, refuse new guarded work and both successful close acknowledgements, and require worker restart. Do not release ownership solely because a timeout elapsed.

## 3. Panel challenges and decisions

| Thought experiment / challenge | Chosen resolution |
|---|---|
| Heartbeat dies while a healthy 70B request is executing | Started capability survives soft expiry under its own finite budget; heartbeat-based is_alive is not used as its sole publication authority |
| Expiry races queued callback entry | One manager-lock winner; expired prestart callback cannot run |
| STARTED callback waits for GPU guard past heartbeat expiry | Permitted under total deadline; hard close/deadline rechecked before launch |
| Simply enable completion_safe everywhere | Rejected: missing blocking owners, early async QUEUED owner release, self-close cycles and monitor cleanup bypasses remain |
| Pin the arena but keep current publication guard | Rejected: valid long work still fails heartbeat-based publication |
| Keep a request's arena borrow until its terminal result | Rejected for self-finalization: phase 1 would wait for a request that waits phase 1; transfer to detached-output ownership first |
| Commit self-finalizing SUCCESS before cleanup | Rejected: later cleanup failure would contradict success; use provisional detached output and commit after successful phase 1 |
| Soft-expiry coordinator already exists when parent self-finalizes | Phase 1 waits resource-drained signals, not parent terminal; elect before releasing borrow and join the existing coordinator |
| External close races self-finalizer election | Hard-close-first refuses election; election-first protects finalizer and coalesces later close callers |
| Free arena at phase 1 then set CLEANED immediately | Rejected: direct create_session could replace the incarnation before terminal result/full-close completion |
| Old internal cleanup targets replacement with same epoch | Exact lease/ticket comparison; epoch alone is insufficient |
| Delayed old client CLOSE arrives after public ID reuse | Mandatory epoch plus strictly increasing incarnation high-water; no mutating lookup on CLOSE |
| Old QUERY_RESULT arrives after close | Historical record lookup only, without session revival |
| Old result timer fires after a new request occupies a public key | Exact outcome identity, never pending-task deletion |
| Stop loop or call manager.close to escape a stuck drain | Refuse successful cleanup/reuse and retain owners; no direct-free fallback |
| A synchronous registered callback frees the arena early | Run destructive callbacks only after resource drain, under the single finalization authority |

The three reviewers supported the resulting architecture. The explicit v1 parent-owned self-finalization ordering is root's selected simplification of the broader two-phase proposal. No design contradiction remained in the reviewed schedules; that is not proof over every interleaving.

## 4. Acceptance contract

Use the actual DjinnServer registry and close implementation, BasicQosScheduler, SessionManager, KV manager and registered thread-to-loop cleanup adapter. Replace expensive model/DMA operations with deterministic CPU barriers and a fake VMU that tracks actual arena/incarnation ownership. Do not replace the component whose ordering is being tested. Tests that stub _close_session_resources or use vmu=None cannot qualify arena lifetime.

Required CPU schedules, including positive and failure controls:

1. Admission versus close/expiry; initialization cancellation; exactly one winner and no leaked provisional ownership.
2. Queued and dispatched-but-unstarted expiry/cancellation: zero model calls, slot/quota cleanup, terminal tombstone.
3. STARTED exceeds heartbeat timeout without synthetic renewal: arena retained and bounded success publication.
4. STARTED waiting GPU guard: soft expiry permits execution; hard close/deadline prevents launch and joins preparation.
5. Monitor runs while model/event loop is blocked: ticket queues, no destructive callback/free, repeated passes coalesce.
6. Heartbeat wins before cutoff versus rejected resurrection afterward; soft expiry upgraded to explicit close.
7. Repeated cancellation after launch, during KV transfer/publication, slot/quota cleanup and terminal insertion; no detached work.
8. External close before/after semantic publication and terminal outcome commit; preserve exact winner and immutable chosen result.
9. Self-finalize with external close before/after election and phase 1, plus an already-running soft-expiry coordinator. No cyclic join.
10. Inject cleanup failure after candidate output preparation: no terminal SUCCESS; record error and leave incarnation non-reusable.
11. Two finalizers/delegated reentry: V1 refuses second distinct mutation; adversarial close reentry cannot wait on its own parent.
12. Duplicate async submit before/after completion/cancellation/payload expiry: one execution, correct retained result/tombstone, bounded metadata.
13. Query after close/replacement: no new arena, heartbeat change, epoch change or state mutation.
14. Old result timer and old cleanup ticket, including failed/retried cleanup, cannot alter replacement pending/result/KV/activity/arena.
15. Delayed old client CLOSE/mutation epoch refuses; no epochless mutation can bypass V1; same-ID reopen requires higher epoch.
16. Output alias and paused-handoff controls: arena release/reuse cannot corrupt the independently owned response; surviving charges transfer before covering charges release, including overlapping detachment storage. Retention accounting follows the outcome without an uncharged interval.
17. Unknown GPU completion, stopped loop and cleanup failure: no false drain/CLEANED/success/reuse; retain strong owners and charges.
18. Shutdown, manager.close, cleanup_all, StateCache and alternate synchronous close/direct-free paths honor protected ownership.
19. FENCE/phase changes respect quiescence and owned work; unsupported protocols refuse before mutation; selected legacy controls still pass with profile disabled.
20. Public client/serializer round trips preserve explicit session, epoch, async execution identity and total deadline through binary EXECUTE metadata and serialized QUERY/CLOSE. Historical result lookup and delayed old-epoch CLOSE are exercised through public dispatch, not only direct server calls. Inspect coordinator.py, model_execution_serializer.py, djinn/__init__.py and tests/test_nsdi_execution_replay.py.

At least these mutations must cause their intended invariant to fail: callback return treated as cleanup completion; public-ID-only cleanup; terminal before result insertion; expired queue allowed to START; heartbeat-only guard for valid STARTED publication; release before delegated join; public-key-only result expiry; arena alias presented as detached output. Use isolated copies/injection, preserve the baseline and confirm the failure is causally relevant.

Trace exact worker/placement incarnation, lease/group identity, epoch, request/execution identity and parent/delegates. Record admission, STARTED, expiry/revocation, close cutoff/membership, terminal GPU join, publication commit/refusal, output transfer, borrow release, phase-1 cleanup/arena release, outcome insertion, slot/quota finalization, logical terminal and external close. Assert ordering and ownership, not just empty dictionaries. Arena free requires zero session-memory borrows and completed resource delegates; CLEANED/full close additionally requires all logical terminal obligations. Quarantine intentionally retains ownership.

After affected CPU tests and independent review, freeze source and run a bounded local A40 packet: fresh native/public Tiny first/repeat outputs and clean close; controlled soft expiry during a started request; explicit close/cancellation through real GPU and post-launch state work; incarnation cleanup/reuse; self-finalizing async result surviving state drain. Use a prospectively declared short diagnostic heartbeat timeout to trigger races quickly, not a long 70B rerun or a changed production timeout. If claiming GPU work was outstanding at expiry, record an incomplete CUDA event at that point. A CPU barrier before synchronize is insufficient for that claim. Unknown-CUDA-fault evidence can remain CPU-only if a GPU injection is unsafe or unavailable; disclose it.

Preserve normal numerical/resource qualification separately from lifecycle diagnostics. Existing /5 normal checks do not cover this ordering. Freeze source, commands, interpreter/import paths, model/input/endpoint, deadline/retention policies, guards and cleanup budget before acquisition. Keep failures and do not widen a failed contract. No paid instance or target campaign is needed for this package. Measure overhead only after correctness with one bounded comparable diagnostic; do not infer speedup or optimality.

## 5. Exit and deferred scope

Complete when the selected profile implements D1–D7, affected per-file controls and meaningful mutations pass, an independent source review clears the final changes, and a fresh source-bound small A40 gate passes its numerical and lifecycle obligations. If the GPU is unavailable, finish implementation and CPU work, preserve the runnable packet, and report GPU qualification pending rather than claiming completion.

Deliver code/tests, source identity, exact commands/results, reviewed invariants, remaining refusals and a short measured/unknown overhead account in the existing execution ledger and implementation plan. Update the current handoff so earlier-source H1/Tiny results are not presented as current-source qualification.

Deferred: general implicit-session migration; unrestricted same-session concurrency; arbitrary background/activation/continuation protocols; durable exactly-once recovery or restart-safe wire identity; scheduler/batching/GDS changes; notebook tensor transparency; new model/capacity or paid-hardware campaigns. These are not prerequisites for closing this selected profile.
