"""Frozen decision-surface inventory for the pre-submission audit."""

from dataclasses import dataclass
from enum import Enum
import hashlib
from pathlib import Path
from typing import Tuple


FROZEN_CLASSIFIER_COMMIT = "940acbcc0a9262f2adca8991c12f599fb8dbc563"


class WiringStatus(str, Enum):
    WIRED_NON_LIFECYCLE = "wired_non_lifecycle"
    DORMANT = "dormant"
    OBSERVABILITY_ONLY = "observability_only"
    WIRED_EXPLICIT_PLACEMENT = "wired_explicit_placement"
    WIRED_SHARE_ACTION = "wired_share_action"
    WIRED_IDENTITY_INPUT = "wired_identity_input"
    RESULT_UNUSED = "result_unused"
    NOT_WIRED = "not_wired"


@dataclass(frozen=True)
class DecisionPoint:
    name: str
    module: str
    symbol: str
    target: str
    raw_labels: Tuple[str, ...]
    wiring: WiringStatus
    audit_note: str


@dataclass(frozen=True)
class FrozenSource:
    path: str
    sha256: str


# FROZEN_SOURCES is provenance: every digest is the sha256 of that path's bytes
# AT FROZEN_CLASSIFIER_COMMIT, which test_audit_decisions.py verifies against git.
# Never edit a digest here to match a working tree -- that would make the audit
# describe code it never audited. Post-audit changes go in AUTHORIZED_DEVIATIONS.
FROZEN_SOURCES = (
    FrozenSource("djinn/frontend/core/operation_classifier.py", "d7281072aefc765f5db9c8e565bf252e1e86f66ac82c426bdcf6f44b256f14e3"),
    FrozenSource("djinn/frontend/core/srg_enrichment.py", "40d0718db1c9e307cd89d2c52fe311a965bb73be31d4e3dca35d9f6cbded48b6"),
    FrozenSource("djinn/server/model_cache_v23.py", "6ef3fada84bb39f9070ccd689a655d18b9479ebce7edfa4a3bbdcbedb3dcce55"),
    FrozenSource("djinn/backend/runtime/unified_vmu.py", "257511a7a43fefd326989f977369ec4601812234a3c79752174bd8a97ccf99ff"),
    FrozenSource("djinn/core/fingerprint_policy.py", "9d04f60b0395349ff35e0e7723ae370482f38bc81148f97a388889d6ee77e614"),
    FrozenSource("djinn/core/enhanced_model_manager.py", "37cf83a6bdede034ee240617f23dbe4101885786fdcd74a00d13244f8511f0de"),
    FrozenSource("djinn/server/meta_simulator.py", "537287dce853a6bd02c6084a8c3fa0d7b490b083eecf5ab48d9a11c7235f9b93"),
    FrozenSource("djinn/server/hybrid_executor.py", "6b8b43f1c1208f3b639a9ca38a1f0316ad0552410ca704a2a728676f8055a391"),
    FrozenSource("djinn/server/state_cache.py", "ce994f318c73797350bf9e6621933df690aa8f897a07dd6dd9585307f44c9427"),
    FrozenSource("djinn/server/server.py", "fa57c358050f7e3703b9b0b8f944f540d25bc39250e3914365e10453c6c4585f"),
    FrozenSource("djinn/server/semantic_memory_manager.py", "79435e54ee365b0449c70d9c04933fba33a4397d5321d2c1c14639e7850d1196"),
    FrozenSource("djinn/server/optimizations/tensor_registry.py", "32c0a78e75b2d21bb599e68bcdfc73b670d76f51ad8aadd2d8ffbb0078790098"),
)


@dataclass(frozen=True)
class AuthorizedDeviation:
    """A frozen path deliberately moved past the audited commit.

    The audit digest stays in FROZEN_SOURCES so provenance remains checkable
    against git. This records the reviewed replacement bytes, so the probe gate
    still refuses any FURTHER drift in the same file rather than going blind.
    """

    path: str
    audit_sha256: str
    current_sha256: str
    reason: str


AUTHORIZED_DEVIATIONS = (
    AuthorizedDeviation(
        path="djinn/core/enhanced_model_manager.py",
        audit_sha256="37cf83a6bdede034ee240617f23dbe4101885786fdcd74a00d13244f8511f0de",
        current_sha256="914d9e454d081933b9c5e41805da58717cf55d0634ae46b89256282b29335ffd",
        reason=(
            "ASPLOS pressure-path error provenance (2026-08-08, reviewed "
            "2026-08-10 as part of the complete d71c1d6..35e18ea Job 1 "
            "delta). EnhancedModelManager._execute_via_cache previously caught "
            "the specific exception raised by coordinator.execute_remote_model, "
            "logged it, then fell through to a hard-coded 'no coordinator "
            "available' RuntimeError. That replaced typed or descriptive remote "
            "failures, including RESOURCE_EXHAUSTED admission refusals, with a "
            "misleading connectivity diagnosis. The first repair wrapped and chained "
            "the original exception, preserving its message but not its type. The "
            "2026-08-10 red-team follow-up now uses a bare raise, preserving public "
            "types such as StaleEpochError as well as their message and traceback. "
            "The no-coordinator branch and every successful "
            "execution/result path are unchanged; no lifecycle classification, "
            "model identity, placement, allocation, tensor payload, or wire "
            "behavior changed. RESOURCE_EXHAUSTED still uses the coordinator's "
            "general RemoteExecutionError until a dedicated public subtype is added."
        ),
    ),
    AuthorizedDeviation(
        path="djinn/backend/runtime/unified_vmu.py",
        audit_sha256="257511a7a43fefd326989f977369ec4601812234a3c79752174bd8a97ccf99ff",
        current_sha256="3f268b32fed9eb5771ca46ec5ba59041f491cecd2863bfe9ea472cafafaaf803",
        reason=(
            "ASPLOS capacity fixes (2026-08-03, user-authorized: 'work on both'). "
            "Two defects on the memory-capacity contribution, both proven by "
            "fail-before/pass-after CPU tests (test_asplos_vmu_tied_weight_dedup, "
            "test_asplos_vmu_shared_gpu_sizing). "
            "(1) Tied-weight double-store: TextSegment.load_model_weights sized and "
            "copied per state_dict key, so a tied embedding (distilgpt2 wte == "
            "lm_head, one Parameter object under two keys) was stored twice -- "
            "~31% of the Text footprint. Fixed by keying each tensor on its "
            "underlying storage identity (data_ptr, storage_offset, shape, "
            "stride, dtype); the canonical copy is stored once and tied aliases "
            "bind a view over the same slab region (recorded via 'tied_to' in "
            "param_metadata). stride is part of the key (added 2026-08-03, review "
            "finding 2.4): the alias binds as a contiguous view, so two entries "
            "sharing storage/offset/shape/dtype but differing in stride (e.g. a "
            "tensor and its transpose) must not collapse to one contiguous copy. "
            "Sharing occurs ONLY when the bytes are provably identical, so "
            "correctness is preserved by construction; a model with no shared "
            "storage has byte-identical layout to before. "
            "(2) Shared-GPU sizing: UnifiedVMU.__init__ derived free memory from "
            "torch.cuda.memory_reserved (its OWN reservation, ~0 at construction), "
            "so on a shared GPU it treated the device as empty and died inside "
            "TextSegment's eager torch.zeros with an opaque CUDA OOM. Fixed to read "
            "torch.cuda.mem_get_info (driver-reported free across all processes) "
            "and to raise an explicit 'will not fit' RuntimeError before allocation "
            "when the Text/Data/Stack budget exceeds free memory. "
            "No frozen probe reads this module; M0's fully-resident distilgpt2 and "
            "M1's streamed-bind correctness oracles remain green. "
            "(3) Slab reclamation was ADDED then REVERTED (2026-08-03, review "
            "finding 3.1). It briefly freed a model's region on unload and reused "
            "it first-fit on the next allocate. That is UNSOUND here: get_model "
            "hands out the nn.Module (whose .data are views into the slab) WITHOUT "
            "bumping usage_count, so a holder (a get_model caller, in-flight "
            "execute, or an open ActivationSession) can outlive usage_count->0; "
            "reusing the freed bytes for a later model then silently corrupts the "
            "still-held module (use-after-free / wrong weights). Reverted to the "
            "bump-only allocator: unload_model drops the cache dict entries but "
            "does NOT free/reuse the region. The bump-only leak under register/"
            "unload churn is benign (bounded by distinct models registered); a "
            "use-after-free is not. Sound reclamation needs weakref-gated liveness "
            "tracking (deferred). free_regions/_free_region are removed; "
            "test_asplos_vmu_reclaim is retargeted to a no-reuse / use-after-free "
            "regression guard, and test_clear_reclaims_slab_bytes is reverted to "
            "test_clear_does_not_reclaim_slab_bytes. "
            "Data Segment reclaim fix (2026-08-05, user-authorized after 'step "
            "back and think if this is expected/optimal' review). DataSegment "
            "(the per-session Session Arena allocator -- unrelated to the "
            "TextSegment model-weight cache the slab-reclamation revert above "
            "concerns) was bump-pointer-only: reserve_arena() only ever grows "
            "next_offset, and free_session() only shrinks it back when the "
            "freed arena happens to be exactly the current tail. Any other "
            "free left the session's bytes permanently unreachable -- not "
            "reused, not even visible as leaked in get_stats(). Measured "
            "impact: the ASPLOS agent-fleet fanout crossover sweep "
            "(2026-08-05, artifacts/asplos/fleet_fanout_staggered_v3) hit "
            "'Data Segment cannot reserve 67108864 bytes' (67108864 bytes = "
            "default_session_arena_mb, i.e. the Session Arena, NOT the KV "
            "cache) at a roughly constant LIFETIME session count for BOTH the "
            "djinn (KV-parking) and pinned (non-parking) arms alike, "
            "regardless of how many sessions were concurrently live -- "
            "meaning the apparent djinn-vs-pinned 'crossover' at N=56-64 was "
            "dominated by this shared allocator artifact, not a real capacity "
            "difference from KV parking. This matches the module's own "
            "long-standing docstring debt marker, 'Data Segment memory "
            "compaction not implemented'. "
            "Fix: DataSegment gained a coalescing free-list "
            "(_free_blocks/_insert_free_block/_take_free_block) consulted by "
            "reserve_arena() before growing the bump pointer; free_session() "
            "now inserts a non-tail free into that list, or, for a tail free, "
            "still shrinks next_offset and additionally absorbs any "
            "now-contiguous free-list blocks so they don't sit stranded below "
            "the old tail. This is NOT the same situation as the TextSegment "
            "slab-reclamation revert above: that revert was unsound because "
            "get_model() hands out live nn.Module references into the Text "
            "slab with no refcount gating a holder outliving usage_count->0, "
            "so reusing freed bytes could corrupt a still-held model. A "
            "DataSegment arena has no such external holder -- it is "
            "exclusively owned by, and only ever read via get_session_view() "
            "during, its one session's own lifetime, which SessionManager's "
            "lease/heartbeat/cleanup contract already bounds; free_session()'s "
            "existing kernel-drain barrier (WS-1c/M9, torch.cuda.synchronize() "
            "before the arena is handed back, exercised by "
            "tests/test_ws1c_lease_drain.py) already made even immediate tail "
            "reuse safe, and this fix only extends that same, already-safe "
            "reuse to non-tail frees. get_stats() gained "
            "free_list_bytes/free_list_blocks, and its "
            "free_bytes/data_internal_waste_bytes/data_external_gap_bytes were "
            "corrected to account for reclaimed-but-not-yet-reused space "
            "(previously silently counted as neither free nor waste). "
            "Verified by seven new CPU-only tests in "
            "tests/test_asplos_vmu_data_segment_reclaim.py, each confirmed "
            "fail-before/pass-after against the pre-fix allocator (git-stash "
            "the file back to HEAD, rerun, confirm exactly the 4 tests "
            "exercising reclaim fail while the 3 unchanged-behavior tests "
            "still pass). No frozen probe reads DataSegment; TextSegment and "
            "StackSegment are untouched. "
            "Device-guard fix (2026-08-06, found while re-verifying the census "
            "on this machine after the Data Segment reclaim fix above): two "
            "PRE-EXISTING call sites -- TextSegment.load_model_weights' "
            "copy_stream construction and DataSegment.free_session's WS-1c/M9 "
            "kernel-drain barrier -- guarded on the global "
            "torch.cuda.is_available() to decide whether THIS segment's own "
            "device needed a CUDA stream/synchronize call. That is the wrong "
            "question on any machine with a real GPU: is_available() is True "
            "for the machine even when the specific segment under test was "
            "constructed with device=torch.device('cpu') (exactly what every "
            "CPU-only unit test in this suite does, deliberately, to test VMU "
            "logic without a GPU), so torch.cuda.synchronize(cpu_device) / "
            "torch.cuda.Stream(device=cpu_device) raised 'Expected a cuda "
            "device, but got: cpu'. This is why the fail-before/pass-after "
            "verification above (and the original tied-weight-dedup tests, "
            "e0ae53d) passed at the time on whatever GPU-visibility state this "
            "box was in, then started failing again later on the same "
            "committed code once the box's GPU visibility changed -- a latent, "
            "environment-dependent defect, not a regression from either "
            "commit. Both guards now read self.device.type == 'cuda' instead: "
            "the question is whether the SEGMENT'S device is CUDA, never "
            "whether the MACHINE has one. No control flow, allocation "
            "strategy, tensor layout, or CUDA-device behavior changed -- a "
            "segment actually on a CUDA device takes the exact same branch as "
            "before; only a CPU-device segment on a GPU-equipped machine now "
            "correctly skips the CUDA-only call instead of crashing on it. "
            "Confirmed by rerunning the full CPU suite: the previously-green "
            "tests/test_asplos_vmu_tied_weight_dedup.py and "
            "tests/test_asplos_vmu_data_segment_reclaim.py, both broken by "
            "this exact defect once GPUs became visible again, are green "
            "after this fix with no other test's behavior changed."
        ),
    ),
    AuthorizedDeviation(
        path="djinn/server/server.py",
        audit_sha256="fa57c358050f7e3703b9b0b8f944f540d25bc39250e3914365e10453c6c4585f",
        current_sha256="0b1720aa398b1730363473567e97f81da562c15e2014d12205b30168acd79eb3",
        reason=(
            "A40 Job 2 v3 N=1 correctness remediation (2026-08-11, user-"
            "authorized: 'go ahead work on rest of the jobs') attaches a named "
            "session's authoritative KV cache to every continuation forward, "
            "including multi-token tool-prefill calls. The prior code attached "
            "KV only when token-count heuristics labeled a call decode; the "
            "retained v3 artifact proved exact initial-prefill equivalence but "
            "divergence at every later step because each tool-prefill reset the "
            "context. A fresh prefill with no history remains unchanged. Missing "
            "KV after session history or a restore attempt now fails closed as "
            "SESSION_STATE_LOST instead of silently running a reset context. "
            "A40 Job 3 worker isolation (2026-08-11, user-authorized: 'go "
            "ahead work on rest of the jobs') makes the existing data-plane "
            "listener honor GENIE_DATA_BIND_HOST. The new non-frozen worker "
            "supervisor sets it to 127.0.0.1 for private CUDA generations, so "
            "only the stable supervisor is network-visible. The default stays "
            "0.0.0.0; request dispatch, tensor bytes, model identity, admission, "
            "and lifecycle behavior are unchanged. The forward path also passes "
            "the request deadline into the non-frozen GPU guard and translates "
            "a queue timeout through the same typed RESOURCE_EXHAUSTED response "
            "used by physical-HBM refusal. It does not change an admitted "
            "forward's model, inputs, outputs, or allocator reservation. "
            "A40 Job 2 red-team remediation (2026-08-11, user-authorized: "
            "'go ahead work on required remediation') replaces the forward HBM "
            "poll/retry heuristic and private prefill-semaphore state with one "
            "pre-launch reservation transaction inside the process-wide GPU "
            "guard. Physical refusal is typed RESOURCE_EXHAUSTED and later "
            "allocator high-waters reconcile the controller; missing/corrupt KV "
            "uses distinct state-integrity codes. Tenant admission calls the new "
            "atomic admit-and-reserve operation. One idempotent close barrier now "
            "releases resident/swapped KV, host swap mappings, explicit state, "
            "activity bookkeeping, leases and safely cancellable pending work; "
            "normal finalization, the prospective v2 CLOSE_SESSION dispatch, and "
            "a bounded lease-monitor cleanup queue converge on it. CACHE_QUERY "
            "now resolves the initialized ServerState instead of the previously "
            "documented undefined name and validates identifier types. These "
            "changes affect admission/lifecycle/error behavior but do not alter "
            "model identity, tensor payload bytes, placement classification, or "
            "the frozen probes' decision inputs; focused CPU tests cover atomic "
            "admission, typed refusal, close replay, pending cancellation, cache "
            "query and the v2 wire operation. "
            "ASPLOS worker work (2026-08-02, user-authorized). Two changes: "
            "_describe_result_payload reports which output class and field the "
            "reduced payload came from (no response payload bytes changed); and "
            "_handle_execute_subgraph_raw implements the 0x03 EXECUTE_SUBGRAPH "
            "handler, which the client had been sending with no server counterpart. "
            "Also adds _handle_persistent_state, the 0x13-0x16 worker half of the "
            "djinn.persist contract, delegating to the new non-frozen "
            "persistent_state_store; and it resolves subgraph state_inputs through "
            "that store so a designated handle can be consumed worker-side "
            "without a round trip. No frozen probe reads this module. "
            "Activation patching (M0 requirement 4) adds three further seams, all "
            "pass-through: _attach_stage_metadata carries activation_directives "
            "from the serializer extras onto the request; the execute path copies "
            "them into the input dict exactly as _generation_params already does; "
            "and the response metrics report which activations the worker stored, "
            "which changes no payload bytes. The hook logic itself lives in the "
            "new non-frozen djinn/server/activation_hooks.py, so the frozen module "
            "keeps only the seam. Finally, the four ModelCacheV23.register_model "
            "call sites now check its boolean result: a refused registration used "
            "to be reported to the client as 'success' and surfaced one request "
            "later as 'model not found in cache'. "
            "Flow control (red-team finding 2): the hard-coded max_credits=100 was a "
            "byte budget of 100 MiB (one credit per MiB of request payload), so a "
            "512 MiB djinn.persist could never be admitted and failed forever with "
            "'please retry'. Sizing now comes from the flow controller's own "
            "configurable default, and an unsatisfiable request raises "
            "Fix B, the opt-in last-token-logits response contract (2026-08-03), adds "
            "_apply_logits_reduction plus a pass-through of the client's "
            "logits_reduction request. The reduction runs AFTER _describe_result_payload "
            "so the descriptor records the original sequence length, is applied only "
            "when the client asked and only when the descriptor identifies the payload "
            "as a 3-D logits tensor (so a generation response's generated_ids is never "
            "sliced), and always reports the outcome including refusals -- the client "
            "verifies the honoured contract against what it requested, in both "
            "directions, so a stale worker cannot silently return full logits under a "
            "reduced contract or vice versa. Measured 14.7x at 512 tokens with the "
            "retained row bit-identical. "
            "Review follow-up (2026-08-03): the chunked/binary bypass branch set "
            "credits_acquired=True with the comment 'skip release later', but the "
            "finally block releases precisely WHEN that flag is true, so every "
            "bypassed request returned credits it never acquired and those phantom "
            "credits came out of another tenant's outstanding total. Now False. "
            "RequestTooLargeError, which this module reports with its real cause "
            "instead of a retry suggestion that can never succeed. "
            "Fleet registration fix (2026-08-04, user-authorized): the non-binary "
            "(ghost-model) registration path _handle_register_model had none of the "
            "idempotency the binary path already has, so N clients sharing one model "
            "each ran a full from_pretrained of the same checkpoint concurrently AND "
            "synchronously on the asyncio event loop -- N concurrent multi-GB filer "
            "reads that blocked the whole worker, so a fleet larger than one client "
            "never made progress (the agent-fleet density hero could not be measured). "
            "It now (a) fast-paths when the fingerprint is already resident, "
            "(b) coalesces concurrent registrations of the same fingerprint on the "
            "existing per-fingerprint self._registration_locks with a double-checked "
            "cache so only ONE load runs and the rest share it, and (c) runs that one "
            "load in the existing self._registration_executor thread pool (extracted "
            "into _load_registration_model_sync) so the event loop stays responsive. "
            "Behaviour is identical for a single client; correctness of the load path "
            "is unchanged (same architecture detection). No response payload bytes "
            "changed and no frozen probe reads this module. "
            "Concurrency fix (2026-08-04, user-authorized): HybridExecutor runs every "
            "forward on a freshly-created CUDA stream (hybrid_executor.py:203), so N "
            "concurrent forwards interleaved kernels over the shared VMU activation "
            "scratch -- a cross-stream data race that tripped a device-side assert and "
            "poisoned the CUDA context for every session (measured N>=8 on Llama-2-7B; "
            "CUDA_LAUNCH_BLOCKING=1 serialized launches and the assert vanished, "
            "confirming a race, not a logic error). Added a per-server asyncio GPU "
            "execution mutex (self._gpu_execution_lock) that serializes the forward "
            "call in _execute_model_impl for both prefill and decode. A single GPU "
            "serializes SM execution regardless and Djinn concedes compute-batching "
            "to vLLM by design, so this is correctness at no real throughput cost; "
            "DJINN_SERIALIZE_GPU_EXECUTION=0 opts out. No payload bytes changed. "
            "Follow-up (2026-08-04): the mutex was promoted from a per-server lock to "
            "the PROCESS-WIDE lock in the new non-frozen djinn/server/gpu_serialization "
            "module, now shared with KV evict/restore (kv_session_manager), because the "
            "async evict/restore host<->device copies raced the same way against "
            "concurrent forwards over VMU-managed memory (which torch's record_stream "
            "guards do not cover). server.py's forward path acquires that shared guard "
            "instead of its own lock; the serialization logic itself lives in the new "
            "non-frozen module, so the frozen seam only calls gpu_execution_guard(). "
            "NSDI N1 unblock (2026-08-05, user-authorized after confirming the wire, "
            "execution-gating, and retention choices) adds two control-plane contracts. "
            "Delta 3 replaces server-minted eight-character task ids with non-empty "
            "caller-supplied execution ids, atomically deduplicates pending and recorded "
            "outcomes by (session_id, execution_id), exposes those outcomes through the "
            "existing QUERY_RESULT dispatch, and replaces the bare 60-second cleanup "
            "sleep with the positive finite DJINN_EXECUTION_RESULT_RETENTION_SECONDS "
            "contract (default 60 seconds). The session-qualified key is required for "
            "tenant isolation: equal caller ids in two sessions execute and poll "
            "independently. Expired or absent outcomes return typed EXECUTION_NOT_FOUND. "
            "Delta 2 dispatches the newly coordinated FENCE=0x17 message and checks the "
            "optional epoch on SIGNAL_PHASE, all four explicit persistent-state messages "
            "(including lease renewal), QUERY_RESULT, and session-bound EXECUTE_MODEL "
            "before reaching their operation. Epoch checks delegate to the non-frozen "
            "SessionManager's per-session monotonic state; lower values return typed "
            "STALE_EPOCH, newer values advance only that session, and omission bypasses "
            "the check for legacy callers. The binary response seam copies typed error "
            "metadata into metrics so EXECUTE_MODEL clients can raise StaleEpochError. "
            "Focused CPU oracles in test_nsdi_execution_replay.py and "
            "test_nsdi_session_epoch.py prove execute-once replay, retention expiry, "
            "client QUERY_RESULT/FENCE wiring, cross-session isolation, stale rejection "
            "before state access, newer-epoch advancement, cleaned-id fence retention, "
            "and unchanged epochless execution; the existing persistent-state, lease, "
            "parking, wire-execution, wrapper, response-contract, and serialization "
            "suites remain green. No forward or hook region gained an await and no "
            "memory-accounting fields changed. "
            "NSDI N1 production interface completion (2026-08-05, user-authorized: "
            "'implement the remaining N1 deltas') adds only dispatch, validation, "
            "and reporting seams to this frozen boundary. GET_CAPABILITIES now "
            "negotiates the explicit operation/schema version range and returns a "
            "typed INCOMPATIBLE_VERSION refusal when no version intersects. Named "
            "multi-worker requests carry _worker_id and are rejected before dispatch "
            "when they reach a different worker. RESOURCE_REPORT=0x18 delegates to "
            "the new non-frozen ResourceReporter, whose monotonic process-qualified "
            "snapshot contains completed HBM/host/queue/model/private-state metadata "
            "without tensor values. EXPORT_STATE=0x19 and IMPORT_STATE=0x1a delegate "
            "to the non-frozen persistent-state store and state-transfer codec: "
            "exports are immutable content-addressed bundles, imports validate and "
            "publish atomically, and the source relinquishes an imported bundle with "
            "one idempotent commit instead of per-state partial deletion. The binary "
            "execute metadata seam also preserves _worker_id. No model forward, hook, "
            "CUDA kernel, allocator, QoS policy, or response tensor format changed in "
            "this frozen file; focused CPU falsification lives in "
            "tests/test_nsdi_n1_runtime_contract.py. The pre-existing subgraph "
            "reply seam moves RESULT/ERROR from the request-colliding 0x04/0x05 "
            "values to the explicit non-overlapping SubgraphReplyType 0x80/0x81; "
            "both production readers and loopback oracles move in the same "
            "negotiated contract change. "
            "Registration error-visibility fix (2026-08-06, user-authorized: 'Fix "
            "server.py'): _load_registration_model_sync's primary loader "
            "(AutoModelForCausalLM.from_pretrained) caught its exception with a "
            "bare `except Exception:` -- no `as` binding and no log statement -- "
            "so a real load failure (observed: a transient HF Hub hiccup) was "
            "silently discarded and only the FALLBACKS' errors ever reached the "
            "log, which are frequently misleading (AutoModelForImageClassification "
            "reporting the wrong model class for a checkpoint that is, in fact, a "
            "perfectly valid causal LM that failed to load for an unrelated "
            "transient reason). Now binds the exception and logs it at warning "
            "level immediately, matching the config_error/vision_error blocks "
            "already in this function. No control flow, fallback order, response "
            "payload, or success-path behavior changed -- the load either "
            "succeeds exactly as before or fails exactly as before, only now with "
            "its real cause visible in the log that reports it. "
            "EXECUTE_SUBGRAPH_RAW reply-path import fix (2026-08-07, user-"
            "authorized: 'work on Table 6 re-verification'), found while "
            "re-running the M0 gate against current HEAD. Both the RESULT and "
            "ERROR reply branches of _handle_execute_subgraph_raw imported "
            "SubgraphReplyType from `.transport.protocol` -- "
            "djinn/server/transport/protocol.py, a backward-compat shim whose "
            "own docstring says it re-exports only MessageType. That import "
            "raised ImportError every time, on both branches: a SUCCESSFUL "
            "subgraph execution failed to send its RESULT, and the broad "
            "`except Exception` that caught that ImportError then ALSO failed "
            "to send an ERROR reply for the same reason, so the connection "
            "closed having written nothing at all. Client-side this surfaced "
            "as `asyncio.IncompleteReadError: 0 bytes read on a total of 1 "
            "expected bytes` on the client's response-type read -- a "
            "genuine, reproducible failure of M0 requirements 1/2/3/5/6/7/9/10 "
            "in the fresh 2026-08-07 gate re-run (2/10 proven), none of it a "
            "GPU-hardware flake as earlier suspected in this same session. "
            "Fixed by importing from the canonical djinn.wire.transport.protocol "
            "instead, matching every other SubgraphReplyType import already in "
            "this codebase (djinn/core/coordinator.py's client-side reader) and "
            "this same file's own correct pattern for other wire-protocol names "
            "(_handle_get_capabilities's WIRE_PROTOCOL_MIN_VERSION import, a few "
            "hundred lines above). No response payload, message ordering, or "
            "control flow changed -- a subgraph that previously computed a "
            "correct result now successfully reports it instead of silently "
            "dropping the connection. A second, narrower, PRE-EXISTING bug was "
            "found in the same investigation and deliberately NOT fixed here "
            "(out of scope for this fix, and not observed to gate any M0 "
            "requirement): _handle_cache_query references a module-level "
            "`server_state` name that is never defined at that scope (only as "
            "a local variable inside two unrelated methods), so every "
            "CACHE_QUERY request returns a caught, well-formed JSON error "
            "response instead of a real cache-hit answer. Logged for whoever "
            "next touches CACHE_QUERY; left as a `NameError` behind a "
            "try/except so it fails safely rather than fixed speculatively "
            "without knowing gpu_cache's intended role. "
            "ASPLOS statistical-rigor safety fixes (2026-08-08, user-approved "
            "as part of establishing the shared north-star runtime) add fail-closed "
            "execution guards for two production failure modes observed under "
            "severe multi-session pressure. A KV restore that was actually attempted "
            "and returned no cache now yields typed RESOURCE_EXHAUSTED instead of "
            "continuing decode with missing context and risking a process-wide CUDA "
            "device-side assertion. A fresh one-token request whose session was never "
            "swapped remains legal: the follow-up fix distinguishes 'nothing was ever "
            "expected' from a failed restore, preserving the registration probe and "
            "ordinary fresh-session behavior. The GPU forward also checks physical "
            "free HBM while holding the existing process-wide GPU execution guard, "
            "closing the earlier time-of-check/time-of-use race; the default safety "
            "margin is 1.5 GiB, configurable through "
            "DJINN_HBM_SAFETY_MARGIN_BYTES. Falling below it returns typed "
            "RESOURCE_EXHAUSTED before launching work that can poison the CUDA "
            "context. These seams alter admission and error reporting only in the "
            "documented exhausted/failed-restore cases; successful response tensors, "
            "state ownership, N1 routing/fencing, and wire framing are unchanged. "
            "ASPLOS post-north-star pressure/admission delta (2026-08-08 through "
            "2026-08-09, reviewed 2026-08-10 across the complete "
            "d71c1d6..35e18ea range). First, the HBM safety refusal became a "
            "bounded retry-with-backoff loop. Each retry samples inside the "
            "process-wide GPU execution guard, releases that guard before sleeping, "
            "and after the configured grace period returns RESOURCE_EXHAUSTED rather "
            "than launching below the safety margin; the final reviewed default in "
            "these bytes is 2.5 GiB with 20 half-second retries, both configurable. "
            "An interim decode semaphore and its release/reacquire logic were added "
            "in 0a5a252, then deliberately removed by 35e18ea after review found it "
            "overlapped TenantResourcePolicy and had created semaphore-hoarding "
            "failure modes; it is not part of the final live behavior. Second, the "
            "unrelated hard-coded per-tenant request cap of 64 became "
            "GENIE_TENANT_MAX_CONCURRENT_REQUESTS with a default of 512, preventing "
            "that stale A100 sweep constant from masquerading as a capacity result. "
            "Third, the tenant VRAM budget no longer assumes an 80 GiB A100: it is "
            "derived from the actually visible device capacity (defaulting to half "
            "for request-owned estimates after reserving the other half for model "
            "residency/overhead) and remains explicitly overrideable through "
            "GENIE_TENANT_MAX_VRAM_GB. Decode estimates now include measured bytes "
            "from tensor, legacy-tuple, or Hugging Face cache inputs, and the "
            "admission call also carries a best-effort live mem_get_info reading. "
            "All changes are admission, queueing, and error-path behavior; they do "
            "not change lifecycle labels, model identity, state ownership, tensor "
            "contents, successful response shaping, or wire framing. Review does "
            "not promote these heuristics into an A40 operating envelope or a "
            "crash-safety proof: unknown KV formats still estimate as zero, live "
            "memory sampling remains best-effort, the historical high-concurrency "
            "campaign retained a reproducible process-wide CUDA crash, and the A40 "
            "handoff therefore requires fresh calibration plus the Job 3 "
            "reservation/supervisor architecture before comparative evidence. "
            "A40 red-team follow-up (2026-08-10) found that tenant admission and "
            "reservation were two separately locked awaits, allowing queued "
            "contenders to pass the same snapshot and oversubscribe collectively. "
            "The server seam now calls TenantResourcePolicy.admit_and_reserve, which "
            "checks and increments bookkeeping in one critical section. Release, "
            "successful tensor execution, response bytes, and wire framing are "
            "unchanged; a 32-contender barrier test against a one-request quota "
            "proves exactly one reservation succeeds. "
            "State-evidence repair (2026-08-13, user-authorized: 'go ahead work "
            "on next jobs one by one') adds opt-in serialized application-frame "
            "receipts at the existing secure persistent-state and raw subgraph "
            "boundaries. The non-frozen recorder writes only when the experiment "
            "sets DJINN_TRAFFIC_RECEIPTS_PATH; this frozen seam reports received "
            "and sent frame/payload facts after normal decode/serialization. It "
            "does not alter dispatch, tensor values, state ownership, CUDA copies, "
            "admission, lifecycle classification, or ordinary-runtime behavior. "
            "Transactional-state close remediation (2026-08-15, user-authorized: "
            "'make Djinn perform much better while maintaining correctness and "
            "its guarantees') scopes raw-subgraph persistent inputs with the "
            "store's execution-borrow context. The context closes immediately "
            "after executor return and unconditionally on failures, allowing the "
            "store to drain live CPU uses and stream-recorded CUDA uses before a "
            "release acknowledgement. Request framing, operation dispatch, output "
            "serialization, tensor values, and the no-state-bytes-on-the-client "
            "boundary are unchanged. "
            "Per-frame evidence strengthening (2026-08-15, same authorization) "
            "adds a SHA-256 digest of the already-serialized request or response "
            "payload to opt-in traffic receipts. Hashing occurs only when the "
            "experiment receipt path is configured; it neither changes the bytes "
            "written to the socket nor decodes, dispatches, or executes them. The "
            "digest lets future evidence pair individual frames rather than merely "
            "compare aggregate byte totals. "
            "Versioned state publication (2026-08-15, same authorization) adds "
            "the protocol-v3 COMPARE_AND_SWAP_STATE dispatch and its fail-closed "
            "validation. It recomputes a canonical digest from decoded tensor "
            "bytes, validates one session epoch, and delegates deterministic "
            "lock-ordered all-or-nothing publication to the non-frozen state "
            "store. Version conflict, invocation-ID collision, digest mismatch, "
            "ownership, and missing-state outcomes are typed errors. Existing "
            "model execution and legacy state message semantics are unchanged; "
            "old workers fail capability negotiation rather than accepting the "
            "new operation. A transaction epoch is mandatory, and the store's "
            "final publication executes under the session manager's epoch guard; "
            "a fence that wins during tensor staging therefore prevents the stale "
            "values from becoming visible. CAS event-loop isolation (2026-08-15, "
            "same authorization) runs that existing synchronized staging and "
            "publication call through asyncio.to_thread. The non-frozen store "
            "still performs complete H2D copies before taking the same epoch "
            "guard and publication lock; only the host thread waiting for those "
            "copies changes. A concurrency oracle proves unrelated event-loop "
            "work progresses during staging. Wire bytes, digest validation, "
            "versions, receipts, and the atomic publication boundary are unchanged."
            " Declarative state programs (2026-08-15, user-authorized: 'work on "
            "next items') add protocol-v4 EXECUTE_STATE_PROGRAM dispatch. The "
            "frozen seam validates the session epoch, serializes GPU work through "
            "the existing process-wide guard, and delegates bounded ATen-only DAG "
            "validation, version-consistent snapshots, execution, and atomic "
            "publication to new non-frozen modules. Synchronized execution runs "
            "off the request loop. Invalid programs, stale versions, invocation "
            "collisions, missing state, and ownership violations remain fail-closed "
            "typed responses. Existing model execution, CAS, state operations, and "
            "wire bytes are unchanged; old peers fail version negotiation. "
            "Replay-safe state-program keep-alive (2026-08-15, user-authorized: "
            "'go ahead') lets only EXECUTE_STATE_PROGRAM opt into multiple "
            "length-framed requests on one TCP connection. The client serializes "
            "the untagged response stream per worker, evicts rather than secretly "
            "retries a failed channel, and closes it during coordinator shutdown. "
            "The server re-enters the existing decode, validation, admission, "
            "execution, receipt, and response paths for each frame; every legacy "
            "opcode and raw protocol retains one-request-per-connection behavior. "
            "The request gains only a transport _keep_alive field. Program digest, "
            "invocation-ID replay/collision semantics, tensor bytes, versions, "
            "atomic publication, traffic evidence, and failure visibility remain "
            "unchanged. The subsequent frozen campaign passed 90/90 correctness "
            "trials but only 23/30 strict time-and-byte comparisons, so it remains "
            "V4_W2. The earlier 1.317 s diagnostic used shorter injected I/O waits "
            "and is not compared to frozen timing. "
            "Bounded continuation batches (2026-08-15, same authorization) let "
            "protocol-v5 clients submit up to 128 ordered program transitions in "
            "one admission. Each step retains a distinct invocation ID, digest, "
            "expected-version check, chain receipt, synchronized execution, and "
            "atomic publication. The whole batch digest binds its ordered metadata "
            "and every input byte; each replay digest derives from it, so a changed "
            "suffix collides at the first previously committed invocation. The "
            "worker validates the entire batch before publication. A runtime fault "
            "may leave a valid committed prefix; retrying identical bytes replays "
            "that prefix and resumes. Per-step result tensors are forbidden, and "
            "step count, operation invocations, and ordinary-input bytes are capped "
            "to bound guard occupancy and request resources. Existing single-step "
            "semantics and every legacy opcode remain unchanged; v4 peers fail the "
            "mandatory v5 capability negotiation."
        ),
    ),
    AuthorizedDeviation(
        path="djinn/server/model_cache_v23.py",
        audit_sha256="6ef3fada84bb39f9070ccd689a655d18b9479ebce7edfa4a3bbdcbedb3dcce55",
        current_sha256="5c2bf1d3391c18a49768f5097992a633f0654c87978676206203002c4a9b060b",
        reason=(
            "ASPLOS M0 requirement 8 (2026-08-03, user-authorized after a "
            "stop-the-line report). The audited concern at decision point "
            "model_text_registration -- 'audit model-id/content keys' -- was "
            "confirmed to be a live output-correctness defect, not just a risk: "
            "register_model keyed the shared Text Segment by model_id while keying "
            "model objects by fingerprint, so a second registration under one "
            "public name discarded its own state_dict and had its parameters "
            "rebound to the FIRST model's param_views. Two tenants requesting two "
            "different checkpoints of one name both received the first one's "
            "weights, demonstrated end to end against the production worker with "
            "two real distilgpt2 revisions. "
            "Repair: weight storage is content-addressed. The key is a digest of "
            "the state_dict being stored and nothing else, so identical content "
            "shares one copy whichever fingerprint, tenant or public name "
            "registered it (the reuse the Text Segment exists for) and two different "
            "contents cannot occupy one entry. The key deliberately excludes "
            "the fingerprint: including it also fixes the aliasing but silently "
            "stops two identities with identical content from sharing, which "
            "discards the deduplication the segment is for. Attribution lives in "
            "metadata instead, exposed through stats(). "
            "CORRECTION (red-team review, same day): content-addressing the segment "
            "was NOT sufficient, and an earlier version of this entry overclaimed "
            "that different content could not collide 'whether the fingerprints "
            "differ or agree'. Execution addresses models by fingerprint alone, and "
            "register_model returned early on a fingerprint hit before considering "
            "content, so a second registration of one fingerprint with DIFFERENT "
            "weights returned success and left that caller executing against the "
            "first registrant's content -- the original defect surviving inside the "
            "repair, reachable via the same-name/unpinned-revision case a ghost "
            "cannot distinguish. The recorded digest is now compared on a "
            "fingerprint hit: equal content is idempotent, differing content is "
            "REFUSED with an error naming both digests and telling the caller to pin "
            "a revision. One fingerprint can address one content, so refusing is the "
            "only alternative to serving somebody the wrong weights. The digest also "
            "moved out of self.lock, since holding it across a size-proportional "
            "hash stalled every concurrent get_model at execution time. "
            "Also repaired in the same function family, each a defect the aliasing "
            "hid: rebinding validated nothing, so a mismatched view shape or an "
            "unbacked weight produced a silently wrong model instead of a refusal; "
            "register_model returned None, so callers could not detect failure; and "
            "clear() dropped the model map while leaving every Text Segment entry "
            "refcounted forever. Sharing is now observable through stats(), and "
            "unregister_model releases references -- references only: "
            "TextSegment.unload_model still carries its own TODO and reclaims no "
            "slab bytes, so repeated register/clear cycles still exhaust the "
            "segment. Rebinding coverage is judged by object identity rather than "
            "by name, so a Text Segment that de-duplicates tied weights (one object "
            "under several state_dict names) is supported rather than refused. "
            "Review follow-up (2026-08-03): a SAMPLED digest may no longer decide "
            "sharing. It reads a bounded window per tensor, so differing checkpoints "
            "it cannot distinguish provably exist; keying on it would let two "
            "checkpoints differing outside the sampled windows silently share one "
            "copy, reported as success. sample-mode entries are now keyed uniquely "
            "and never deduplicate: the mode trades away sharing, not correctness. "
            "Red-team finding 3: the 'sample' digest mode is now salted per process. "
            "Unsalted, its offsets were fixed and public, which made it not merely "
            "weaker detection but a forgeable cross-tenant substitution vector -- a "
            "caller able to supply weight bytes (the non-ghost path accepts "
            "weights_binary) could craft a checkpoint agreeing with a victim's "
            "sampled chunks and be handed the victim's shared copy. Sharing is "
            "intra-process only, so a per-process salt costs nothing; 'full' stays "
            "unsalted and reproducible because reading every byte is already "
            "unforgeable. "
            "The audit note and wiring status of the decision point are "
            "deliberately left unchanged: they record what was audited and that "
            "finding was correct."
        ),
    ),
    AuthorizedDeviation(
        path="djinn/server/hybrid_executor.py",
        audit_sha256="6b8b43f1c1208f3b639a9ca38a1f0316ad0552410ca704a2a728676f8055a391",
        current_sha256="2ef32f60404b84335f9a7a0fc93f2c06336ad5e43505b4ca261d326ad7d336da",
        reason=(
            "A40 Job 2 v5 continuation diagnostic (2026-08-11, user-"
            "authorized: 'go ahead work on rest of the jobs') preserves the "
            "caller-supplied incremental suffix and attention mask. The phase "
            "preparer previously treated the presence of past_key_values as "
            "proof of a one-token decode and silently sliced both tensors to "
            "their last element. Agent tool results are multi-token suffixes, so "
            "that changed model semantics; the sealed in-process HybridExecutor "
            "diagnostic reproduced the fleet's wrong continuation hash while the "
            "initial prefill remained exact. Callers already own suffix selection, "
            "and HuggingFace accepts multi-token cache continuations. "
            "A40 Job 2 v4 continuation diagnostic (2026-08-11, user-"
            "authorized: 'go ahead work on rest of the jobs') keeps "
            "past_key_values worker-resident while materializing response fields "
            "to CPU. KV is stripped by the server response sanitizer and never "
            "belongs on the wire. Previously the executor copied it D2H, then "
            "KVSessionManager launched a nonblocking H2D copy outside the GPU "
            "guard before a custom execution stream consumed it; the retained "
            "v4 Djinn and pinned N=1 diagnostics diverged identically while a "
            "synchronous local CPU round-trip was bit-exact. Preserving the GPU "
            "object removes the needless unsynchronized copy without changing "
            "client-visible payload fields. "
            "ASPLOS structured outputs (2026-08-02, user-authorized): "
            "_materialize_to_cpu preserved list/tuple types but rebuilt mappings "
            "as plain dicts, discarding HuggingFace ModelOutput classes on the "
            "CUDA path only. It now preserves dict subclasses. No frozen probe "
            "reads this module. Activation patching (M0 requirement 4) adds one "
            "seam: the forward call is wrapped in an ActivationSession from the "
            "non-frozen activation_hooks module, which installs and removes the "
            "capture/patch hooks, plus the ExecutionMetrics field reporting what "
            "was captured. No execution semantics change when no directives are "
            "present -- the session is inert and installs no hooks. A40 acceptance "
            "follow-up (2026-08-10) makes the recursive calls use the class method "
            "explicitly, so the already-supported class-level CPU-materialization "
            "contract does not dereference a None receiver when walking nested "
            "ModelOutput/dict/sequence values. Instance behavior and tensor bytes "
            "are unchanged. A40 Job 2 telemetry (2026-08-11) replaces the VMU "
            "stack-offset activation proxy, which remains zero for ordinary "
            "Hugging Face forwards, with the CUDA allocator peak above the "
            "per-request baseline. The production server's process-wide GPU "
            "execution guard serializes this measurement window. Metrics API "
            "failures degrade to a zero sample and cannot change forward success, "
            "tensor values, placement, admission, or cleanup semantics."
        ),
    ),
)


def deviation_for(path: str):
    """Return the authorized deviation for ``path``, if one is recorded."""
    for deviation in AUTHORIZED_DEVIATIONS:
        if deviation.path == path:
            return deviation
    return None


FROZEN_DECISION_POINTS = (
    DecisionPoint(
        name="operation_execution",
        module="djinn.frontend.core.operation_classifier",
        symbol="OperationClassifier.classify",
        target="operation execution/materialization",
        raw_labels=(
            "materialization_trigger",
            "reduction_operation",
            "compute_operation",
            "shape_dependent",
            "tuple_returning",
        ),
        wiring=WiringStatus.WIRED_NON_LIFECYCLE,
        audit_note="No scientifically valid mapping from operation class to storage lifecycle.",
    ),
    DecisionPoint(
        name="automatic_lifecycle_classifier",
        module="<absent>",
        symbol="<absent>",
        target="general automatic storage lifecycle classification",
        raw_labels=("not_wired",),
        wiring=WiringStatus.NOT_WIRED,
        audit_note="No production decision point maps arbitrary rooted storage to Text/Data/Stack.",
    ),
    DecisionPoint(
        name="srg_tensor_lifecycle",
        module="djinn.frontend.core.srg_enrichment",
        symbol="_get_lifecycle/allocate_tensor_with_srg",
        target="LazyTensor placement into Data or Stack",
        raw_labels=("persistent", "ephemeral"),
        wiring=WiringStatus.DORMANT,
        audit_note="No production caller enables enrichment; unknown/errors default to ephemeral.",
    ),
    DecisionPoint(
        name="meta_lifecycle_summary",
        module="djinn.server.meta_simulator",
        symbol="MetaSimulator._build_semantic_summary",
        target="aggregate persistent/ephemeral byte summary",
        raw_labels=("persistent_bytes", "ephemeral_bytes"),
        wiring=WiringStatus.OBSERVABILITY_ONLY,
        audit_note="HybridExecutor documents this plan as observability-only and object identity is lost.",
    ),
    DecisionPoint(
        name="model_text_registration",
        module="djinn.server.model_cache_v23",
        symbol="ModelCacheV23.register_model",
        target="state_dict storage shared through the Text segment",
        raw_labels=("text",),
        wiring=WiringStatus.WIRED_SHARE_ACTION,
        audit_note="Actual share action; audit model-id/content keys, mutable buffers, and write protection.",
    ),
    DecisionPoint(
        name="model_identity_key",
        module="djinn.core.fingerprint_policy",
        symbol="FingerprintPolicy.compute_fingerprint",
        target="identity input used by model cache and registration",
        raw_labels=("fingerprint",),
        wiring=WiringStatus.WIRED_IDENTITY_INPUT,
        audit_note="A collision is a risk input, not by itself an observed Text disposition or Ftext.",
    ),
    DecisionPoint(
        name="explicit_encoder_state",
        module="djinn.server.state_cache",
        symbol="StateCache.store_encoder_state",
        target="explicit encoder output retained in the Data segment",
        raw_labels=("data",),
        wiring=WiringStatus.WIRED_EXPLICIT_PLACEMENT,
        audit_note="Explicit specialized state API, not automatic general lifecycle inference.",
    ),
    DecisionPoint(
        name="lifetime_evictor",
        module="djinn.server.semantic_memory_manager",
        symbol="LifetimeBasedEvictor.analyze_graph_lifetimes",
        target="lifetime analysis result",
        raw_labels=("lifetime",),
        wiring=WiringStatus.RESULT_UNUSED,
        audit_note="Analysis is invoked, but no frozen caller consumes its result as a placement action.",
    ),
    DecisionPoint(
        name="smart_tensor_registry",
        module="djinn.server.optimizations.tensor_registry",
        symbol="SmartTensorRegistry.check_and_register",
        target="specialized model tensor cache",
        raw_labels=("cache_hit", "cache_miss"),
        wiring=WiringStatus.WIRED_NON_LIFECYCLE,
        audit_note="Separate name/version keyed cache policy, not general lifecycle inference.",
    ),
)


def automatic_lifecycle_classifier_is_wired() -> bool:
    """Whether the frozen tree has a wired general storage lifecycle classifier."""

    point = next(
        item
        for item in FROZEN_DECISION_POINTS
        if item.name == "automatic_lifecycle_classifier"
    )
    return point.wiring is not WiringStatus.NOT_WIRED


def verify_frozen_sources(repository_root: Path) -> Tuple[str, ...]:
    """Return paths whose live bytes differ from the attributed frozen commit."""

    mismatches = []
    for source in FROZEN_SOURCES:
        path = repository_root / source.path
        if not path.is_file():
            mismatches.append(source.path)
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest == source.sha256:
            continue
        # An authorized deviation must match its reviewed bytes exactly, so a
        # later unreviewed edit to the same file still trips this gate.
        deviation = deviation_for(source.path)
        if deviation is not None and digest == deviation.current_sha256:
            continue
        mismatches.append(source.path)
    return tuple(mismatches)
