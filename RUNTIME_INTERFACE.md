# Djinn ASPLOS runtime interface ledger

Status: **FROZEN**
Bootstrap/integration-base commit: `3c82b4cc736d21dbe74c65c125481f49eda15a3d`
Reviewed `integration/north-star` runtime-base commit: `9650a2ee7c220ee64068bd2f6a67af81a3a3e545`
Approving user/integrator: Jaewan Hong (explicit approval, 2026-08-08)
Last reconciled: 2026-08-08

Prospective A40 remediation note (2026-08-11): this worktree now negotiates a
v2 operation set, not a silent mutation of the frozen v1 boundary. V2 adds
`CLOSE_SESSION = 0x1B` and the public `djinn.close_session()` /
`close_session_async()` completion barriers. They launch no model work and
acknowledge only after resident/swapped KV, host-swap accounting, persistent
state, activity state, leases, and safely cancellable pending executions reach
the idempotent close barrier. This successor remains branch-local until its CPU
and A40 gates pass and protected north-star review explicitly promotes it.
The intercepted `DjinnModelWrapper.register()` is likewise an explicit
non-executing registration/warmup barrier; it must not create KV or a session.

This ledger records the reviewed shared runtime surface used by both the ASPLOS
and NSDI workstreams. The declaration commit that contains this approval is a
child of the reviewed runtime-base commit named above.

**Status note (updated 2026-08-08): the evidence and approval conditions are
met.** M0 is green on all ten requirements in one sitting
(`scripts/asplos_m0_gate.py`, artifact `artifacts/asplos/m0_gate_20260803/`), and
M1 part (b) is streamed-equals-resident and bit-exact at headline size on
Llama-2-13B. The approving integrator explicitly promoted this interface for
shared ASPLOS/NSDI integration on 2026-08-08. Frozen means that incompatible
changes require a negotiated successor contract; it does not erase the narrow
scope and limitations recorded below.

## Shared-project integration policy

ASPLOS and NSDI are two papers from one Djinn implementation, not independent
forks. `integration/north-star` is their reviewed common runtime boundary.
Each workstream keeps an isolated branch/worktree for safe development, then
periodically merges reviewed changes back through `integration/north-star`:

- at every N0/N1/N2 or ASPLOS gate boundary;
- before any paper-quality correctness or performance campaign; and
- whenever a shared wire, session, state, execution, admission, or ownership
  contract changes.

Integration is deliberate rather than automatic: record both parent commits,
preserve unrelated dirty work, reconcile this ledger and frozen-source census,
run the full CPU gate, and run the affected GPU oracle before advancing the
north-star ref. Code, mechanisms, fixes, and empirical knowledge are shared
aggressively. The papers keep separate novelty claims, headline figures, and
claim-to-evidence ledgers so shared engineering is not double-counted.

## Public APIs

The `DRAFT` labels in individual rows describe implementation/evidence maturity,
not integration approval. The API names, wire assignments, ownership rules, and
fail-closed semantics recorded here are the frozen v1 boundary; a row may remain
narrow or carry explicit non-goals without becoming mutable by implication.

| Area | Current surface | Contract state |
|---|---|---|
| Initialization and workers | `djinn.init(server_address=None, ...)`, where `server_address` is one `host:port` string or an ordered `{worker_id: host:port}` mapping; `DjinnCoordinator.workers`; `await coordinator.get_worker_resource_report(worker_id)` | DRAFT N1 contract. A mapping provides stable explicit worker identity; duplicate endpoints and unknown IDs fail closed. Every named-worker request carries `_worker_id`, and a worker refuses a request addressed to another identity. Initialization handshakes with every configured worker and negotiates the operation/schema contract through `GET_CAPABILITIES`; no common version raises `IncompatibleProtocolError` before work is admitted. Resource reports use schema `djinn.worker-resource/v1`, bind worker/process identity, advance a process-local generation monotonically, and report completed HBM, bounded host, queue, resident-model and metadata-only private-state inventory. The client rejects identity mismatches and stale generations. A single string retains the historical default-worker behavior. `intercept_huggingface=True` remains the explicit fail-closed loader enablement. |
| Model loading | `transformers.AutoModelForCausalLM.from_pretrained(model_id, revision=None)` after `djinn.init(..., intercept_huggingface=True)` | DRAFT narrow contract. Loads configuration, creates a metadata-only inference-mode `nn.Module` ghost carrying the production registration descriptor, and never silently falls back to the original weight loader. Eager registration is absent. **`revision` is supported and identity-bearing**: a pinned revision is validated as a non-empty string, used to resolve the config at that same checkpoint, carried in the ghost descriptor, and folded into the fingerprint via `GhostMetadata.architecture_hash()`, so two checkpoints of one public name cannot alias. Other non-default options whose remote semantics are not implemented—explicit configs, client-local/offline/cache controls, authentication arguments, remote code, and positional model arguments—fail closed. `AutoModel.from_pretrained` is also intercepted but deliberately fails closed because the current server does not honor generic-auto-model class selection. Other auto-model classes and real checkpoints are not yet in the compatibility matrix. |
| Model invocation | Ordinary `model(*args, **kwargs)` on the returned `DjinnModelWrapper` | DRAFT narrow contract. Registration and execution now cross a **real socket**: `REGISTER_MODEL` (0x05) then `EXECUTE_MODEL` (0x06), one connection per request, with inputs verified byte-faithful in both directions and the structured output decoded through `ModelExecutionSerializer` (`PROTOCOL_VERSION = 0x02`). Registration is provably metadata-only (`state_dict()` is a fatal sentinel, zero calls). **Validated against the production worker.** Structured Hugging Face outputs now work: the worker reports the output class, the field it reduced, and any withheld fields, and the client rebuilds that class, so `outputs.logits`, `outputs["logits"]` and `outputs[0]` all work (verified as `CausalLMOutputWithCrossAttentions` on GPT-2). Fields the worker owns -- notably `past_key_values`, which stays server-side for the scheduler -- read as `None` on the client by design. Reconstruction is refused unless class, module and field are all present and the module is allowlisted; otherwise the bare tensor is returned unchanged. Worker-side registration requires CUDA, though the init handshake does not. A private bridge owns the async manager loop; because `nn.Module.forward` is synchronous, invocation still blocks the calling thread, including an application's event-loop thread. Multiple positional inputs, duplicate positional/keyword `input_ids`, training mode, and `generate()` fail closed. Worker-side execution and Hugging Face output classes are now **proven against production on an A100**; concurrent first registration and live error/cancellation behaviour remain unproven. |
| Response shaping | `with djinn.last_token_logits(): model(...)`; `djinn.ResponseContractError` | DRAFT narrow contract for model invocation. Inside the context, the worker returns only the final sequence position while preserving the logits rank and shape convention `(batch, 1, vocab)`. The worker slices the already-computed result, so this saves response serialization and transfer rather than model compute. The scope is thread-local, nestable, and does not latch after exit. Client and worker report and verify the requested reduction in both directions: a worker that ignores the request, or reduces a response without a request, raises `ResponseContractError` rather than silently changing tensor meaning. The retained row was bit-identical to the full response in the production A100 oracle under `artifacts/asplos/last_token_logits_20260803/`; the 512-token arm reduced the payload by 512x and measured 14.70x lower median latency on loopback. `LazyTensor.materialize()` is not affected. |
| Session | `with djinn.session(..., session_id=..., epoch=None)`; `djinn.fence_session(...)`; `djinn.signal_phase(...)`; `await djinn.signal_phase_async(..., worker_id=...)`; prospective v2 `djinn.close_session(...)` / `await djinn.close_session_async(...)` | DRAFT. Epoch adoption is opt-in for legacy operations. `FENCE = 0x17` and every epoch-bearing session operation monotonically advance that worker's per-session epoch; lower values receive typed `STALE_EPOCH`. Fence state survives ABA-safe session-id reuse. Both synchronous and asynchronous phase APIs are completion barriers: acknowledged `IO_WAIT` and `COMPUTE` mean explicit state and legacy KV transitions have completed. Calling the synchronous API from a running event loop is refused with an instruction to await the async API; it never reports success for fire-and-forget work. Every subsequent forward in a named session consumes the authoritative KV cache regardless of whether token-count heuristics label it prefill or decode; missing KV after history/restore is typed `SESSION_STATE_LOST`, never a reset-context success. Physical HBM admission refusal is typed `RESOURCE_EXHAUSTED`; missing or corrupt KV is a distinct state-integrity failure and cannot be counted as a capacity boundary. V2 close is non-executing, idempotent, and acknowledged only after worker-owned resources are closed. |
| Worker failure | Stable public supervisor endpoint; private CUDA worker generation | DRAFT. The public endpoint buffers a complete worker reply before publication. A worker exit, response truncation, deadline, device-side assertion, illegal memory access, destroyed context, or launch failure fences and terminates that generation and returns typed `WORKER_GENERATION_FAILED`. The next request starts a fresh process and CUDA context. Model registrations, KV, pending results, and persistent state are process-local and explicitly do **not** survive restart; callers must re-register and reconstruct state. Allocation OOM alone is not classified as context poisoning. GPU-bearing work waits on one process-wide queue with a positive finite deadline (`DJINN_GPU_QUEUE_TIMEOUT_SECONDS`, default 30 s, narrowed by a request deadline); expiry returns typed `RESOURCE_EXHAUSTED` with reason `gpu_queue_deadline` before launch. |
| Persistent state | `djinn.persist(tensor, name=None) -> djinn.PersistentTensor`; handle methods `.read()`, `.write(tensor)`, `.close()`, `.as_lazy()`, context-manager use; properties `.state_id`, `.session_id`, `.name`, `.shape`, `.dtype`, `.is_closed` | DRAFT narrow contract, implemented on the production worker. **Ownership:** the creating session (active `djinn.session` context if any); every wire op carries the session id and both client and worker refuse a foreign handle. **Mutability:** the tensor is serialized at submission, so later local mutation does not reach remote state; only `.write()` changes it. **Lifetime:** an open local handle registers its session with one client renewal thread; `.close()` releases the state and unregisters the handle. If the process dies, renewal stops and the worker destroys all explicit state for that session after the lease timeout plus monitor delay. Defaults are a 300 s worker timeout, 5 s monitor interval, 30 s client renewal interval, and 5 s renewal-RPC timeout, configurable with `DJINN_SESSION_LEASE_TIMEOUT_SECONDS`, `DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS`, `DJINN_SESSION_LEASE_RENEW_INTERVAL_SECONDS`, and `DJINN_SESSION_LEASE_RPC_TIMEOUT_SECONDS`. Lease expiry uses monotonic time. Exiting `djinn.session` alone still does not discover or close its handles. **Park vs destroy:** `IO_WAIT` moves resident values into bounded worker-host backing and `COMPUTE` restores them; there is deliberately no client-selectable PARK message. The default logical host budget is 32 GiB and is configurable through `DJINN_PERSISTENT_HOST_CAPACITY_GB`; backing is allocated on demand and CUDA workers use pinned tensors. Failed copies retain the old authoritative tier and are not counted as reclaimed. A live parked handle has no destructive idle TTL; a dead owner's lease does. **Device affinity:** worker-chosen; a handle never names a device. **Read:** idempotent and returns a CPU copy without changing residency; genuine loss raises `StateNotFoundError` and never returns zeros. `djinn.persist` fails closed without a worker. **Worker-side consumption:** `.as_lazy()` captures a state reference into a subgraph request; the worker resolves `state_inputs` with `borrow_for_execution`, so the tensor remains worker-side instead of making a worker-to-client-to-worker round trip. **Important limits:** the lease is cooperative and keyed by logical session id, not an authenticated capability; a network pause longer than the timeout is indistinguishable from death. Direct state consumption is currently through captured tensor subgraphs, not an arbitrary model-forward argument contract. |
| Materialization | `LazyTensor.materialize()`; implicit value-demanding operations including `.cpu()`, `.numpy()`, `.item()`, `.tolist()`, and Python scalar conversion | DRAFT. A captured program now materializes from worker bytes over a real socket (capture → subgraph build → cache query → submit → result decode → concrete CPU tensor) with **zero `djinn.server` imports**: client-side subgraph building and caching moved to `djinn.frontend.graph`. **Fails closed**: all four former local fallbacks (remote-failed, no-coordinator, nested-event-loop, generic) now raise `RemoteExecutionError`. Remote materialization is still unsupported from a running event loop, and local materialization remains the documented behaviour only when no remote is configured. |
| Activation control | `with djinn.capture_activation(model, module, name=None, positions=None, output_index=0) as capture:` then `capture.handle -> djinn.PersistentTensor`; `with djinn.patch_activation(model, module, source, positions=None, output_index=0):` | DRAFT narrow contract, implemented on the production worker. This is the tensor-level surface a completion endpoint cannot express (M0 requirement 4). `module` is a dotted path addressed against the **unwrapped** model as the worker sees it (e.g. `transformer.h.3`), hooked on that module's **output**. **The activation never crosses the wire in either direction**: capture stores it into the worker's persistent-state store and patch borrows it there, restoring a parked value worker-side. The client learns only shape, dtype and byte count, reported in the response metrics; `capture.handle` is an ordinary `PersistentTensor` with the same ownership, lease, parking and `close()` rules, so a foreign session's state is refused for patching exactly as for `read()`. Directives are thread-local and scoped to the `with` block; they nest and unwind independently, and apply to every forward call inside the region without changing its signature. `capture.handle` **raises** until a forward pass has actually run and the worker has reported the capture, so a dropped directive cannot look like a normal result. **Verified against production on an A100:** identity substitution is bit-exact (0.0), capture does not perturb the pass it observes (0.0), and a cross-prompt patch matches a fully resident fp32 reference within fp16 tolerance with identical top-5 while differing from both unpatched runs. **Limits:** one module per directive; capturing and patching the same module in one pass is refused rather than given an invented precedence; a patch requires exact dtype and device agreement (no silent cast) and a `(batch, sequence, hidden)` activation; patching a module's *inputs*, or any tensor with no module boundary, is not expressible. Path existence is validated by the worker, not the client — a ghost carries metadata, not a module tree — so the client only refuses an out-of-range layer index, which its config does prove. Recorded application change: the two context managers and reading `capture.handle`. |
| Async execution | `DjinnCoordinator.execute_remote_model(..., execution_id=..., async_mode=True)`; `await coordinator.query_execution_result(execution_id, session_id=..., epoch=...)` | DRAFT N1 contract. Async submission requires a non-empty caller-supplied execution id. Pending and completed requests are deduplicated by `(session_id, execution_id)`, so a retry reuses the first execution and outcome without exposing a colliding id from another session. Outcomes are process-local and retained for `DJINN_EXECUTION_RESULT_RETENTION_SECONDS` (positive finite seconds, default 60) after storage; durability across worker restart is explicitly not promised. Polling after expiry returns typed `EXECUTION_NOT_FOUND` with reason `not_found_or_expired`. |
| State movement | `export_remote_session_state(worker_id=..., session_id=..., epoch=...)`; `import_remote_session_state(worker_id=..., bundle=...)`; `move_remote_session_state(source_worker_id=..., target_worker_id=..., session_id=..., epoch=...)`; `abort_remote_session_export(...)` | DRAFT N1 contract for explicitly persisted state. Export produces a deterministic `djinn.private-state/v1` bundle whose canonical manifest, per-tensor hashes, raw bytes, session and epoch are covered by SHA-256; dtype decoding is fail-closed and bf16 bit-preserving. Target import validates the whole bundle, stages all device copies, and publishes every state at one lock-protected commit point. Exact import replay is effect-free. A move fences both workers, retains the source through target publication, then performs one idempotent atomic source-export commit; acknowledgement loss cannot produce per-state partial deletion. A prepared source export prevents mutation or execution borrowing until commit or abort. Failed target publication attempts an idempotent abort, and `release_source=False` aborts after target publication so the retained source is immediately usable rather than left fenced. Durability across worker-process loss and authenticated capabilities remain outside N1. |
| Errors | `djinn.DjinnError`, `RemoteConnectionRequiredError`, `RemoteExecutionError`, `StateHandleClosedError`, `StateNotFoundError`, `StaleEpochError`, `IncompatibleProtocolError`, `WorkerRoutingError`, `StateTransferError`, `ActivationPatchError` | DRAFT. The public fail-closed contract: a requested remote path either reaches the named worker or raises; no local result substitutes for failed remote work. |

## Wire/schema

The operation/schema contract is negotiated independently from its codecs:

- The frozen boundary used `WIRE_PROTOCOL_MIN_VERSION = WIRE_PROTOCOL_VERSION = 1`.
  The prospective A40 successor sets both to `2` and adds `CLOSE_SESSION = 0x1B`;
  it therefore rejects v1 peers rather than silently changing v1 semantics. It is exchanged in
  `GET_CAPABILITIES`; configured workers with no common version are rejected at
  initialization. Codec versions below remain scoped implementation details;

- subgraph fast serialization uses `SerializationVersion.V2_BINARY = 2`;
- model-execution serialization uses `PROTOCOL_VERSION = 0x02`;
- secure request serialization uses `PROTOCOL_VERSION = 1`;
- the restored client-safe `djinn.wire.transport.protocol.MessageType` enum
  retains the existing byte assignments (`REGISTER_MODEL = 0x05`,
  `EXECUTE_MODEL = 0x06`, `WARMUP_GPU = 0x08`, `GET_CAPABILITIES = 0x12`,
  `ERROR = 0xFF`); this is compatibility restoration, not a new protocol
  version;
- the persistent-state contract adds four **new** byte assignments,
  `PERSIST_STATE = 0x13`, `READ_STATE = 0x14`, `WRITE_STATE = 0x15`,
  `RELEASE_STATE = 0x16`, carried as `SecureSerializer` requests whose payload
  includes the tensor directly. No existing byte moved; the exhaustive
  `tests/test_wire_transport_protocol.py` mapping is the gate. All four are
  dispatched by the production worker;
- session fencing claims the next previously unused assignment, `FENCE = 0x17`.
  Its secure request carries `(session_id, epoch)` and lower epochs receive a
  typed `STALE_EPOCH` response. Session-bound operations carry the same optional
  epoch field; omission preserves the pre-fencing behavior;
- async `EXECUTE_MODEL` metadata carries `execution_id` and `async_mode`; the
  secure `QUERY_RESULT` request carries `execution_id` plus optional session
  fencing fields. Result identity is scoped by session rather than globally;
- internal explicit-state lease renewal consumes no additional message byte. It
  uses `RELEASE_STATE` with a reserved, non-persistable state id and a
  `LEASE_RENEW` request tag; the response boolean is a renewal acknowledgement.
  It deliberately does not use `SIGNAL_PHASE`, because a liveness keepalive
  must not become a scheduling or placement hint;
- the request/response frame on the message-type path is
  `[1 byte MessageType][8 byte big-endian length][payload]` in both directions,
  one request per connection, verified against the production
  `_send_tcp_request` by the loopback oracle;
- **Negotiated v6 successor (2026-08-21), not a silent v1/v2 mutation.**
  `WIRE_PROTOCOL_VERSION = 6` and `WIRE_PROTOCOL_MIN_VERSION` remains `5`, so
  existing v5 clients still negotiate. New previously unused bytes
  `TENSOR_PROCESS_ADOPT = 0x1E` and `TENSOR_PROCESS_EXECUTE = 0x1F` are
  admitted only when the negotiated version is `>= 6`. No existing byte moved.
  Callable program code is never accepted from the client; certificates are
  worker-deployed. Identity envelope, Text/Data/Stack ownership, and the
  publication linearization point are specified by
  `experiments/asplos_tensor_process_production_vertical_slice_protocol_v1.md`.
- subgraph replies and request messages use non-overlapping typed namespaces.
  The subgraph path sends `MessageType.EXECUTE_SUBGRAPH = 0x03`; its dedicated
  `SubgraphReplyType` uses `RESULT = 0x80` and `ERROR = 0x81`. The
  subgraph reply also has its own shape,
  `[0x80][4 byte profiling length][profiling JSON][4 byte tensor length][tensor]`,
  and the cache query is plain JSON rather than `SecureSerializer`. The
  negotiated contract identifies these as distinct frame families and no byte
  is shared between the request and subgraph-reply enums;
- N1 assigns `RESOURCE_REPORT = 0x18`, `EXPORT_STATE = 0x19`, and
  `IMPORT_STATE = 0x1A`. These are secure message frames and every named-worker
  request is identity-bound.
- Prospective v2 assigns `CLOSE_SESSION = 0x1B`. Its secure request carries a
  session id plus optional epoch, performs no GPU forward, and returns the
  accounting result from the authoritative idempotent close path.

`djinn.wire.transport.{base,connection_pool,tcp_transport,dpdk_transport}` are
restored from the pre-relocation implementations at `85e7bad^`. The
`djinn.server.transport.*` modules remain shims that re-export them, so
worker-side callers of the old paths keep working. Neither the wire modules nor
`_query_remote_capabilities` may import `djinn.server`.

`djinn.frontend.graph.{subgraph_builder,smart_subgraph_builder,subgraph_cache}`
were likewise relocated out of `djinn.server` because materialization needs them
on the client; `djinn.server.*` re-export shims remain, and the top-level lazy
exports (`djinn.SubgraphBuilder`, `djinn.SmartSubgraphBuilder`, …) now resolve to
the client-safe modules.

Unknown serialization versions and unsupported dtypes fail closed. After this
freeze, an incompatible API or wire change requires a negotiated successor
version, focused compatibility tests, an updated ledger, and review through the
shared integration process. Silent mutation of v1 is not permitted.

## Ownership and lifetime

- A client owns its captured `LazyTensor` DAG and concrete input tensors until a
  submission serializes them. Graph-builder state is async/thread-local.
- A deserialized output tensor is CPU-resident and owned by the caller.
- The runtime lazily owns one daemon event-loop thread for synchronous model
  invocation. Internal runtime shutdown and process exit stop it; accepted work
  is canceled rather than stranded during shutdown.
- `djinn.session` currently owns context-local hints, not server state, but a
  `PersistentTensor` created inside one records that session id as its owner.
- `djinn.persist` establishes public private-state ownership: one session owns
  the handle, `close()` destroys, and parking never changes ownership. Exiting
  the session-hint context does not release handles. Open handles renew one
  worker-side session lease. On abrupt client death, renewal stops and a
  cleanup callback removes that session's resident and parked state after at
  most the configured lease timeout plus monitor interval and scheduling delay.
  Cleanup holds the session id in a non-reusable `DEAD` state until every
  callback succeeds, retries callback failures, and suppresses concurrent
  duplicate cleanup. This contract covers explicit persistent handles only.
- Prospective v2 GPU execution admission reserves the A40-reference phase
  workspace plus `DJINN_HBM_SAFETY_MARGIN_BYTES` (default 2.5 GiB) while holding
  the process-wide GPU execution guard. It has no polling/retry path; insufficient
  physical HBM returns typed `RESOURCE_EXHAUSTED` before launch, and intrinsic
  allocator-boundary telemetry reconciles later phase high-waters.

## Evidence and gates

- M0 call ledger: `docs/asplos/M0_PUBLIC_PATH_LEDGER.md`
- M0 boundary test: `tests/test_asplos_m0_public_path.py`
- Historical failing artifact: `artifacts/asplos/m0_public_path_20260802/pytest.txt`
- Passing loader artifact: `artifacts/asplos/m0_loader_optin_20260802/pytest.txt`
- Reviewed loader-lifecycle artifact:
  `artifacts/asplos/m0_loader_review_20260802/pytest.txt`
- Historical invocation failure and passing offline invocation artifacts:
  `artifacts/asplos/m0_wrapper_invocation_20260802/pytest_before.txt` and
  `artifacts/asplos/m0_wrapper_invocation_20260802/pytest_after.txt`
- Shared subprocess harness: `tests/asplos_client_harness.py`
- Remote-init oracle: `tests/test_asplos_m0_remote_init.py`
- Wire execution oracle: `tests/test_asplos_m0_wire_execution.py`
- Materialization boundary/fail-closed/end-to-end oracle:
  `tests/test_asplos_m0_materialization_boundary.py`
- Persistent-state contract oracle: `tests/test_asplos_m0_persistent_state.py`
  with `artifacts/asplos/m0_persistent_state_20260802/`
- Persistent-state parking unit/phase oracles:
  `tests/test_asplos_m0_state_store.py` and
  `tests/test_asplos_m0_persistent_parking.py`
- Production-worker parking harness:
  `scripts/asplos_m0_persistent_parking.py`, with short and >10-minute artifacts
  in `artifacts/asplos/m0_persistent_parking_20260802/` and
  `artifacts/asplos/m0_persistent_parking_620s_20260802/`
- Lease/lifetime unit and real-wire oracles:
  `tests/test_asplos_m0_session_lease.py`
- Production-worker client-death harness:
  `scripts/asplos_m0_client_death_cleanup.py`, with the killed-client artifact
  in `artifacts/asplos/m0_client_death_cleanup_20260802/` and the live-idle
  default-timeout control in
  `artifacts/asplos/m0_persistent_parking_lease_620s_20260802/`
- Content-identity / differential-weight oracle:
  `tests/test_asplos_m0_text_identity.py` with
  `artifacts/asplos/m0_text_identity_20260802/`

## Model identity

Identity for a ghost is `model_id + revision + config + architecture + parameter
signature`, not `model_id` alone. The client cannot hash weight values (a ghost
has none), so a **pinned revision is the content lever**: two pinned revisions of
one public name get distinct fingerprints and distinct worker registrations.
Identical unpinned loads still share one identity, which is the intended reuse.

**The worker half was broken and is now fixed (2026-08-03).** The differential
oracle originally cited here ran against a worker double and a fake `transformers`,
so it verified the fingerprint contract and nothing about real weight loading.
Against the production worker with two genuine `distilgpt2` checkpoints differing
in one weight tensor, published as two revisions of one name, the fingerprints were
correctly distinct but **the worker served the first checkpoint's weights to both
tenants**: B's logits matched A's resident reference (0.077) and not its own
(1.805), while the two references genuinely differ by 1.809.

Root cause: `ModelCacheV23.register_model` kept two identities for one object --
model objects keyed by fingerprint, their weights in the shared Text Segment keyed
by `model_id` -- so the second registration's own `state_dict` was discarded and
its parameters rebound to the first model's `param_views`. The census decision point
`model_text_registration` had flagged this ("audit model-id/content keys") and its
probe recorded the aliasing as fact; that run was the first demonstration it
produced wrong outputs rather than only risking them.

Repair: weight storage is **content-addressed**. The Text Segment key is a digest of
the `state_dict` being stored and nothing else, so identical content shares one copy
whichever fingerprint, tenant or public name registered it. The key deliberately
excludes the fingerprint; including it also stops the aliasing but silently stops two
identities with identical content from sharing, discarding the deduplication the
segment exists for. Digest cost is one CPU pass at registration (blake2b, 0.89 s for
distilgpt2's 482 MB, ~48% on top of `from_pretrained`);
`DJINN_TEXT_SEGMENT_DIGEST=sample` bounds it to 6 ms at a stated weaker guarantee,
salted per process so the sampled offsets are not forgeable, and logs a warning.

**Retraction (red-team review, 2026-08-03).** An earlier version of this section
claimed content addressing meant "different content cannot collide whether the
fingerprints differ **or agree**". The second half was false. Execution addresses a
model by fingerprint alone — that is the only identity a request carries — and
`register_model` returned early on a fingerprint hit *before considering content*, so
a second registration of one fingerprint with different weights returned success and
left that caller executing against the first registrant's content. The original
aliasing survived inside its own repair, reachable through exactly the residual case
described below. Fixed in `ce4967e`: the recorded digest is compared on a fingerprint
hit, identical content stays idempotent, and **differing content is refused** with an
error naming both digests. One fingerprint can address one content, so refusing is the
only alternative to serving somebody the wrong weights.

Verified after the fix: each tenant matches its **own** checkpoint's fully resident
reference (0.077 and 0.078, top-5 identical for both) and neither matches the
other's (1.805, 1.817); the two served results differ by 1.8125; and A is unchanged
after B registers. Oracles: `scripts/asplos_m0_checkpoint_identity.py`,
`tests/test_asplos_m0_checkpoint_identity_gpu.py`, the unit contract in
`tests/test_asplos_m0_text_segment_aliasing.py` (which also pins the sharing a fix
must not break), and raw before/after artifacts in
`artifacts/asplos/m0_checkpoint_identity_20260803/`.

Residual risk: one public name, an *unpinned* revision, identical
architecture/shapes/dtypes, different weight values. No client-side signal can
separate those, so the worker remains the authority — pin a revision or enable
`verify_hf_weights` for that trust boundary. **The consequence is now a refusal, not
an alias**: the second registration is rejected with an explicit error telling the
caller to pin a revision, where it previously returned success and served the first
checkpoint. So the two contents never mix, but they also cannot both be served under
one unpinned name — that is a stated limitation of the identity scheme, not a
silent one. In normal operation it does not fire, because the worker resolves weights
from its own cache by `(model_id, revision)` and two clients asking for the same pair
get the same bytes. `djinn/core/fingerprint_policy.py`
is census-frozen; its reported `metadata['revision']` and its "unresolved
revision" warning still come from its own hub lookup and go stale when the caller
pinned one. The fingerprint itself is correct because the ghost architecture hash
carries the pin. Correcting the reported field requires frozen-file coordination.
- Wire execution artifact: `artifacts/asplos/m0_wire_execution_20260802/`
- Materialization artifacts:
  `artifacts/asplos/m0_materialization_boundary_20260802/` (records the
  locally-computed false pass in `pytest_before.txt`) and
  `artifacts/asplos/m0_remote_materialization_20260802/`
- Historical false-green remote-init artifact (`status='success'` with zero
  sockets opened):
  `artifacts/asplos/m0_remote_init_20260802/pytest_before.txt`
- Passing remote-init and fail-closed artifacts:
  `artifacts/asplos/m0_remote_init_20260802/pytest_after.txt` and
  `artifacts/asplos/m0_remote_init_failclosed_20260802/pytest_after.txt`
- Real-worker harness: `scripts/asplos_m0_real_worker.py`, gpu-marked wrapper
  `tests/test_asplos_m0_real_worker_gpu.py`, artifact
  `artifacts/asplos/m0_real_worker_20260802/`
- M0 status: **GREEN, 10/10 in one reproducible gate**. The authoritative
  artifact is `artifacts/asplos/m0_gate_20260803/summary.json`
  (`m0_green: true`, every requirement proven, no requirement without an
  oracle). It includes the enforced CPU-only-wheel/no-driver client, production
  worker and real-model tensor-level activation path, checkpoint identity,
  two-client isolation, death cleanup, and 0/1/60/620-second parking cases.
  The fair 512 MiB application-managed-offload comparison is recorded under
  `artifacts/asplos/state_baselines_512mib_20260802/`: Djinn provides the same
  idle reclamation at no measurable resume penalty with substantially fewer
  client-moved bytes. This supports that bounded claim, not a general speedup.
- M1 ring-correctness artifacts: `results/m1_ring_correctness_llama2_13b.json`
  and `results/m1_ring_correctness_tinyllama.json`.
