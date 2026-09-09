# ASPLOS session status

Last updated: 2026-08-02
Interface state: `DRAFT`

## Session objective

This continuation resumed from clean HEAD `167f66b` after phase-driven parking.
Its single mergeable slice was the recorded next dependency: give explicit
persistent handles a worker-authoritative liveness lease, prove that a live but
idle parked handle survives beyond the production timeout, and reclaim only an
abruptly killed client's state within a documented bound while another tenant
retains exact state and continues useful remote execution.

Non-goals this continuation: a throughput/capacity result, policy prediction,
recomputation, cross-worker migration, direct handle consumption by execution,
general lifecycle coverage for legacy KV/model-only sessions, authentication,
ring-buffer work, and paper prose.

## Reconciled repository state

- Bootstrap base: `3c82b4cc736d21dbe74c65c125481f49eda15a3d`.
- Branch `paper/asplos-runtime`, worktree `/home/jhong/Djinn_asplos`.
- Original session start HEAD: `be1d09c`; this continuation started at
  `167f66b`. This status checkpoint makes twenty-five commits since the
  original start; none were pushed. The newest implementation commits are:
  - `baec7b3` bounded lease cleanup for explicit persistent state
  - `caa657a` phase-driven parking for explicit persistent state
- Earlier commits in this workstream:
  - `06d77b5` restore neutral transport layer + loopback remote-init oracle
  - `ad8da8f` fail closed on an unreachable requested remote
  - `0fcb38b` ledger checkpoint
  - `26b1296` refuse to resurrect a failed remote request as local execution
  - `7dd088e` prove ordinary model execution over a real socket
  - `aef9e01` hold the client boundary and fail closed through materialization
  - `f26a05d` complete remote materialization end to end over the wire
  - `ecaf1ed` ledger checkpoint
  - `c8f2bd9` explicit persistent-state ownership contract
  - `456e608` ledger + status reconciliation
  - `f1b6bc5` pinned revisions are content-identifying (step 7)
  - `1893ff0` ledger + census-freeze incident
  - `058b093` M0 correctness against the REAL worker on an A100
  - `f994d8e` real-worker findings
  - `2167b9a` structured Hugging Face outputs from the worker
  - `db4fcc2`, `c870c9d` ledger corrections
  - `c118c5e` 0x03 EXECUTE_SUBGRAPH worker handler
  - `20c3d83` 0x13-0x16 persistent-state worker handlers
  - `7b093d8` two-client interleaving on one worker (step 8)
  - `149bdbe` ledger checkpoint through step 8
- Reviewed integration base: none; `integration/north-star` not created.
- Census: `djinn/server/server.py` and `djinn/server/hybrid_executor.py` were
  modified with explicit user authorization for the structured-output work.
  `FROZEN_SOURCES` digests were NOT rewritten -- they remain provenance against
  `FROZEN_CLASSIFIER_COMMIT` -- and the changes are recorded in the new
  `AUTHORIZED_DEVIATIONS` with their exact reviewed hashes, so further drift in
  those files still trips the probe gate. No frozen probe reads either module.
  `verify_frozen_sources()` reports no mismatches. See findings 12 and 19.

## Outcome and gate state

**M0 is GREEN: 10/10 requirements, proven in one sitting.** `scripts/asplos_m0_gate.py`
runs every requirement's oracle back to back against one tree under one lock
acquisition and writes a requirement-to-evidence matrix, so "M0 is green" is now a
command that exits zero rather than a claim assembled from separate runs across
sessions. Artifact: `artifacts/asplos/m0_gate_20260803/summary.json`.

| req | oracle | result |
| --- | --- | --- |
| 1 | `cpu_only_wheel_client` (genuine CPU-only wheel, masked device nodes) | PASS 15.9 s |
| 2, 3, 5, 10 | `real_worker` | PASS 20.7 s |
| 4, 10 | `activation_patching` | PASS 19.7 s |
| 8, 10 | `checkpoint_identity` | PASS 23.0 s |
| 7 | `two_client_interleave` | PASS 7.0 s |
| 9 | `client_death_cleanup` | PASS 16.0 s |
| 6, 7 | `parking_idle_0s / 1s / 60s / 620s` | PASS 11.8 / 12.7 / 71.2 / **632.6 s** |

Total 875.6 s. Requirement 1 used the real CPU-only-wheel interpreter at
`/var/local/jhong/djinn-cpu-client-venv/bin/python`, not a CUDA build with devices
hidden. Requirement 6's greater-than-ten-minute interval was measured at 632.6 s,
not asserted.

**Caveat on requirement 8, found by review after this table was first written.** The
`checkpoint_identity` oracle constructs two *pinned* revisions, which is the
configuration where the client fingerprint always distinguished the two checkpoints.
The configuration that actually aliased — one public name, **unpinned**, so both
loads produce one fingerprint — is not exercised by the gate at all. It is covered,
but only by a CPU unit test
(`test_same_fingerprint_different_content_is_refused_not_aliased`), and there the
correct behaviour is a *refusal* rather than two correctly served tenants. So read
requirement 8 as: **pinned revisions are served correctly and do not alias; an
unpinned collision is refused rather than aliased.** Both halves satisfy "do not
alias", but the gate demonstrates only the first, and a green gate must not be read
as covering the second. Extending the oracle to drive the unpinned path end to end
is the honest way to close this.

Writing the gate runner surfaced two defects that existed *because* the oracles had
only ever been run by their own pytest wrappers:

- **Three requirements had no test driving them at all.** The
  greater-than-ten-minute idle interval, parked-while-another-progresses, and
  bounded client-death cleanup live in harness scripts that no pytest test invokes,
  so a full test run never touched requirement 6, half of 7, or 9.
- **Two oracles depended on their caller for correctness.**
  `asplos_m0_real_worker.py` inherited the ambient Hugging Face cache root, which on
  this host does not contain `distilgpt2`, and the CPU-only wrapper needed
  `DJINN_CPU_CLIENT_PYTHON` exported. Both were supplied by the pytest wrappers, so
  each harness worked there and nowhere else. Both now resolve what they need
  themselves.

Green subgates, each with a raw artifact:

- loader opt-in and ordinary invocation (earlier sessions, unchanged);
- **public remote initialization** over a real loopback socket, one
  `djinn.init(...)` call, sentinel GPU count returned through the public API;
- **fail-closed remote connection**, including recovery and no local
  resurrection;
- **live registration and execution over the wire**: `REGISTER_MODEL` (0x05)
  then `EXECUTE_MODEL` (0x06), inputs byte-faithful both ways, structured output
  decoded through `ModelExecutionSerializer` (0x02), registration provably
  metadata-only;
- **remote materialization over the wire**: capture → subgraph build → cache
  query → submit → decode → concrete CPU tensor, values only the worker could
  have produced;
- **client boundary through `materialize()`**: zero `djinn.server` imports;
- **explicit persistent-state contract**: create/read/write/release over four
  new message types, ownership enforced on both client and worker, loss and
  closure fail loudly;
- **content-safe model identity**: two pinned revisions of one public name get
  distinct fingerprints and registrations, proven by a differential oracle in
  which serving the wrong entry changes the returned values;
- **production-worker persistent-state parking**: an acknowledged synchronous
  `IO_WAIT` means explicit state has completed its move to bounded pinned host
  backing; `COMPUTE` restores it exactly, and failed placement is not reported
  as reclaimed capacity;
- **parked-tenant progress and long survival**: an independent CPU-hidden
  client completes exact remote subgraphs while tenant A is parked, and A's
  state survives a measured 620.000-second parked interval; and
- **explicit-state client-death cleanup**: open handles renew a worker-owned
  lease; `SIGKILL` stops renewal, and the worker removes only the dead tenant's
  resident/parked state while a second tenant remains exact and continues
  remote materialization.

Formerly red, all four now closed (this list is kept because each entry names a
distinct thing that had to be built, not just re-run):

- ~~genuine CPU-only-wheel / no-`/dev/nvidia*` environment~~ — closed in `0348909`
  and re-proven inside the gate: CPU-only wheel, `/dev/nvidia0` no longer a
  character device, `nvidia-smi` cannot execute;
- ~~a real tensor-level task against a real model~~ — closed in `c920af0` by
  worker-resident activation patching, with identity substitution bit-exact (0.0);
- ~~direct worker-side consumption of a persistent handle~~ — closed by
  `as_lazy()` plus the store's execution-facing borrow, so a parked value is
  restored on the worker and never round-trips through the client;
- ~~any capacity or performance claim against fair application-managed offload~~ —
  measured, and the comparison is now separable rather than transfer-bound (see the
  state-baselines entry below).

**The double is no longer the only evidence.** `058b093` runs the production
`DjinnServer` on GPU 0 and drives it from a separate CPU-only client: ordinary
`from_pretrained("distilgpt2")` + `model(input_ids)` after one `djinn.init`,
with `torch.cuda.device_count() == 0` and zero `djinn.server` imports on the
client, and the logits match a fully resident local reference (identical top-5,
`max_abs_err` 0.077 at fp16 -- justified agreement, not bit-exact).

Both formerly double-only paths now have worker implementations and are proven
against the production server: subgraph materialization (`0x03`) and the four
persistent-state messages (`0x13-0x16`). Designated state survives 0 s, ~1 s and
**620 s** (M0 requirement 6). Two independently owned client processes interleave
on one worker with 12/12 cross-tenant reads refused by the worker.

Parking now uses a dedicated explicit-state backing store rather than the legacy
KV `HostSwapPool`: live host bytes are logically bounded (32 GiB by default,
configurable), allocated on demand, and pinned on CUDA workers. The short A100
oracle moved 16 MiB, measured an exact 16 MiB fall in
`torch.cuda.memory_allocated()`, ran four correct tenant-B materializations, and
restored byte-exact state. The long oracle repeated the transition with 4 MiB
for 620.000 seconds and two tenant-B materializations.

This proves mechanism correctness only. The test is loopback, creates no HBM
pressure, and the state originated at the client. A handle cannot be passed
directly to subgraph/model execution; `.read()` returns a CPU tensor, so reuse
still takes a worker→client→worker path. An omniscient application using the
same pinned-memory and copy mechanisms can reproduce this placement. The paper
therefore must not claim an intrinsic advantage over application-managed
`.cpu()` offload from this evidence.

Bounded cleanup now uses one worker authority for explicit state. Each open
client handle reference-counts a process-wide renewal registration. The worker
uses monotonic lease expiry, changes an expired session to `DEAD` before cleanup,
keeps its public id non-reusable until all callbacks succeed, retries callback
failures, and suppresses concurrent duplicate callback execution. The store is
the cleanup callback, so both resident tensors and pinned host backing are
released. Merely exiting `djinn.session` still does not release handles; handle
lifetime remains explicit.

The production death oracle uses a compressed 1.5-second lease and 50 ms
monitor: A remained parked and actively renewed for 4.004 seconds, then was
`SIGKILL`ed and reclaimed in 1.446 seconds. A reached zero state/host bytes; B
retained its exact separate state and completed 34 exact remote materializations
before the kill and 16 after. The live-idle control uses the real 300-second
default timeout: A remained parked for 620.000 seconds, the worker observed 21
distinct renewal timestamps, and exact restore passed.

The lease is cooperative, not a security boundary: a session id is not an
unforgeable token. A client or network pause longer than the timeout is
indistinguishable from death. Renewal is carried as an internal reserved request
over the existing persistent-state channel; it is not a `SIGNAL_PHASE`, because
liveness must not silently mark a mixed model session as scheduler-managed.

## Findings

1. **The transport layer had been absent since `85e7bad`.** That relocation left
   shims pointing at `djinn.wire.transport.{base,connection_pool,tcp_transport,
   dpdk_transport}` and never added them, so every client remote connection and
   every `djinn.server.transport` import was broken. VERIFIED, fixed.
2. **`djinn.init` reported a false green.** With the transport missing it
   returned `status='success', error=None` while `connection_status='failed'` and
   zero sockets opened. VERIFIED in
   `artifacts/asplos/m0_remote_init_20260802/pytest_before.txt`, fixed.
3. **An unreachable worker was reported as connected.** A client-side
   `TCPTransport.initialize()` opens no socket, so `start()` succeeded against a
   dead port; warmup and capabilities then swallowed their errors, producing
   `connection_status='connected'`, `initialized=True`, and a fabricated
   `{'gpu_count': 0, 'node_id': 'unknown'}`. VERIFIED, fixed.
4. **`get_runtime_state()` is not a passive accessor** — it calls
   `ensure_initialized()`, so observing post-failure state changed it. VERIFIED.
5. **Auto-init resurrected failed remote requests as local execution.** Fixed:
   `failed_remote_request` blocks auto-init and `ensure_initialized()` raises
   `RemoteConnectionRequiredError`; only an explicit init clears it.
6. **Client port selection is out of band.** `_genie_init_async_impl` treats
   control port 5555 as "might conflict", scans 5560-5600, and derives
   `data_port = control_port + 1`. Outside the ASPLOS 15000-15999 band and a
   silent fallback. The client never binds these, so nothing collided, but the
   policy is wrong for paper runs. Oracles pin the ports in band; the production
   policy is **not yet fixed**.
7. **The import-linter contract's rationale was false.** It exempted
   `lazy_tensor -> djinn.server.{subgraph_cache, optimizations.
   smart_subgraph_builder}` as an "optional local-executor path" that "never
   fires on a pure client". Both are on the remote materialization path, the
   pure-client path. Fixed by relocating to `djinn.frontend.graph`; the
   exemptions and the stale rationale are gone.
8. **`materialize()` silently computed results locally.** Where the server
   package is installed — the machine every correctness comparison runs on — a
   failed remote materialization returned a locally computed tensor with no
   error. Recorded in
   `artifacts/asplos/m0_materialization_boundary_20260802/pytest_before.txt`
   (`tensor([[-0.3264, 0.7890, 0.6334]])`, `failure=None`). This is the failure
   shape that would have made the whole M0 correctness matrix pass with nothing
   running on the worker. All four fallbacks now raise `RemoteExecutionError`.
9. **Remote materialization had never completed, ever.** Removing the fallbacks
   exposed why: `_materialize_factory_op` rewrote only a `meta` device to CPU, so
   `torch.randn(device='remote_accelerator:0')` was re-captured into another
   LazyTensor, which was stored as a subgraph input, which made
   `FastSerializer.serialize_subgraph` call `.cpu()` on it and re-enter
   materialization inside the submitting event loop. The nested-loop fallback
   then computed everything locally. The full CPU suite passed unchanged after
   the fix, confirming nothing had ever covered that path. VERIFIED and fixed.
10. **Two overlapping wire byte spaces share one port.** The subgraph path sends
    `0x03` (EXECUTE_SUBGRAPH, undefined in `MessageType`) and replies with `0x04`
    RESULT / `0x05` ERROR, colliding with `MessageType.CACHE_QUERY` and
    `MessageType.REGISTER_MODEL`; its reply framing and the plain-JSON cache
    query differ from `SecureSerializer` too. Recorded, not unified — collapsing
    namespaces is a wire change.
11. **The revision mitigation was unreachable.** `FingerprintPolicy` documents
    "pin a commit revision" as the fix for the one aliasing case a ghost cannot
    detect, but the loader rejected every explicit `revision`. Fixed in the
    non-frozen loader; `GhostMetadata.architecture_hash()` already covered
    revision and the frozen policy honours the ghost hash through its own hook.
12. **I tripped the census freeze.** My first attempt at step 7 edited
    `djinn/core/fingerprint_policy.py`, a FROZEN_SOURCES file, and eight frozen
    probes refused to run. The edit was reverted and the same behaviour reached
    through non-frozen code. `verify_frozen_sources()` now reports no
    mismatches. Process note for the next session: check FROZEN_SOURCES in
    `state_census/audit/inventory.py` BEFORE editing anything under
    `djinn/core` or `djinn/server`.
14. **The real server returned a bare tensor, not a Hugging Face output.**
    `outputs.logits` raised AttributeError; the double had returned
    `{'logits': ...}` and hidden it. **FIXED** in `2167b9a`; the client now
    receives `CausalLMOutputWithCrossAttentions`.
19. **`_materialize_to_cpu` destroyed the output class, GPU path only.** It
    preserved list/tuple types but rebuilt every mapping as a plain `dict`, and
    a HuggingFace `ModelOutput` is a dict subclass. Guarded by
    `if not torch.cuda.is_available(): return output`, so the CPU and GPU paths
    returned different types for the same model -- which is why no CPU test
    caught it. This was the true root cause of finding 14. **FIXED**.
15. **`0x03` EXECUTE_SUBGRAPH had no server handler.** The constant existed in
    an unused registry while `server.py` used a hand-written dispatch chain.
    **FIXED** in `c118c5e`; the production worker now executes and returns the
    materialized subgraph result.
16. **Worker registration requires CUDA; the handshake does not.** The real
    server boots and serves GET_CAPABILITIES/WARMUP_GPU CPU-only, but ghost
    registration fails with "No CUDA GPUs are available".
17. **CapabilityProvider ignores `CUDA_VISIBLE_DEVICES`.** It reads nvidia-smi,
    so a CPU-bound worker still advertises two A100s to clients. Matters for
    artifact provenance, which must record the device actually used.
18. **Server port and diagnostics policy.** `ports_to_try` silently falls back
    through `[data_port, control_port, 5557..5560]`, and diagnostics binds
    `0.0.0.0:9095` (host env-configurable, port hardcoded). The harness pins
    diagnostics to loopback and asserts the requested data port; the
    server-side fallback is untouched because `server.py` is frozen.
13. **Cache-query failures degrade softly** ("assuming nothing cached"). Benign
    and conservative, but it does swallow a malformed response. Not changed.
20. **The synchronous public phase signal never crossed the wire.** With no
    application-owned event loop, `djinn.signal_phase` returned `False` instead
    of using the runtime's blocking async bridge. **FIXED**: synchronous calls
    now wait for the worker reply. Calls from an already-running event loop are
    still fire-and-forget and have no completion contract.
21. **Explicit state stayed resident during `IO_WAIT`.** The phase handler only
    scheduled the legacy KV path. **FIXED** in `caa657a`: explicit state moves
    through a lossless resident/parked state machine with bounded live host-byte
    accounting and completed-placement responses.
22. **A 64 MiB non-binary state request is unconditionally rejected.** The
    production flow controller charges one credit per MiB but caps one client
    at 25 of its default 100 credits. This is a separate scalability blocker,
    preserved as a negative artifact; the parking oracle uses 16 MiB.
23. **The first >10-minute harness could not succeed by construction.** Its
    server and client deadlines were 600 seconds while the requested park was
    620 seconds. The run was stopped, preserved, and the harness now derives
    both deadlines from the requested hold plus 300 seconds of headroom.
24. **The production cache-query path logs `name 'server_state' is not defined`.**
    Subgraph materialization conservatively proceeds and all outputs are exact,
    but this unrelated soft-failure remains visible in both parking artifacts.
25. **The existing 300-second `SessionManager` could not safely reclaim parked
    state without renewal.** A timeout-only hookup would destroy a legitimate
    620-second idle handle. **FIXED for explicit persistent handles** with
    client-to-worker renewal and callback-driven store cleanup.
26. **The first lease hookup eagerly allocated about 20.14 GB of HBM.** Merely
    constructing `SessionManager` called `get_vmu()`, whose Text slab dwarfed
    the 4 MiB oracle. Preserved as a rejected artifact. **FIXED** by observing
    or attaching an existing VMU without creating one; the repeated run used
    8,520,192 CUDA-allocated bytes and asserts allocation below 1 GiB.
27. **A first renewal design reused `SIGNAL_PHASE`.** The production server
    marks every such request as a semantic scheduler signal before delegation,
    so a keepalive could silently change mixed model-session policy. Caught in
    review before commit. **FIXED** with a reserved liveness-only request on the
    existing persistent-state channel.
28. **The eager-VMU fix initially touched census-frozen `unified_vmu.py`.** The
    full regression failed nine frozen-source gates. The edit was reverted
    byte-for-byte, the accessor moved to non-frozen code, and
    `verify_frozen_sources()` again returns `()`. The failed CPU run is retained
    rather than hidden.

## Tests and artifacts

Client-boundary oracles are subprocess-isolated, block or record
`djinn.server`, pin ports in the 15000-15999 band, and use no network beyond
127.0.0.1:

- `tests/asplos_client_harness.py` — shared harness: server-import sentinel
  (blocking or recording), atomic in-band port reservation, and the loopback
  worker double with pluggable per-message handlers, `RawFrame` for
  self-framing replies, and handler tracebacks surfaced via `handler_errors`.
- `tests/test_asplos_m0_remote_init.py` (5) — connection, fail-closed, recovery,
  no local resurrection, client-safe wire modules, shim re-exports.
- `tests/test_asplos_m0_wire_execution.py` (1) — registration + execution.
- `tests/test_asplos_m0_materialization_boundary.py` (4) — boundary, fail-closed
  with the server package visible, end-to-end materialization, shim re-exports.
- `tests/test_asplos_m0_persistent_state.py` (2) — the state contract and its
  fail-closed behaviour without a worker.
- `tests/test_asplos_m0_text_identity.py` (2) — the differential-weight oracle
  and the intended-sharing case.
- `tests/test_asplos_m0_state_store.py` (12) — resident/parked transitions,
  exact values, per-session isolation, bounded backing, failed park/restore,
  transient replacement capacity, release accounting, and lock scope.
- `tests/test_asplos_m0_persistent_parking.py` (3) — completed phase placement,
  failed-placement response, and synchronous public signal traversal.
- `tests/test_asplos_m0_session_lease.py` (9) — dead-tenant-only reclamation,
  live-idle renewal, monotonic expiry, heartbeat/cleanup and session-id ABA
  races, failed-callback retry, reserved-id non-aliasing, local handle reference
  counts, and real-wire renewal with the client import boundary enforced.
- `scripts/asplos_m0_persistent_parking.py` — production worker on one A100 plus
  two independent CPU-hidden clients, timestamped residency/CUDA-allocation
  sampling, worker lease sampling, exact restore, and tenant-B work inside A's
  parked interval.
- `scripts/asplos_m0_client_death_cleanup.py` — production worker on one A100,
  two independent CPU-hidden clients, real `SIGKILL`, bounded reclamation,
  worker-reaching cross-read refusal, and exact tenant-B work before/after.

Artifacts under `artifacts/asplos/`: `m0_remote_init_20260802/`,
`m0_remote_init_failclosed_20260802/`, `m0_no_local_resurrection_20260802/`,
`m0_wire_execution_20260802/`, `m0_materialization_boundary_20260802/`,
`m0_remote_materialization_20260802/`, `m0_persistent_state_20260802/`. Each has
`pytest_after.txt` and a regression log; the two that captured false greens keep
`pytest_before.txt`.

Parking artifacts:

- `m0_persistent_parking_20260802/` — final 16 MiB short A100 pass, including
  exact 16 MiB CUDA allocated-byte drop and the full CPU regression;
- `m0_persistent_parking_620s_20260802/` — 620.000-second A100 pass;
- `m0_persistent_parking_20260802_attempt1_overload/` and
  `m0_persistent_parking_20260802_attempt2_flow_credit_64mib/` — preserved
  admission failures, including the unconditional 64 MiB flow-credit cap;
- `m0_persistent_parking_20260802_attempt3_success_pre_pin_metric/` — superseded
  pass before pinned-byte instrumentation; and
- `m0_persistent_parking_620s_20260802_attempt_harness_timeout/` — preserved
  aborted run exposing the fixed 600-second deadline error.

Lease/cleanup artifacts:

- `m0_client_death_cleanup_20260802/` — final killed-client pass, full CPU
  regression, and the preserved census-gate failure from the reverted frozen
  edit;
- `m0_client_death_cleanup_20260802_attempt1_eager_vmu_20gib/` — mechanism pass
  rejected for its 20.14 GB eager allocation;
- `m0_persistent_parking_lease_regression_20260802/` — short post-lease parking
  regression;
- `m0_persistent_parking_lease_620s_20260802/` — live-idle renewal across the
  real 300-second worker timeout; and
- `m0_persistent_parking_lease_620s_20260802_attempt_missing_lease_metric/` —
  aborted early because the first harness could not observe renewals.

- Full non-GPU regression: **449 passed, 15 skipped** (404 at original
  session start).
- Focused parking/state/lease contract: **26 passed**.
- Ruff: clean on the new harness, renewal module, state store, session manager,
  phase handler, protocol, and focused tests. The newly touched coordinator
  retains its pre-existing unused-import/local findings; the new method adds
  none.
  Repository-wide pre-existing findings in `coordinator.py`, `__init__.py`, and
  `lazy_tensor.py` remain outside this slice.
- `git diff --check` clean.
- `verify_frozen_sources()` returns `()`; no frozen source changed in this
  continuation.
- Import-linter still cannot run (`lint-imports`/`importlinter` not installed).
  The subprocess oracles are the enforcing gate; a static sweep confirms the only
  remaining frontend→server edges are the four opt-in local-executor ones.
- Environment: Python 3.10.12, torch 2.5.1+cu121. Production-worker oracles
  used GPU 0, NVIDIA A100-PCIE-40GB. Client processes reported zero visible
  CUDA devices, but this is **not** the decisive CPU-only-wheel/no-driver
  environment.

## Interface changes

- Remote connection either reaches the worker or fails closed; `get_capabilities`
  on a client coordinator now raises instead of fabricating a zero-GPU dict.
- New public `djinn.errors`: `DjinnError`, `RemoteConnectionRequiredError`
  (moved), `RemoteExecutionError`, `StateHandleClosedError`,
  `StateNotFoundError`.
- Materialization fails closed and no longer imports `djinn.server`.
- New public `djinn.persist` / `djinn.PersistentTensor` contract.
- Wire: four new message bytes 0x13-0x16. No existing byte moved.
- Synchronous `djinn.signal_phase` now waits for a worker reply. Explicit state
  uses `IO_WAIT`/`COMPUTE` as completed placement barriers; active-loop calls
  remain fire-and-forget.
- The worker store owns resident/parked state, pinned on-demand host backing,
  logical capacity accounting, and lossless failed transitions. No public PARK
  message was added.
- Open persistent handles renew a worker lease through a liveness-only internal
  request; runtime shutdown stops renewal before the coordinator/async bridge.
  Abrupt death causes bounded worker cleanup, while legitimate idle parking
  continues across the default timeout.
- Relocations with shims left behind: `djinn.wire.transport.*` (restored) and
  `djinn.frontend.graph.*` (subgraph builder/planner/cache).

## Owned resources

None at handoff. No PIDs, GPU locks, ports, caches, downloads, or offload
directories. GPU 0 was used under the prescribed locks and released; both
A100s are idle (GPU 0
`GPU-a6f9662c-db8d-8ac3-fa88-261d24609621`, GPU 1
`GPU-53734a1a-80bf-91ca-f351-3833e1fa27a8`). The shared checkout
`/home/jhong/Djinn_p2` was left byte-for-byte as found.

## Continuation: worker-side state references (commit `81cdaac`)

`PersistentTensor.as_lazy()` lets a computation consume designated state in
place. The subgraph carries a `state_inputs` reference rather than bytes, and the
worker resolves it via `PersistentStateStore.borrow_for_execution`, which applies
the same ownership and liveness rules as `read()` and restores a parked value in
place. Verified on the production worker from a CPU-only client: persisted
`[2,4,6,8]` scaled by 10 returns `[20,40,60,80]`, the state's bytes never reach
the client, zero `djinn.server` imports.

That removes the round trip the previous entry called out, so the mechanism now
exists. The comparison does not: no fair baseline has been run, so C3 and any
advantage over application-managed offload remain **unclaimed**.

Two harness defects were found and fixed while running it: the two GPU harnesses
shared server ports (and the server's port selection silently falls back), and
the real-worker harness wrote `summary.json` only on success while its test
checked a different Hugging Face cache root than the subprocess used -- together
producing a failure with empty stdout, empty stderr and no artifact.

Regression after this work: **452 passed, 15 deselected** on CPU; all 15 gpu
tests pass; `verify_frozen_sources()` reports no mismatches.

## Continuation: CPU-only client environment (commit `0348909`)

M0 requirement 1 is **closed**. The client now runs on a genuinely CPU-only
PyTorch wheel with no bundled CUDA runtime, inside a user+mount namespace where
every `/dev/nvidia*` node is masked by an empty file and `nvidia-smi` cannot
execute -- and the north-star path is unchanged, with correctness identical to the
CUDA-build client. Nothing in the client path depended on CUDA being installed,
which is the risk this run existed to find. The host is unmodified.

Limit stated in the artifact: the masked device paths still exist as (non-device)
files, so this is stronger than hiding devices and weaker than a container or
separate host.

Also this continuation: `perf` commit `2dda599` recorded the first measured
state-management comparison (in-worker parking beats application-managed offload
5.3x on resume latency and 11x on client bytes) together with **finding 20**, the
~25 MiB per-client flow-control cap that currently makes any capacity measurement
impossible, and the fact that no reclamation is observable at that size.

Regression: **452 passed, 16 deselected** on CPU; all 16 gpu tests pass.

## Continuation: capacity unblocked and measured (commits `78458cc`, `0348909`)

**M0 requirement 1 is closed** and the **capacity half of C3 has its first real
number**. At 512 MiB designated state, Djinn parking reclaims all of it during
idle (state resident 512 -> 0 MiB, worker allocation 520 -> 8 MiB) with no
measurable resume penalty against keeping it resident (3121 vs 3131 ms), while
application-managed offload reaches the same reclamation at 8650 ms per resume
and 5632 MiB across the client boundary instead of 512 MiB.

Read the latency honestly: all arms sit near 3.1 s because each round returns a
512 MiB result to the client, which dominates. Park-vs-resident is "no measurable
penalty"; park-vs-client-offload is the strong signal.

Two real bugs had to be fixed to get there, both found only by measuring:

- **finding 20 is fixed** -- one credit per MiB against a 25-credit per-client cap
  made any request over ~25 MiB structurally unadmittable while reporting
  transient overload. Also fixed: a timed-out multi-credit acquire never released
  what it had already taken, so each failed large request permanently retired
  capacity;
- **session identity had two authorities, so phase-driven parking was
  unreachable.** `djinn.persist` used the implicit process session while
  `signal_phase` required an explicit `djinn.session` and returned False without
  one, so the documented pairing did nothing. The store's own park/restore unit
  tests passed throughout because they call the store directly -- the exact gap an
  end-to-end measurement exists to catch.

Instrumentation note: `nvidia-smi` cannot observe parking at any size, because the
CUDA caching allocator retains freed blocks and the process reservation never
falls. `torch.cuda.memory_allocated` plus the store's `resident_bytes` are the
instruments that can.

Regression: **457 passed, 16 deselected** on CPU; all 16 gpu tests pass.

## Requirement 4 closed; requirement 8 opened a stop-the-line defect

Commits `c920af0` (requirement 4) and `6893c59` (requirement 8 oracle).

**Requirement 4 is green: worker-resident activation patching.** Two context
managers, `djinn.capture_activation` and `djinn.patch_activation`, hook a module by
dotted path. The activation is captured into the worker's *own* persistent-state
store and consumed there on the second pass, so it never crosses the wire in
either direction; the client holds a `PersistentTensor` handle, and ownership,
leases, parking and close follow the rules `djinn.persist` established.

Measured against the production worker on an A100, distilgpt2, block 3, position 3:

| oracle | result |
| --- | --- |
| identity substitution | max_abs_err **0.0** (run-to-run floor also 0.0) |
| capture perturbation of its own pass | **0.0** |
| cross-prompt patch vs resident fp32 reference | 0.069511 max, top-5 identical |
| unpatched control, same tolerance | 0.069511 max |
| patch effect vs unpatched | 19.81 (reference: 19.85) |
| captured activation | [1,5,768] fp16, 7680 bytes, worker-side |
| cross-session patch attempt | refused |

The identity substitution being bit-exact establishes mechanism correctness without
appealing to any tolerance. The cross-prompt patch then agrees with a plain-PyTorch
fully resident reference at the same tolerance the unpatched control agrees at, and
differs from both unpatched runs, so the patch demonstrably acted.

Correction to this document's earlier claim: requirement 4 was described as needing
"no new mechanism, mostly workload construction". That was wrong. The
model-execution path reduces every output to logits, so there was no way to read an
internal activation or to inject one. It was a mechanism gap.

Correction to the earlier next-step list: **requirement 7 was already green.** The
parked-while-another-progresses half is `scripts/asplos_m0_persistent_parking.py`,
not the interleave harness (which documents that it does not park, by design).
Re-verified this session: `b_compute_events_while_a_parked = 4/4`,
`max_parked_bytes = max_pinned_parked_bytes = 16 MiB`, device allocation fell by
16 MiB, parked interval 5.000 s, restored afterwards.

**Requirement 8 stays RED, now with a demonstrated output-correctness bug rather
than a fake-`transformers` green.** Two genuine distilgpt2 checkpoints differing in
one weight tensor, published as two revisions of one public name, both
registrations live in one worker:

| observation | value |
| --- | --- |
| client fingerprints A / B | `14d8f618` / `2d8b09a7` (distinct, correct) |
| resolved configs identical | True |
| the two references genuinely differ | 1.809 max abs |
| A vs its own reference | 0.077 -> matches |
| B vs its own reference | 1.805 -> does **not** match |
| B vs **A's** reference | 0.077 -> **matches** |
| A vs B as served | 0.0 |

The worker served revision A's weights to the tenant that asked for B. Client
identity is correct; the worker aliases.

Root cause, four lines of frozen `ModelCacheV23.register_model`: the shared Text
Segment is keyed by `model_id`, not by content. On the second registration
`load_model_to_text` reports the weights already present, the second model's own
`state_dict` is never stored, and its parameters are rebound to the first model's
`param_views`. A four-line unit reproduction confirms it with no model and no
server: two fingerprints, one `model_id`, differing weights, `same storage: True`.

The census audit anticipated this exactly -- decision point
`model_text_registration` covers this symbol and its note reads "audit
model-id/content keys, mutable buffers, and write protection". This is the first
end-to-end demonstration that it produces wrong outputs rather than only risking
them.

**The fix is identified but not applied, pending coordination.** Keying the Text
Segment by fingerprint resolves it while preserving the intended sharing --
identical content yields an identical fingerprint, which a companion test now pins
so a repair cannot overcorrect. But `model_cache_v23.py` is census-frozen *and* is
the probed subject of that decision point, so editing it changes what the audit
describes at the precise symbol the audit flagged. Both aliasing assertions are
strict xfails: they document the defect today and report as unexpected passes the
moment it is fixed.

Two further silent-degradation defects found by measuring rather than reading:

- `ModelExecutionSerializer.deserialize_execute_request` builds `extras` from an
  explicit allowlist, so a key absent from it is dropped even though the client
  serialized it. The first activation-patching run therefore reached the worker with
  no directives and ran a silently unpatched forward pass. Fixed (non-frozen).
- The client cannot validate module paths against a ghost: it is metadata only and
  has no module tree. Validation now checks what the config does prove (layer index
  in range) and leaves path existence to the worker, which refuses explicitly.

Regression: **493 passed** on CPU (36 new); GPU 3 passed + 1 strict xfail for the
aliasing, plus the pre-existing 16.

## Requirement 8: worker weight sharing is content-addressed (partly overclaimed, see below)

Commit `a61912a`, user-authorized after the stop-the-line report above. **Read this
section together with the retraction that follows it** — as written, `a61912a` closed
the pinned-revision half of requirement 8 and left the unpinned half broken.

The Text Segment key is now a digest of the `state_dict` being stored and nothing
else, so identical content shares one copy whichever fingerprint, tenant or public
name registered it.

The key deliberately excludes the fingerprint. Including it also stops the aliasing
but silently stops two identities with identical content from sharing, discarding
the deduplication the segment exists for. The first attempt did include it and the
"must not overcorrect" test caught it.

Verified against the production worker, same harness that found the defect:

| observation | before | after |
| --- | --- | --- |
| A vs its own reference | 0.077 match | 0.077 match, top-5 identical |
| B vs its own reference | 1.805 **mismatch** | **0.078 match, top-5 identical** |
| B vs A's reference | 0.077 **match** | **1.817 correctly no match** |
| A vs B as served | 0.0 | **1.8125** |
| A stable after B registers | -- | 0.0 |

Four further defects in the same function family, each hidden by the aliasing:
rebinding validated nothing (a mismatched view shape or an unbacked weight produced
a silently wrong model behind a `logger.warning`); `register_model` returned `None`
so no caller could detect failure, and a refusal reached the client as `success`
then resurfaced as "model not found in cache"; `clear()` freed nothing because it
dropped the model map while leaving every Text Segment entry resident and
reference-counted; and sharing was unobservable. All repaired, with `stats()` now
reporting entries, holders and digest mode.

Two problems found only by measuring: the first sample-mode digest used a strided
read, which samples bounded bytes but touches every cache line, costing 246 ms
against 889 ms for the full digest — contiguous chunks bring it to 6 ms. And sha256
runs at 0.36 GB/s here, so blake2b is used for a 1.5x gain at equal strength.

Strict validation immediately caught a real incompatibility in the new code:
`named_parameters()` deduplicates by object, so a tied weight (distilgpt2 ties
`lm_head.weight` to `transformer.wte.weight`) is in `state_dict()` but not in the
default listing, and **every tied model — most causal LMs — was refused**. It
surfaced as an end-to-end refusal to register distilgpt2 at all, precisely because
failures are now reported instead of swallowed. Fixed with `remove_duplicate=False`.

The aliasing coverage moved off the GPU marker: `TextSegment` works on CPU, so 14
tests covering both the defect and the sharing it must not break run in the default
suite. Regression: **524 CPU tests pass**, frozen tree reports no mismatches,
requirement 4 re-verified unchanged.

Environment note for anyone reproducing: both GPUs were held by an unrelated tenant
at ~38.5 GiB of 39.5 GiB. The VMU sizes its slab from `torch.cuda.memory_reserved`
rather than `mem_get_info`, so it does not see another process's memory and tries to
allocate far more than is free; `GENIE_VMU_OS_RESERVE_GB` bounds it. Each harness
passes under a footprint sized for it (the checkpoint oracle is Text-heavy, two
models resident; activation patching is session-arena-heavy, seven forwards), but a
single shared footprint did not fit in the sub-gigabyte headroom left, and the
headroom shrank during the session. A combined run of all four model-registration
harnesses still needs an idle GPU. See
`artifacts/asplos/m0_checkpoint_identity_20260803/README.md`.

## Red-team review: three findings against the above, all now fixed

An adversarial pass over this session's own work. The headline correction, **since
resolved** — requirement 8 was 9/10 when this was written, was fixed in `ce4967e`,
and the combined gate above now proves 10/10. The finding is kept in full because
the defect it describes was subtle and the reasoning is what a reviewer will want:

**M0 was 9/10, not 10/10.** `a61912a` closed requirement 8's *pinned-revision* case
and left the *unpinned* case with the original defect. Content-addressing the Text
Segment was necessary but not sufficient: execution addresses a model by fingerprint
alone, and `register_model` returned early on a fingerprint hit before considering
content, so a second registration of one fingerprint with different weights returned
success and left that caller executing against the first registrant's content.
Reproduced: register `1.0`, then `7.0` under one fingerprint, second tenant served
`1.0`. My test for this had called `unregister_model()` first — precisely the path
that avoids the bug — so it asserted a property the code did not have.

Fixed in `ce4967e`: the recorded digest is compared on a fingerprint hit; identical
content is idempotent, differing content is **refused** with both digests named and a
pointer to pinning a revision. One fingerprint can address one content, so refusal is
the only alternative to serving the wrong weights. The same false claim was corrected
in `RUNTIME_INTERFACE.md`, in this document, in the `AUTHORIZED_DEVIATIONS` reason,
and in `ASPLOS_NEXT_SESSION.md`.

Fixed in `055e603`:

- **Admission control was under-counting by 20x.** Four clients x 512 MiB were all
  admitted — 2 GiB in flight — while the controller reported 0 of 100 credits
  available, because the finding-20 repair clamped the *charge* to the per-client
  allowance. The real root cause of finding 20 was never the clamp: one credit is one
  MiB of payload and the pool was hard-coded to 100, a 100 MiB budget for a runtime
  whose capacity arm designates 512 MiB in one request. Now charged at true size,
  all-or-nothing (the one-at-a-time loop both leaked on timeout and could deadlock
  two large requests), with a single oversized request allowed the whole pool while
  its client is otherwise idle, a 4096 MiB configurable default, and
  `RequestTooLargeError` for a request that can never fit instead of "please retry".
- **`sample` digest mode was a forgeable substitution vector**, not merely weaker
  detection: fixed public offsets plus a registration path that accepts
  `weights_binary` meant a caller could craft a checkpoint agreeing with a victim's
  sampled chunks and be handed the victim's shared copy. Now salted per process.
  Sharing is intra-process only, so the salt costs nothing; `full` stays unsalted and
  reproducible.
- **Activation hook isolation was accidental.** `hybrid_executor` has no lock — its
  docstring's "Acquire stream lock (one execution at a time)" is false — so
  cross-tenant capture was prevented only because the hooked region happens to
  contain no `await`. Offloading the forward to a thread, which the request-path
  profile now makes attractive, would have silently made one tenant's capture read
  another's activations. A module may now carry hooks for one owner at a time.

Both remaining items from that pass have since been dealt with:

- ~~**`clear()` releases references, not slab bytes.**~~ **Fixed in `620989a`.** The
  bump allocator's `# TODO: Implement actual weight unloading` is implemented, so
  `TextSegment.unload_model` reclaims the slab region. The canary worked as designed:
  `test_clear_does_not_yet_reclaim_slab_bytes` was deliberately written to start
  failing the moment the TODO was implemented, and that commit replaced it with
  `test_clear_reclaims_slab_bytes`. This is the intended lifecycle for a test that
  pins a known limitation rather than a desired behaviour.
- **One tenant's forward blocks the whole worker event loop** — still true, and
  deliberately not fixed. It is synchronous and unawaited, so "two tenants
  interleave" is **request-granular, not concurrent compute**, and the paper must not
  imply otherwise. Note the interaction with red-team finding 5: offloading the
  forward to a thread is the obvious remedy, and doing it *without* preserving the
  `ActivationSession` one-owner-per-module invariant would silently enable
  cross-tenant activation capture. Scope this limitation honestly rather than
  building a batching scheduler for it.

Also worth noting: correcting the aliasing **costs** the memory the bug was
"saving" — two distinct checkpoints now genuinely occupy two entries. Any capacity
number measured before this fix that involved more than one checkpoint of a name is
suspect.

## Next dependency

~~**Run all ten M0 requirements in one sitting on an idle GPU.**~~ **Done** — see the
gate matrix at the top of this document. `scripts/asplos_m0_gate.py` is now the
standing way to re-decide M0 after any change; run it, do not re-assemble the claim
from separate runs. `--quick` shortens the idle intervals to verify the composition
in ~2.5 minutes without deciding requirement 6, and records that it did so.

With M0 green and M1(b) bit-exact at headline size, the remaining gap to a
submission is **evaluation breadth and prose**, not mechanism. Nothing in the M0 or
M1 evidence is blocked on code.

The ring-buffer M1 items that this section previously listed as the largest
unexamined risk have since been closed in parallel work: M1 part (b) is
streamed-equals-resident and bit-exact at headline size on Llama-2-13B (`d7d1d53`),
and the request path has been profiled (`9e11348`). Treat any earlier text in this
document calling them untouched as superseded.

Note on hardware during this session: both GPUs were held by an unrelated tenant at
~38.5 GiB of 39.5 GiB, not mine to disturb and not holding the lock, so runs used
GPU 1 under `gpu1.lock` with a bounded VMU footprint.

Also still open: the four expert code reviews requested earlier (lost to a session
limit).

The superseded framing follows.

**Fix finding 20, then measure capacity.** The baseline comparison exists now and
already shows the round-trip advantage, but the capacity half of C3 cannot be
measured at all while a single client is capped at ~25 MiB of designated state
(`credits_needed = length // 1MiB` against `_max_credits_per_client =
max_credits // 4 = 25`). Reclamation is also invisible to `nvidia-smi` at that
size because the CUDA caching allocator retains freed blocks, so the capacity
oracle needs in-worker accounting from `PersistentStateStore.stats()` as well as
larger state.

After that, the remaining M0 gap is requirement 4: a genuine tensor-level task
(activation patching across two forwards) rather than a plain forward plus
arithmetic. Then the ring-buffer M1 items, which have gone untouched all session
and carry the largest unexamined risk: a known swallowed parameter-bind error and
an unverified headline-size correctness rerun, on the contribution that holds the
paper's best numbers. Check the OPT-scale cache and free disk before scoping that
window -- the local filesystem is at 93%.

The older framing of this entry follows, for the record.

**Run the fair baselines.** The mechanism now exists end to end; what is missing
is the comparison that turns it into a claim.

The arms, all on the same machine, same model, same state sizes, under the
exclusive host lock:

1. application-managed `.cpu()` offload from the client;
2. application-directed worker-local offload using the same pinned-copy
   mechanism the store uses, so the comparison isolates policy from plumbing;
3. discard and recompute;
4. Djinn parking with `as_lazy()` consumption.

Headline metric per the plan: completed interactive steps per GPU under a
resume-latency SLO, with correctness checked at every point. Report context/state
size, active fraction, host-pool size, measured pinned-H2D ceiling, physical GPU
UUID and software versions alongside it.

Before any of that counts as a paper number, two things this session did not do:
profile the request path at all (no profiling has ever been run on it), and
establish the genuinely CPU-only-wheel/no-driver client environment -- every run
so far used a CUDA-enabled build with devices hidden, which the work-session
prompt explicitly calls the weaker smoke test.
