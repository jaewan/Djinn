# Runtime-contract integration design (28 Nov 2026)

Scope: reconcile the main tree's typed placement receipt / park ticket work
(`Djinn_asplos`, branch `session/asplos-nnsight-defeater-20260818`, dirty) with
the publication candidate's request ownership, staging, cancellation and
device-fence code. This worktree (`integration/runtime-contract-20261128`) starts
from `b9fc093` plus the verified candidate overlay (archive SHA-256 `092c468b…`)
as commit `74ff5ac`. Neither source checkout is modified. Nothing here is a
release or a performance claim.

## What each branch already has

| Concern | Main tree (`770692b` + dirty) | Candidate (`b9fc093` + overlay) |
|---|---|---|
| Typed park outcome | `KVParkResult(outcome, reason, moved_bytes, incarnation, content_version, park_id)`; outcomes `absent/moved/already_parked/refused/state_lost/indeterminate` | none: `evict_kv_to_host` returns an `int`; 0 is ambiguous |
| Session epoch | `_lease_publication_guard(session_id, expected_epoch)` reads the global lease | `SessionPublicationGuard(manager, lease, epoch)` bound to an exact `SessionLease` object; reopen creates a new object with a strictly larger epoch |
| KV incarnation | `KVSession.incarnation` uuid | `KVSession` object identity + `_publication_lease` binding |
| Content version | `content_version` | `content_version`, bumped only by `update_kv` commit |
| Committed park id | `park_id` minted at publish; `committed_park_matches` | none; `park_token` exists only while the copy is pending |
| Pending copy ownership | `_finish_on_cancel`; `prepare/commit/discard_managed_park` | per-session operation gate, `run_owned_thread`, pool `park_token`/`restore_token`, completion-unknown quarantine of all owners, retained-charge release outside locks |
| Phase handler | `djinn.phase-placement.v1` receipt; ticket-bound prefetch | owned V1 phase (`owned_phase.py`) under a request hold; legacy handler without prefetch |

The candidate's copy ownership is stronger; the main tree's outcome and ticket
model is stronger. The integration keeps the candidate's mechanics and adds the
main tree's receipt/ticket semantics on top. Main-tree files are not copied.

## Source authorities

1. **Session incarnation and epoch: `SessionManager`.** The exact incarnation is
   the `SessionLease` object; the epoch is `lease.epoch`. Both are captured once
   as a `SessionPublicationGuard` and revalidated under `manager.lock` at every
   publication. The KV manager never creates or renews a lease.
2. **KV incarnation: the `KVSession` object**, bound at creation to the lease it
   was published under (`_publication_lease`). A `uuid4` `incarnation` string is
   added only for receipts and tickets; comparisons also require object identity.
3. **Cache content version: `KVSession.content_version`**, advanced only by a
   committed `update_kv`. Park/restore change residency, never the version.
4. **Committed park identity: `park_id`**, minted by the manager inside the
   pool's `commit_managed_park` critical section (pool lock → manager publish),
   stored on both the `KVSession` and the `SwapMapping`. It is cleared by the
   restore commit, by `update_kv` superseding a parked image, and by close.
   A **park ticket** is `(session_id, kv incarnation, lease epoch, content_version,
   park_id)`. A ticket is valid only while all five match the live session *and*
   the pool mapping carries the same `park_id`.
5. **Pending copies: the pool's `park_token`/`restore_token`**, serialized by the
   per-session operation gate and joined by `run_owned_thread`. If completion is
   unknown, source, destination, host lease and tokens are quarantined, never
   released. This is unchanged.

## Public outcome (`KVPlacementResult`)

| Outcome | Meaning | Certifies |
|---|---|---|
| `absent` | no KV session and no prior authoritative KV | nothing to move; **not** capacity |
| `moved` | this call committed a park; ticket returned | bytes now on host under `park_id` |
| `already_parked` | committed park with matching pool mapping | existing ticket returned |
| `refused` | source still authoritative on device (capacity, session limit, layout, copy failed with known completion, publication conflict) | KV remains resident |
| `stale` | caller's lease/epoch or ticket no longer names the live incarnation | nothing done to the successor |
| `state_lost` | manager says parked/authoritative but backing missing or conflicting | must not be reported as success |
| `indeterminate` | device completion unknown; owners quarantined | nothing; worker unsafe |

A zero `moved_bytes` never certifies absence or capacity: only the `outcome`
does. Persistent-state outcomes remain separate (`failed_states`/`moved_states`);
a phase response reports both components and never implies atomic rollback.

The pool keeps its `int` return for compatibility but writes a reason into an
optional `refusal` dict on every zero return (`already_swapped`,
`session_limit`, `memory_limit`, `unsupported_type`, `copy_failed`).

`DJINN_KV_RETAIN_SHARED_IDLE=1` lets the background headroom pass skip a reader
whose published KV is entirely backed by an immutable allocation held by another
resident. The pass continues its victim search with the current free bytes and
next-turn reservations. It indexes backing owners once per resident snapshot,
prefers an eligible owner whose park can release bytes immediately, and, when
actual demand exceeds available headroom, may park an entirely eligible group
through its final owner. It rechecks the group and grants after each park and
credits only the release recorded for the matching park. An explicit `IO_WAIT`
still completes the host copy and issues a park receipt for that version.
The pass waits until the GPU guard is idle before draining shared owners, so a
forward's temporary workspace is not mistaken for a lasting shortfall.

## Exact-version remote reads

Workers advertising `djinn.kv-read/1` accept `ModelStepClient.read_choice` on
an existing version. A remote caller supplies the model fingerprint, expected
version, suffix IDs and allowed token IDs. The worker returns the allowed token
with the highest last-position score and breaks ties in the caller's order.

```python
token_id, metrics = await client.read_choice(fingerprint, client.version, suffix_ids, choice_ids)
version_read = metrics['kv_read']['version']
```

`read_logits` has the same version check and returns the whole vocabulary at the
last position. Both methods preserve the committed KV, write sequence and live
write grant. `retry()` resends the original bytes and checks the same version
again. An intervening append makes that retry stale. A concurrent mutation can
produce a busy refusal. `execute()` continues to require a committed step on
success. An execute caller can request a compact committed answer by supplying
`choice_ids` together with `logits_reduction='last_token'` in `options`.
The worker refuses these requests on a compatibility route, validates the
worker epoch, model/tenant owner and live KV version under the request hold,
and builds the receipt from those observations. A full read must produce an
identified, floating-point vocabulary logits tensor with one final position.

For qualified outputs, choice scores are gathered on the producing stream
before transfer to the host; the usual completion fence and host-output lease
cover the gathered tensor. Full rows remain available to other callers and for
shared openings. `logits_d2h_bytes` reports the logits transfer performed by the
qualified executor (zero on CPU or an opening-cache hit). Invalid compact-write
envelopes are rejected before client pending state is created; a worker's
definitive pre-admission refusal also leaves that attempt number available.
Transport loss retains the exact original request for replay.

Workers advertising `djinn.model-step-version-only/1` can return a committed
opening receipt without transmitting its logits:

```python
_, metrics = await client.execute(fingerprint, inputs, phase='prefill',
                                  options={'logits_reduction': 'last_token'},
                                  version_only=True)
```

The receipt is restricted to a clean initial opening. It carries the normal
committed model-step identity and participates in the same identical-request
replay protocol after a lost reply.

## Legacy entry points

* `evict_kv_to_host(session_id) -> int` becomes a wrapper over the typed park.
* The semantic idle/resume callbacks carry only a session ID. They are wired to
  wrappers that **refuse** any KV session bound to a protected V1 lease (those
  must use the owned phase with an epoch) and refuse a session whose bound lease
  is no longer the live lease. Unbound legacy sessions keep placement-only
  semantics; restore stays on demand.
* Speculative prefetch stays disabled. Re-enabling it requires the ticket path
  to pass the interleaving tests below and a bounded device qualification.

## Increments and regression tests

1. Typed park outcome + ticket mint (pool reason channel, `park_id` on mapping).
   Tests: each outcome; zero bytes never `moved`/`absent` by accident; stale
   epoch mid-copy → `stale` and the copy is discarded.
2. Ticket-checked restore. Tests: close/reopen same ID, repark, update between
   park and delayed restore, worker replacement (new manager) → stale, no action.
3. Owned phase and legacy handler use the receipt; idle/resume wrappers.
4. Cancellation/unknown-completion interleavings with the typed path (existing
   quarantine tests must keep passing).
5. Only then: fence-cost measurement (whole-manager, contended) and, separately
   enveloped, a bounded real-device qualification.

## Review corrections (28 Nov, independent review)

* Idle callback: the lease-bound refusal now runs inside the per-session gate in
  the same critical section that selects the park source (`require_unbound`).
  A successor that appears while the callback waits is refused.
* Typed precheck consults a pool snapshot: a host mapping with no manager
  authority (no session, empty session, resident session) is `state_lost /
  unexpected_host_mapping`, never `absent`. Unknown device completion is
  checked first and dominates.
* Pool lookups in the precheck, ticket check and `phase_residency` run via
  `asyncio.to_thread` inside the session gate and outside manager metadata
  locks. **Former residual, fixed in `8d9c63b`:** commits take the pool lock
  on the event loop under the manager lock, and the pool used to hold that lock
  across pinned/device allocation, copy issue and failure drains (CPU witness:
  a 300 ms foreign copy stalled a 10 ms heartbeat by ~304 ms,
  `runtime_contract_20261128/commit-lock-witness-before-fix.json`). Now
  `allocate_and_swap` and `restore_and_copy` reserve or pin under the lock,
  allocate and issue copies without it, and publish or roll back under it. An
  in-flight park is a `staging` placeholder (counted toward limits, invisible to
  readers, immune to reapers/release); a legacy restore pins its source with an
  internal token. On unknown completion the host lease (park) or pin (restore)
  is retained. Orphan reconciliation uses `release_idle_session`, which skips
  in-flight mappings. Witness after the fix: 10.6 ms, the heartbeat period
  (`commit-lock-witness-after-fix.json`). Behaviour change: a concurrent legacy
  `release_session` or second restore during a legacy restore now raises
  instead of blocking; manager callers are serialized by the session gate.
* Legacy `AgentPhaseHandler` stops before persistent copies on `stale` as well
  as `indeterminate` (it still carries no epoch guard of its own).
* Public delayed-ticket round trip: owned COMPUTE accepts the IO_WAIT
  `kv_ticket`; it is strictly decoded, must name this session/epoch, is checked
  before any persistent restore (`STALE_PARK_TICKET`) and enforced again at the
  KV restore commit. Without a ticket, COMPUTE keeps on-demand guarded restore.
* Not established: worker-crash recovery; speculative prefetch remains disabled.

## Red-team corrections (29 Nov)

* **Epoch fence after a park:** `accept_epoch` advances the epoch on the same
  lease object. An `already_parked` reply under the newer epoch now re-issues the
  ticket for that epoch with the same `park_id` (pool mapping unchanged); the
  old-epoch ticket no longer equals `sess.park_ticket` and is stale. Previously the
  client could never obtain a usable ticket for that park.
* **Lost-reply COMPUTE retry:** a ticket whose park was restored into the same
  incarnation, content version and epoch, with nothing changed since, is
  reported as `consumed`; the owned COMPUTE treats it as idempotent success
  (`kv_action=already_resident`, `kv_ticket=consumed`). Any later commit or park
  makes it `not_parked` / `park_changed`.
* **Check order:** `park_kv_to_host` checks unknown device completion before
  the guard and the unbound check, so a faulted worker always reports
  `indeterminate`.
* **Test gap closed:** `tests/test_owned_phase_ticket_e2e.py` drives owned
  IO_WAIT -> ticket -> guarded COMPUTE with the real SessionManager,
  KVSessionManager and HostSwapPool (the guarded+ticket restore re-enters the
  session-manager RLock; the earlier fixture used a non-reentrant lock).

Behaviour changes visible to existing callers (stated, not hidden):
* A concurrent legacy `restore_and_copy`, `release_session` or `clear()` during a
  legacy restore now raises instead of blocking (manager callers are serialized
  by the session gate).
* `current_swapped_mb` now includes in-flight staging reservations; it is a
  reservation figure, not completed parks (`swaps_performed` counts completions).
* Owned IO_WAIT with a full host pool now reports `PHASE_TRANSITION_PARTIAL`
  (`park_refused`) instead of success with `no_resident_kv`; the legacy handler
  returns `KV_PARK_REFUSED`. Both after persistent state was parked.
* Semantic idle eviction is a no-op for lease-bound (V1) sessions by design;
  the refusal is logged at debug level only.

Open (documented, not fixed): pool `_cleanup_stale_swaps` runs reapers under
the pool lock; `_reserved_mb()` is O(mappings) per call; each phase makes 2-3
`to_thread` hops that can queue behind persistent-store work on the default
executor; the eval() trim does not catch a submodule-only `.train()` and the
fingerprint memo goes stale if parameters are added in place (no worker path
does either today).

## Follow-up corrections and hot-path changes (29 Nov, later)

* **Fence reissue inside the guard (e7ea6a2).** An already-parked IO_WAIT re-issued
  its ticket outside the request's publication guard, so a request fenced
  after its guard could return a successor epoch's ticket. The check, the
  unbound refusal, the precheck and any reissue now run under one guard.
* **Allocator snapshot fallback (6751c99).** Device resolution moved inside the
  public-API fallback; CPU-only hosts no longer raise.
* **Transfer-helper cycles (b97d0d8).** Recursive copy closures referenced
  themselves, so a committed park kept its GPU source (and a restore its staging
  destinations) alive until cyclic GC. A40: release at the park reply went from
  GC-dependent (1 of 9 earlier pre-repair parks immediate) to 4/4.
* **Legacy Text sizing (2f4653a).** The legacy fit estimate counted tied weights
  twice (OPT-125m: 625 vs 477.8 MiB placed), streaming models that fit. Both
  estimate sites now count distinct tensors once, keyed like the Text layout.
  This changes legacy placement for tied models relative to earlier runs.
* **Pre-pinned KV host slab (c136011, 21afe8c, 1420400, d79b980).** The KV host
  pool can pin a slab once and serve each park from one region; each tensor gets
  its own storage window (managed restore requires independent storage), and a
  region is reused only after its last view is collected and events recorded on
  the pool streams complete (it leaks rather than risk reuse otherwise). No
  fitting region -> per-tensor pinned allocation. model-v1 pins min(1 GiB, pool)
  by default; DJINN_KV_HOST_PREPIN_GB / DJINN_KV_HOST_PREPIN override it; an
  explicit request that cannot be pinned stops the worker, the implicit default
  reports slab_error and continues. A40: cold park ~21 -> ~4 ms; warm parks and
  restores unchanged; region reuse verified.

Still open: Djinn per-call overhead vs a purpose-built owner; slab
fragmentation under mixed sizes is untested (first-fit regions; a fixed-block
allocator is the likely next step); park is still synchronous with the
client's IO_WAIT.

Evaluation pointers (development experiments, one A40, scripted loopback):
`OSDI_Evaluation/resubmission_continuation/pause_share_20261128/` in the main
tree, notably `pressure_20261129` (8 paused OPT agents) and `chat_20261129`
(8 multi-turn TinyLlama conversations). In both, parking at the application
boundary admits the full fleet plus a peer within a predicted, repeated band of
allocator caps where the same owner without parking cannot; Djinn matches a
purpose-built native owner's capacity and costs ~25-45% more per call.
