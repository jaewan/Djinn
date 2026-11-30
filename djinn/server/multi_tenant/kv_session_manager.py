"""
KV Cache Session Manager for stateful decode operations.

Phase 1 Enhancement:
- Session-based KV cache pinning (keeps cache on same GPU across steps)
- Automatic idle-timeout cleanup
- Async-first design with asyncio.Lock
- Integration with coordinator for GPU affinity

This reduces network traffic by 500× for autoregressive decode operations
by keeping KV cache resident on GPU rather than transferring it every step.
"""

import asyncio
import logging
import time
from contextlib import nullcontext, asynccontextmanager
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Any, List
from uuid import uuid4

import torch

logger = logging.getLogger(__name__)


def _try_swap_pool_session_ids(swap_pool) -> Optional[set[str]]:
    """Snapshot existing mappings without waiting behind a pool transfer.

    None means busy, never absent. Callers must defer pool-dependent checks.
    Manager callers retain the existing manager -> pool lock order.
    """
    if swap_pool is None:
        return set()
    if not swap_pool._lock.acquire(blocking=False):
        return None
    try:
        return set(swap_pool.swapped_sessions)
    finally:
        swap_pool._lock.release()


@dataclass
class KVSession:
    """Represents a stateful KV cache session."""
    session_id: str
    gpu_id: int
    kv_cache: Optional[Any] = None
    last_access: float = field(default_factory=time.time)
    bytes_used: int = 0
    step_count: int = 0
    is_swapped: bool = False  # Whether KV is on host (Phase 3)
    prefetch_in_progress: bool = False  # ✅ Prevent race condition: skip COMPUTE restore if prefetch already scheduled
    # Lookups include requests refused before launch. They are not evidence
    # that missing KV represents lost history. This fact is monotone within
    # one session incarnation and survives park/release of the resident copy.
    had_authoritative_kv: bool = False
    # The tokens whose keys and values are IN kv_cache, as a 1-D CPU int64
    # tensor -- the session's own record of what its cache covers.
    #
    # It exists because a continuation is only meaningful relative to a
    # history. A client that restates the whole conversation (the natural
    # thing to send, and what every OpenAI-shaped client does) is
    # indistinguishable from one sending only new tokens unless the session
    # can say what it already absorbed; without this the server appended the
    # restated prompt BEHIND the cached one and the model answered on a
    # doubled context. Cheap next to the cache it describes: 8 bytes per
    # token against ~135 KB per token of fp16 KV for an 8B model.
    #
    # ``None`` means "history unknown" -- never "empty". Reconciliation must
    # degrade rather than guess when it is None. It survives swap-out (host
    # state either way) and dies with the session.
    token_ids: Optional[Any] = field(default=None, repr=False, compare=False)
    # True when `token_ids` was RECOVERED from a client's declared full prompt
    # rather than composed from tokens this server actually fed. It is then a
    # trusted claim, not a verified fact, and it stays trusted for the rest of
    # the session because nothing can ever confirm the prefix after the fact.
    # A trusted history may be used to TRIM (helpful, and right whenever the
    # client told the truth) but never to REFUSE, since refusing on unverified
    # grounds rejects a legitimate request.
    token_ids_trusted: bool = False
    # Guarded semantic requests may not adopt an unbound/older incarnation's KV.
    # This metadata identity is not a resource borrow or an expiry deferral.
    _publication_lease: Any = field(default=None, repr=False, compare=False)

    retained_charge: Any = field(default=None, repr=False, compare=False)
    # Semantic version; residency changes do not rewrite the history.
    content_version: int = 0
    # Use the same admission lock as the exact lease's request borrows when
    # idle cleanup detaches this record. Standalone sessions need only _lock.
    _lease_lock: Any = field(default=None, repr=False, compare=False)
    # Receipt/ticket identity of this KV incarnation. Comparisons also require
    # KVSession object identity; the string exists for receipts only.
    incarnation: str = field(default_factory=lambda: uuid4().hex)
    # The exact committed park, or None while resident/pending/absent. Minted
    # inside the pool's commit critical section and cleared by restore commit,
    # superseding update and close.
    park_ticket: Optional["KVParkTicket"] = field(default=None, compare=False)
    # park_id of the most recent park restored into this incarnation; lets a
    # lost-reply COMPUTE retry with the consumed ticket be recognised.
    last_restored_park_id: Optional[str] = field(default=None, compare=False)
    # (park_id, outcome, reason) of the most recent background park; cleared
    # by a later content update or by the commit of a different park.
    background_park: Optional[tuple] = field(default=None, compare=False)

    def __post_init__(self):
        self.had_authoritative_kv = bool(self.had_authoritative_kv or self.kv_cache is not None)


#: Grace added to a lease's timeout when parking its state, so a resume that
#: arrives at the very edge of the entitlement still finds its KV.
_SWAP_TTL_SLACK_SECONDS = 60.0


def _swap_ttl_for(session_id: str) -> Optional[float]:
    """How long this session's parked KV may live, from its lease.

    The lease is what promises the session it can come back; an age limit
    shorter than that promise deletes exactly the state the promise covers.
    ``None`` means "no age limit" -- correct when there is no lease to consult,
    because the close path releases the host copy explicitly and a heuristic
    would only ever be wrong in the direction that loses data.
    """
    try:
        from djinn.server.session_manager import get_session_manager
        lease = get_session_manager().sessions.get(session_id)
    except Exception:  # pragma: no cover - defensive; no manager, no limit
        logger.debug("Could not consult the lease for %s", session_id, exc_info=True)
        return None
    timeout = getattr(lease, "timeout_secs", None)
    if timeout is None:
        return None
    try:
        timeout = float(timeout)
    except (TypeError, ValueError):
        return None
    if not (timeout > 0) or timeout != timeout or timeout == float("inf"):
        return None
    return timeout + _SWAP_TTL_SLACK_SECONDS


def _swap_deadline_probe_for(session_id: str):
    """A callable giving this session's CURRENT parked-state deadline.

    Read at reap time, not at park time, because a lease is renewable: a
    dormant client that keeps heartbeating remains entitled to its state, and
    a deadline frozen when the copy was parked would delete it out from under a
    live session. The read is deliberately lock-free. It runs under the swap
    pool's own lock, on whatever thread called `allocate_and_swap`, and taking
    another subsystem's lock from there would create a new ordering edge
    between the pool and the session manager where none exists today -- the
    only order in place is kv_manager -> pool, via `release_session`. A plain
    dict lookup is atomic enough for a hint whose sole effect is to postpone a
    reap; the worst a racing write can do is cost one extra dormancy.

    (An earlier version of this comment claimed the lock would "invert an
    existing lock order". That was an overclaim: no session_manager -> pool
    order is demonstrable. The reason to stay lock-free is to avoid creating
    one, which is sufficient on its own.)
    """
    def probe() -> Optional[float]:
        try:
            from djinn.server.session_manager import get_session_manager
            lease = get_session_manager().sessions.get(session_id)
            if lease is None:
                return None
            timeout = float(getattr(lease, "timeout_secs", 0.0) or 0.0)
            last = float(getattr(lease, "last_heartbeat", 0.0) or 0.0)
            if timeout <= 0 or last <= 0 or timeout == float("inf"):
                return None
            return last + timeout + _SWAP_TTL_SLACK_SECONDS
        except Exception:
            return None

    return probe


def kv_seq_length(kv_cache) -> Optional[int]:
    """Sequence length a materialized KV cache covers, or None if unknowable.

    Used to cross-check a session's recorded history against the cache it
    claims to describe. Returning None (rather than guessing 0) keeps the
    caller honest: an unrecognized cache shape must degrade, not reconcile
    against a fabricated length.
    """
    if kv_cache is None:
        return None
    try:
        get_len = getattr(kv_cache, "get_seq_length", None)
        if callable(get_len):
            return int(get_len())
        # Legacy format: tuple/list of per-layer (key, value); key is
        # [batch, heads, seq, head_dim].
        if isinstance(kv_cache, (tuple, list)) and kv_cache:
            layer = kv_cache[0]
            if isinstance(layer, (tuple, list)) and layer:
                key = layer[0]
                if torch.is_tensor(key) and key.dim() >= 3:
                    return int(key.shape[-2])
    except Exception:  # pragma: no cover - defensive; an odd cache is "unknown"
        logger.debug("Could not determine KV sequence length", exc_info=True)
    return None


def _validate_publication_owner(sess, publication_guard):
    owner = getattr(publication_guard, 'lease', None)
    if owner is not None and sess._publication_lease is not owner:
        from djinn.server.session_manager import SessionLeaseInvalid
        raise SessionLeaseInvalid(sess.session_id, 'kv_session_lease_mismatch')


PLACEMENT_OUTCOMES = frozenset({
    'absent', 'moved', 'already_parked', 'refused', 'stale', 'state_lost', 'indeterminate',
    'restored', 'already_resident',
    'parking',  # background park started; the ticket names the park it will commit
})


@dataclass(frozen=True)
class KVParkTicket:
    """Names one committed park of one live KV and lease incarnation.

    Valid only while every field matches the live session and the pool mapping
    carries the same park_id. A ticket is not a lease and grants no borrow.
    """
    session_id: str
    incarnation: str
    lease_epoch: Optional[int]
    content_version: int
    park_id: str

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class KVPlacementResult:
    """Typed KV placement outcome. moved_bytes alone never certifies anything."""
    outcome: str
    reason: Optional[str] = None
    moved_bytes: int = 0
    ticket: Optional[KVParkTicket] = None
    incarnation: Optional[str] = None
    content_version: Optional[int] = None

    def __post_init__(self):
        if self.outcome not in PLACEMENT_OUTCOMES:
            raise ValueError(f'unknown KV placement outcome {self.outcome!r}')
        if (self.moved_bytes > 0) != (self.outcome in ('moved', 'restored')):
            raise ValueError('moved_bytes must be positive exactly for a completed move')

    def as_dict(self):
        return {'outcome': self.outcome, 'reason': self.reason,
                'moved_bytes': self.moved_bytes,
                'park_id': self.ticket.park_id if self.ticket else None,
                'ticket': self.ticket.as_dict() if self.ticket else None,
                'incarnation': self.incarnation, 'content_version': self.content_version}


class StatePublicationConflictForPark(RuntimeError):
    """The park source changed while its copy was staged; KV stays resident."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def ticket_from_wire(value) -> KVParkTicket:
    """Strictly decode a client-returned ticket; raises ValueError."""
    fields = ('session_id', 'incarnation', 'lease_epoch', 'content_version', 'park_id')
    if type(value) is not dict or set(value) != set(fields):
        raise ValueError('kv_ticket must have exactly the ticket fields')
    if not all(isinstance(value[k], str) and value[k] for k in ('session_id', 'incarnation', 'park_id')):
        raise ValueError('invalid kv_ticket identity fields')
    if type(value['content_version']) is not int or not (
            value['lease_epoch'] is None or type(value['lease_epoch']) is int):
        raise ValueError('invalid kv_ticket version fields')
    return KVParkTicket(**{k: value[k] for k in fields})


class StaleKVParkTicket(RuntimeError):
    """A delayed caller's ticket no longer names the live committed park."""

    def __init__(self, session_id, reason):
        self.session_id, self.reason = session_id, reason
        super().__init__(f'session {session_id}: stale KV park ticket ({reason})')


def _note_admission(controller, method, *args, **kwargs):
    """Best-effort admission-ledger update (controller doubles may lack it)."""
    function = getattr(controller, method, None)
    if callable(function):
        try:
            try:
                function(*args, **kwargs)
            except TypeError:
                if not kwargs:
                    raise
                function(*args)               # a double without the keyword
        except Exception:
            logger.debug("admission ledger %s failed", method, exc_info=True)


def _lease_epoch(sess):
    return getattr(sess._publication_lease, 'epoch', None)


async def _pool_mapping_state(session_id):
    """Pool snapshot taken off the event loop and outside manager metadata locks.

    Callers hold the per-session operation gate, which serializes every manager
    transition of this session's mapping; managed mappings are immune to the
    pool's own reaper, so the snapshot stays valid until the gate is released.
    """
    from djinn.server.host_swap_pool_v2 import peek_swap_pool
    pool = peek_swap_pool()
    if pool is None or not hasattr(pool, 'mapping_state'):
        return None
    return await asyncio.to_thread(pool.mapping_state, session_id)


def _ticket_mismatch(sess, ticket, pool_state) -> Optional[str]:
    """None when ticket names sess's live committed park; else the reason.

    'consumed' means the park this ticket names was already restored into the
    same KV incarnation and content version under the same epoch, and nothing
    has changed since: a lost-reply retry of the same COMPUTE, not a successor.
    """
    if sess is None:
        return 'session_absent'
    if sess.incarnation != ticket.incarnation:
        return 'kv_incarnation_changed'
    if sess.park_ticket is None:
        background = sess.background_park
        if (background is not None and background[0] == ticket.park_id
                and background[1] == 'refused' and not sess.is_swapped
                and sess.kv_cache is not None
                and sess.content_version == ticket.content_version
                and _lease_epoch(sess) == ticket.lease_epoch):
            # The background park this ticket names was refused (the KV never
            # left the device) and nothing has changed since. Only 'refused'
            # certifies that: indeterminate, state_lost or a failure must
            # surface as errors, never as a resident success.
            return 'consumed'
        if (not sess.is_swapped and sess.kv_cache is not None
                and sess.content_version == ticket.content_version
                and _lease_epoch(sess) == ticket.lease_epoch
                and sess.last_restored_park_id == ticket.park_id):
            return 'consumed'
        return 'not_parked'
    if sess.park_ticket != ticket:
        return 'park_changed'
    if _lease_epoch(sess) != ticket.lease_epoch:
        return 'lease_epoch_changed'
    lease = sess._publication_lease
    if lease is not None:
        from djinn.server.session_manager import get_session_manager
        manager = get_session_manager()
        with manager.lock:
            if manager.sessions.get(sess.session_id) is not lease or not lease.is_alive:
                return 'lease_incarnation_changed'
    if (pool_state is None or pool_state['pending'] or not pool_state['managed']
            or pool_state['park_id'] != ticket.park_id):
        return 'pool_mapping_changed'
    return None


class KVSessionManager:
    """
    Manages stateful KV cache sessions for autoregressive decoding.

    Key features:
    - Session → GPU affinity (session pinned to one GPU)
    - KV cache resident on GPU (no transfers between steps)
    - Automatic cleanup of idle sessions (>60s)
    - Async-first design (all operations are async)
    - Thread-safe via asyncio.Lock
    """
    
    def __init__(self, idle_timeout_seconds: float = 60.0, cleanup_interval_seconds: float = 10.0):
        """
        Initialize KV session manager.
        
        Args:
            idle_timeout_seconds: Sessions idle > this are evicted (default: 60s)
            cleanup_interval_seconds: How often to run cleanup task (default: 10s)
        """
        self._sessions: Dict[str, KVSession] = {}
        self._lock = asyncio.Lock()
        self._operation_gates = {}
        self._background_parks = set()
        self.idle_timeout_seconds = idle_timeout_seconds
        self.cleanup_interval_seconds = cleanup_interval_seconds
        self.stats = {
            "sessions_created": 0,
            "sessions_closed": 0,
            "kv_bytes_pinned": 0,
            "max_concurrent_sessions": 0,
            "cleanup_evictions": 0,
        }
        self._cleanup_task: Optional[asyncio.Task] = None
        logger.info(
            "KVSessionManager initialized (idle_timeout=%.0fs, cleanup_interval=%.0fs)",
            idle_timeout_seconds,
            cleanup_interval_seconds,
        )

    @asynccontextmanager
    async def _session_operation(self, session_id):
        """Serialize one session's transfer/commit, never all sessions' GPU waits."""
        async with self._lock:
            gate = self._operation_gates.setdefault(session_id, [asyncio.Lock(), 0])
            gate[1] += 1
        acquired = False
        try:
            await gate[0].acquire()
            acquired = True
            yield
        finally:
            if acquired:
                gate[0].release()
            # The registry lives on one event loop. No await is needed to drop
            # a waiter reference, including a task cancelled during acquisition.
            gate[1] -= 1
            if gate[1] == 0 and self._operation_gates.get(session_id) is gate:
                del self._operation_gates[session_id]

    def _publication_identity(self, sess, publication_guard):
        from djinn.server.state_publication import StateIdentity
        return StateIdentity(self, sess.session_id, sess, sess.content_version,
                             getattr(publication_guard, 'lease', None),
                             getattr(getattr(publication_guard, 'lease', None), 'epoch', None))

    async def capture_publication_identity(self, session_id, *, publication_guard=None):
        """Capture after restore and before binding/forward, without renewing it."""
        async with self._lock:
            with publication_guard() if publication_guard is not None else nullcontext():
                sess = self._sessions.get(session_id)
                if sess is None:
                    raise ValueError(f'Session {session_id} not found')
                _validate_publication_owner(sess, publication_guard)
                return self._publication_identity(sess, publication_guard)

    async def get_or_create(self, session_id: str, gpu_id: int,
                            initial_kv: Optional[Any] = None, *, publication_guard=None) -> KVSession:
        async with self._session_operation(session_id):
            async with self._lock:
                with publication_guard() if publication_guard is not None else nullcontext():
                    sess = self._sessions.get(session_id)
                    if sess is not None:
                        _validate_publication_owner(sess, publication_guard)
                        sess.last_access = time.time()
                        sess.step_count += 1
                        return sess
            kv_gpu, cancellation = None, None
            if initial_kv is not None:
                from djinn.server.gpu_serialization import gpu_execution_guard
                from djinn.server.owned_thread import run_owned_thread
                device = torch.device('cpu' if gpu_id < 0 else f'cuda:{gpu_id}')
                def move_and_fence():
                    try:
                        moved = self._move_structure_to_device(initial_kv, device)
                        return moved
                    finally:
                        if device.type == 'cuda' and torch.cuda.is_available():
                            try:
                                torch.cuda.synchronize(device)
                            except BaseException as error:
                                from djinn.server.completion_safe_launch import mark_gpu_completion_unknown
                                mark_gpu_completion_unknown(error, owners=(self,))
                async with gpu_execution_guard(phase='kv_create'):
                    kv_gpu, cancellation = await run_owned_thread(move_and_fence)
            if publication_guard is not None and cancellation is not None:
                raise cancellation
            bytes_used = self._estimate_size_bytes(kv_gpu) if kv_gpu is not None else 0
            async with self._lock:
                with publication_guard() if publication_guard is not None else nullcontext():
                    sess = KVSession(session_id=session_id, gpu_id=gpu_id, kv_cache=kv_gpu,
                                     bytes_used=bytes_used, step_count=1,
                                     _publication_lease=getattr(publication_guard, 'lease', None),
                                     _lease_lock=getattr(getattr(publication_guard, 'manager', None), 'lock', None))
                    self._sessions[session_id] = sess
                    self.stats['sessions_created'] += 1
                    self.stats['kv_bytes_pinned'] += bytes_used
                    self.stats['max_concurrent_sessions'] = max(
                        self.stats['max_concurrent_sessions'], len(self._sessions))
            if cancellation is not None:
                raise cancellation
            return sess

    async def update_kv(
        self, session_id: str, kv_cache: Any, *, publication_guard=None,
        absorbed_token_ids: Any = None, history_trusted: bool = False,
        retention_policy=None, tenant_id="default", expected_identity=None,
        completed_state=None, model_step=None,
    ) -> KVSession:
        """Stage outside metadata locks, then commit one exact cache version.

        An issued completion receipt is validated, never downgraded to a copy
        after failure. Legacy callers without a producer token capture at entry;
        production execution passes its pre-forward identity even on fallback.
        """
        from djinn.server.gpu_serialization import gpu_execution_guard
        from djinn.server.owned_thread import run_owned_thread
        from djinn.server.host_swap_pool_v2 import peek_swap_pool
        from djinn.server.state_publication import StatePublicationConflict
        from djinn.server.completion_safe_launch import await_uninterruptibly
        from djinn.server.kv_retention_charge import KVRetentionCharge

        async with self._session_operation(session_id):
            async with self._lock:
                with publication_guard() if publication_guard is not None else nullcontext():
                    sess = self._sessions.get(session_id)
                    if sess is None:
                        raise StatePublicationConflict('KV session closed before publication')
                    _validate_publication_owner(sess, publication_guard)
                    identity = self._publication_identity(sess, publication_guard)
                    if expected_identity is not None:
                        expected_identity.validate(self, session_id, sess, sess.content_version,
                                                   identity.lease, identity.epoch)
            device = torch.device('cpu' if sess.gpu_id < 0 else f'cuda:{sess.gpu_id}')
            history = absorbed_token_ids
            cancellation = None
            if completed_state is not None:
                # Cheap identity precheck before charging retention (no event
                # query or signature walk); the full receipt validation runs
                # once, under the metadata lock at commit (below).
                if getattr(completed_state, 'payload', None) is not kv_cache:
                    raise StatePublicationConflict('completion receipt does not cover this payload')
                if torch.is_tensor(history) and history.device.type != 'cpu':
                    raise StatePublicationConflict('completed-state history must be CPU-owned')
                kv_gpu = kv_cache
            else:
                def move_and_fence():
                    try:
                        moved = self._move_structure_to_device(kv_cache, device)
                        tokens = history.detach().to('cpu').reshape(-1) if torch.is_tensor(history) else None
                        return moved, tokens
                    finally:
                        if device.type == 'cuda' and torch.cuda.is_available():
                            try:
                                torch.cuda.synchronize(device)
                            except BaseException as error:
                                from djinn.server.completion_safe_launch import mark_gpu_completion_unknown
                                mark_gpu_completion_unknown(error, owners=(self,))
                async with gpu_execution_guard(phase='kv_update'):
                    (kv_gpu, history), cancellation = await run_owned_thread(move_and_fence)
            if publication_guard is not None and cancellation is not None:
                raise cancellation
            # No device conversion or last-owner destruction under the metadata
            # or session-manager lock. Retain the old generation until retired.
            history = history.detach().reshape(-1) if torch.is_tensor(history) else None
            new_bytes = self._estimate_size_bytes(kv_gpu)
            charge = None
            committed = False
            try:
                if retention_policy is not None:
                    charge = await KVRetentionCharge.acquire(kv_gpu, retention_policy, tenant_id)
                async with self._lock:
                    with publication_guard() if publication_guard is not None else nullcontext():
                        if self._sessions.get(session_id) is not sess:
                            raise StatePublicationConflict('KV incarnation replaced while staging')
                        identity.validate(self, session_id, sess, sess.content_version,
                                          getattr(publication_guard, 'lease', None),
                                          getattr(getattr(publication_guard, 'lease', None), 'epoch', None))
                        if completed_state is not None:
                            completed_state.validate(identity, kv_cache, device)
                        if model_step is not None:
                            model_step.validate_publication(sess.content_version)
                        old_kv, old_charge = sess.kv_cache, sess.retained_charge
                        old_history = sess.token_ids
                        was_swapped = sess.is_swapped
                        old_bytes = 0 if was_swapped else sess.bytes_used
                        sess.kv_cache = kv_gpu
                        sess.token_ids = history
                        sess.token_ids_trusted = bool(history is not None and
                                                     (history_trusted or sess.token_ids_trusted))
                        sess.had_authoritative_kv = bool(sess.had_authoritative_kv or kv_gpu is not None)
                        sess.is_swapped = False
                        sess.park_ticket = None
                        sess.last_restored_park_id = None
                        sess.background_park = None
                        sess.bytes_used = new_bytes
                        sess.last_access = time.time()
                        sess.step_count += 1
                        sess.content_version += 1
                        if model_step is not None:
                            model_step.committed_publication(sess.content_version)
                        sess.retained_charge = charge
                        self.stats['kv_bytes_pinned'] += new_bytes - old_bytes
                        committed = True
                if was_swapped:
                    swap_pool = peek_swap_pool()
                    if swap_pool is not None:
                        swap_pool.release_session(session_id)
                if old_charge is not None:
                    await await_uninterruptibly(old_charge.release())
                del old_kv, old_history
                if cancellation is not None:
                    raise cancellation
                return sess
            finally:
                if charge is not None and not committed:
                    await await_uninterruptibly(charge.release())

    async def close_session(self, session_id: str) -> int:
        """Remove exact metadata, then retire its owners without the registry lock."""
        result = await self._close_session(session_id)
        return result if result is not None else 0

    async def _close_session(self, session_id: str, *, idle_candidate=None,
                             inconsistent_candidate=None) -> Optional[int]:
        from djinn.server.host_swap_pool_v2 import peek_swap_pool
        from djinn.server.completion_safe_launch import await_uninterruptibly
        async with self._session_operation(session_id):
            async with self._lock:
                sess = self._sessions.get(session_id)
                if sess is None:
                    return None
                if idle_candidate is None and inconsistent_candidate is None:
                    del self._sessions[session_id]
                elif idle_candidate is not None:
                    if sess is not idle_candidate:
                        return None
                    # Admission may have borrowed the session after the idle
                    # scan. Recheck and detach in the same critical section.
                    # Retire tensors and async quota outside the lease lock.
                    with sess._lease_lock if sess._lease_lock is not None else nullcontext():
                        # V1 session close/expiry owns its retained KV even
                        # between requests. A request borrow alone only protects
                        # in-flight work; the shorter KV timer is not authority
                        # to discard a live, expired-but-draining or quarantined
                        # incarnation. Exact close still uses the normal branch.
                        if (getattr(sess._publication_lease, "protected_v1", False)
                                or sess.is_swapped or time.time() - sess.last_access <= self.idle_timeout_seconds
                                or getattr(sess._publication_lease, "resource_borrows", 0)):
                            return None
                        del self._sessions[session_id]
                else:
                    if sess is not inconsistent_candidate:
                        return None
                    swap_pool = peek_swap_pool()
                    swap_pool_ids = _try_swap_pool_session_ids(swap_pool)
                    if swap_pool_ids is None:
                        return None
                    if not (sess.is_swapped and
                            (session_id not in swap_pool_ids or sess.kv_cache is not None)):
                        return None
                    with sess._lease_lock if sess._lease_lock is not None else nullcontext():
                        # Preserve the state-loss evidence and its owner. A
                        # later request must fail or restore, never create an
                        # apparently fresh KV session under the same lease.
                        if getattr(sess._publication_lease, "protected_v1", False):
                            return None
                        del self._sessions[session_id]
                old_kv, old_history, charge = sess.kv_cache, sess.token_ids, sess.retained_charge
                resident_bytes = sess.bytes_used if old_kv is not None else 0
                self.stats['sessions_closed'] += 1
                self.stats['kv_bytes_pinned'] = max(0, self.stats['kv_bytes_pinned'] - resident_bytes)
                sess.kv_cache = None
                sess.token_ids = None
                sess.is_swapped = False
                sess.park_ticket = None
                sess.retained_charge = None
                from djinn.server.gpu_reservation import get_gpu_reservation_controller
                _note_admission(get_gpu_reservation_controller(), 'session_closed', session_id)
            swap_pool = peek_swap_pool()
            host_bytes = swap_pool.release_session(session_id) if swap_pool is not None else 0
            if charge is not None:
                await await_uninterruptibly(charge.release())
            del old_kv, old_history
            return resident_bytes + host_bytes

    async def start_cleanup(self) -> None:
        """Start periodic cleanup task for idle sessions."""
        if self._cleanup_task is not None:
            return  # Already running
        
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info("KV session cleanup task started")
    
    async def stop_cleanup(self) -> None:
        """Stop cleanup task."""
        if self._cleanup_task is not None:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None
            logger.info("KV session cleanup task stopped")
    
    async def _cleanup_loop(self) -> None:
        """Periodic cleanup of idle sessions."""
        try:
            while True:
                await asyncio.sleep(self.cleanup_interval_seconds)
                await self._cleanup_idle_sessions()
        except asyncio.CancelledError:
            logger.info("Cleanup loop cancelled")
            raise
    
    async def _cleanup_idle_sessions(self) -> None:
        """Evict ABANDONED sessions idle > idle_timeout_seconds.

        A parked session is not abandoned. Declaring IO_WAIT is a statement that
        the session will be back, and parking its KV to host is the mechanism
        that makes the wait cheap; eviction does not refresh last_access, so a
        session that declared dormancy kept counting toward this timeout and was
        destroyed by the very sweep meant to reclaim sessions nobody is coming
        back for. With a 60 s timeout and a 60 s think time, roughly half of all
        dormant sessions were reaped mid-dormancy and returned to find
        no_kv_state -- the state this feature exists to preserve, deleted by its
        own housekeeping.

        The lifetime of a PARKED session is governed by its lease, which COMPUTE
        renews, and by the host pool's capacity policy. Neither is this timer,
        whose job is to notice a session that stopped talking without saying so.
        """
        now = time.time()
        to_close = []
        
        async with self._lock:
            for session_id, sess in self._sessions.items():
                if sess.is_swapped or getattr(sess._publication_lease, "protected_v1", False):
                    # Only a prefilter; the authoritative protected/borrowed
                    # recheck remains inside _close_session under the lease lock.
                    continue
                idle_time = now - sess.last_access
                if idle_time > self.idle_timeout_seconds:
                    to_close.append((sess, idle_time))
        
        for sess, idle_time in to_close:
            session_id = sess.session_id
            if await self._close_session(session_id, idle_candidate=sess) is None:
                continue
            self.stats["cleanup_evictions"] += 1
            logger.info(
                "Idle session evicted: session_id=%s, idle_time=%.1fs",
                session_id, idle_time
            )
    
    async def get_session_kv(self, session_id: str) -> Optional[torch.Tensor]:
        """
        Get KV cache for a session without updating access time.
        
        Useful for read-only queries about session state.
        """
        async with self._lock:
            sess = self._sessions.get(session_id)
            return sess.kv_cache if sess else None
    
    async def check_prefetch_in_progress(self, session_id: str) -> bool:
        """
        Thread-safe check if prefetch is in progress for a session.
        
        HARDENED: Uses proper async lock instead of direct dict access.
        
        Args:
            session_id: Session to check
            
        Returns:
            True if prefetch is in progress, False otherwise
        """
        async with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return False
            return sess.prefetch_in_progress
    
    async def set_prefetch_in_progress(self, session_id: str, value: bool) -> bool:
        """
        Thread-safe setter for prefetch_in_progress flag.
        
        HARDENED: Uses proper async lock instead of direct dict access.
        
        Args:
            session_id: Session to update
            value: New value for prefetch_in_progress
            
        Returns:
            True if session exists and was updated, False otherwise
        """
        async with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return False
            sess.prefetch_in_progress = value
            return True
    
    def get_stats(self) -> Dict:
        """Get session manager statistics."""
        return {
            **self.stats,
            "active_sessions": len(self._sessions),
            "kv_bytes_pinned_mb": self.stats["kv_bytes_pinned"] / (1024 * 1024),
        }
    
    async def audit_resources(self) -> Dict:
        """
        HARDENED: Audit resources to detect leaks between sessions and swap pool.
        
        Checks for:
        - Orphaned swaps (in swap pool but session doesn't exist)
        - Swapped sessions without swap pool entry
        - Sessions marked swapped but with kv_cache still set
        
        Returns:
            Audit report with any detected issues; busy pool entries are unknown.
        """
        from djinn.server.host_swap_pool_v2 import peek_swap_pool
        
        issues = []
        
        async with self._lock:
            session_ids = set(self._sessions.keys())
            swapped_session_ids = {sid for sid, sess in self._sessions.items() if sess.is_swapped}
            sessions_with_kv = {sid for sid, sess in self._sessions.items() if sess.kv_cache is not None}
            
            swap_pool = peek_swap_pool()
            swap_pool_ids = _try_swap_pool_session_ids(swap_pool)
            if swap_pool_ids is None:
                return {
                    "timestamp": time.time(),
                    "total_sessions": len(session_ids),
                    "total_swapped": len(swapped_session_ids),
                    "swap_pool_entries": None,
                    "issues": [{"type": "swap_pool_busy"}],
                    "healthy": False,
                }
            
            # Check 1: Orphaned swaps (in pool but no session)
            orphaned_swaps = swap_pool_ids - session_ids
            if orphaned_swaps:
                issues.append({
                    "type": "orphaned_swaps",
                    "count": len(orphaned_swaps),
                    "session_ids": list(orphaned_swaps)[:5],  # First 5
                })
                logger.warning(f"Resource audit: {len(orphaned_swaps)} orphaned swaps in pool")
            
            # Check 2: Session marked swapped but not in pool
            missing_swaps = swapped_session_ids - swap_pool_ids
            if missing_swaps:
                issues.append({
                    "type": "missing_swaps",
                    "count": len(missing_swaps),
                    "session_ids": list(missing_swaps)[:5],
                })
                logger.warning(f"Resource audit: {len(missing_swaps)} sessions marked swapped but not in pool")
            
            # Check 3: Session swapped but still has kv_cache (should be None)
            bad_state_sessions = swapped_session_ids & sessions_with_kv
            if bad_state_sessions:
                issues.append({
                    "type": "swapped_with_kv_cache",
                    "count": len(bad_state_sessions),
                    "session_ids": list(bad_state_sessions)[:5],
                })
                logger.warning(f"Resource audit: {len(bad_state_sessions)} swapped sessions still have kv_cache")
        
        return {
            "timestamp": time.time(),
            "total_sessions": len(session_ids),
            "total_swapped": len(swapped_session_ids),
            "swap_pool_entries": len(swap_pool_ids),
            "issues": issues,
            "healthy": len(issues) == 0,
        }
    
    async def cleanup_orphaned_resources(self) -> int:
        """
        HARDENED: Clean up orphaned resources detected by audit.
        
        Returns:
            Number of resources cleaned up
        """
        from djinn.server.host_swap_pool_v2 import peek_swap_pool
        
        cleaned = 0
        async with self._lock:
            session_ids = set(self._sessions.keys())
            swap_pool = peek_swap_pool()
            swap_pool_ids = _try_swap_pool_session_ids(swap_pool)
            if swap_pool_ids is None:
                return 0
            orphaned = swap_pool_ids - session_ids
            inconsistent = {
                sid: sess for sid, sess in self._sessions.items()
                if (sess.is_swapped and sid not in swap_pool_ids)
                or (sess.is_swapped and sess.kv_cache is not None)
            }

        # Use public accounting paths. Directly deleting a pool mapping leaks
        # its reserved-byte/session counters; clearing ``is_swapped`` after a
        # missing mapping silently blesses lost KV as an empty cache.
        for sid in orphaned:
            # Do not release a mapping that was adopted after the snapshot.
            async with self._session_operation(sid):
                async with self._lock:
                    if sid in self._sessions:
                        continue
                    current_ids = _try_swap_pool_session_ids(swap_pool)
                    if current_ids is None or sid not in current_ids:
                        continue
                if swap_pool.release_idle_session(sid):
                    cleaned += 1
                    logger.info("Cleaned orphaned swap: %s", sid[:12])
        for sid, candidate in inconsistent.items():
            closed = await self._close_session(sid, inconsistent_candidate=candidate)
            if closed is not None:
                cleaned += 1
                logger.error(
                    "Closed inconsistent KV session instead of continuing with lost state: %s",
                    sid[:12],
                )
        return cleaned

    def _move_structure_to_device(self, data: Any, device: torch.device) -> Any:
        """
        Recursively move tensors to the specified device.
        
        CRITICAL FIX for DynamicCache: Must deep-clone the cache object to capture
        tensor state BEFORE HuggingFace's internal loop modifies/clears it.
        
        Without this deep-copy, the DynamicCache object becomes a zombie with empty
        key_cache/value_cache lists after model.generate() completes.
        """
        if isinstance(data, torch.Tensor):
            # Avoid redundant copies when tensor already resides on target device.
            # .to(... ) creates a new tensor even if device matches, which adds
            # milliseconds of overhead per KV block and dominates wake latency.
            if data.device == device:
                return data
            return data.to(device, non_blocking=True)
        if isinstance(data, (list, tuple)):
            converted = [self._move_structure_to_device(elem, device) for elem in data]
            return type(data)(converted)
        if isinstance(data, dict):
            return {k: self._move_structure_to_device(v, device) for k, v in data.items()}
        
        # ✅ CRITICAL: Handle HuggingFace DynamicCache (or any Cache subclass).
        # Convert to the legacy tuple-of-(key, value)-per-layer form and move that
        # to the target device. transformers-5.x aware: to_legacy_cache/key_cache
        # were removed, so _dynamic_cache_to_legacy reads cache.layers[i].keys/.values.
        try:
            from djinn.server.host_swap_pool_v2 import (
                _is_hf_cache, _dynamic_cache_to_legacy, _legacy_to_dynamic_cache,
            )
            if _is_hf_cache(data):
                logger.debug(f"Deep-moving DynamicCache to {device} (capturing tensor state)")
                legacy_cache = _dynamic_cache_to_legacy(data)
                moved_legacy = self._move_structure_to_device(legacy_cache, device)
                # Preserve the Cache type so the next model.forward() receives a
                # DynamicCache (transformers 5.x rejects a raw legacy tuple as
                # past_key_values). Reconstruction references the moved tensors.
                return _legacy_to_dynamic_cache(moved_legacy)
        except Exception as e:
            logger.warning(f"Exception handling DynamicCache: {e}")
            # A failed move/reconstruction cannot certify that the original
            # cache is resident on the requested device. Preserve prior manager
            # authority by refusing publication rather than returning it as-is.
            raise

        return data

    def _estimate_size_bytes(self, data: Any) -> int:
        """Recursively estimate tensor memory usage in bytes.

        A kv_append prefix view holds its whole buffer (reserved append
        capacity included), so count the backing storage, not just its tokens.
        """
        if isinstance(data, torch.Tensor):
            from djinn.server.kv_append import is_prefix_view
            if is_prefix_view(data):
                return data.untyped_storage().nbytes()
            return data.element_size() * data.numel()
        if isinstance(data, (list, tuple)):
            return sum(self._estimate_size_bytes(elem) for elem in data)
        if isinstance(data, dict):
            return sum(self._estimate_size_bytes(v) for v in data.values())
        
        # Handle HuggingFace DynamicCache (transformers-5.x aware: to_legacy_cache
        # was removed, tensors live in cache.layers[i].keys/.values).
        try:
            from djinn.server.host_swap_pool_v2 import _is_hf_cache, _dynamic_cache_to_legacy
            if _is_hf_cache(data):
                return self._estimate_size_bytes(_dynamic_cache_to_legacy(data))
        except Exception:
            pass
        
        # Fallback: try to collect from object attributes
        total_bytes = 0
        for attr_name in dir(data):
            if attr_name.startswith('_'):
                continue
            try:
                attr = getattr(data, attr_name)
                if torch.is_tensor(attr):
                    total_bytes += self._estimate_size_bytes(attr)
                elif isinstance(attr, (list, tuple, dict)):
                    total_bytes += self._estimate_size_bytes(attr)
            except:
                pass
        
        return total_bytes
    
    async def evict_kv_to_host(self, session_id: str) -> int:
        """Compatibility byte count. Zero is ambiguous; use park_kv_to_host."""
        result = await self.park_kv_to_host(session_id)
        if result.outcome == 'indeterminate':
            from djinn.server.completion_safe_launch import GpuCompletionUnknown
            raise GpuCompletionUnknown(result.reason or 'KV park completion unknown')
        return result.moved_bytes

    async def idle_park_callback(self, session_id: str) -> KVPlacementResult:
        """Semantic idle callback: session ID only, emitted earlier on another thread.

        It carries no lease, epoch or ticket, so it must not act on a session
        bound to a lease (a V1 incarnation, possibly a successor of the one that
        went idle). The binding check runs inside the per-session gate in the
        same critical section that selects the park source, so a successor that
        appears while the callback waits is refused, not parked.
        """
        result = await self.park_kv_to_host(session_id, require_unbound=True)
        logger.debug('idle park %s: %s', session_id[:12], result.outcome)
        return result

    async def resume_restore_callback(self, session_id: str) -> None:
        """Semantic resume callback: deliberately inert.

        Without an exact ticket captured at park time, a delayed resume can
        target a successor. The request path restores on demand under its own
        publication guard, so nothing is lost by declining here.
        """
        logger.debug('resume callback for %s left to on-demand restore', session_id[:12])
        return None

    def _park_precheck(self, sess, pool_state) -> Optional[KVPlacementResult]:
        """Classify a session that needs no copy. Caller holds self._lock and gate."""
        if sess is None:
            if pool_state is not None:
                return KVPlacementResult('state_lost', 'unexpected_host_mapping')
            return KVPlacementResult('absent')
        info = dict(incarnation=sess.incarnation, content_version=sess.content_version)
        if sess.is_swapped:
            if sess.kv_cache is not None:
                return KVPlacementResult('state_lost', 'conflicting_kv_authority', **info)
            ticket = sess.park_ticket
            if (ticket is not None and pool_state is not None and not pool_state['pending']
                    and pool_state['managed'] and pool_state['park_id'] == ticket.park_id):
                epoch = _lease_epoch(sess)
                if ticket.lease_epoch != epoch:
                    # The lease was fenced to a newer epoch (same lease object)
                    # after this park. A guarded caller holds its publication
                    # guard across this reissue, so the epoch cannot change
                    # between its authority check and this mutation. The
                    # park_id and pool mapping are unchanged.
                    ticket = sess.park_ticket = KVParkTicket(
                        ticket.session_id, ticket.incarnation, epoch,
                        ticket.content_version, ticket.park_id)
                return KVPlacementResult('already_parked', ticket=ticket, **info)
            return KVPlacementResult('state_lost', 'missing_committed_mapping', **info)
        if pool_state is not None:
            # The manager says resident or empty; a host mapping is a second authority.
            return KVPlacementResult('state_lost', 'unexpected_host_mapping', **info)
        if sess.kv_cache is None:
            if sess.had_authoritative_kv:
                return KVPlacementResult('state_lost', 'missing_authoritative_kv', **info)
            return KVPlacementResult('absent', **info)
        return None

    async def park_kv_to_host(self, session_id: str, *, publication_guard=None,
                              require_unbound: bool = False) -> KVPlacementResult:
        """Park one session's KV and report a typed outcome with an exact ticket.

        With a publication guard, the park is bound to that exact lease and
        epoch at entry and again inside the commit critical section; a guard
        that lost authority yields ``stale`` and the staged copy is discarded.
        Cancellation after the copy is joined still commits or rolls back, then
        re-raises. Unknown device completion yields ``indeterminate`` with all
        owners quarantined by the fence path.
        """
        async with self._session_operation(session_id):
            return await self._park_under_gate(session_id, publication_guard=publication_guard,
                                               require_unbound=require_unbound)

    async def _park_under_gate(self, session_id: str, *, publication_guard=None,
                               require_unbound: bool = False,
                               park_id: Optional[str] = None) -> KVPlacementResult:
        """park_kv_to_host's body; the caller holds this session's operation gate.

        ``park_id`` pre-assigns the committed park identity (background parks
        hand their ticket to the client before the copy starts).
        """
        from djinn.server.host_swap_pool_v2 import get_swap_pool
        from djinn.server.gpu_serialization import gpu_execution_guard
        from djinn.server.transfer_chunks import run_with_guard_yields
        from djinn.server.session_manager import SessionLeaseInvalid
        from djinn.server.completion_safe_launch import (
            GpuCompletionUnknown, assert_gpu_completion_known, await_uninterruptibly,
        )
        pool_state = await _pool_mapping_state(session_id)
        async with self._lock:
            sess = self._sessions.get(session_id)
            try:
                # Unknown device completion dominates every other answer,
                # including stale/refused: quarantined owners may look
                # inconsistent, and nothing may be decided about them.
                assert_gpu_completion_known()
            except GpuCompletionUnknown as error:
                return KVPlacementResult(
                    'indeterminate', f'worker_completion_unknown: {error}',
                    incarnation=sess.incarnation if sess else None,
                    content_version=sess.content_version if sess else None)
            try:
                with publication_guard() if publication_guard is not None else nullcontext():
                    sess = self._sessions.get(session_id)
                    if sess is not None and publication_guard is not None:
                        _validate_publication_owner(sess, publication_guard)
                    if (sess is not None and sess._publication_lease is not None
                            and (require_unbound or publication_guard is None)):
                        # A lease-bound session is parked only under a guard
                        # bound to its lease and epoch: without one, the
                        # owner check above and the commit-time lease/epoch
                        # check are skipped, so a fenced or expired lease
                        # could still have its state moved.
                        return KVPlacementResult('refused', 'requires_epoch_bound_phase',
                                                 incarnation=sess.incarnation,
                                                 content_version=sess.content_version)
                    # A no-copy path can still publish a replacement ticket.
                    # Keep that check and mutation inside the same guard as
                    # the authority check; the source snapshot is likewise
                    # selected while the captured lease/epoch is stable.
                    early = self._park_precheck(sess, pool_state)
                    if early is not None:
                        return early
                    source, revision = sess.kv_cache, sess.content_version
            except SessionLeaseInvalid as error:
                return KVPlacementResult('stale', error.reason)
        info = dict(incarnation=sess.incarnation, content_version=revision)
        pool = get_swap_pool()
        swap_ttl = _swap_ttl_for(session_id)
        deadline_probe = _swap_deadline_probe_for(session_id)
        park_token = object()
        refusal = {}
        def swap_and_fence(chunk_hook=None):
            def fence():
                if sess.gpu_id >= 0:
                    try:
                        torch.cuda.synchronize(sess.gpu_id)
                    except BaseException as error:
                        from djinn.server.completion_safe_launch import mark_gpu_completion_unknown
                        mark_gpu_completion_unknown(error, owners=(self, sess, pool, source))
            # A device-wide join establishes that the prior owner finished
            # producing source KV before the pool's dedicated D2H stream
            # reads it. record_stream protects lifetime, not producer order.
            # A known CUDA placement must not skip this merely because
            # runtime device discovery later starts returning false.
            fence()
            try:
                return pool.allocate_and_swap(session_id, source, sess.gpu_id,
                    ttl_seconds=swap_ttl, deadline_probe=deadline_probe,
                    managed=True, park_token=park_token, refusal=refusal,
                    **({'chunk_hook': chunk_hook} if chunk_hook is not None else {}))
            finally:
                fence()
        ticket, conflict = None, None
        try:
            async with gpu_execution_guard(phase='kv_evict'):
                # Chunked (DJINN_KV_TRANSFER_CHUNK_BYTES > 0): queued non-transfer
                # work runs between chunks; otherwise one owned thread, as before.
                actual_bytes, cancellation = await run_with_guard_yields(swap_and_fence, kind='park')
                if actual_bytes > 0:
                    committed = False
                    async def commit_park():
                        nonlocal committed, ticket
                        async with self._lock:
                            with publication_guard() if publication_guard is not None else nullcontext():
                                if (self._sessions.get(session_id) is not sess
                                        or sess.content_version != revision
                                        or sess.kv_cache is not source or sess.is_swapped):
                                    raise StatePublicationConflictForPark('kv_source_changed')
                                if publication_guard is not None:
                                    _validate_publication_owner(sess, publication_guard)
                                minted = KVParkTicket(session_id, sess.incarnation, _lease_epoch(sess),
                                                      revision, park_id or uuid4().hex)
                                def publish():
                                    old = (sess.is_swapped, sess.kv_cache, sess.park_ticket,
                                           self.stats['kv_bytes_pinned'], sess.background_park)
                                    try:
                                        sess.is_swapped = True
                                        self.stats['kv_bytes_pinned'] -= actual_bytes
                                        sess.kv_cache = None
                                        sess.park_ticket = minted
                                        if (sess.background_park is not None
                                                and sess.background_park[0] != minted.park_id):
                                            # A newer park supersedes an older background record.
                                            sess.background_park = None
                                    except BaseException:
                                        (sess.is_swapped, sess.kv_cache, sess.park_ticket,
                                         self.stats['kv_bytes_pinned'], sess.background_park) = old
                                        raise
                                pool.commit_managed_park(session_id, actual_bytes, park_token,
                                                         publish, park_id=minted.park_id)
                                ticket, committed = minted, True
                                from djinn.server.gpu_reservation import get_gpu_reservation_controller
                                _note_admission(get_gpu_reservation_controller(), 'session_released', session_id)
                    try:
                        # Once a copy has completed, publication or rollback
                        # remains mandatory even under repeated cancellation.
                        await await_uninterruptibly(commit_park())
                    except (SessionLeaseInvalid, StatePublicationConflictForPark) as error:
                        conflict = error
                    finally:
                        if not committed:
                            pool.discard_managed_park(session_id, park_token)
        except GpuCompletionUnknown as error:
            return KVPlacementResult('indeterminate', f'completion_unknown: {error}', **info)
        if cancellation is not None:
            raise cancellation
        if ticket is not None:
            return KVPlacementResult('moved', moved_bytes=actual_bytes, ticket=ticket, **info)
        if isinstance(conflict, SessionLeaseInvalid):
            return KVPlacementResult('stale', conflict.reason, **info)
        if conflict is not None:
            return KVPlacementResult('refused', conflict.reason, **info)
        reason = refusal.get('reason', 'unreported_zero_copy')
        if reason == 'already_swapped':
            # The manager says resident; a host mapping is a second authority.
            return KVPlacementResult('state_lost', 'unexpected_host_mapping', **info)
        return KVPlacementResult('refused', reason, **info)

    async def begin_background_park(self, session_id: str, *, publication_guard):
        """Start a park whose copy overlaps the caller's idle time.

        Returns ``(result, task)``. A task takes this session's operation gate
        before anything else and holds it until the park commits or rolls back,
        so every later operation on the session (COMPUTE, a model step, close)
        waits for it. Under the gate it mints the ticket the committed park will
        carry (same incarnation, epoch, content version; pre-assigned park_id)
        and the result is ``parking`` with that ticket. A session that is not an
        unparked resident KV is handled exactly like park_kv_to_host and its
        final result is returned with ``task=None``.

        ``publication_guard`` must be lease-bound (it outlives the request): a
        fence, reopen or close before commit makes the park ``stale`` and the
        staged copy is discarded, leaving the KV resident and authoritative.
        """
        from djinn.server.session_manager import SessionLeaseInvalid
        from djinn.server.completion_safe_launch import (
            GpuCompletionUnknown, assert_gpu_completion_known,
        )
        ready = asyncio.get_running_loop().create_future()

        async def run():
            try:
                async with self._session_operation(session_id):
                    ticket, sess = None, None
                    async with self._lock:
                        sess = self._sessions.get(session_id)
                        try:
                            # A faulted worker never hands out a 'parking' ticket:
                            # fall through to the synchronous body, which reports
                            # 'indeterminate' exactly as park_kv_to_host does.
                            assert_gpu_completion_known()
                            with publication_guard():
                                if (sess is not None and sess.kv_cache is not None
                                        and not sess.is_swapped and sess.park_ticket is None):
                                    _validate_publication_owner(sess, publication_guard)
                                    ticket = KVParkTicket(session_id, sess.incarnation,
                                                          _lease_epoch(sess), sess.content_version,
                                                          uuid4().hex)
                        except (SessionLeaseInvalid, GpuCompletionUnknown):
                            ticket = None
                    if ticket is None:
                        result = await self._park_under_gate(session_id,
                                                             publication_guard=publication_guard)
                        ready.set_result((result, False))
                        return result
                    ready.set_result((KVPlacementResult(
                        'parking', ticket=ticket, incarnation=ticket.incarnation,
                        content_version=ticket.content_version), True))
                    try:
                        result = await self._park_under_gate(
                            session_id, publication_guard=publication_guard,
                            park_id=ticket.park_id)
                    except asyncio.CancelledError:
                        sess.background_park = (ticket.park_id, 'cancelled', 'worker_shutdown')
                        raise
                    except Exception as error:
                        # The client already holds the ticket: record what
                        # happened so its COMPUTE gets an explicit answer.
                        try:
                            assert_gpu_completion_known()
                            outcome = 'failed'
                        except GpuCompletionUnknown:
                            outcome = 'indeterminate'
                        sess.background_park = (ticket.park_id, outcome, repr(error)[:300])
                        raise
                    sess.background_park = (ticket.park_id, result.outcome, result.reason)
                    return result
            except BaseException as error:
                if not ready.done():
                    if isinstance(error, asyncio.CancelledError):
                        ready.cancel()
                    else:
                        ready.set_exception(error)
                raise

        task = asyncio.create_task(run())
        self._background_parks.add(task)

        def finished(done):
            self._background_parks.discard(done)
            if not done.cancelled() and done.exception() is not None:
                logger.error("Background KV park for %s failed: %r", session_id, done.exception())

        task.add_done_callback(finished)
        result, background = await asyncio.shield(ready)
        return result, (task if background else None)

    def background_park_outcome(self, session_id: str, park_id: str) -> Optional[tuple]:
        sess = self._sessions.get(session_id)
        record = getattr(sess, 'background_park', None)
        return record if record is not None and record[0] == park_id else None

    def session_residency(self, session_id: str) -> str:
        """Where this session's KV is: 'resident', 'swapped', or 'absent'.

        restore_kv_from_host returns 0 for two opposite reasons -- the session is
        still resident and needs no restore, or there is no session state at all.
        Callers that report what happened cannot tell those apart from the return
        value, and they are opposite answers to "did this turn reuse its state".
        """
        sess = self._sessions.get(session_id)
        if sess is None:
            return "absent"
        return "swapped" if getattr(sess, "is_swapped", False) else "resident"

    async def phase_residency(self, session_id: str) -> str:
        """Placement postcondition without moving state or constructing a pool.

        Unlike the legacy diagnostic, an empty, never-published session has no
        state to move. Previously authoritative state without backing is missing,
        not an idempotently completed transition. Manager -> pool lock order is
        the same order used for metadata/placement publication.
        """
        from djinn.server.host_swap_pool_v2 import peek_swap_pool
        async with self._session_operation(session_id):
            async with self._lock:
                sess = self._sessions.get(session_id)
                if sess is None or not sess.is_swapped:
                    # The pool mapping only matters for a swapped session.
                    return self._residency_locked(session_id, False)
            pool = peek_swap_pool()
            if pool is not None and hasattr(pool, 'mapping_state'):
                # Never wait for the pool lock on the event loop (it is held
                # for the duration of other sessions' copies).
                state = await asyncio.to_thread(pool.mapping_state, session_id)
                mapped = state is not None and not state['pending']
            else:
                mapped = pool is not None and pool.is_swapped(session_id)
            async with self._lock:
                return self._residency_locked(session_id, mapped)

    def _residency_locked(self, session_id, mapped):
        sess = self._sessions.get(session_id)
        if sess is None:
            return 'absent'
        if sess.is_swapped:
            if sess.kv_cache is not None:
                return 'unknown'
            return 'swapped' if mapped else 'missing'
        if sess.kv_cache is not None:
            return 'resident'
        return 'missing' if sess.had_authoritative_kv else 'absent'

    async def check_park_ticket(self, session_id: str, ticket: KVParkTicket) -> Optional[str]:
        """None if ticket names the live committed park; otherwise the stale reason."""
        async with self._session_operation(session_id):
            pool_state = await _pool_mapping_state(session_id)
            async with self._lock:
                return _ticket_mismatch(self._sessions.get(session_id), ticket, pool_state)

    async def restore_kv_from_host(self, session_id: str, *, publication_guard=None,
                                   expected_ticket: Optional[KVParkTicket] = None) -> int:
        """Restore KV with one authoritative image throughout cancellation.

        The pool keeps its host mapping until the copy's completion fence and
        manager publication succeed. Unguarded legacy callers retain their
        commit-then-cancel behavior; guarded callers refuse cancelled publication.
        Closing this session waits on its operation gate. Other sessions never
        wait for this transfer while holding the global metadata lock.

        A delayed caller (prefetch, idle/resume callback) must present the
        ticket of the exact committed park it observed. Any mismatch -- close
        and reopen of the same ID, repark, superseding update, lease rollover,
        a different manager/pool -- raises StaleKVParkTicket before any copy.
        """
        from djinn.server.host_swap_pool_v2 import get_swap_pool, _legacy_to_dynamic_cache
        from djinn.server.gpu_reservation import get_gpu_reservation_controller
        from djinn.server.gpu_serialization import gpu_execution_guard
        from djinn.server.transfer_chunks import run_with_guard_yields

        async with self._session_operation(session_id):
            pool_state = (await _pool_mapping_state(session_id)
                          if expected_ticket is not None else None)
            async with self._lock:
                with publication_guard() if publication_guard is not None else nullcontext():
                    sess = self._sessions.get(session_id)
                    if sess is not None:
                        _validate_publication_owner(sess, publication_guard)
                    if expected_ticket is not None:
                        mismatch = _ticket_mismatch(sess, expected_ticket, pool_state)
                        if mismatch is not None:
                            raise StaleKVParkTicket(session_id, mismatch)
                    if sess is None or not sess.is_swapped:
                        return 0
                    if sess.kv_cache is not None:
                        raise RuntimeError(
                            f"session {session_id} has conflicting resident and swapped KV"
                        )
                    unguarded_lease = (publication_guard is None
                                       and sess._publication_lease is not None)
                    identity = self._publication_identity(sess, publication_guard)
            pool = get_swap_pool()
            async with gpu_execution_guard(phase="kv_restore"):
                restore_bytes = pool.get_swapped_size_bytes(session_id)
                if restore_bytes <= 0:
                    raise RuntimeError(
                        f"session {session_id} is marked swapped but has no host mapping"
                    )
                if unguarded_lease:
                    # Same rule as parking: without a guard bound to the lease
                    # and epoch, the commit could publish into a fenced or
                    # expired lease. Refused before any admission or copy.
                    from djinn.server.session_manager import SessionLeaseInvalid
                    raise SessionLeaseInvalid(session_id, 'kv_requires_publication_guard')
                controller = get_gpu_reservation_controller()
                device_bytes, context = (pool.restore_device_bytes(session_id)
                                         if hasattr(pool, 'restore_device_bytes') else (restore_bytes, 0))
                # Include the observed/predicted headroom for known sessions.
                # This is a preflight estimate, not a guarantee that arbitrary
                # future work will fit. A refusal leaves the session parked.
                turn = getattr(controller, 'turn_workspace', None)
                turn_cost = getattr(controller, 'turn_reservation', None)
                # A restore is admitted only with its next turn guaranteed
                # (otherwise the restored session could not take that turn).
                with controller.reservation(
                    phase="restore", required_bytes=0,
                    persistent_bytes=max(restore_bytes, device_bytes), device=sess.gpu_id,
                    session_id=session_id,
                    **({'next_turn': turn_cost(session_id, context), 'require_next': True}
                       if callable(turn_cost) else
                       {'own_turn_workspace': turn(session_id, context)}),
                ) if callable(turn) else controller.reservation(
                    phase="restore", required_bytes=restore_bytes, device=sess.gpu_id,
                ):
                    restore_token = pool.begin_managed_restore(session_id)
                    committed = False
                    def restore_and_fence(chunk_hook=None):
                        events = []
                        restored = None
                        try:
                            restored = pool.restore_and_copy(
                                session_id, sess.gpu_id, events, retain_mapping=True,
                                restore_token=restore_token,
                                **({'chunk_hook': chunk_hook} if chunk_hook is not None else {}),
                            )
                            return restored
                        finally:
                            try:
                                if events:
                                    for event in events:
                                        event.synchronize()
                                elif sess.gpu_id >= 0:
                                    torch.cuda.synchronize(sess.gpu_id)
                            except BaseException as error:
                                from djinn.server.completion_safe_launch import mark_gpu_completion_unknown
                                # Explicitly retain the completed-or-partial
                                # destination as well as the host mapping.
                                # Do not rely on exception traceback frames to
                                # keep its GPU allocations alive indefinitely.
                                mark_gpu_completion_unknown(
                                    error, owners=(self, sess, pool, events, restored, restore_token))

                    try:
                        restored, cancellation = await run_with_guard_yields(restore_and_fence, kind='restore')
                        if restored is None:
                            raise RuntimeError(
                                f"KV restore failed for swapped session {session_id}: "
                                "host mapping was retained but no GPU cache was produced"
                            )
                        if isinstance(restored, (tuple, list)):
                            restored = _legacy_to_dynamic_cache(restored)
                            if not hasattr(restored, "get_seq_length"):
                                raise RuntimeError("KV reconstruction did not return a DynamicCache")
                        pool.validate_managed_restore(session_id, restore_token, restored)
                        size_bytes = self._estimate_size_bytes(restored)
                        if publication_guard is not None and cancellation is not None:
                            raise cancellation
                        async with self._lock:
                            with publication_guard() if publication_guard is not None else nullcontext():
                                identity.validate(self, session_id, self._sessions.get(session_id),
                                                  sess.content_version,
                                                  getattr(publication_guard, 'lease', None),
                                                  getattr(getattr(publication_guard, 'lease', None), 'epoch', None))
                                if expected_ticket is not None and sess.park_ticket != expected_ticket:
                                    raise StaleKVParkTicket(session_id, 'park_changed')
                                old_kv = sess.kv_cache
                                def publish():
                                    old = (sess.kv_cache, sess.had_authoritative_kv, sess.is_swapped,
                                           sess.bytes_used, self.stats['kv_bytes_pinned'], sess.park_ticket,
                                           sess.last_restored_park_id)
                                    try:
                                        sess.kv_cache = restored
                                        sess.had_authoritative_kv = True
                                        sess.is_swapped = False
                                        sess.bytes_used = size_bytes
                                        self.stats['kv_bytes_pinned'] += size_bytes
                                        sess.last_restored_park_id = (sess.park_ticket.park_id
                                                                      if sess.park_ticket else None)
                                        sess.park_ticket = None
                                    except BaseException:
                                        (sess.kv_cache, sess.had_authoritative_kv, sess.is_swapped,
                                         sess.bytes_used, self.stats['kv_bytes_pinned'],
                                         sess.park_ticket, sess.last_restored_park_id) = old
                                        raise
                                mapping = pool.finish_managed_restore(session_id, restore_token, publish)
                                committed = True
                        _note_admission(controller, 'note_session_resident', session_id, context,
                                        device=sess.gpu_id)
                        # Drop the last host owner outside metadata/lease locks.
                        mapping.cpu_data = None
                        del mapping, old_kv
                        if cancellation is not None:
                            raise cancellation
                        return size_bytes
                    finally:
                        if not committed:
                            from djinn.server.completion_safe_launch import quarantine_if_completion_unknown
                            if not quarantine_if_completion_unknown((pool, restore_token)):
                                pool.abort_managed_restore(session_id, restore_token)

    def _copy_to_host(self, kv_gpu: Any, host_view: torch.Tensor, size_bytes: int) -> int:
        """
        Copy KV cache from GPU to host pinned memory (ZERO-COPY via tensor bytes).
        
        ✅ ZERO-COPY DESIGN: No serialization overhead - direct tensor memcpy via flattened bytes.
        This aligns with Djinn's disaggregation philosophy and achieves ~24GB/s with pinned memory.
        
        Args:
            kv_gpu: KV cache structure on GPU (tuple of tensors, DynamicCache, etc.)
            host_view: Tensor view into host swap pool (pre-allocated pinned CPU memory)
            size_bytes: Expected size of flattened KV in bytes
            
        Returns:
            Actual number of bytes swapped (for restore tracking)
        """
        try:
            # ✅ STEP 1: Flatten nested KV structure to a single contiguous tensor
            # This handles DynamicCache, tuples, lists, etc. without serialization
            kv_flat_gpu = self._flatten_structure_to_tensor(kv_gpu)
            
            # ✅ STEP 2: Calculate actual size
            actual_bytes = kv_flat_gpu.element_size() * kv_flat_gpu.numel()
            if actual_bytes > size_bytes:
                raise RuntimeError(
                    f"Flattened KV cache exceeds allocated space: {actual_bytes} > {size_bytes}"
                )
            
            # ✅ STEP 3: Zero-copy memcpy from GPU to pinned host memory
            # Ensure both are flat uint8 tensors for byte-level copy
            kv_flat_bytes = kv_flat_gpu.view(-1).view(torch.uint8)  # Flatten to 1D uint8
            host_view_bytes = host_view.view(-1).view(torch.uint8)[:actual_bytes]  # Flatten to 1D uint8
            
            # Non-blocking async DMA transfer (leverages PCIe DMA engine)
            host_view_bytes.copy_(kv_flat_bytes, non_blocking=True)
            
            # Sync to ensure transfer completes before returning
            if torch.cuda.is_available():
                torch.cuda.current_stream().synchronize()
            
            logger.debug(f"✅ Swapped KV to host: {actual_bytes / (1024**2):.1f}MB (zero-copy)")
            
            return actual_bytes  # Return actual bytes for tracking
            
        except Exception as e:
            logger.error(f"❌ KV swap to host failed: {e}")
            raise
    
    def _copy_from_host(self, host_view: torch.Tensor, kv_gpu: Any, size_bytes: int) -> None:
        """
        Restore KV cache from host pinned memory back to GPU (ZERO-COPY via tensor bytes).
        
        ✅ ZERO-COPY DESIGN: Direct tensor memcpy without deserialization overhead.
        Restores the exact flattened byte structure that was swapped.
        
        Args:
            host_view: Tensor view into host swap pool (source)
            kv_gpu: Original KV structure (for device inference, not reconstruction)
            size_bytes: Size of flattened KV data in bytes
        
        Returns:
            Restored KV cache on GPU (as flattened tensor - caller must reconstruct structure)
        """
        try:
            # ✅ STEP 1: Get target device from original KV structure
            target_device = self._get_device_from_structure(kv_gpu)
            
            # ✅ STEP 2: Zero-copy memcpy from pinned host memory to GPU
            # Flatten host memory to 1D uint8 bytes
            host_bytes = host_view.view(-1).view(torch.uint8)[:size_bytes]
            
            # Create GPU tensor and copy bytes (also 1D uint8)
            gpu_bytes = torch.empty(size_bytes, dtype=torch.uint8, device=target_device)
            gpu_bytes.copy_(host_bytes, non_blocking=True)
            
            # Sync to ensure transfer completes
            torch.cuda.current_stream().synchronize()
            
            logger.debug(f"✅ Restored KV from host: {size_bytes / (1024**2):.1f}MB (zero-copy)")
            
            # Return as bytes - caller will use original KV structure metadata to reconstruct
            return gpu_bytes
            
        except Exception as e:
            logger.error(f"❌ KV restore from host failed: {e}")
            raise
    
    def _get_structure_metadata(self, data: Any) -> Dict[str, Any]:
        """Extract structure metadata for proper deserialization after flatten."""
        if isinstance(data, torch.Tensor):
            return {
                'type': 'tensor',
                'shape': tuple(data.shape),
                'dtype': str(data.dtype),
                'device': str(data.device),
            }
        if isinstance(data, (list, tuple)):
            return {
                'type': 'sequence',
                'is_tuple': isinstance(data, tuple),
                'length': len(data),
                'elements': [self._get_structure_metadata(elem) for elem in data],
            }
        if isinstance(data, dict):
            return {
                'type': 'dict',
                'keys': list(data.keys()),
                'values': {k: self._get_structure_metadata(v) for k, v in data.items()},
            }
        # Handle HuggingFace DynamicCache
        if hasattr(data, 'to_legacy_cache'):
            try:
                legacy = data.to_legacy_cache()
                return {
                    'type': 'dynamic_cache',
                    'structure': self._get_structure_metadata(legacy),
                }
            except:
                pass
        return {'type': 'unknown'}
    
    def _flatten_structure_to_tensor(self, data: Any) -> torch.Tensor:
        """
        Flatten nested KV cache structure to a single contiguous tensor on GPU.
        
        Supports:
        - torch.Tensor
        - list/tuple of tensors
        - dict of tensors
        - HuggingFace DynamicCache (has get_seq_length() and past_key_values property)
        
        Returns a uint8 tensor containing all the data bytes.
        """
        tensors = []
        total_bytes = 0
        
        def collect_tensors(obj):
            nonlocal total_bytes
            if isinstance(obj, torch.Tensor):
                # Calculate size in bytes
                num_bytes = obj.numel() * obj.element_size()
                total_bytes += num_bytes
                # Store as contiguous float tensor (will convert to bytes later)
                tensors.append(obj.detach().contiguous())
            elif isinstance(obj, (list, tuple)):
                for elem in obj:
                    collect_tensors(elem)
            elif isinstance(obj, dict):
                for v in obj.values():
                    collect_tensors(v)
            elif hasattr(obj, 'to_legacy_cache'):
                # HuggingFace DynamicCache - convert to legacy tuple format
                try:
                    legacy_cache = obj.to_legacy_cache()
                    collect_tensors(legacy_cache)
                except Exception as e:
                    logger.warning(f"Failed to convert DynamicCache to legacy: {e}")
            else:
                # Try to extract as attributes
                for attr_name in dir(obj):
                    if attr_name.startswith('_'):
                        continue
                    try:
                        attr = getattr(obj, attr_name)
                        if torch.is_tensor(attr):
                            collect_tensors(attr)
                        elif isinstance(attr, (list, tuple, dict)):
                            collect_tensors(attr)
                    except:
                        pass
        
        collect_tensors(data)
        
        if not tensors:
            raise RuntimeError(f"No tensors found in KV structure (type={type(data).__name__})")
        
        # Concatenate all tensors on GPU, then convert to bytes
        if len(tensors) == 1:
            flattened_gpu = tensors[0].view(torch.uint8)
        else:
            # Convert each tensor to bytes, concatenate, then view as uint8
            byte_tensors = [t.view(torch.uint8) for t in tensors]
            flattened_gpu = torch.cat(byte_tensors)
        
        return flattened_gpu
    
    def _get_device_from_structure(self, data: Any) -> torch.device:
        """Extract device from KV structure."""
        if isinstance(data, torch.Tensor):
            return data.device
        if isinstance(data, (list, tuple)):
            for elem in data:
                dev = self._get_device_from_structure(elem)
                if dev is not None:
                    return dev
        if isinstance(data, dict):
            for v in data.values():
                dev = self._get_device_from_structure(v)
                if dev is not None:
                    return dev
        return torch.device('cuda:0')
    
    def _deserialize_kv_from_flat(
        self, 
        flat_tensor: torch.Tensor, 
        target_structure: Any, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> Any:
        """
        ✅ ZERO-COPY RECONSTRUCT: Deserialize flattened KV cache back to original structure.
        
        Takes the flattened uint8 tensor from host swap and reconstructs the nested
        KV structure (DynamicCache, tuple of tensors, etc.) using metadata.
        
        Args:
            flat_tensor: Flattened uint8 tensor from host memory
            target_structure: Template for device/dtype info (not modified)
            metadata: Structure metadata captured during flatten
            
        Returns:
            Reconstructed KV cache in original format on same device as flat_tensor
        """
        if metadata is None:
            # Fallback: if structure is single tensor, just return reshaped
            if isinstance(target_structure, torch.Tensor):
                return flat_tensor.view(target_structure.shape)
            # Otherwise return flat
            return flat_tensor
        
        offset = 0
        
        def reconstruct_recursive(meta):
            """Recursively reconstruct structure from metadata and flat bytes."""
            nonlocal offset
            
            if meta['type'] == 'tensor':
                # Extract shape and dtype from metadata
                shape = tuple(meta['shape'])
                dtype_str = meta['dtype']
                
                # Parse dtype
                if 'torch.float32' in dtype_str:
                    dtype = torch.float32
                    element_size = 4
                elif 'torch.float16' in dtype_str:
                    dtype = torch.float16
                    element_size = 2
                elif 'torch.int64' in dtype_str:
                    dtype = torch.int64
                    element_size = 8
                else:
                    dtype = torch.float32
                    element_size = 4
                
                # Calculate tensor size in bytes
                num_elements = 1
                for dim in shape:
                    num_elements *= dim
                tensor_size_bytes = num_elements * element_size
                
                # Extract bytes from flat tensor
                tensor_bytes = flat_tensor[offset:offset + tensor_size_bytes]
                offset += tensor_size_bytes
                
                # Reconstruct: view as dtype and reshape
                reconstructed = tensor_bytes.view(dtype).reshape(shape)
                return reconstructed
            
            elif meta['type'] == 'sequence':
                # Reconstruct list/tuple
                reconstructed = []
                for elem_meta in meta['elements']:
                    reconstructed.append(reconstruct_recursive(elem_meta))
                # Return as tuple if original was tuple
                return tuple(reconstructed) if meta.get('is_tuple', False) else reconstructed
            
            elif meta['type'] == 'dict':
                # Reconstruct dict
                reconstructed = {}
                for key, value_meta in meta['values'].items():
                    reconstructed[key] = reconstruct_recursive(value_meta)
                return reconstructed
            
            else:
                logger.warning(f"Unknown metadata type: {meta['type']}")
                return flat_tensor
        
        try:
            return reconstruct_recursive(metadata)
        except Exception as e:
            logger.error(f"❌ Deserialization with metadata failed: {e}")
            logger.warning(f"Returning flattened tensor as fallback")
            return flat_tensor
    
    def is_swapped(self, session_id: str) -> bool:
        """
        Check if a session's KV cache is currently on host.
        
        Verifies consistency with both KVSession.is_swapped and HostSwapPool state.
        
        Args:
            session_id: Session to check
            
        Returns:
            True if swapped, False otherwise
        """
        # Import here to avoid circular dependency
        from djinn.server.host_swap_pool_v2 import peek_swap_pool
        
        # Check local state
        if session_id not in self._sessions:
            return False
        
        sess = self._sessions[session_id]
        
        # Verify consistency with host swap pool
        try:
            swap_pool = peek_swap_pool()
            pool_has_mapping = swap_pool is not None and swap_pool.is_swapped(session_id)
            
            # They should match
            if sess.is_swapped != pool_has_mapping:
                logger.warning(
                    f"Swap state mismatch for {session_id}: "
                    f"KVSession.is_swapped={sess.is_swapped}, "
                    f"pool.is_swapped={pool_has_mapping}. "
                    f"Assuming pool state is authoritative."
                )
                return pool_has_mapping
            
            return sess.is_swapped
        except Exception as e:
            logger.debug(f"Could not verify swap pool state: {e}")
            return sess.is_swapped
    
    def get_eviction_candidates(self, memory_pressure_bytes: int = 0) -> List[str]:
        """
        Get sessions to evict based on SRG lifetime analysis and priority.
        
        Returns sessions sorted by eviction priority (lowest priority first).
        Candidates are sessions that are NOT already swapped and HAVE KV cache.
        
        Args:
            memory_pressure_bytes: Bytes needed (for future heuristics)
        
        Returns:
            List of session IDs sorted by eviction priority
        """
        candidates = []
        
        try:
            with self._lock:
                for session_id, sess in self._sessions.items():
                    if sess.is_swapped or sess.kv_cache is None:
                        continue  # Skip already swapped or empty sessions
                    
                    # Use eviction priority from semantic memory manager
                    # Lower priority value = evict first
                    priority_value = sess.eviction_priority.value if hasattr(sess, 'eviction_priority') and sess.eviction_priority else 5
                    candidates.append((session_id, priority_value))
            
            # Sort by priority (lowest first)
            candidates.sort(key=lambda x: x[1])
            
            # Return just the session IDs
            result = [s for s, _ in candidates]
            logger.debug(f"Eviction candidates: {len(result)} sessions, top 3: {[s[:12] for s in result[:3]]}")
            return result
        
        except Exception as e:
            logger.debug(f"Error getting eviction candidates: {e}")
            return []


_global_kv_session_manager: Optional[KVSessionManager] = None


def peek_kv_session_manager() -> Optional[KVSessionManager]:
    """Return the existing manager without creating it or scheduling cleanup."""
    return _global_kv_session_manager


async def close_existing_kv_session(session_id: str) -> int:
    """Close existing KV owners without constructing a manager or swap pool."""
    manager = peek_kv_session_manager()
    if manager is not None:
        return await manager.close_session(session_id)
    from djinn.server.host_swap_pool_v2 import peek_swap_pool
    swap_pool = peek_swap_pool()
    return swap_pool.release_session(session_id) if swap_pool is not None else 0


async def cleanup_existing_kv_resources() -> int:
    """Reconcile existing owners, including a pool with no KV manager.

    The registry lives on the server event loop. The absent-manager branch has
    no suspension between observing that absence and releasing orphaned swaps.
    It therefore cannot race a manager creation on that loop.
    """
    manager = peek_kv_session_manager()
    if manager is not None:
        return await manager.cleanup_orphaned_resources()
    from djinn.server.host_swap_pool_v2 import peek_swap_pool
    swap_pool = peek_swap_pool()
    if swap_pool is None:
        return 0
    session_ids = _try_swap_pool_session_ids(swap_pool)
    if session_ids is None:
        return 0
    cleaned = 0
    for session_id in session_ids:
        if swap_pool.release_idle_session(session_id):
            cleaned += 1
            logger.info("Cleaned orphaned swap: %s", session_id[:12])
    return cleaned


def get_kv_session_manager() -> KVSessionManager:
    """Get or create global KV session manager."""
    global _global_kv_session_manager
    if _global_kv_session_manager is None:
        _global_kv_session_manager = KVSessionManager()
        try:
            loop = asyncio.get_event_loop()
            loop.create_task(_global_kv_session_manager.start_cleanup())
        except RuntimeError:
            logger.warning("Async loop not running; KV session cleanup not started")
    return _global_kv_session_manager
