"""Ticket-bound read-only model work on a parked notebook session."""
from contextlib import ExitStack, asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
import asyncio
import os
import time

from .bounded_dispatch import dispatch_hint, model_dispatch
from .completion_safe_launch import assert_gpu_completion_known, quarantine_if_completion_unknown
from .multi_tenant.kv_session_manager import (
    StaleKVParkTicket, _ticket_mismatch, get_kv_session_manager, ticket_from_wire,
)
from .persistent_state_store import StateNotFound, StateOwnershipViolation, StateVersionConflict

_sources = ContextVar("parked_probe_sources", default=None)


def current_source(sid, name, version):
    sources = _sources.get()
    if sources is None:
        return None
    # A missing key in a parked request can never fall back to a promoting read.
    return sources[(sid, name, version)]


@contextmanager
def pinned_sources(hold, versions):
    """Bind exact donor versions to the forward through completion on either KV tier."""
    from .persistent_state_store import get_persistent_state_store
    pins = ExitStack()
    sid = hold.lease.session_id
    try:
        store = get_persistent_state_store()
        with store.request_scope(hold):
            donors = pins.enter_context(store.borrow_many_for_execution(
                session_id=sid, expected_versions=versions, preserve_placement=True)) if versions else {}
        token = _sources.set({(sid, name, versions[name]): tensor for name, tensor in donors.items()})
        try:
            yield donors
        finally:
            _sources.reset(token)
    finally:
        if not quarantine_if_completion_unknown(pins):
            pins.close()


@asynccontextmanager
async def resident_read_guard(guard, request, session):
    """Give a waiting resident reader the same bounded turn as a pinned host reader."""
    from djinn.core.choice_read import patch_handles
    hold = request['_v1_hold']
    versions = patch_handles(request['_activation_directives'], hold.lease.session_id)
    with ExitStack() as scopes:
        with hold.manager.request_publication_guard(hold):
            resident = (session._publication_lease is hold.lease
                        and session.content_version == request['_kv_read']['version']
                        and session.kv_cache is not None and not session.is_swapped and not session.background_park
                        and session._v1_model_owner == (request['fingerprint'], request.get('tenant_id', 'default')))
        if resident and versions:
            try:
                scopes.enter_context(pinned_sources(hold, versions))
            except (StateNotFound, StateOwnershipViolation, StateVersionConflict):
                pass  # Ordinary execution returns the existing typed refusal.
            else:
                scopes.enter_context(dispatch_hint("ready_read", request.get("_offer_deadline", 0.0)))
        async with guard:
            yield


@dataclass
class ParkedSnapshot:
    session: object
    pairs: tuple
    donor_bytes: int
    metrics: dict

    @contextmanager
    def completion(self, device):
        import torch
        from .completion_safe_launch import mark_gpu_completion_unknown
        try:
            yield
        finally:
            if torch.device(device).type == "cuda":
                try:
                    torch.cuda.synchronize(device)
                except BaseException as exc:
                    mark_gpu_completion_unknown(exc, owners=(self,))
            self.metrics["forward_complete"] = time.monotonic()


def decode(request, spec):
    if not isinstance(spec, dict) or set(spec) != {"mode", "ticket"}:
        raise ValueError("parked_probe requires mode and an exact park ticket")
    mode = spec["mode"]
    if mode not in ("joined", "parked_read"):
        raise ValueError("unsupported parked probe mode")
    hold = request.get("_v1_hold")
    if (hold is None or request.get("_kv_probe") is not True
            or request.get("_logits_reduction") != "last_token"
            or request.get("_model_step") or request.get("_capture_attempt")
            or request.get("_continuation") or request.get("_generation_params")
            or request.get("use_generate") or request.get("_session_finalize")
            or request.get("_session_prompt", "delta") != "delta"
            or set(request.get("inputs", {})) != {"input_ids"}):
        raise ValueError("parked_probe requires a versioned, read-only delta probe")
    sid = hold.lease.session_id
    ticket = ticket_from_wire(spec["ticket"])
    if ticket.session_id != sid or ticket.lease_epoch != hold.epoch:
        raise StaleKVParkTicket(sid, "wrong_session_or_epoch")
    directives = request.get("_activation_directives") or {}
    if set(directives) - {"patch"}:
        raise ValueError("parked read accepts only versioned patch reads")
    versions = {}
    for patch in directives.get("patch", []):
        if patch.get("session_id") != sid:
            raise StateOwnershipViolation("patch names another notebook")
        name, version = patch.get("state_id"), patch.get("expected_version")
        if (not isinstance(name, str) or not name or type(version) is not int
                or version < 0 or "value" in patch or versions.get(name, version) != version):
            raise ValueError("every parked patch requires a consistent exact handle version")
        versions[name] = version
    return mode, hold, ticket, versions


def automatic_ticket(request):
    """Snapshot a candidate under the caller's hold. Execution checks it again under the KV gate."""
    from djinn.core.choice_read import patch_handles

    hold = request.get("_v1_hold")
    if (hold is None or request.get("_kv_probe") is not True
            or request.get("_logits_reduction") != "last_token" or request.get("_exactness") == "bitwise"
            or request.get("_session_prompt", "delta") != "delta"
            or set(request.get("inputs", {})) != {"input_ids"}):
        return None
    sid = hold.lease.session_id
    directives = request.get("_activation_directives")
    if directives:
        if patch_handles(directives, sid) is None:
            return None
    elif "_kv_read" not in request:
        return None
    with hold.manager.request_publication_guard(hold):
        session = get_kv_session_manager()._sessions.get(sid)
        if (session is not None and session._publication_lease is hold.lease and session.is_swapped
                and getattr(session, "_v1_model_owner", None) ==
                (request.get("fingerprint"), request.get("tenant_id", "default"))):
            return session.park_ticket
    return None


async def _joined(server, request, hold, ticket):
    from .owned_phase import _transition
    from .completion_safe_launch import await_uninterruptibly
    sid = hold.lease.session_id
    metrics = dict(mode="joined", job_acquired=time.monotonic())
    metrics["start"] = metrics["job_acquired"]
    restore = asyncio.create_task(_transition(sid, "COMPUTE", hold, ticket, server=server))
    parked = None
    try:
        # If withdrawn mid-copy, learn what the mover actually published before
        # deciding which placements need to be returned to host.
        restored = await await_uninterruptibly(restore)
        if restored.get("status") == "ok":
            result = await server._execute_model_steps(request)
            if result.get("status") == "success":
                metrics["answer_ready"] = time.monotonic()
        else:
            result = restored
    finally:
        if restore.done() and not restore.cancelled() and restore.exception() is None:
            placement = restore.result()
            progress = placement.get("progress", {})
            moved = progress.get("persistent_state", {}).get("moved_bytes", 0)
            if placement.get("status") == "ok" or moved or progress.get("kv_bytes"):
                # _transition rechecks the exact request authority at entry and
                # before publication. A close/fence retains control of its lease.
                parked = await await_uninterruptibly(_transition(sid, "IO_WAIT", hold, server=server))
    if parked is not None:
        progress = parked.get("progress", parked)
        terminal = progress.get("kv_placement", {})
        confirmed = terminal.get("outcome") in ("moved", "already_parked") and terminal.get("ticket") is not None
        if confirmed:
            if parked.get("status") != "ok":
                hold.check()
                assert_gpu_completion_known()
            metrics["ticket"] = terminal["ticket"]
        if parked.get("status") == "ok" and confirmed:
            metrics["parked_complete"] = time.monotonic()
        else:
            # KV and captures have independent placement outcomes. A capacity refusal
            # after a committed KV park must carry its ticket over the normal error wire.
            metrics["repark"] = parked
            result = server._v1_error("PARKED_PROBE_REPARK_FAILED",
                                      "joined repark incomplete; see parked_probe.repark")
    metrics["output_in_reply"] = result.get("status") == "success"
    metrics["restored_bytes"] = restored.get("kv_bytes", 0)
    metrics["job_complete"] = time.monotonic()
    result.setdefault("metrics", {})["parked_probe"] = metrics
    return result


async def execute_parked_probe(server, request, spec):
    if os.environ.get("DJINN_PARKED_PROBE") != "1":
        return server._v1_error("PARKED_PROBE_DISABLED", "parked probes are opt-in")
    from .host_swap_pool_v2 import get_swap_pool
    try:
        mode, hold, ticket, versions = decode(request, spec)
        sid = ticket.session_id
        hold.check()
        manager = get_kv_session_manager()
        # Check the model/tenant before a joined request can change placement.
        session = manager._sessions.get(sid)
        owner = (request.get("fingerprint"), request.get("tenant_id", "default"))
        if session is None or session._publication_lease is not hold.lease:
            raise StaleKVParkTicket(sid, "session_replaced")
        if getattr(session, "_v1_model_owner", None) != owner:
            return server._v1_error("KV_OWNER_MISMATCH", "prefix belongs to another tenant or model")
        async with model_dispatch(server).turn(joined=mode == "joined"):
            if mode == "joined":
                mismatch = await manager.check_park_ticket(sid, ticket)
                if mismatch is not None:
                    raise StaleKVParkTicket(sid, mismatch)
                # A joined turn holds the dispatch entrance: a memory wait here would
                # block the admissions whose completion it waits for (memory_wait).
                from .memory_wait import waiting_disabled
                with waiting_disabled():
                    return await _joined(server, request, hold, ticket)
            async with manager._session_operation(sid):
                pool = get_swap_pool()
                with hold.manager.request_publication_guard(hold):
                    current = manager._sessions.get(sid)
                    reason = _ticket_mismatch(current, ticket, pool.mapping_state(sid))
                    if reason or current is not session or current.content_version != ticket.content_version:
                        raise StaleKVParkTicket(sid, reason or "version_changed")
                    identity = request.get("_kv_read")
                    if identity is not None and identity["version"] != ticket.content_version:
                        return server._v1_error("KV_READ_VERSION_CONFLICT", "parked KV differs from the requested version")
                    assert_gpu_completion_known()
                    token = pool.begin_managed_restore(sid)
                pins = ExitStack()
                pins.callback(pool.abort_managed_restore, sid, token)
                try:
                    pairs = pool.pinned_read_pairs(sid, token)
                    with pinned_sources(hold, versions) as donors:
                        metrics = dict(mode=mode, sources_pinned=time.monotonic(),
                                       kv_host_bytes=sum(t.nbytes for pair in pairs for t in pair))
                        snapshot = ParkedSnapshot(session, pairs, sum(t.nbytes for t in donors.values()), metrics)
                        ready = request.get("_kv_read") and getattr(getattr(server, "_deployment_profile", None),
                                                                    "placement_reads", False)
                        with dispatch_hint("ready_read", request.get("_offer_deadline", 0.0)) if ready else nullcontext():
                            result = await server._execute_model_steps(request, parked=snapshot)
                    with hold.manager.request_publication_guard(hold):
                        if manager._sessions.get(sid) is not session or session.park_ticket != ticket:
                            raise StaleKVParkTicket(sid, "park_changed_before_reply")
                    metrics.update(ticket=ticket.as_dict(), parked_complete=time.monotonic())
                    result.setdefault("metrics", {})["parked_probe"] = metrics
                    return result
                finally:
                    if not quarantine_if_completion_unknown(pins):
                        pins.close()
    except StaleKVParkTicket as exc:
        return server._v1_error("STALE_PARK_TICKET", str(exc))
    except StateVersionConflict as exc:
        return server._v1_error("STATE_VERSION_CONFLICT", str(exc))
    except StateOwnershipViolation as exc:
        return server._v1_error("STATE_OWNERSHIP_VIOLATION", str(exc))
    except StateNotFound as exc:
        return server._v1_error("STATE_NOT_FOUND", str(exc))
    except (ValueError, TypeError) as exc:
        return server._v1_error("PARKED_PROBE_INVALID", str(exc))

