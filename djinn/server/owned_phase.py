"""Bounded, exact-incarnation placement transitions for the V1 profile.

A phase is an owned session mutation, not a hint to a detached scheduler. Copies
already issued finish before the hold is released. Multi-layout transitions are
not atomic: a completed placement stays authoritative if a later stage refuses;
the response reports progress and a caller may retry the same desired phase.

Exception, opt-in: IO_WAIT with ``kv_park="background"`` (sessions without
persistent state) replies ``parking`` with the ticket the park will commit and
lets the KV copy overlap the caller's idle time. Ownership does not leave the
worker: the park holds the session's operation gate until it commits or rolls
back (later COMPUTE/model steps/close wait for it), publishes only under a
lease-bound guard (fence/reopen/close -> stale, KV stays resident), and is
registered as a phase owner that CLOSE drains. ``parking`` does NOT mean the
device memory has been reclaimed (``kv_memory="reclaim_pending"``); it is freed
when the park commits. Once dispatched, a background park proceeds under its
lease authority even if the request that started it is withdrawn.
"""
from __future__ import annotations

import asyncio
import os
import uuid
import time


def _capacity_refusal(exc) -> bool:
    """Only an HBM capacity refusal may trigger pressure parking (not a queue deadline)."""
    from .gpu_reservation import GpuReservationRejected
    return (type(exc) is GpuReservationRejected
            and getattr(exc, "reason", "physical_hbm_reservation") == "physical_hbm_reservation")


def deferred_persistent_restore() -> bool:
    """DJINN_COMPUTE_PERSISTENT=deferred: COMPUTE leaves persistent state parked."""
    return os.environ.get("DJINN_COMPUTE_PERSISTENT", "all") == "deferred"


def _error(code, message, **details):
    return dict(status="error", code=code, message=message, **details)


def server_park_holds(server):
    """The live request holds taken by server-initiated parks (pressure, idle)."""
    holds = getattr(server, "_server_park_holds", None)
    if holds is None:
        holds = server._server_park_holds = set()
    return holds


async def _wait_for_quiescence(server, manager, sid, epoch, deadline):
    """Let a client's phase signal wait out the session's draining borrows (bounded).

    A client sends IO_WAIT right after its step's reply, on another connection, and
    can arrive while that step's request hold is still being released (or a capture
    obligation discharged): refusing it BUSY left the tenant's KV on the GPU for its
    whole think time. Hold nothing while waiting; admission below re-checks under the
    lock and still refuses BUSY if the session is busy for longer than
    DJINN_PHASE_BUSY_WAIT_MS (default 500) or the request's deadline. Server-initiated
    parks never wait (they skip a busy session).
    """
    from .session_manager import SessionState
    bound = float(os.environ.get("DJINN_PHASE_BUSY_WAIT_MS", "500")) / 1000.0
    give_up = min(deadline, time.monotonic() + bound)
    stats = server.__dict__.setdefault("_phase_busy_waits", {"waits": 0, "seconds": 0.0, "gave_up": 0})
    started = None
    while True:
        with manager.lock:
            lease = manager.sessions.get(sid)
            busy = (lease is not None and lease.state is SessionState.ACTIVE and lease.epoch == epoch
                    and bool(lease.resource_borrows or lease.terminal_obligations))
        if not busy:
            break
        now = time.monotonic()
        if started is None:
            started = now
            stats["waits"] += 1
        if now >= give_up or getattr(server, "_v1_stopping", False):
            stats["gave_up"] += 1
            break
        await asyncio.sleep(min(0.005, give_up - now))
    if started is not None:
        stats["seconds"] += time.monotonic() - started


async def handle_owned_phase(server, request, *, origin="client"):
    """``origin``: who asked for an IO_WAIT park. "client" for every wire
    request; a server-initiated idle park passes "idle", which is labelled
    on the session only when this transition mints its own background park
    (never on a park the client already asked for); pressure parking passes
    "pressure" and labels the exact KV image when its publication commits. Any origin
    other than "client" leaves the label untouched up front. Python argument
    only."""
    from .session_manager import get_session_manager, SessionState
    from .completion_safe_launch import await_uninterruptibly

    if getattr(server, "_v1_stopping", False):
        return _error("REQUEST_ADMISSION_REFUSED", "worker shutdown has stopped phase admission")
    sid, epoch = request.get("session_id"), request.get("epoch")
    phase = request.get("phase")
    if not isinstance(sid, str) or not sid:
        return _error("SESSION_ID_REQUIRED", "phase requires session_id")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        return _error("INVALID_EPOCH", "phase requires a non-negative integer epoch")
    if not isinstance(phase, str) or phase.upper() not in ("IO_WAIT", "COMPUTE"):
        return _error("INVALID_PHASE", "phase must be IO_WAIT or COMPUTE")
    phase = phase.upper()
    kv_park = request.get("kv_park", "sync")
    if (kv_park not in ("sync", "background", "auto") or (kv_park != "sync" and phase != "IO_WAIT")
            or (kv_park == "auto" and not getattr(getattr(server, "_deployment_profile", None),
                                                  "placement_reads", False))):
        return _error("INVALID_KV_PARK_MODE", "unsupported KV placement mode for this phase and profile")
    ticket = None
    if request.get("kv_ticket") is not None:
        from .multi_tenant.kv_session_manager import ticket_from_wire
        try:
            ticket = ticket_from_wire(request["kv_ticket"])
        except ValueError as exc:
            return _error("INVALID_KV_TICKET", str(exc))
        if phase != "COMPUTE" or ticket.session_id != sid or ticket.lease_epoch != epoch:
            return _error("INVALID_KV_TICKET", "kv_ticket must name this session's COMPUTE epoch")
    manager = get_session_manager()
    try:
        deadline = server._v1_deadline(request)
        if origin == "client":
            await _wait_for_quiescence(server, manager, sid, epoch, deadline)
        # Keep the existence check and admission atomic: admit_request by itself
        # may create/reopen a session, which phase signals must never do.
        with manager.lock:
            lease = manager.sessions.get(sid)
            if lease is None or lease.state is not SessionState.ACTIVE:
                return _error("SESSION_LEASE_INVALID", "phase requires a live existing session")
            if lease.epoch != epoch:
                return _error("STALE_EPOCH", "phase epoch must match the existing incarnation")
            if lease.resource_borrows or lease.terminal_obligations:
                return _error("REQUEST_LIFETIME_SESSION_BUSY", "phase requires a quiescent session")
            # Placement signals do not advance semantic KV content, but must
            # borrow the same protected session authority as its model route.
            hold = manager.admit_request(sid, epoch, "phase:" + uuid.uuid4().hex, deadline,
                                         model_step=lease.model_step_protocol)
            if origin != "client":
                # A server-initiated park: registered by hold object (never by a
                # client-chosen id), so a returning request waits for it instead
                # of being refused BUSY (busywait_20261201).
                server_park_holds(server).add(hold)
    except Exception as exc:
        return _error("REQUEST_ADMISSION_REFUSED", str(exc))

    task = None
    record = None
    window = getattr(server, "_preparations", None)
    preparation = window.resume(hold) if window is not None and window.sessions else None
    try:
        # CLOSE joins this operation completion, never the long-lived ingress
        # task that happened to submit it. Register before the first await.
        owners = getattr(server, "_v1_phase_owners", None)
        if owners is None:
            owners = server._v1_phase_owners = {}
        record = (hold.lease, asyncio.get_running_loop().create_future())
        owners[hold.request_id] = record
        hold.grant_started()
        if phase == "IO_WAIT":
            # Recorded before the transition, so every outcome (committed,
            # partial, cancelled after commit, background) leaves "client": a
            # probe must never restore a park the client asked for. Only a
            # pressure park that actually moved bytes overrides it.
            from .multi_tenant.kv_session_manager import get_kv_session_manager
            session = getattr(get_kv_session_manager(), "_sessions", {}).get(sid)
            if session is not None and origin == "client" and kv_park != "auto":
                session.park_origin = "client"
        coroutine = _transition(sid, phase, hold, ticket, kv_park=kv_park, server=server,
                                origin=None if origin == "client" else origin)
        try:
            task = asyncio.create_task(coroutine)
        except BaseException:
            coroutine.close()
            raise
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Withdrawal forbids dispatch of subsequent stages; an issued mover
            # retains authority to finish its placement before session teardown.
            manager.revoke_request_hold(hold, reason="phase_cancelled")
            await await_uninterruptibly(task, reraise_deferred=False)
            raise
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if getattr(exc, "reason", None) == "session_epoch_changed":
            # A fence landed between admission and start: the same typed answer as a
            # request that arrived with the old epoch (found by the interleaving search).
            return _error("STALE_EPOCH", str(exc), phase=phase, session_id=sid)
        return _error("PHASE_TRANSITION_FAILED", str(exc), phase=phase, session_id=sid)
    finally:
        try:
            from .completion_safe_launch import quarantine_if_completion_unknown
            if not quarantine_if_completion_unknown(hold):
                hold.release()
        finally:
            # Always unregistered, even if the release raised: a stale entry would
            # make every returning request wait out the full bound.
            server_park_holds(server).discard(hold)
        if record is not None:
            owners.pop(hold.request_id, None)
            if not record[1].done():
                record[1].set_result(None)
        if preparation is not None:
            background_owner = (getattr(server, "_v1_phase_owners", {}) or {}).get("kv-park:" + hold.request_id)
            if background_owner is not None:
                background_owner[1].add_done_callback(lambda _: preparation.release())
            else:
                preparation.release()


async def _transition(sid, phase, hold, ticket=None, *, kv_park="sync", server=None, origin=None):
    from .persistent_state_store import get_persistent_state_store
    from .multi_tenant.kv_session_manager import get_kv_session_manager
    from .gpu_serialization import gpu_execution_guard
    from .gpu_reservation import get_gpu_reservation_controller
    from .completion_safe_launch import run_completion_safe
    import torch

    def synchronize():
        device = torch.device(getattr(store, "device", "cpu"))
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    progress = {}
    store = get_persistent_state_store()
    store_device = torch.device(getattr(store, "device", "cpu"))
    cuda_device = store_device if store_device.type == "cuda" else None
    kv = get_kv_session_manager()
    publication_guard = lambda: hold.manager.request_publication_guard(hold)
    publication_guard.lease = hold.lease
    placement = None
    presented = ticket  # the ticket as presented (``ticket`` may be consumed below)
    try:
        hold.check()
        from .completion_safe_launch import assert_gpu_completion_known
        has_entries = getattr(store, "has_session_entries", None)
        persistent_entries = has_entries(sid) if callable(has_entries) else True
        # Lean: no persistent state AND a store that can report the empty
        # transition. Skipping the mover also skips its GPU guard, which was
        # this path's completion check, so lean paths assert it explicitly.
        lean = not persistent_entries and callable(getattr(store, "empty_transition", None))
        empty = None
        # A server idle park (origin "idle") moves only the KV: it leaves the
        # session's persistent entries (e.g. activation captures) resident and
        # never runs the persistent mover (DESIGN_idle_park_v2). Client and
        # pressure parks still move persistent state.
        kv_only = (origin == "idle" and kv_park == "background" and phase == "IO_WAIT"
                   and kv is not None and not lean)
        background = (kv_park == "background" and phase == "IO_WAIT" and kv is not None
                      and (lean or kv_only))
        if background:
            from .completion_safe_launch import GpuCompletionUnknown
            try:
                assert_gpu_completion_known()
            except GpuCompletionUnknown:
                # Same answer as a synchronous park on a faulted worker:
                # KV_PARK_INDETERMINATE, never a 'parking' ticket.
                background = False
        if background and kv_only:
            # Same shape as the mover's result; nothing moved by design.
            empty = {"session_id": sid, "moved_states": 0, "moved_bytes": 0, "already_states": 0,
                     "failed_states": 0, "failures": [], "outcome": "not_moved",
                     "reason": "kv_only_idle_park"}
        elif background:
            empty = store.empty_transition(sid, "park_session")
            background = empty is not None  # state appeared: use the synchronous path
        if kv_park == "background":
            progress["kv_park_mode"] = "background" if background else "sync_fallback"
        if background:
            from .session_manager import SessionPublicationGuard
            lease_guard = SessionPublicationGuard(hold.manager, hold.lease, hold.epoch)
            # Register the owner before the first await so a concurrent CLOSE
            # can never snapshot owners without it.
            owners = getattr(server, "_v1_phase_owners", None)
            if owners is None:
                owners = server._v1_phase_owners = {}
            key, done = "kv-park:" + hold.request_id, asyncio.get_running_loop().create_future()
            owners[key] = (hold.lease, done)

            def joined(_task=None, key=key, done=done):
                owners.pop(key, None)
                if not done.done():
                    done.set_result(None)

            try:
                placement, task = await kv.begin_background_park(
                    sid, publication_guard=lease_guard,
                    **({"origin": origin} if origin is not None else {}))
            except BaseException:
                joined()
                raise
            progress["persistent_state"] = empty
            if task is not None:
                task.add_done_callback(joined)
                progress.update(kv_bytes=0, kv_placement=placement.as_dict(),
                                kv_action="parking", kv_residency="parking",
                                kv_memory="reclaim_pending")
                return dict(status="ok", phase=phase, session_id=sid, epoch=hold.epoch,
                            action="parking", **progress)
            joined()
            # Not an unparked resident KV: handled exactly like a synchronous park.
            progress["kv_bytes"] = placement.moved_bytes
            progress["kv_placement"] = placement.as_dict()
        retained = False
        if kv_park == "auto" and kv is not None:
            assert_gpu_completion_known()
            session = kv._sessions.get(sid)
            if (session is not None and getattr(session, "_publication_lease", None) is hold.lease
                    and session.kv_cache is not None and not session.is_swapped
                    and not session.background_park):
                window = getattr(server, "_preparations", None)
                demand = max(session.bytes_used, window.charged if window is not None else 0)
                retained = get_gpu_reservation_controller().can_retain_idle(session.gpu_id, demand)
            progress.update(kv_park_mode="auto", kv_bytes=0)
        if phase == "IO_WAIT" and kv is not None and not background and not retained:
            # Bound to this hold's exact lease and epoch at entry and commit.
            park_origin = "idle" if kv_park == "auto" else origin
            placement = await kv.park_kv_to_host(sid, publication_guard=publication_guard,
                                                 **({"origin": park_origin} if park_origin is not None else {}))
            progress["kv_bytes"] = placement.moved_bytes
            progress["kv_placement"] = placement.as_dict()
        if placement is not None:
            if placement.outcome in ("indeterminate", "stale"):
                # Never launch explicit-state copies into a worker whose device
                # completion is unknown, or on behalf of a lost incarnation.
                progress["kv_action"] = ("kv_state_unknown" if placement.outcome == "indeterminate"
                                         else "stale_epoch")
                progress["persistent_state"] = {"outcome": "not_attempted"}
                return _error("KV_PARK_INDETERMINATE" if placement.outcome == "indeterminate"
                              else "STALE_EPOCH",
                              f"KV placement {placement.outcome}: {placement.reason}",
                              phase=phase, session_id=sid, progress=progress)
        if ticket is not None and kv is not None and not lean:
            # A delayed COMPUTE that names a park must not act on a successor:
            # check before any persistent restore; restore re-checks at commit.
            # Without persistent state the KV restore's own pre-copy check
            # (below) is the first action, so this extra pool read is skipped.
            stale = await kv.check_park_ticket(sid, ticket)
            if stale == "consumed":
                # Lost-reply retry of a COMPUTE that already restored this exact
                # park: succeed idempotently (on-demand restore finds it resident).
                progress["kv_ticket"] = "consumed"
                ticket = None
                stale = None
            if stale is not None:
                progress["kv_action"] = "stale_park_ticket"
                return _error("STALE_PARK_TICKET", f"KV park ticket is stale: {stale}",
                              phase=phase, session_id=sid, progress=progress)
        hold.check()
        # IO_WAIT records its (empty) persistent park here, as the mover would.
        # COMPUTE records its empty restore only after the KV restore accepted
        # the ticket, so a stale ticket leaves no persistent trace at all.
        if empty is None and lean and phase == "IO_WAIT":
            assert_gpu_completion_known()
            empty = store.empty_transition(sid, "park_session")
        elif kv_park == "auto" and callable(getattr(store, "settled_park", None)):
            assert_gpu_completion_known()
            empty = store.settled_park(sid)
        if empty is not None:
            # No persistent state: same result, no mover thread, guard or sync.
            progress["persistent_state"] = empty
        elif phase == "COMPUTE" and not lean and deferred_persistent_restore():
            # Opt-in: COMPUTE moves only the KV. The next step restores, under its
            # own admission and before launch, exactly the states its patches name
            # (or stages them from host for a versioned read), so a tenant that
            # patches one layer no longer moves every layer's capture per step.
            progress["persistent_state"] = {
                "session_id": sid, "moved_states": 0, "moved_bytes": 0, "already_states": 0,
                "failed_states": 0, "failures": [], "outcome": "not_moved",
                "reason": "deferred_to_step"}
        elif not (lean and phase == "COMPUTE"):
            # This outer guard covers only the persistent mover: KV takes its own
            # guard and must never be called while this non-reentrant guard is held.
            async with gpu_execution_guard(phase="owned_phase"):
                hold.check()
                if phase == "COMPUTE":
                    size = store.get_parked_size_bytes(sid)
                    # Restored persistent state stays allocated: admit it as
                    # persistent so it keeps the ledger's guarantees intact.
                    with get_gpu_reservation_controller().reservation(
                            phase="persistent_restore", required_bytes=0,
                            persistent_bytes=size):
                        result = await run_completion_safe(
                            lambda: store.restore_session(sid), synchronize,
                            cuda_device=cuda_device)
                else:
                    result = await run_completion_safe(
                        lambda: store.park_session(sid), synchronize,
                        cuda_device=cuda_device)
                progress["persistent_state"] = result
                if result["failed_states"]:
                    return _error("PHASE_TRANSITION_PARTIAL", "one or more state placements failed; completed placements remain authoritative", phase=phase, session_id=sid, progress=progress)
        hold.check()
        if phase == "COMPUTE" and kv is not None:
            from .multi_tenant.kv_session_manager import StaleKVParkTicket
            from .kv_retention_charge import KVRetentionQuotaRefused
            ticket_kwargs = {"expected_ticket": ticket} if ticket is not None else {}
            if lean:
                assert_gpu_completion_known()
            from .gpu_reservation import GpuReservationRejected
            try:
                progress["kv_bytes"] = await kv.restore_kv_from_host(
                    sid, publication_guard=publication_guard, **ticket_kwargs)
            except GpuReservationRejected as refused:
                # Pressure-driven parking (design_pressure_park): park idle
                # resident sessions of other tenants and retry the restore.
                restored = False
                pressure = getattr(server, "_pressure_park", None)
                record = {}
                while (callable(pressure) and _capacity_refusal(refused)
                       and await pressure(exclude_session=sid, record=record)):
                    try:
                        progress["kv_bytes"] = await kv.restore_kv_from_host(
                            sid, publication_guard=publication_guard, **ticket_kwargs)
                        restored = True
                        progress["pressure_parked"] = list(record.get("_pressure_parked", []))
                        break
                    except GpuReservationRejected as again:
                        refused = again
                        if not _capacity_refusal(again):
                            break
                from .memory_wait import request_deadline, retry_until_deadline
                wait_deadline = (request_deadline() if not restored and _capacity_refusal(refused)
                                 else None)
                if wait_deadline is not None:
                    # Opt-in (DJINN_MEMORY_WAIT_MS): nothing more could be parked;
                    # wait, earliest deadline first, for a release, then retry
                    # (memory_wait). Outside every GPU guard: the restore takes its own.
                    async def attempt():
                        return await kv.restore_kv_from_host(
                            sid, publication_guard=publication_guard, **ticket_kwargs)

                    async def relieve(_exc):
                        if callable(pressure):
                            await pressure(exclude_session=sid, record=record)

                    try:
                        progress["kv_bytes"] = await retry_until_deadline(
                            attempt, wait_deadline, first_refusal=refused,
                            refused=_capacity_refusal, relieve=relieve)
                        restored = True
                        progress["memory_wait"] = True
                        if record.get("_pressure_parked"):
                            progress["pressure_parked"] = list(record["_pressure_parked"])
                    except GpuReservationRejected as final:
                        refused = final
                if not restored:
                    # Refused before any copy: the session stays parked and its
                    # ticket stays valid; the client may retry the same COMPUTE.
                    progress["kv_action"] = "restore_refused_capacity"
                    progress["kv_residency"] = "swapped"
                    return _error("RESOURCE_EXHAUSTED", str(refused), phase=phase,
                                  session_id=sid, progress=progress)
            except KVRetentionQuotaRefused as quota:
                # The tenant's device quota cannot take this KV back; nothing
                # was copied, the session stays parked and its ticket valid.
                progress["kv_action"] = "restore_refused_quota"
                progress["kv_residency"] = "swapped"
                return _error("TENANT_QUOTA_EXCEEDED", str(quota), phase=phase,
                              session_id=sid, progress=progress)
            except StaleKVParkTicket as stale:
                # Reached only when the early check was skipped (no persistent
                # state) or the park changed after it; nothing was copied.
                reader = getattr(kv, "background_park_outcome", None)
                record = reader(sid, presented.park_id) if callable(reader) and presented else None
                if record is not None and record[1] not in ("moved", "refused"):
                    # The background park this ticket names did not complete
                    # cleanly: say so instead of calling the ticket stale.
                    progress["kv_background_park"] = {"outcome": record[1], "reason": record[2]}
                    progress["kv_action"] = "kv_state_unknown"
                    return _error("KV_PARK_INDETERMINATE" if record[1] == "indeterminate"
                                  else "KV_BACKGROUND_PARK_FAILED",
                                  f"background KV park {record[1]}: {record[2]}",
                                  phase=phase, session_id=sid, progress=progress)
                if stale.reason != "consumed":
                    progress["kv_action"] = "stale_park_ticket"
                    return _error("STALE_PARK_TICKET", f"KV park ticket is stale: {stale.reason}",
                                  phase=phase, session_id=sid, progress=progress)
                progress["kv_ticket"] = "consumed"
                progress["kv_bytes"] = 0
        if lean and phase == "COMPUTE":
            empty = store.empty_transition(sid, "restore_session")
            if empty is None:
                # State appeared after the check (not expected under V1's single
                # outstanding request); refuse rather than skip the real mover.
                return _error("PHASE_TRANSITION_PARTIAL",
                              "persistent state appeared during a lean COMPUTE",
                              phase=phase, session_id=sid, progress=progress)
            progress["persistent_state"] = empty
        reader = getattr(kv, "background_park_outcome", None)
        if phase == "COMPUTE" and presented is not None and callable(reader):
            # Read after the restore, which waited for any background park.
            outcome = reader(sid, presented.park_id)
            if outcome is not None:
                progress["kv_background_park"] = {"outcome": outcome[1], "reason": outcome[2]}
        hold.check()
        residency = await kv.phase_residency(sid) if kv is not None else "absent"
        hold.check()
        progress["kv_residency"] = residency
        if placement is not None and placement.outcome not in ("moved", "already_parked", "absent"):
            progress["kv_action"] = {"refused": "park_refused",
                                     "state_lost": "kv_state_missing"}.get(
                placement.outcome, "kv_state_unknown")
            return _error("PHASE_TRANSITION_PARTIAL",
                          "KV placement did not reach the requested phase; completed placements remain authoritative",
                          phase=phase, session_id=sid, progress=progress)
        moved = progress.get("kv_bytes", 0)
        if phase == "COMPUTE" and moved:
            restored_session = getattr(kv, "_sessions", {}).get(sid)
            source = getattr(restored_session, "last_restore_source", None)
            if source:
                progress["kv_restore_source"] = source
                if source == "resident_public":
                    progress["kv_transferred_bytes"] = 0
        target = "resident" if phase == "COMPUTE" or retained else "swapped"
        if residency not in {"absent", target}:
            progress["kv_action"] = (
                "kv_state_missing" if residency == "missing" else
                "restore_refused" if phase == "COMPUTE" and residency == "swapped" else
                "park_refused" if phase == "IO_WAIT" and residency == "resident" else
                "kv_state_unknown")
            return _error("PHASE_TRANSITION_PARTIAL",
                          "KV placement did not reach the requested phase; completed placements remain authoritative",
                          phase=phase, session_id=sid, progress=progress)
        if retained:
            progress["kv_action"] = "retained"
        elif phase == "COMPUTE":
            progress["kv_action"] = "restored" if moved else {
                "resident": "already_resident", "absent": "no_kv_state",
            }.get(residency, "kv_state_unknown")
        else:
            progress["kv_action"] = {"moved": "evicted", "already_parked": "already_parked",
                                     "absent": "no_kv_state"}.get(
                placement.outcome if placement is not None else "absent", "kv_state_unknown")
        return dict(status="ok", phase=phase, session_id=sid, epoch=hold.epoch,
                    action=("retained" if retained else "parked" if phase == "IO_WAIT" else "restored"), **progress)
    except Exception as exc:
        from .gpu_reservation import GpuReservationRejected
        if isinstance(exc, GpuReservationRejected):
            # Refused before allocation: typed and retryable; completed
            # placements (if any) remain authoritative, as for any partial phase.
            return _error("RESOURCE_EXHAUSTED", str(exc), phase=phase, session_id=sid,
                          progress=progress)
        if not progress and getattr(exc, "reason", None) == "session_epoch_changed":
            return _error("STALE_EPOCH", str(exc), phase=phase, session_id=sid)
        return _error("PHASE_TRANSITION_PARTIAL" if progress else "PHASE_TRANSITION_FAILED",
                      str(exc), phase=phase, session_id=sid, progress=progress)


async def drain_owned_phases(server, lease):
    """Join phase storage ownership before CLOSE touches KV or persistent state."""
    from .completion_safe_launch import assert_gpu_completion_known
    while True:
        # Re-snapshot: an owner (e.g. a background park) may register while
        # earlier ones are being joined.
        completions = [done for owner, done in
                       list(getattr(server, "_v1_phase_owners", {}).values())
                       if owner is lease and not done.done()]
        if not completions:
            break
        await asyncio.shield(asyncio.gather(*completions))
    # A completed handler may have quarantined its hold rather than freed it.
    # Never run storage cleanup on the strength of task completion alone.
    assert_gpu_completion_known()
