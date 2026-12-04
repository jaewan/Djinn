"""Bounded, worker-local observations for explicit park tickets."""

import asyncio
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import logging
import os
import time
import threading

import torch

log = logging.getLogger(__name__)


def allocator_sample(device):
    stats = torch.cuda.memory_stats(device)
    keys = ("num_device_alloc", "num_device_free", "num_alloc_retries",
            "allocated_bytes.all.allocated", "reserved_bytes.all.allocated",
            "allocated_bytes.all.current", "reserved_bytes.all.current")
    return {k: int(stats[k]) for k in keys if k in stats}


class RestoreDiagnostics:
    def __init__(self):
        self.mode = os.environ.get("DJINN_KV_CLOSE_RECLAIM", "off")
        if self.mode not in ("off", "shadow", "on"):
            raise ValueError("DJINN_KV_CLOSE_RECLAIM must be off, shadow or on")
        self.tracing = os.environ.get("DJINN_KV_RESTORE_TRACE", "0") == "1"
        self.park_headroom = int(os.environ.get("DJINN_KV_PARK_RECLAIM_HEADROOM_BYTES", "0"))
        if self.park_headroom < 0:
            raise ValueError("park reclaim headroom must be nonnegative")
        self.records = deque(maxlen=512)
        self.next_forward = {}
        self.foreground = 0
        self.active_ingress = set()
        self.ingress_owner = ContextVar("close_reclaim_ingress", default=None)
        self.maintenance = None
        self.last_attempt = None
        self.next_allowed = 0.0
        self.stopping = False
        self.worker = None

    @property
    def maintenance_enabled(self):
        return self.mode == "on" or self.park_headroom > 0

    def observe_ingress(self, scope):
        if not self.maintenance_enabled:
            return scope

        @contextmanager
        @wraps(scope)
        def observed(server, kind):
            # The close's own custody can propagate into its cleanup task.
            # All other ready requests count, including work still at ingress.
            owner = object()
            self.active_ingress.add(owner)
            token = self.ingress_owner.set(owner)
            try:
                with scope(server, kind):
                    yield
            finally:
                self.ingress_owner.reset(token)
                self.active_ingress.discard(owner)
        return observed

    def busy(self, owner=None):
        if self.stopping or self.foreground or any(item is not owner for item in self.active_ingress):
            return True
        scheduler = getattr(self.worker, "qos_scheduler", None)
        registrations = getattr(self.worker, "_registration_queue", None)
        return bool(getattr(scheduler, "_inflight_total", 0) or any(getattr(scheduler, "_queues", {}).values())
                    or getattr(registrations, "_unfinished_tasks", 0)
                    or any(not t.done() for t in getattr(self.worker, "_pending_tasks", {}).values()))

    @staticmethod
    def supported_worker():
        from .gpu_serialization import gpu_serialization_enabled
        return (gpu_serialization_enabled() and torch.cuda.device_count() == 1
                and torch.cuda.get_allocator_backend() == "native")

    async def shutdown(self):
        self.stopping = True
        task = self.maintenance
        if task is not None and not task.done():
            # A started flush owns the guard until the thread has returned.
            from .completion_safe_launch import await_uninterruptibly
            task.cancel()
            await await_uninterruptibly(asyncio.gather(task, return_exceptions=True))

    @contextmanager
    def restore(self, session, ticket):
        record = dict(event="restore", session=session, ticket=ticket.as_dict() if ticket else None,
                      start=time.monotonic())
        try:
            yield record
        except BaseException as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            record["end"] = time.monotonic()
            self.records.append(record)
            if "published" in record:
                if len(self.next_forward) >= self.records.maxlen:
                    self.next_forward.pop(next(iter(self.next_forward)))
                self.next_forward[session] = record

    def foreground_request(self, *, forward=False):
        def decorate(fn):
            if self.mode == "off" and not self.tracing and not self.park_headroom:
                return fn

            @wraps(fn)
            async def observed(server, request):
                self.foreground += 1
                session = request.get("_session_id") or request.get("session_id")
                record = self.next_forward.pop(session, None) if forward else None
                try:
                    if record is not None:
                        record["forward_start"] = time.monotonic()
                        self.sample(record, "before_forward")
                    result = await fn(server, request)
                    if record is not None:
                        record["forward_status"] = result.get("status")
                    return result
                finally:
                    if record is not None:
                        self.sample(record, "after_forward")
                        record["forward_end"] = time.monotonic()
                    self.foreground -= 1
            return observed
        return decorate

    @staticmethod
    def sample(record, name):
        try:
            record[name] = allocator_sample(record["device"])
        except Exception as exc:
            record[name + "_error"] = type(exc).__name__

    def explicit_park_finished(self, manager, session):
        """One speculative attempt for a newly published synchronous client park."""
        if (not self.park_headroom or self.stopping or not self.supported_worker()
                or session.park_ticket is None or session.park_origin != "client"):
            return
        if self.maintenance is not None and not self.maintenance.done():
            return
        self.maintenance = asyncio.create_task(self._reclaim_after_park(
            manager, session.park_ticket, session.gpu_id, self.ingress_owner.get()))

    async def _reclaim_after_park(self, manager, ticket, device, owner):
        from .gpu_reservation import get_gpu_reservation_controller
        from .gpu_serialization import guard_available_for_maintenance

        controller = get_gpu_reservation_controller()
        target = controller.safety_margin_bytes + self.park_headroom
        record = dict(event="park_workspace_reclaim", device=device, session=ticket.session_id,
                      park_id=ticket.park_id, watermark_bytes=target, offered=time.monotonic())

        def eligible():
            if self.busy(owner) or not self.current_ticket(manager, ticket):
                record["reason"] = "foreground_or_changed_ticket"
                return False
            if time.monotonic() < self.next_allowed:
                record["reason"] = "cooldown"
                return False
            free = int(torch.cuda.mem_get_info(device)[0])
            cached = int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device))
            short = target - free
            record.update(driver_free_bytes=free, cached_bytes=cached)
            record["reason"] = "has_room" if short <= 0 else "insufficient_cache"
            return 0 < short <= cached

        try:
            if not guard_available_for_maintenance():
                record["reason"] = "foreground"
                return
            if eligible():
                await self._flush_when_ready(device, record, eligible)
        except asyncio.CancelledError:
            record["cancelled"] = True
            if "flush_start" not in record:
                record["reason"] = "cancelled"
            raise
        except Exception as exc:
            record.update(reason="maintenance_error", error=repr(exc))
        finally:
            record["end"] = time.monotonic()
            self.records.append(record)

    def resident_released(self, manager, closed, device, resident_bytes):
        self.next_forward.pop(closed, None)
        if self.mode == "off" or self.stopping or not resident_bytes:
            return
        tickets = [s.park_ticket for s in manager._sessions.values()
                   if s.is_swapped and s.park_origin == "client" and s.park_ticket
                   and s.gpu_id == device]
        record = dict(event="shadow_close" if self.mode == "shadow" else "close_reclaim", closed=closed, device=device,
                      resident_bytes=resident_bytes, released=time.monotonic(),
                      explicit_tickets=len(tickets), eligible=False)
        if len(tickets) != 1:
            record["reason"] = "requires_one_explicit_ticket"
            self.records.append(record)
            return
        ticket, = tickets
        record["ticket"] = ticket.as_dict()
        loop = asyncio.get_running_loop()
        if self.mode == "shadow":
            loop.call_soon(self.observe_close, manager, ticket, record)
        elif self.maintenance is not None and not self.maintenance.done():
            record["reason"] = "coalesced"
            self.records.append(record)
        else:
            self.maintenance = loop.create_task(self.reclaim(manager, ticket, record, self.ingress_owner.get()))

    @staticmethod
    def current_ticket(manager, ticket):
        # Loop-thread generation check. Never await a session gate under the GPU guard.
        sid = ticket.session_id
        sess = manager._sessions.get(sid)
        lease = getattr(sess, "_publication_lease", None)
        if lease is not None:
            from .session_manager import get_session_manager
            if (not lease.is_alive or lease.epoch != ticket.lease_epoch or
                    get_session_manager().sessions.get(sid) is not lease):
                return False
        return bool(sess is not None and sess.park_ticket == ticket and sess.park_origin == "client"
                    and sid not in manager._operation_gates and sess.is_swapped)

    def observe_close(self, manager, ticket, record, owner=None):
        from .gpu_serialization import guard_available_for_maintenance
        from .host_swap_pool_v2 import peek_swap_pool
        record["observed"] = time.monotonic()
        try:
            device, sid = record["device"], ticket.session_id
            if not self.supported_worker():
                record["reason"] = "unsupported_worker"
                return
            if self.busy(owner) or not guard_available_for_maintenance():
                record["reason"] = "foreground"
                return
            if not self.current_ticket(manager, ticket):
                record["reason"] = "stale_or_busy"
                return
            pool = peek_swap_pool()
            if pool is None or pool.committed_park_id(sid) != ticket.park_id:
                record["reason"] = "mapping_changed"
                return
            physical, context = pool.restore_device_bytes(sid)
            destination = max(pool.get_swapped_size_bytes(sid), physical)
            record["context_tokens"] = context
            self._restoration_demand(manager, ticket, record, pool, device, destination, context)
        except Exception as exc:
            record.update(reason="observation_error", error=repr(exc))
        finally:
            self.records.append(record)

    def _restoration_demand(self, manager, ticket, record, pool, device, destination, context):
        from .gpu_reservation import get_gpu_reservation_controller
        from .public_prefix import parked_opening

        controller = get_gpu_reservation_controller()
        session = manager._sessions[ticket.session_id]
        alias = parked_opening(session)
        next_turn, _ = manager.restore_turn_profile(session, pool, controller, context, alias)
        record["dense_destination_bytes"] = destination
        self.check_demand(controller, ticket.session_id, device,
                          0 if alias is not None else destination, context, record, next_turn=next_turn)

    @staticmethod
    def check_demand(controller, sid, device, destination, context, record, *, next_turn=None):
        preview = controller.preview_restore(sid, destination, context, next_turn=next_turn)
        free = int(torch.cuda.mem_get_info(device)[0])
        cached = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        gap = max(0, preview["demand_bytes"] - free)
        record.update(preview, driver_free_bytes=free, cached_bytes=cached, shortfall_bytes=gap)
        record["eligible"] = 0 < gap <= cached
        record["reason"] = ("would_flush" if record["eligible"] else
                            "driver_has_room" if gap == 0 else "insufficient_cache")

    async def _flush_when_ready(self, device, record, eligible):
        """Reserve a CPU worker first, then try the GPU and recheck the same ticket."""
        from .completion_safe_launch import await_uninterruptibly
        from .gpu_serialization import try_maintenance_guard

        loop = asyncio.get_running_loop()
        ready, decision = asyncio.Event(), threading.Event()
        granted = False

        def worker():
            loop.call_soon_threadsafe(ready.set)
            decision.wait()
            if not granted:
                return
            with torch.cuda.device(device):
                record["flush_start"] = time.monotonic()
                try:
                    torch.cuda.empty_cache()
                    record["reason"] = "flushed"
                finally:
                    record["flush_end"] = time.monotonic()

        work = loop.run_in_executor(None, worker)
        try:
            await ready.wait()
            record["cpu_ready"] = time.monotonic()
            async with try_maintenance_guard() as acquired:
                if not acquired:
                    record["reason"] = "foreground"
                    return
                if not eligible():
                    return
                record["guard_acquired"] = time.monotonic()
                granted = True
                decision.set()
                try:
                    await await_uninterruptibly(work)
                finally:
                    # Cancellation is delivered only after the physical flush
                    # returns. Charge its real cost even if the caller left.
                    if "flush_end" in record:
                        end = record["flush_end"]
                        self.next_allowed = end + max(2.0, 99 * (end - record["flush_start"]))
                        record["next_allowed"] = self.next_allowed
                        record["driver_bytes_returned"] = int(torch.cuda.mem_get_info(device)[0]) - record["driver_free_bytes"]
        finally:
            decision.set()
            if not granted:
                work.cancel()

    async def reclaim(self, manager, ticket, record, owner):
        from .host_swap_pool_v2 import peek_swap_pool
        self.observe_close(manager, ticket, record, owner)
        if not record["eligible"]:
            return
        if ticket == self.last_attempt or time.monotonic() < self.next_allowed:
            record["reason"] = "already_attempted" if ticket == self.last_attempt else "cooldown"
            return
        device = record["device"]

        def eligible():
            if self.busy(owner):
                record["reason"] = "foreground"
                return False
            if not self.current_ticket(manager, ticket):
                record["reason"] = "stale_or_busy"
                return False
            pool = peek_swap_pool()
            if pool is None or pool.committed_park_id(ticket.session_id) != ticket.park_id:
                record["reason"] = "mapping_changed"
                return False
            self._restoration_demand(manager, ticket, record, pool, device,
                                     record["dense_destination_bytes"], record["context_tokens"])
            if record["eligible"]:
                # The ready worker is committed in the same loop turn.
                self.last_attempt = ticket
            return record["eligible"]

        try:
            await self._flush_when_ready(device, record, eligible)
        except asyncio.CancelledError:
            record["cancelled"] = True
            raise
        except Exception as exc:
            record.update(reason="maintenance_error", error=repr(exc))


diagnostics = RestoreDiagnostics()
