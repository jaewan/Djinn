"""Bounded, worker-local observations for explicit park tickets."""

import asyncio
from collections import deque
from contextlib import contextmanager
from functools import wraps
import logging
import os
import time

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
        if self.mode not in ("off", "shadow"):
            raise ValueError("DJINN_KV_CLOSE_RECLAIM must be off or shadow")
        self.tracing = os.environ.get("DJINN_KV_RESTORE_TRACE", "0") == "1"
        self.records = deque(maxlen=512)
        self.next_forward = {}
        self.foreground = 0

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
            if self.mode == "off" and not self.tracing:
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

    def resident_released(self, manager, closed, device, resident_bytes):
        self.next_forward.pop(closed, None)
        if self.mode != "shadow" or not resident_bytes:
            return
        tickets = [s.park_ticket for s in manager._sessions.values()
                   if s.is_swapped and s.park_origin == "client" and s.park_ticket
                   and s.gpu_id == device]
        record = dict(event="shadow_close", closed=closed, device=device,
                      resident_bytes=resident_bytes, released=time.monotonic(),
                      explicit_tickets=len(tickets), eligible=False)
        if len(tickets) != 1:
            record["reason"] = "requires_one_explicit_ticket"
            self.records.append(record)
            return
        ticket, = tickets
        record["ticket"] = ticket.as_dict()
        asyncio.get_running_loop().call_soon(self.observe_close, manager, ticket, record)

    def observe_close(self, manager, ticket, record):
        from .gpu_serialization import get_gpu_execution_lock, gpu_serialization_enabled
        from .host_swap_pool_v2 import peek_swap_pool
        from .gpu_reservation import get_gpu_reservation_controller
        record["observed"] = time.monotonic()
        try:
            device, sid = record["device"], ticket.session_id
            if (not gpu_serialization_enabled() or torch.cuda.device_count() != 1
                    or torch.cuda.get_allocator_backend() != "native"):
                record["reason"] = "unsupported_worker"
                return
            guard = get_gpu_execution_lock()
            # A released guard can already be promised to a woken waiter.
            if (self.foreground or guard.locked() or
                    any(not w.cancelled() for w in (getattr(guard, "_waiters", None) or ()))):
                record["reason"] = "foreground"
                return
            sess = manager._sessions.get(sid)
            lease = getattr(sess, "_publication_lease", None)
            if (sess is None or sess.park_ticket != ticket or sess.park_origin != "client"
                    or sid in manager._operation_gates or not sess.is_swapped
                    or (lease is not None and (not lease.is_alive or lease.epoch != ticket.lease_epoch))):
                record["reason"] = "stale_or_busy"
                return
            pool = peek_swap_pool()
            if pool is None or pool.committed_park_id(sid) != ticket.park_id:
                record["reason"] = "mapping_changed"
                return
            physical, context = pool.restore_device_bytes(sid)
            destination = max(pool.get_swapped_size_bytes(sid), physical)
            preview = get_gpu_reservation_controller().preview_restore(sid, destination, context)
            free = int(torch.cuda.mem_get_info(device)[0])
            cached = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
            gap = max(0, preview["demand_bytes"] - free)
            record.update(preview, driver_free_bytes=free, cached_bytes=cached, shortfall_bytes=gap)
            record["eligible"] = 0 < gap <= cached
            record["reason"] = ("would_flush" if record["eligible"] else
                                "driver_has_room" if gap == 0 else "insufficient_cache")
        except Exception as exc:
            record.update(reason="observation_error", error=repr(exc))
        finally:
            self.records.append(record)


diagnostics = RestoreDiagnostics()
