"""Experimental single-reader loan at a completed stock decoder layer group.

The opening keeps its placement, next-turn reservation and private PyTorch
tensors. The physical guard stays locked to all ordinary work. Only a pinned
read-only request can enter, once, after a stream fence and a fresh size check.
"""
import asyncio
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
import copy
import json
import os
import threading
import time
import weakref

import torch

_active = None                     # GPU owner loop only
_reader = ContextVar("prefill_handoff_reader", default=None)
GROUP = 4
MIN_TOKENS = 1024


class _AfterGroup(torch.nn.Module):
    def __init__(self, layer, index, checkpoint):
        super().__init__()
        self.layer, self.index, self.checkpoint = layer, index, checkpoint

    def forward(self, *args, **kwargs):
        out = self.layer(*args, **kwargs)
        self.checkpoint(self.index)
        return out


class _PrivateHead(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, hidden):
        return self.head(hidden)


def private_forward(model, checkpoint, *, group=GROUP):
    """Borrow weights; isolate the layer callbacks and last-position head hook."""
    def replace(parent, **children):
        new = copy.copy(parent)
        new._modules = dict(parent._modules, **children)
        return new
    layers = model.model.layers
    groups = torch.nn.ModuleList(
        _AfterGroup(layer, i, checkpoint) if i % group == 0 and i < len(layers) else layer
        for i, layer in enumerate(layers, 1))
    return replace(model, model=replace(model.model, layers=groups), lm_head=_PrivateHead(model.lm_head))


def configured_path():
    value = os.environ.get("DJINN_PREFILL_HANDOFF", "")
    return None if value.strip().lower() in ("", "0", "false", "off", "no") else value


def one_layer_row(directives):
    patches = directives.get("patch") if isinstance(directives, dict) and set(directives) == {"patch"} else None
    if not isinstance(patches, list) or len(patches) != 1 or not isinstance(patches[0], dict):
        return False
    patch = patches[0]
    module = patch.get("module")
    positions = patch.get("positions")
    return (isinstance(module, str) and module.startswith("model.layers.")
            and module[len("model.layers."):].isdigit()
            and isinstance(positions, list) and len(positions) == 1 and type(positions[0]) is int)


def current():
    return _active


def is_reader():
    return _reader.get() is asyncio.current_task()


class Window:
    def __init__(self, session, model, device, path, *, owner_baseline=None, owner_deadline=None):
        self.session, self.model, self.device, self.path = session, model, device, path
        self.loop = asyncio.get_running_loop()
        self.owner = asyncio.current_task()
        self.pending = None
        self.owner_baseline = owner_baseline
        self.owner_deadline = owner_deadline
        self.peak_before_loan = None
        self.reset_after_loan = False
        self.owner_peak_bytes = None
        self.requested = threading.Event()
        self.finished_loan = threading.Event()
        self.used = False
        group = int(os.environ.get('DJINN_PREFILL_HANDOFF_GROUP', str(GROUP)))
        if group not in (1, 2, 4):
            raise ValueError('handoff interval must be one, two or four layers')
        self.record = dict(owner=session, start=time.monotonic(), group_layers=group, attempts=[])
        # The overlay borrows the owning window; a bound method would create
        # a cycle retaining all model weights until a cyclic collection.
        owner = weakref.proxy(self)
        def checkpoint(index):
            owner.checkpoint(index)
        self.forward = private_forward(model, checkpoint, group=group)

    @contextmanager
    def open(self):
        global _active
        if _active is not None:
            raise RuntimeError("nested prefill handoff window")
        _active = self
        try:
            yield
        finally:
            _active = None
            if self.pending is not None:
                _, ready, _, _, _ = self.pending
                if not ready.done():
                    ready.set_result(False)
            if self.used and self.reset_after_loan:
                try:
                    from .completion_safe_launch import assert_gpu_completion_known
                    from .cuda_memory_snapshot import allocator_counters
                    assert_gpu_completion_known()
                    peak_after = allocator_counters(self.device).peak_allocated
                    self.owner_peak_bytes = max(0, max(self.peak_before_loan, peak_after) - self.owner_baseline)
                    self.record.update(owner_baseline_bytes=self.owner_baseline,
                                       owner_peak_before_loan=self.peak_before_loan,
                                       owner_peak_after_loan=peak_after,
                                       owner_transient_peak_bytes=self.owner_peak_bytes)
                except Exception:
                    pass  # Unknown telemetry retains the conservative shape fallback.
            self.record["end"] = time.monotonic()
            if self.path and self.path != "1":
                with open(self.path, "a", encoding="utf8") as file:
                    file.write(json.dumps(self.record) + "\n")

    def checkpoint(self, index):
        if self.finished_loan.is_set():
            return
        # Bound submission lookahead even when the CPU gets far ahead of the
        # GPU. Waiting on this stream event leaves the intake loop available.
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream())
        event.synchronize()
        if self.requested.is_set():
            resume = threading.Event()
            self.loop.call_soon_threadsafe(self._grant, index, resume)
            resume.wait()
            from .completion_safe_launch import assert_gpu_completion_known
            assert_gpu_completion_known()

    def _grant(self, index, resume):
        pending = self.pending
        if pending is None:
            resume.set()
            return
        attempt, ready, fits, deadline, _ = pending
        attempt['candidate_layer'] = index
        try:
            allowed = not ready.done() and time.monotonic() < deadline and fits(attempt)
        except Exception:
            allowed = False
        if allowed and self.owner_baseline is not None:
            try:
                from .cuda_memory_snapshot import allocator_counters
                from .gpu_reservation import get_gpu_reservation_controller
                # The opener still owns the stream. Preserve the first segment
                # for its shape estimate and for the worker-wide high-water.
                self.peak_before_loan = allocator_counters(self.device).peak_allocated
                get_gpu_reservation_controller().observe_handoff_cut(self.device, attempt["free_bytes"])
            except Exception:
                self.peak_before_loan = None
        # Capacity and allocator queries can block the loop past the deadline.
        cut_ready = time.monotonic()
        if not allowed or cut_ready >= deadline:
            if not ready.done():
                ready.set_result(False)
            self.pending = None
            self.requested.clear()
            resume.set()
            return
        attempt.update(layer=index, cut_ready=cut_ready)
        self.pending = (attempt, ready, fits, deadline, resume)
        ready.set_result(True)

    @asynccontextmanager
    async def borrow(self, session, deadline, fits):
        if (self.used or self.pending is not None or session == self.session
                or not deadline or deadline <= time.monotonic()):
            yield False
            return
        ready = self.loop.create_future()
        attempt = dict(peer=session, arrived=time.monotonic())
        self.record["attempts"].append(attempt)
        self.pending = (attempt, ready, fits, deadline, None)
        self.requested.set()
        try:
            done, _ = await asyncio.wait((ready,), timeout=max(0., deadline-time.monotonic()))
            entered = time.monotonic()
            granted = bool(done) and ready.result() and entered < deadline
        except BaseException:
            self._retire(ready)
            raise
        if not granted:
            self._retire(ready)
            yield False
            return
        self.used = True
        attempt["granted"] = entered
        token = _reader.set(asyncio.current_task())
        try:
            yield True
        finally:
            _reader.reset(token)
            self._retire(ready)

    def _retire(self, ready):
        if self.pending is None or self.pending[1] is not ready:
            return
        attempt, _, _, _, resume = self.pending
        self.pending = None
        self.requested.clear()
        if resume is None:
            return
        if self.used:
            if self.peak_before_loan is not None:
                try:
                    from .completion_safe_launch import assert_gpu_completion_known
                    assert_gpu_completion_known()
                    torch.cuda.reset_peak_memory_stats(self.device)
                    self.reset_after_loan = True
                except Exception:
                    pass
            attempt["released"] = time.monotonic()
            self.finished_loan.set()
        resume.set()


def physical_fit(device, required, margin, attempt):
    free = int(torch.cuda.mem_get_info(device)[0])
    attempt.update(free_bytes=free, required_bytes=int(required), margin_bytes=int(margin))
    return free >= required + margin


def read_workspace(pairs, donor_bytes):
    # Both backends require scratch for host H2D + combined K/V, the complete
    # donor row, and a fixed conservative allowance for short-suffix temporaries.
    return (256 << 20) + 2 * sum(t.nbytes for t in pairs[0]) + donor_bytes


def owner_can_yield(window, deadline, attempt, reader_budget_seconds):
    """Conservative remaining-work screen; the opener keeps its reservation."""
    if not deadline:
        return False
    now = time.monotonic()
    completed = attempt['candidate_layer']
    layers = len(window.model.model.layers)
    elapsed = now - window.record['start']
    remaining = 2 * elapsed * max(0, layers - completed) / completed
    attempt.update(owner_remaining_estimate_ms=1000 * remaining,
                   owner_slack_ms=1000 * (deadline - now))
    return now + remaining + reader_budget_seconds < deadline
