"""
Djinn Server - Main server component for disaggregated GPU cluster.

Manages:
- GPU resource discovery and allocation
- Network transport initialization
- Control plane for coordination
- Remote computation execution
"""

import asyncio
import logging
import os
import sys
import struct
import json
import math
import queue
import numpy as np
import time
import uuid
import concurrent.futures
from dataclasses import dataclass
from functools import cached_property
from contextlib import nullcontext
from typing import Dict, List, Optional, Any

import torch

from ..core.coordinator import DjinnCoordinator, CoordinatorConfig
from .capability_provider import CapabilityProvider
from ..core.metadata_types import ResultMetadata, ErrorMetadata, create_result_metadata, create_error_metadata
from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.wire.transport.protocol import MessageType
from djinn.wire.response_framing import (
    RESPONSE_CHUNK_BYTES,
    RESPONSE_CLOSE_TIMEOUT_SECONDS,
    abort_response,
    write_bounded_response,
)
from ..backend.runtime.unified_vmu import get_vmu, peek_vmu
from .qos import BasicQosScheduler, QoSClass
from .session_manager import get_session_manager, SessionLeaseInvalid
from .multi_tenant.kv_session_manager import (
    cleanup_existing_kv_resources, get_kv_session_manager, peek_kv_session_manager,
)
from .memory_metrics import get_metrics
from .diagnostics_server import DiagnosticsServer
from .restore_diagnostics import diagnostics as restore_diagnostics
from .architecture_registry import get_architecture_registry
from .kv_cache_estimator import (
    build_transformer_kv_spec,
    kv_bytes_per_token,
    normalize_config_sources,
)

logger = logging.getLogger(__name__)


def request_lifetime_v1_enabled() -> bool:
    return os.environ.get("DJINN_REQUEST_LIFETIME_V1", "0") == "1"


from .completion_safe_launch import (  # noqa: E402  single implementation
    await_uninterruptibly as _await_uninterruptibly,
)


class V1OutputAdmissionRefused(RuntimeError):
    """Retained output did not fit its device or host budget.

    Raised before the copy is made, so the request refuses cleanly instead of
    allocating first and discovering the overage afterwards.
    """


def _v1_session_arena_span(vmu) -> Optional[tuple]:
    """Byte span of the VMU Data slab, or None when it has none yet.

    Every per-session arena is a byte range of this one slab. Reads ``buffer``
    rather than the ``slab`` property on purpose: the property lazily allocates
    the whole segment, and asking a question about a response must never reserve
    HBM as a side effect.

    A span rather than a base pointer because identity is not enough. A tensor
    that shares the slab's ``StorageImpl`` is caught by either test, and that is
    what ``DataSegment.get_session_view`` produces today. But slab memory can
    also be re-wrapped in a *separate* storage -- ``torch.frombuffer``,
    ``from_numpy``, ``set_()`` onto an externally wrapped storage -- which
    aliases the arena while comparing unequal. Such a response reads back as
    whatever the arena's next owner wrote. Overlap is the property that actually
    matters, and it costs the same to test.
    """
    segment = getattr(vmu, 'data_segment', None)
    buffer = getattr(segment, 'buffer', None)
    if buffer is None:
        return None
    try:
        storage = buffer.untyped_storage()
        base = int(storage.data_ptr())
        return base, base + int(storage.nbytes())
    except Exception:  # pragma: no cover - defensive against exotic storages
        return None


def _v1_view_signature(tensor):
    """Identity of one exact view: same signature means one shared copy."""
    return (int(tensor.data_ptr()), tuple(tensor.size()), tuple(tensor.stride()),
            tensor.dtype, str(tensor.device))


#: Distinguishes "no retained value supplied" from a value that is legitimately
#: None, so the charge falls back to the plan only when it truly has nothing.
_V1_NO_VALUE = object()


class _V1DetachPlan:
    """What a response must copy to survive its session's arena release.

    Built before any allocation so the retained-output charge can be admitted
    or refused against the real figure, rather than against a storage-level
    estimate that disagreed with what the copy actually allocated.
    """

    def __init__(self, arena_span: Optional[tuple], conservative: bool):
        self.arena_span = arena_span
        self.conservative = conservative
        self.views: Dict[tuple, None] = {}
        self.cuda_bytes = 0
        self.host_bytes = 0
        # CUDA events recorded after the copies, one per device, to be
        # synchronized OFF the event loop by _fence_detached_outputs.
        self.fence_events: List[Any] = []
        # Filled in by _detach_v1_output: the tensors it actually allocated.
        # The charge is admitted against these and must be committed against
        # exactly these -- not against every tensor in the response, most of
        # which the reservation never covered.
        self.copied_tensors: List[Any] = []

    def needs_copy(self, tensor) -> bool:
        if self.conservative:
            # Origin cannot be established without a VMU, so fail towards
            # independence: an aliased response presented as detached is the
            # failure this whole package exists to prevent.
            return True
        if self.arena_span is None:
            return False
        arena_lo, arena_hi = self.arena_span
        try:
            storage = tensor.untyped_storage()
            low = int(storage.data_ptr())
            high = low + int(storage.nbytes())
        except Exception:  # pragma: no cover
            return True
        return high > arena_lo and low < arena_hi

    def add(self, tensor) -> None:
        signature = _v1_view_signature(tensor)
        if signature in self.views:
            # The same view reached twice (a tuple and a dict both holding it)
            # gets one copy and keeps its alias identity, instead of silently
            # becoming two independent tensors charged as one.
            return
        self.views[signature] = None
        nbytes = tensor.numel() * tensor.element_size()
        if tensor.device.type == 'cuda':
            self.cuda_bytes += nbytes
        else:
            self.host_bytes += nbytes

    def __bool__(self) -> bool:
        return bool(self.views)


def _walk_v1_tensors(value, visit):
    """Apply ``visit`` to every tensor in a response, rebuilding containers."""
    if torch.is_tensor(value):
        return visit(value)
    if isinstance(value, dict):
        return {key: _walk_v1_tensors(item, visit) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_walk_v1_tensors(item, visit) for item in value)
    if isinstance(value, list):
        return [_walk_v1_tensors(item, visit) for item in value]
    return value


def _model_step_metadata_footprint(response, segments):
    """Conservatively charge retained Python objects and wire control bytes.

    Tensor backing is charged by the existing output owner; count only the
    small tensor wrappers here. Shared Python objects are counted once per
    reply, and storage held by a memoryview is covered by that output owner.
    """
    total, seen = 0, set()
    stack = [response, segments, segments.parts, segments.owners]
    while stack:
        value = stack.pop()
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)
        total += sys.getsizeof(value)
        if torch.is_tensor(value):
            continue
        if isinstance(value, dict):
            stack.extend(value.keys())
            stack.extend(value.values())
        elif isinstance(value, (tuple, list)):
            stack.extend(value)
    return total


def _v1_retained_footprint(value, plan: "_V1DetachPlan") -> tuple:
    """Bytes a retained response actually occupies, as (cuda, host).

    The charge used to cover only what detachment would COPY, and returned
    early when the plan copied nothing. That misses the common case: an
    ordinary forward's largest tensor is its logits, which the caching
    allocator already owns, so no copy is needed -- and it is then held for the
    whole retention window, unaccounted. Avoiding an unnecessary copy is right;
    excluding the payload from the budget is not, because the design requires
    continuous ownership and accounting of every retained payload.

    Unique storage only. Two views of one allocation cost one allocation, and
    charging each would refuse owners that fit. A tensor the plan will copy is
    counted at its own size, because the copy is a fresh compact allocation
    rather than a share of the arena it came from.
    """
    cuda = host = 0
    seen = set()

    def visit(tensor):
        nonlocal cuda, host
        try:
            if plan.needs_copy(tensor):
                # Becomes its own allocation; the arena storage it aliases now
                # is not what will be retained.
                nbytes = int(tensor.numel()) * int(tensor.element_size())
                key = ("copy", id(tensor))
            else:
                storage = tensor.untyped_storage()
                key = (tensor.device.type, tensor.device.index, storage.data_ptr())
                nbytes = int(storage.nbytes())
            if key in seen:
                return tensor
            seen.add(key)
            if tensor.device.type == "cuda":
                cuda += nbytes
            else:
                host += nbytes
        except Exception:  # pragma: no cover - an exotic tensor is not chargeable
            logger.debug("Could not size a retained tensor", exc_info=True)
        return tensor

    _walk_v1_tensors(value, visit)
    return cuda, host


def _plan_v1_detach(value, vmu) -> _V1DetachPlan:
    """Decide which parts of a response actually alias session storage."""
    conservative = vmu is None
    plan = _V1DetachPlan(
        None if conservative else _v1_session_arena_span(vmu), conservative)

    def visit(tensor):
        if plan.needs_copy(tensor):
            plan.add(tensor)
        return tensor

    _walk_v1_tensors(value, visit)
    return plan


def _detach_v1_output(value, plan: Optional[_V1DetachPlan] = None):
    """Make a response independent of session storage, copying only what must be.

    The previous implementation cloned every tensor unconditionally and
    synchronized once per CUDA tensor. That copied the largest object in a
    forward -- the logits, which the caching allocator already owns and which no
    arena release can invalidate -- and duplicated aliased views into separate
    tensors while charging for one. Here:

    * only tensors aliasing the VMU Data slab are copied;
    * identical views share one copy, so aliasing survives detachment; and
    * a single synchronize per device fences all of them together.

    ``plan`` is the pre-admitted plan from ``_plan_v1_detach``; passing None
    rebuilds it, which is the conservative copy-everything path used when no
    VMU can vouch for a tensor's origin.
    """
    caller_fences = plan is not None
    if plan is None:
        plan = _plan_v1_detach(value, None)
    if not plan:
        return value
    plan.copied_tensors = []
    plan.fence_events = []
    copies: Dict[tuple, Any] = {}
    devices = set()

    def visit(tensor):
        signature = _v1_view_signature(tensor)
        if signature not in plan.views:
            return tensor
        existing = copies.get(signature)
        if existing is not None:
            return existing
        # clone() allocates this view's own elements, not the slab storage it
        # happens to sit inside, so the copy is the size of the response rather
        # than the size of the arena.
        detached = tensor.detach().clone()
        copies[signature] = detached
        plan.copied_tensors.append(detached)
        if detached.device.type == 'cuda':
            devices.add(detached.device)
        return detached

    result = _walk_v1_tensors(value, visit)
    for device in devices:
        # One fence per device for every copy issued on it. Fencing per tensor
        # serialized the host against each copy in turn for no added safety.
        #
        # An event on the current stream, not ``torch.cuda.synchronize(device)``:
        # a device-wide synchronize waits on every stream on the card, including
        # other tenants' work, so collapsing N per-tensor stream fences into one
        # device fence trades a smaller count for a much wider scope -- a bad
        # trade on a shared GPU, which is the deployment. The copies above were
        # issued on this stream, so an event recorded here fences exactly them.
        event = torch.cuda.Event()
        with torch.cuda.device(device):
            event.record(torch.cuda.current_stream(device))
        if caller_fences:
            # The caller awaits _fence_detached_outputs, which synchronizes on
            # an executor thread. Waiting here would block the event loop --
            # the exact cost this package exists to reduce.
            plan.fence_events.append(event)
        else:
            event.synchronize()
    return result


async def _fence_detached_outputs(events) -> None:
    """Wait for detachment copies to land without blocking the event loop.

    Callers must await this through ``_await_uninterruptibly``: a cancel that
    lands here otherwise abandons the wait with the copy still in flight, and a
    close then frees the arena underneath it -- the hazard the restore join
    guards against, in the D2D direction. The watchdog makes a stuck fence
    visible rather than a silently occupied executor thread.
    """
    if not events:
        return
    from .completion_safe_launch import _fence_watchdog
    loop = asyncio.get_running_loop()

    def synchronize(event):
        with _fence_watchdog(f"detach:{id(event):x}"):
            event.synchronize()

    for event in events:
        await loop.run_in_executor(None, synchronize, event)


@dataclass
class _V1RequestRecord:
    key: tuple
    hold: Any
    owner: Optional[asyncio.Task] = None
    # The submitting handler owns rollback until the task actually enters its
    # coroutine. Task.cancel() before that point runs no coroutine finalizer.
    owner_started: bool = False
    prestart_finalized: bool = False
    terminal: Optional[asyncio.Future] = None
    self_finalizing: bool = False
    # Set by the total-deadline timer so the resulting cancellation is reported
    # as a deadline, not as an anonymous revocation.
    deadline_expired: bool = False
    deadline_handle: Optional[Any] = None

    def cancel_deadline(self) -> None:
        handle, self.deadline_handle = self.deadline_handle, None
        if handle is not None:
            handle.cancel()


def _input_token_count(inputs) -> int:
    ids = inputs.get('input_ids') if isinstance(inputs, dict) else None
    try:
        return int(ids.shape[-1]) if ids is not None and getattr(ids, 'ndim', 0) >= 1 else 0
    except Exception:
        return 0


def _kv_new_buffer_bytes(result, request_cache) -> int:
    """Bytes of KV buffers the step allocated that stay with the session.

    Counted from the produced cache's storages that were not already backing the
    request cache (first prefill or growth), including reserved capacity.
    """
    try:
        produced = getattr(result, 'past_key_values', None)
        if produced is None and isinstance(result, dict):
            produced = result.get('past_key_values')
        from .kv_append import storage_set, resident_bytes_of
        before = storage_set(request_cache)
        return resident_bytes_of(produced, exclude=before)
    except Exception:
        return 0


class _StepAdmission:
    __slots__ = ("step_tokens", "step_context", "generation_steps", "batch_size",
                 "step_kv", "next_tokens", "reservation_kwargs")

    def __init__(self, **values):
        for key, value in values.items():
            setattr(self, key, value)


def _capture_persistent_bytes(model, inputs, step_tokens, batch_size) -> int:
    """Bytes the request's capture directives will persist (hidden-size activations)."""
    directives = inputs.get('_activation_directives') if isinstance(inputs, dict) else None
    captures = (directives or {}).get('capture') or [] if isinstance(directives, dict) else []
    if not captures or not step_tokens:
        return 0
    config = getattr(model, 'config', None)
    hidden = getattr(config, 'hidden_size', None)
    try:
        elem = next(model.parameters()).element_size()
    except (AttributeError, StopIteration, TypeError):
        return 0
    if type(hidden) is not int or hidden <= 0:
        return 0
    total = 0
    for item in captures:
        positions = item.get('positions') if isinstance(item, dict) else None
        rows = len(positions) if isinstance(positions, (list, tuple)) else step_tokens
        total += batch_size * rows * hidden * elem
    return total


def _plan_step_admission(controller, model, inputs, session_id, execution_phase,
                         fingerprint=None, device=0, last_token_only=False,
                         read_only_probe=False) -> "_StepAdmission":
    """Admission arithmetic for one model step (pure apart from floor registration).

    * KV: an exact replay of this request's cache updates (kv_append.growth_split):
      the coexisting copy of a regrow (or a stock torch.cat image) is transient
      and goes into required_bytes; only the net persistent change is admitted
      as persistent_bytes. An in-place append costs neither.
    * Workspace: the controller's estimate for this shape, raised to the model's
      geometry floor (eager attention) and to a generation logits floor.
    * Next turn: the forecast turn length (controller.next_turn_tokens) replayed
      from the pre-step cache through this step, plus that turn's workspace,
      is this session's own_turn_workspace.
    """
    from .kv_append import kv_tokens
    from .split_kv import SplitForward, profile as split_profile
    past = inputs.get('past_key_values')
    step_tokens = _input_token_count(inputs)
    step_context = past.get_seq_length() if type(past) is SplitForward else kv_tokens(past)
    gen_params = inputs.get('_generation_params') or {}
    generation_steps = (gen_params.get('max_new_tokens', 50)
                        if isinstance(gen_params, dict) and gen_params else 1)
    ids = inputs.get('input_ids')
    batch_size = int(ids.shape[0]) if getattr(ids, 'ndim', 0) == 2 else 1
    turn_forecast = getattr(controller, 'next_turn_tokens', None)
    next_tokens = (turn_forecast(session_id, execution_phase, step_tokens, step_context)
                   if callable(turn_forecast) else max(1, step_tokens))
    from .kv_append import KVGrowth, growth_split, step_and_turn_after
    step_kv = after = None
    if step_tokens and type(past) is SplitForward:
        base = past.state.opening.length
        tail = step_context - base
        step_kv = split_profile(model, base, tail, step_tokens)
        if read_only_probe:
            step_kv = KVGrowth(step_kv.transient, 0, 0)
        else:
            after = split_profile(model, base, tail + step_tokens, next_tokens)
    elif step_tokens and read_only_probe:
        # The physical peak must fit. A probe never publishes suffix KV or
        # acquires a reservation for a hypothetical next turn.
        from .probe_kv import ProbeKV
        if isinstance(past, ProbeKV):
            step_kv = KVGrowth(past.scratch_bytes(), 0, 0)
        else:
            stock = growth_split(past, step_tokens, model=model, batch_size=batch_size,
                                 generation_steps=generation_steps)
            if stock is not None:
                step_kv = KVGrowth(stock.peak, 0, stock.first)
    elif step_tokens:
        both = step_and_turn_after(past, step_tokens, next_tokens, model=model,
                                   batch_size=batch_size, generation_steps=generation_steps)
        if both is not None:
            step_kv, after = both
    register_floor = getattr(controller, 'register_workspace_floor', None)
    if callable(register_floor) and fingerprint is not None:
        from .workspace_floor import workspace_floor_fn
        floor_fn = workspace_floor_fn(model)
        if floor_fn is not None:
            register_floor(fingerprint, floor_fn)
    estimate = getattr(controller, 'workspace_estimate', None)
    required_workspace = (estimate(execution_phase, step_tokens, step_context)
                          if callable(estimate) and step_tokens
                          else controller.workspace_bytes(execution_phase))
    # Logit rows are a property of the request, not of the shape: one row when
    # the output head runs on the last position only, else every position.
    from .workspace_floor import logits_bytes, sdpa_workspace_floor_fn
    sdpa_floor = sdpa_workspace_floor_fn(model)
    if sdpa_floor is not None and step_tokens:
        rows = 1 if last_token_only else step_tokens
        floor_now = sdpa_floor(step_tokens, step_context, batch_size)
        if floor_now is not None:
            required_workspace = max(required_workspace,
                                     floor_now + logits_bytes(model, rows, batch_size))
    if inputs.get('_generation_params'):
        from .generation_workspace import generation_workspace_floor
        known_logits = generation_workspace_floor(model, inputs, inputs['_generation_params'])
        if known_logits is not None:
            # A request-shaped lower bound prevents obvious full-logit
            # underestimates, but cannot prove the total forward fits.
            required_workspace = max(required_workspace, known_logits)
    # Activation captures become durable state during the forward; admit their
    # bytes here as durable growth (never part of, or consuming, a guarantee;
    # every guaranteed session stays covered), so a refusal happens before
    # launch, where pressure parking can help. The capture sites draw on this
    # admitted budget and check anything beyond it in full.
    capture_bytes = _capture_persistent_bytes(model, inputs, step_tokens, batch_size)
    # Each hook keeps a private snapshot until the forward has succeeded.
    # The staging and durable copies coexist during publication.
    capture_staging = capture_bytes
    reservation_kwargs = dict(phase=execution_phase or "unknown",
                              required_bytes=required_workspace + capture_staging
                              + (0 if step_kv is None else step_kv.transient),
                              persistent_bytes=0 if step_kv is None else max(0, step_kv.persistent),
                              durable_bytes=capture_bytes,
                              device=device, session_id=session_id)
    if step_kv is not None and not read_only_probe:
        # What a guaranteed session's consumption is judged on: this request's
        # KV-only transient and the tokens it appends.
        reservation_kwargs['step_shape'] = (step_kv.transient,
                                            step_tokens + generation_steps - 1)
    if after is not None and callable(estimate) and session_id:
        # The session's next turn as it will run after this step is published.
        next_context = step_context + step_tokens + generation_steps - 1
        workspace = max(estimate('decode', 1, next_context),
                        estimate('prefill', next_tokens, next_context))
        if sdpa_floor is not None:
            next_floor = sdpa_floor(next_tokens, next_context, batch_size)
            if next_floor is not None:
                workspace = max(workspace, next_floor + logits_bytes(
                    model, 1 if last_token_only else next_tokens, batch_size))
        reservation_kwargs['next_turn'] = (
            workspace + after.transient, max(0, after.persistent),
            after.transient, next_tokens + generation_steps - 1)
        # A new session is admitted only if its next turn is guaranteed too.
        reservation_kwargs['require_next'] = step_context == 0
    return _StepAdmission(step_tokens=step_tokens, step_context=step_context,
                          generation_steps=generation_steps, batch_size=batch_size,
                          step_kv=step_kv, next_tokens=next_tokens,
                          reservation_kwargs=reservation_kwargs)


def _next_turn_kv(produced_kv, next_tokens, model=None, batch_size=1, generation_steps=1):
    """KV profile of the session's forecast next turn from its produced cache.

    The next forward receives a request-private wrapper with the append update
    (a legacy tuple included), so replay it as that wrapper.
    """
    from .kv_append import bound_append, growth_split
    probe = produced_kv
    if not bound_append(produced_kv):
        try:
            probe = _request_private_session_kv(produced_kv)
        except (TypeError, ValueError, ImportError):
            probe = produced_kv
    return growth_split(probe, max(1, int(next_tokens)), model=model, batch_size=batch_size,
                        generation_steps=max(1, int(generation_steps)))


def _workspace_from_peak(measured_peak, forecast_growth):
    """Transient workspace to learn from a step that reserved KV separately.

    Unknown telemetry stays unknown. ``learned + forecast == peak`` whenever
    the forecast does not exceed the peak.
    """
    if measured_peak is None:
        return None
    if forecast_growth is None:
        return measured_peak
    return measured_peak - min(max(0, int(forecast_growth)), measured_peak)


def _is_missing_state(exc) -> bool:
    """True for PersistentStateStore._require's lookup miss ("state <id> not found")."""
    import re
    message = exc.args[0] if getattr(exc, "args", None) else ""
    return isinstance(message, str) and re.fullmatch(r"state \S+ not found", message) is not None


def _request_private_session_kv(cache_obj, lend_append: bool = True):
    """Fork supported cache metadata without copying its immutable prefix.

    Transformers 4.44.2 DynamicCache.update appends by replacing each layer's
    tensor with torch.cat's result. Its lists and seen-token counter, however,
    are mutable. Lending the authoritative wrapper to a forward therefore
    changes session state even if that request is cancelled before publication.
    A fresh wrapper and fresh lists isolate those replacements while the old
    tensors remain shared, read-only inputs. The existing publication boundary
    alone may install the completed candidate as authoritative session state.

    Immutable legacy tuple-of-tensor-pairs remains the ordinary legacy input
    contract. This is not a generic cache clone: static/sliding/offloaded caches,
    subclasses, patched update methods and unqualified dependency versions may
    write shared prefix storage in place and require a separate ownership
    adapter. Refuse them rather than copying an entire cache or shallow-copying
    unknown mutable state. Models that directly write legacy prefix tensors are
    outside this read-only-prefix contract as well.
    """
    import transformers
    from transformers.cache_utils import DynamicCache
    from .kv_append import enabled as append_enabled

    if type(cache_obj) is tuple:
        if not all(type(pair) is tuple and len(pair) == 2
                   and all(torch.is_tensor(tensor) for tensor in pair)
                   for pair in cache_obj):
            raise TypeError("legacy session KV requires immutable tensor-pair tuples")
        if (not lend_append or not append_enabled() or not cache_obj
                or transformers.__version__ != "4.44.2"):
            return cache_obj
        # A first prefill without a cache returns a legacy tuple (4.44.2
        # return_legacy_cache), so the session's KV starts as one. Present it
        # to the forward as a request-private DynamicCache with the append
        # update (no copy): its first append copies into owned buffers (the
        # stock cost), and the published candidate is then a DynamicCache
        # whose later appends can go in place. Fill the lists and the
        # seen-token counter before installing the update.
        keys = [pair[0] for pair in cache_obj]
        values = [pair[1] for pair in cache_obj]
        lengths = set()
        for key, value in zip(keys, values):
            if (key.ndim != 4 or value.shape != key.shape
                    or value.device != key.device or value.dtype != key.dtype):
                # Only a [B, H, L, D] key/value layout is wrapped; any other
                # legacy tuple keeps the previous read-only pass-through.
                return cache_obj
            lengths.add(key.shape[-2])
        if len(lengths) != 1:
            return cache_obj
        private = DynamicCache()
        private.key_cache = keys
        private.value_cache = values
        private._seen_tokens = lengths.pop()
        from .kv_append import lend
        lend(private)
        return private

    if transformers.__version__ != "4.44.2" or type(cache_obj) is not DynamicCache:
        raise TypeError(
            "session KV isolation supports legacy tuples and exact "
            "transformers==4.44.2 DynamicCache only")
    from .kv_append import bound_append, lend
    update_func = getattr(cache_obj.update, "__func__", None)
    if update_func is not DynamicCache.update and not bound_append(cache_obj):
        raise TypeError("a modified DynamicCache update has no prefix-isolation contract")
    keys = getattr(cache_obj, "key_cache", None)
    values = getattr(cache_obj, "value_cache", None)
    if type(keys) is not list or type(values) is not list or len(keys) != len(values):
        raise ValueError("authoritative DynamicCache has malformed layer lists")
    lengths = set()
    for key, value in zip(keys, values):
        if (not torch.is_tensor(key) or not torch.is_tensor(value)
                or key.ndim != 4 or value.shape != key.shape
                or value.device != key.device or value.dtype != key.dtype):
            raise ValueError("authoritative DynamicCache has malformed key/value geometry")
        lengths.add(key.shape[-2])
    if len(lengths) > 1:
        raise ValueError("authoritative DynamicCache contains a partial layer update")
    seen = getattr(cache_obj, "_seen_tokens", None)
    if type(seen) is not int or seen < 0:
        raise ValueError("authoritative DynamicCache has an invalid seen-token counter")

    private = DynamicCache()
    private.key_cache = list(keys)
    private.value_cache = list(values)
    private._seen_tokens = seen
    # Append into Djinn-owned buffers (kv_append). Each append writes into
    # reserved capacity only if, atomically at write time, the buffer is owned
    # and no view has ever been extended past this one (its write extent);
    # otherwise it copies into a fresh owned buffer (stock cost). The update is
    # bound by weak reference, so there is no reference cycle.
    if lend_append:
        lend(private)
    return private


def _forget_frames(exc):
    """Drop the traceback of an exception that outlives its ``except``, and of
    every exception reachable from it through ``__cause__`` / ``__context__``.

    A refusal kept in a local (to retry, or to answer with later) references
    its traceback, whose frames include the very frame that holds it: a cycle
    only the cyclic GC can free, which pins everything that frame holds (the
    request's inputs and its forward's output, i.e. a session's whole KV).
    gap_20261201 d-gap6: five such frames pinned 5 GB while admission refused
    for want of that memory. The refusal's data (code, sizes) is kept.
    """
    pending, seen = [exc], set()
    while pending:
        item = pending.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        item.__traceback__ = None
        pending.extend((item.__cause__, item.__context__))
        pending.extend(getattr(item, 'exceptions', ()) or ())     # exception groups
    return None


#: Stands in for a finished restore task (see _execute_model_impl).
_RESTORE_ATTEMPTED = object()


def _server_parked(session) -> bool:
    """The session's park was the server's own (pressure or idle), never the client's."""
    return getattr(session, 'park_origin', None) in ('pressure', 'idle')


def _client_ticket_outstanding(session) -> bool:
    """A client's background park that did not move the KV (refused, failed,
    stale, cancelled, indeterminate) left the client holding a ticket its next
    COMPUTE presents and gets an explicit answer for. A server park would
    supersede that ticket (STALE_PARK_TICKET on a valid client flow), so such a
    session is not a server-park victim until its next publish clears the record.
    A 'moved' record, or one from a server-initiated park, certifies nothing a
    client holds."""
    record = getattr(session, 'background_park', None)
    return (record is not None and record[1] != 'moved'
            and getattr(session, 'park_origin', None) == 'client')


def _lease_park_check(manager, sid):
    """(reason, epoch): why ``sid``'s lease forbids a server-initiated park now
    (reason None: an ACTIVE protected session with no live hold, borrow or
    obligation). Shared by pressure and idle parking."""
    from .session_manager import SessionState
    with manager.lock:
        lease = manager.sessions.get(sid)
        reason = ('lease_inactive' if lease is None or lease.state is not SessionState.ACTIVE or lease.is_expired
                  else 'unprotected' if not lease.protected_v1
                  else 'request_in_flight' if any(not hold.released for hold in lease.request_holds.values())
                  else 'borrows_or_obligations' if lease.resource_borrows or lease.terminal_obligations
                  else None)
        return reason, (None if reason is not None else lease.epoch)


def _existing_activity_session(sid):
    sessions = getattr(peek_kv_session_manager(), '_sessions', None)
    if sessions is not None and isinstance(sid, str):
        return sessions.get(sid)
    return None


def _last_session_activity(session, wall_to_monotonic):
    # Request/phase activity uses a monotonic clock. Older or externally created
    # KV sessions have only a wall-clock last_access; convert that fallback once
    # per selection rather than comparing timestamps from different clocks.
    last = getattr(session, 'last_activity_monotonic', None)
    return last if last is not None else (getattr(session, 'last_access', 0.0) or 0.0) + wall_to_monotonic


def _drop_probe_kv(result) -> None:
    """Release a probe's unpublished KV copy held by the model output (step 4c)."""
    if isinstance(result, dict) and 'past_key_values' in result:
        result['past_key_values'] = None
    elif hasattr(result, 'past_key_values'):
        try:
            result.past_key_values = None
        except Exception:  # pragma: no cover - immutable output types
            pass


def _bind_session_kv(inputs: Dict, kv_session, *, restore_attempted: bool,
                     prompt_mode: str = "delta", strict_session: bool = False,
                     lend_append: bool = True, parked_prefix=None):
    """Attach authoritative KV to a continuation, reconciled against its history.

    A tool result commonly contains several tokens and is therefore classified
    as prefill, but it is still a continuation of the named session. Restricting
    KV attachment to one-token decode silently reset context at every tool turn.

    Attaching the cache is only half the contract, though, and the missing half
    was silent and expensive. ``past_key_values`` means "these tokens come
    AFTER the cached ones", so a client that restates the whole conversation --
    the natural shape, and what every OpenAI-style client sends -- had its
    prompt appended behind the copy already in the cache. The model then
    answered a doubled context, and each turn re-prefilled everything, so
    reusing state cost MORE than recomputing it.

    The session knows exactly which tokens its cache covers, so this is settled
    by comparison, not by heuristics: if the request's prompt begins with the
    session's recorded history, the cached prefix is trimmed off and only the
    genuinely new tokens are fed. ``prompt_mode`` says what the client claims
    to be sending -- "delta" (new tokens only, the historical default) or
    "full" (the whole conversation every turn). It changes only what a
    divergence means: under "full" a prompt that does not extend the history is
    a mismatch and is refused, because computing on the wrong context is worse
    than failing; under "delta" it is simply a delta and passes through.
    """
    cache_obj = kv_session.kv_cache if parked_prefix is None else parked_prefix
    if strict_session and "past_key_values" in inputs:
        return _continuation_error(
            kv_session, "SESSION_CONTEXT_UNSUPPORTED", "client_supplied_cache",
            "cannot use a client-supplied cache in a managed session")
    # A failed first admission increments the manager's lookup counter but
    # never produces KV. Retrying it is still a first forward, not a lost
    # continuation. Older/foreign state objects lacking explicit history keep
    # the conservative legacy rule; real KVSession instances track actual KV.
    had_kv = getattr(kv_session, "had_authoritative_kv", None)
    if had_kv is None:
        had_kv = int(getattr(kv_session, "step_count", 0)) > 1
    cache_expected = bool(
        restore_attempted
        or kv_session.is_swapped
        or had_kv
    )
    if cache_obj is None:
        if cache_expected:
            return None, {
                "status": "error",
                "code": "SESSION_STATE_LOST",
                "reason": "kv_cache_missing_for_continuation",
                "message": (
                    f"session {kv_session.session_id[:12]} has no authoritative "
                    "KV cache for a continuation"
                ),
            }
        if strict_session:
            return _reconcile_strict_session_prompt(inputs, kv_session, None, prompt_mode)
        return inputs, None
    try:
        # lend_append=False (probes, step 4c): the forward gets the stock
        # copying update, so it never claims or writes the authoritative
        # buffers' spare capacity; admission replays that copy as transient.
        from .split_kv_state import SplitKV
        request_cache = cache_obj if type(cache_obj) is SplitKV else _request_private_session_kv(
            cache_obj, lend_append=lend_append)
    except (ImportError, TypeError) as exc:
        return _continuation_error(
            kv_session, "SESSION_CACHE_UNSUPPORTED", "cache_isolation_unsupported",
            f"cannot lend its KV cache to a request safely: {exc}")
    except ValueError as exc:
        return _continuation_error(
            kv_session, "SESSION_STATE_INCONSISTENT", "malformed_authoritative_cache",
            str(exc))
    bound = dict(inputs)
    bound["past_key_values"] = request_cache
    # Reconciliation reads the authoritative version; model execution receives
    # only the private candidate. Failure, cancellation or refused publication
    # leaves both authoritative wrapper metadata and token history untouched.
    if strict_session:
        return _reconcile_strict_session_prompt(bound, kv_session, cache_obj, prompt_mode)
    return _reconcile_continuation_prompt(bound, kv_session, cache_obj, prompt_mode)


#: Below this many tokens, an exact prefix match is a plausible coincidence
#: rather than evidence that the client restated its history, so delta mode
#: does not act on it. Declaring session_prompt="full" bypasses the inference.
_INFERRED_RESTATEMENT_MIN_PREFIX = 16


def _continuation_error(kv_session, code: str, reason: str, message: str):
    return None, {
        "status": "error",
        "code": code,
        "reason": reason,
        "message": f"session {kv_session.session_id[:12]} {message}",
    }


def _reconcile_strict_session_prompt(bound: Dict, kv_session, cache_obj,
                                     prompt_mode: str):
    """V1 semantic-KV contract: literal deltas or verified full prefixes.

    Only single unpadded token sequences with default positions are supported.
    Restrict the first prefill as well as later calls: token IDs alone cannot
    verify a prefix whose mask, positions or other conditioning were different.
    The legacy reconciliation helper remains unchanged for compatibility.
    """
    from .multi_tenant.kv_session_manager import kv_seq_length

    if prompt_mode not in ("delta", "full"):
        return _continuation_error(
            kv_session, "SESSION_CONTEXT_UNSUPPORTED", "invalid_prompt_mode",
            "requires session_prompt='delta' or 'full'")
    allowed = {"input_ids", "attention_mask", "past_key_values"}
    if set(bound) - allowed:
        return _continuation_error(
            kv_session, "SESSION_CONTEXT_UNSUPPORTED", "unsupported_conditioning",
            "requires token IDs, an optional all-ones mask, and default positions")
    ids = bound.get("input_ids")
    if (not torch.is_tensor(ids) or ids.dim() != 2 or ids.shape[0] != 1
            or ids.shape[1] < 1 or ids.dtype not in (torch.int32, torch.int64)):
        return _continuation_error(
            kv_session, "SESSION_CONTEXT_UNSUPPORTED", "invalid_token_shape",
            "requires one nonempty integer token sequence")

    cached_length = 0 if cache_obj is None else kv_seq_length(cache_obj)
    if cached_length is None or cached_length < 0:
        return _continuation_error(
            kv_session, "SESSION_STATE_INCONSISTENT", "unknown_cache_length",
            "has a KV cache with an unknown sequence length")
    history = getattr(kv_session, "token_ids", None)
    if cache_obj is not None and (history is None or getattr(kv_session, "token_ids_trusted", False)):
        return _continuation_error(
            kv_session, "SESSION_HISTORY_UNVERIFIABLE", "unverified_cached_prefix",
            "cannot verify the token history of its KV cache")
    if cache_obj is not None and history is not None:
        if (not torch.is_tensor(history) or history.dim() != 1
                or history.device.type != "cpu" or history.dtype != torch.int64
                or int(history.numel()) != cached_length):
            return _continuation_error(
                kv_session, "SESSION_STATE_INCONSISTENT", "history_cache_length_mismatch",
                "has token history that does not describe its KV cache")

    total = int(ids.shape[1])
    mask = bound.get("attention_mask")
    mask_length = total if prompt_mode == "full" else cached_length + total
    if mask is not None and (not torch.is_tensor(mask) or mask.dim() != 2
            or tuple(mask.shape) != (1, mask_length) or not bool(torch.all(mask == 1))):
        return _continuation_error(
            kv_session, "SESSION_CONTEXT_UNSUPPORTED", "noncanonical_attention_mask",
            "requires an all-ones mask covering the complete cached and new sequence")

    if cache_obj is None or prompt_mode == "delta":
        # Every supplied delta token is new, even when it echoes the history.
        return bound, None
    if total < cached_length or not torch.equal(
            ids[0, :cached_length].detach().to(device="cpu", dtype=torch.int64), history):
        return _continuation_error(
            kv_session, "SESSION_STATE_MISMATCH", "prompt_does_not_extend_history",
            "was sent a full prompt that does not extend its cached history")
    if total == cached_length:
        return _continuation_error(
            kv_session, "CONTINUATION_EMPTY", "no_tokens_beyond_history",
            "was sent no tokens beyond its cached history")
    bound = dict(bound)
    bound["input_ids"] = ids[:, cached_length:]
    bound["_djinn_trimmed_prefix"] = cached_length
    return bound, None


def _reconcile_continuation_prompt(bound: Dict, kv_session, cache_obj,
                                   prompt_mode: str):
    """Trim the tokens this session's cache already covers, or refuse.

    Returns the same ``(inputs, error)`` pair as its caller. Every path that
    cannot establish the relationship between prompt and cache leaves the
    request exactly as it was: an unknown history must degrade to the old
    behaviour, never guess, because trimming against a wrong length silently
    deletes real tokens from the conversation.
    """
    ids = bound.get("input_ids")
    history = getattr(kv_session, "token_ids", None)

    if not torch.is_tensor(ids) or ids.dim() != 2 or ids.shape[0] != 1:
        # Batch > 1 (or a non-tensor prompt): the generation contract is
        # batch-1 and a batch gives one history no way to describe N prompts.
        return bound, None

    from .multi_tenant.kv_session_manager import kv_seq_length

    if history is None:
        # A history is recorded on every turn, but one update that could not
        # compose it clears it -- and without recovery that single miss would
        # disable reconciliation for the rest of the session's life, silently
        # returning every later turn to the doubled-context defect behind
        # nothing but a warning.
        #
        # Under `session_prompt="full"` the client has ASSERTED that its prompt
        # is the whole conversation. That assertion plus the cache's own length
        # is enough: the first `recovered` tokens of the prompt are the cached
        # ones. This is the single place the reconciliation trusts a claim
        # rather than verifying it, so it is confined to the mode where the
        # claim was made explicitly, it is logged, and it is never worse than
        # the alternative -- if the claim is false, the cached prefix belonged
        # to a different conversation either way and appending behind it is
        # also wrong. The recovered history is recorded afterwards, so the
        # session is verified again from the next turn on.
        recovered = kv_seq_length(cache_obj)
        if prompt_mode == "full" and recovered is not None and 0 < recovered < int(ids.shape[1]):
            logger.warning(
                "Session %s lost its token history; trusting the client's "
                "declared full prompt and the cache's own length (%d) to "
                "resume reconciliation.",
                kv_session.session_id[:12], recovered)
            bound["_djinn_recovered_prompt"] = ids
            bound["_djinn_history_trusted"] = True
            bound["input_ids"] = ids[:, recovered:]
            bound["_djinn_trimmed_prefix"] = recovered
            return _strip_stale_positions(bound, kv_session,
                                          int(ids.shape[1]), recovered)
        logger.warning(
            "Session %s has KV but no recorded token history; a restated prompt "
            "cannot be detected and would be appended behind the cache. "
            "Proceeding unreconciled.",
            kv_session.session_id[:12])
        return bound, None

    prefix_len = int(history.numel())

    cache_len = kv_seq_length(cache_obj)
    if cache_len is not None and cache_len != prefix_len:
        return _continuation_error(
            kv_session, "SESSION_STATE_INCONSISTENT", "history_cache_length_mismatch",
            f"records a {prefix_len}-token history but its KV cache covers "
            f"{cache_len}; refusing to reconcile a continuation against state "
            "that does not describe itself")

    total = int(ids.shape[1])
    declared_full = prompt_mode == "full"
    # In delta mode a restatement is INFERRED, and a short prefix makes that
    # inference unsafe: a client legitimately resending one token that happens
    # to equal its one-token history is indistinguishable from a restatement,
    # and trimming it would drop a real token. Over a long prefix an exact
    # match is not a coincidence. A client that wants the short case handled
    # says so with session_prompt="full", which is a claim, not a guess.
    long_enough = declared_full or prefix_len >= _INFERRED_RESTATEMENT_MIN_PREFIX
    restates = (
        total >= prefix_len
        and prefix_len > 0
        and long_enough
        and bool(torch.equal(ids[0, :prefix_len].detach().cpu().to(history.dtype),
                             history))
    )

    if not restates:
        if declared_full:
            if getattr(kv_session, "token_ids_trusted", False):
                # The history was recovered from a client claim, never verified
                # against tokens this server fed. A prompt that does not extend
                # it is evidence the claim was wrong -- not grounds to reject
                # the request. Drop the discredited history and continue
                # unreconciled; the next turn can recover again from scratch.
                logger.warning(
                    "Session %s: its recovered (unverified) %d-token history "
                    "does not match this prompt; discarding the history and "
                    "continuing unreconciled rather than refusing on a claim.",
                    kv_session.session_id[:12], prefix_len)
                bound["_djinn_discredited_history"] = True
                return bound, None
            return _continuation_error(
                kv_session, "SESSION_STATE_MISMATCH", "prompt_does_not_extend_history",
                f"was sent a full prompt of {total} tokens that does not begin "
                f"with its own {prefix_len}-token history; the cached context "
                "belongs to a different conversation")
        return bound, None

    if total == prefix_len:
        if not declared_full:
            # Inferred, not declared: these may genuinely be new tokens that
            # repeat the history. Run them rather than refuse the request.
            return bound, None
        return _continuation_error(
            kv_session, "CONTINUATION_EMPTY", "no_tokens_beyond_history",
            "was sent exactly the tokens it has already absorbed and nothing "
            "new; resend the pending suffix ahead of the new tokens")

    if not declared_full:
        # An exact match over a whole history is not a coincidence, so trim --
        # but say so, because a client in this mode believes it is sending a
        # delta and something upstream of it is not.
        logger.warning(
            "Session %s restates its %d-token history in delta mode; trimming to "
            "the %d new tokens. Send session_prompt='full' to make this explicit.",
            kv_session.session_id[:12], prefix_len, total - prefix_len)

    bound["input_ids"] = ids[:, prefix_len:]
    bound["_djinn_trimmed_prefix"] = prefix_len
    return _strip_stale_positions(bound, kv_session, total, prefix_len)


def _strip_stale_positions(bound: Dict, kv_session, total: int, prefix_len: int):
    """Reconcile the request's position metadata with the trimmed prompt.

    `attention_mask` is deliberately NOT trimmed. HuggingFace's convention is
    # that it covers `past + new`, i.e. the whole KV length -- so a mask the
    # client built for the untrimmed prompt is already exactly the right shape
    # once the prefix lives in the cache instead of in `input_ids`. Trimming it
    # to the new tokens raises a shape error in the attention itself
    # (`size of tensor a (43) must match tensor b (3)`), under both sdpa and
    eager. An earlier version of this function did exactly that, having written
    the convention down backwards.

    `position_ids` and `cache_position` are the opposite case: they describe the
    tokens being fed, so ones built for the untrimmed prompt are now the wrong
    length AND the wrong values. They are dropped rather than recomputed,
    because the model derives both correctly from the cache's length when they
    are absent -- the only source that cannot disagree with the cache.
    """
    for key in ("position_ids", "cache_position"):
        value = bound.get(key)
        if torch.is_tensor(value) and value.shape[-1] == total:
            # Removing something the client sent, so say so: a caller using a
            # non-standard position scheme needs to know the server replaced it
            # with the cache-derived one rather than honouring it.
            logger.warning(
                "Session %s: %s was built for the untrimmed prompt (%d) and is "
                "now both the wrong length and the wrong values; dropping it so "
                "the model derives positions from the cache.",
                kv_session.session_id[:12], key, total)
            bound.pop(key)
    for key in ("attention_mask", "token_type_ids"):
        value = bound.get(key)
        # After trimming, KV length == prefix + new == the original prompt
        # length, so a well-formed mask is exactly `total` long. (An earlier
        # version wrote this as `prefix_len + (total - prefix_len)` to show the
        # derivation, which reads as though it accepts two different lengths.)
        if torch.is_tensor(value) and value.dim() == 2 and value.shape[1] != total:
            # A mask of any other length describes a different span.
            logger.warning(
                "Session %s: %s has length %d, which describes neither the "
                "prompt (%d) nor the cache plus new tokens; dropping it rather "
                "than applying it to a different span.",
                kv_session.session_id[:12], key, int(value.shape[1]), total)
            bound.pop(key)
    return bound, None


@dataclass
class ServerConfig:
    """Configuration for Djinn server."""
    node_id: Optional[str] = None  # Use centralized config if None
    control_port: Optional[int] = None  # Use centralized config if None
    data_port: Optional[int] = None     # Use centralized config if None
    gpu_indices: Optional[List[int]] = None  # Which GPUs to use (None = all available)
    prefer_dpdk: Optional[bool] = None  # Use centralized config if None
    tcp_fallback: Optional[bool] = None  # Use centralized config if None
    max_concurrent_transfers: Optional[int] = None  # Use centralized config if None
    # Explicit experiment configuration; None preserves HF's ordinary choice.
    registration_attention_implementation: Optional[str] = None
    # Fixed for this worker's lifetime, not a per-request/client precision hint.
    # None preserves the historical loaders, including their fallback defaults.
    registration_dtype: Optional[str] = None

    def get_config(self):
        """Get configuration using centralized config as fallback."""
        from ..config import get_config
        config = get_config()

        return {
            'node_id': self.node_id or config.server.node_id,
            'control_port': self.control_port or config.network.control_port,
            'data_port': self.data_port or config.network.data_port,
            'gpu_indices': self.gpu_indices or [],
            'prefer_dpdk': self.prefer_dpdk if self.prefer_dpdk is not None else config.network.prefer_dpdk,
            'tcp_fallback': self.tcp_fallback if self.tcp_fallback is not None else config.network.tcp_fallback,
            'max_concurrent_transfers': self.max_concurrent_transfers or config.server.max_concurrent_transfers,
        }


class DjinnServer:
    """
    Main server for Djinn disaggregated GPU cluster.

    Handles remote tensor execution and data transfers.
    """

    def __init__(self, config: ServerConfig):
        from djinn.core.deployment_profile import PLACEMENT_PROFILE, configure_launch_profile, configured_profile
        self._deployment_profile = (configure_launch_profile(PLACEMENT_PROFILE)
                                    if os.environ.get('DJINN_DEPLOYMENT_PROFILE') == PLACEMENT_PROFILE
                                    else configured_profile())
        self.config = config
        # Get centralized configuration
        from ..config import get_config
        self._central_config = get_config()

        # Resolve configuration values
        resolved_config = config.get_config()
        self.node_id = resolved_config['node_id']
        self.control_port = resolved_config['control_port']
        self.data_port = resolved_config['data_port']
        self.max_concurrent_transfers = resolved_config['max_concurrent_transfers']

        self.capabilities = None
        self.coordinator = None
        self.control_plane = None
        self.executor = None  # Remote executor for operations
        self.is_running = False
        self.tcp_server = None  # Server's own TCP server
        self.tcp_transport = None  # TCP transport for sending results
        self._model_handler = None  # Shared model handler instance
        
        from .flow_control import get_flow_controller
        # One credit is one MiB of in-flight request payload. The previous value of
        # 100 was a byte budget of 100 MiB, so a single 512 MiB djinn.persist could
        # never be admitted and failed with "please retry" forever. Sizing comes
        # from the flow controller's own default (DJINN_FLOW_CONTROL_MAX_MIB) so the
        # budget is configurable per deployment rather than hard-coded here.
        self.flow_controller = get_flow_controller()
        
        # Caller-addressable async execution registry. N1 intentionally keeps
        # this process-local, but its retention is an explicit contract.
        self._pending_tasks: Dict[tuple, asyncio.Task] = {}  # (session_id, execution_id)
        self._task_results: Dict[tuple, Any] = {}  # (session_id, execution_id)
        self._execution_tombstones: Dict[tuple, float] = {}
        self._v1_requests: Dict[tuple, _V1RequestRecord] = {}
        self._v1_output_charges: Dict[tuple, tuple] = {}
        from .model_step import ModelStepLedger
        self._model_steps = ModelStepLedger()
        from .capture_attempt import CaptureAttemptLedger
        self._capture_attempts = CaptureAttemptLedger()
        self._task_lock = asyncio.Lock()
        retention_raw = os.getenv("DJINN_EXECUTION_RESULT_RETENTION_SECONDS", "60")
        try:
            self.execution_result_retention_seconds = float(retention_raw)
        except ValueError as exc:
            raise ValueError(
                "DJINN_EXECUTION_RESULT_RETENTION_SECONDS must be a positive finite number"
            ) from exc
        if (
            not math.isfinite(self.execution_result_retention_seconds)
            or self.execution_result_retention_seconds <= 0
        ):
            raise ValueError(
                "DJINN_EXECUTION_RESULT_RETENTION_SECONDS must be a positive finite number"
            )
        self._kv_overhead_ratio = 0.2
        self._kv_per_token_cache: Dict[str, int] = {}
        self._diagnostics_server: Optional[DiagnosticsServer] = None
        self._lease_cleanup_queue: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        self._lease_cleanup_callback = self._lease_cleanup_queue.put
        self._lease_cleanup_task: Optional[asyncio.Task] = None
        
        # : Server health reporter for fleet coordination
        self._health_reporter = None
        from .resource_report import ResourceReporter
        self._resource_reporter = ResourceReporter(self.node_id)

        # QoS scheduler (initialized based on config)
        self.qos_scheduler: Optional[BasicQosScheduler] = None
        self._default_qos_class: QoSClass = QoSClass.INTERACTIVE
        self._configure_qos_scheduler()
        
        # Tenant resource policy (Phase 1: multi-tenant isolation)
        from .tenant_resource_policy import TenantResourcePolicy, TenantLimits
        self.tenant_resource_policy = TenantResourcePolicy()
        self._configure_default_tenants()
        
        # PHASE 2: Background registration infrastructure
        self._registration_queue: Optional[asyncio.Queue] = None
        self._registration_workers: List[asyncio.Task] = []
        self._registration_locks: Dict[str, asyncio.Lock] = {}  # fingerprint -> Lock
        self._registration_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._registration_enabled = self._deployment_profile.allows(MessageType.REGISTER_MODEL)
        self._configure_registration_backend()
        
        # GPU-work serialization is handled process-wide by djinn.server.
        # gpu_serialization (shared by the forward path here and KV evict/restore
        # in kv_session_manager); see that module for why a single-GPU worker must
        # serialize forward/evict/restore. Nothing to construct here.
        from .gpu_serialization import gpu_serialization_enabled
        logger.info(
            "Physical GPU admission enabled: serialize_gpu_execution=%s",
            gpu_serialization_enabled(),
        )

    def _compute_optimal_prefill_concurrency(self) -> int:
        """
        TIER 3 OPTIMIZATION: Compute optimal prefill concurrency based on GPU memory.
        
        Strategy:
        - Get total GPU memory
        - Reserve 30% for model weights and overhead
        - Allocate remaining 70% for concurrent prefills
        - Assume ~3GB per prefill for Llama-13B (2048 tokens)
        
        Returns:
            Optimal number of concurrent prefills (minimum 2, maximum 16)
        """
        try:
            if not torch.cuda.is_available():
                return 4  # Default fallback
            
            # Get total GPU memory in GB
            total_memory_bytes = torch.cuda.get_device_properties(0).total_memory
            total_memory_gb = total_memory_bytes / (1024**3)
            
            # Reserve 30% for model weights and overhead
            available_for_prefills_gb = total_memory_gb * 0.70
            
            # ✅ OPTIMIZATION: Reduced from 4.0 to 3.0 GB per prefill
            # Llama-13B @ 2048 tokens needs: ~2GB activation + ~1GB KV cache = ~3GB total
            # This allows more concurrent prefills, reducing queue time
            memory_per_prefill_gb = 3.0
            
            optimal_concurrency = int(available_for_prefills_gb / memory_per_prefill_gb)
            
            # ✅ OPTIMIZATION: Increased cap from 12 to 16 for H100 (80GB)
            # Clamp to reasonable bounds: [2, 16]
            optimal_concurrency = max(2, min(16, optimal_concurrency))
            
            logger.info(
                f"Computed optimal prefill concurrency: {optimal_concurrency} "
                f"(GPU: {total_memory_gb:.1f}GB, available: {available_for_prefills_gb:.1f}GB, "
                f"per_prefill: {memory_per_prefill_gb:.1f}GB)"
            )
            
            return optimal_concurrency

        except Exception as e:
            logger.warning(f"Failed to compute optimal prefill concurrency: {e}, using default=4")
            return 4

    def _configure_qos_scheduler(self) -> None:
        """Initialize the QoS scheduler if enabled in config."""
        qos_cfg = getattr(self._central_config, 'server', None)
        from .residency_dispatch import serial_residency_dispatch
        serial_dispatch = serial_residency_dispatch(qos_cfg, getattr(self, 'capabilities', None))
        default_cls = QoSClass.from_string(
            getattr(qos_cfg, 'qos_default_class', None) if qos_cfg else None
        )
        self._default_qos_class = default_cls or QoSClass.INTERACTIVE

        if not qos_cfg or not getattr(qos_cfg, 'enable_qos', False):
            logger.info("QoS scheduler disabled via configuration")
            self.qos_scheduler = None
            return

        try:
            # Phase 3: Add LIFO parameters from config
            use_lifo = getattr(qos_cfg, 'use_lifo_on_overload', True)
            
            self.qos_scheduler = BasicQosScheduler(
                max_concurrency=1 if serial_dispatch else max(1, qos_cfg.qos_max_concurrency),
                class_shares=qos_cfg.qos_class_shares,
                escalation_delay_ms=qos_cfg.qos_escalation_delay_ms,
                use_lifo_on_overload=use_lifo,
            )
            logger.info(
                "QoS scheduler enabled (max_concurrency=%d, lifo_on_overload=%s)",
                1 if serial_dispatch else max(1, qos_cfg.qos_max_concurrency),
                use_lifo,
            )
        except Exception as qos_error:
            if serial_dispatch:
                raise RuntimeError('serial residency dispatch scheduler initialization failed') from qos_error
            logger.error(f"Failed to initialize QoS scheduler: {qos_error}")
            self.qos_scheduler = None
    
    def _configure_default_tenants(self) -> None:
        """Set up default tenant limits."""
        from .tenant_resource_policy import TenantLimits

        # Default tenant (for backward compatibility)
        # OSDI FIX: Increased limits to support high-concurrency agent scaling experiments
        #
        # BUGFIX (2026-08-09, root-caused during the ASPLOS statistical-rigor
        # campaign): max_concurrent_requests was a hardcoded 64 with no
        # env-var override -- exactly the "cap masquerade" this project's own
        # design philosophy forbids elsewhere (host-pool-gb, max-swapped are
        # both deliberately env-configurable so a density run reports a real
        # bound, not a stale constant). Every N tested in this campaign
        # (80/96/112/128) exceeds 64, and this counter tracks ALL in-flight
        # requests for the tenant (prefill, decode, the harness's own
        # preregistration probe -- not just concurrent forward passes), so it
        # binds well before genuine GPU capacity does. Confirmed via
        # server.log: "Concurrency limit exceeded: 64 active requests >= 64
        # limit" fired 0/2/22/54 times at N=80/96/112/128 respectively -- a
        # clean, monotonic escalation with how far N exceeds 64, hitting both
        # arms identically (it's tenant-level, unaware of djinn vs pinned).
        # Worse, when this rejects a client's PREREGISTRATION request
        # specifically, that client can exit cleanly (code 0) without ever
        # writing its barrier-ready file, stalling the entire cohort's start
        # for the full --reg-timeout-s + 120s (here, ~1020s) until the
        # harness's fallback gives up waiting and releases anyway -- which
        # incidentally handed some N=112/128 trials a long, clean memory-reset
        # window before real load began, and is very likely why those trials
        # looked BETTER than N=80/96 despite higher N: an artifact of this
        # bug's stall, not the system's real behavior. See
        # ASPLOS_HERO_RESULTS.md's rigor-campaign note for the full derivation.
        # Now env-configurable with a default far above anything tested here;
        # 512 is deliberately generous -- the real ceiling should be actual
        # GPU memory (this tenant policy's VRAM budget below, and the
        # HBM-safety-margin check in _execute_model_impl), not an arbitrary
        # request count.
        max_concurrent_requests = int(
            os.environ.get("GENIE_TENANT_MAX_CONCURRENT_REQUESTS", 512)
        )

        # BUGFIX (2026-08-09, same investigation): max_vram_gb was ALSO
        # hardcoded, to 80.0 ("Full A100-80GB allocation") -- on this box's
        # actual 40GB A100, that budget is double the card's total physical
        # capacity, so the VRAM-quota check in TenantResourcePolicy.
        # check_admission could never bind: it was silently a no-op the
        # entire time, on every card smaller than 80GB. That check is
        # otherwise a well-designed, atomic (single asyncio.Lock),
        # per-request-estimate admission gate -- it just needed a budget
        # that reflects reality. Auto-detect actual GPU memory and reserve
        # half of it for resident model weights + host-side overhead
        # (matching _compute_optimal_prefill_concurrency's own "reserve for
        # weights, budget the rest" convention elsewhere in this file); the
        # remaining half becomes the budget for concurrent requests'
        # estimated footprint. Also see _estimate_vram_usage's KV-cache-size
        # fix -- a correctly-sized budget still needs an estimate that
        # accounts for the KV cache, or it under-admits based on a number
        # that was never measuring the real cost in the first place.
        try:
            if torch.cuda.is_available():
                total_gpu_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            else:
                total_gpu_gb = 40.0  # sane fallback for CPU-only test runs
        except Exception as e:
            logger.warning(f"Failed to detect GPU memory, defaulting max_vram_gb budget base to 40GB: {e}")
            total_gpu_gb = 40.0
        max_vram_gb = float(
            os.environ.get("GENIE_TENANT_MAX_VRAM_GB", total_gpu_gb * 0.5)
        )

        self.tenant_resource_policy.configure_tenant('default', TenantLimits(
            max_vram_gb=max_vram_gb,
            max_concurrent_requests=max_concurrent_requests,
            priority=1,
        ))

        logger.info(
            f"Tenant resource policy initialized with default tenant "
            f"(max_vram_gb={max_vram_gb:.1f} of {total_gpu_gb:.1f} detected, "
            f"max_concurrent_requests={max_concurrent_requests})"
        )
    
    def _configure_registration_backend(self) -> None:
        """PHASE 2: Configure background registration infrastructure."""
        if not self._registration_enabled:
            logger.info("Registration backend disabled (testing mode)")
            return
        
        # Create registration queue and workers
        self._registration_queue = asyncio.Queue(maxsize=100)  # Limit queue size
        self._registration_stopping = False
        
        # Thread pool for CPU-bound work (HuggingFace loading, deserialization)
        self._registration_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="djinn-registration"
        )
        
        # Start background registration workers
        num_workers = 2  # Concurrent registration workers
        for i in range(num_workers):
            worker_task = asyncio.create_task(
                self._registration_worker(f"worker-{i}")
            )
            self._registration_workers.append(worker_task)
        
        logger.info(
            f"PHASE 2: Registration backend initialized "
            f"({num_workers} workers, thread pool: {self._registration_executor._max_workers} threads)"
        )

    async def _start_compatibility_services(self, server_state) -> None:
        """Start the legacy transfer path only for its deployment profile.

        The public named-profile listener handles its admitted routes directly.
        It must not construct a second, unprofiled operation ingress or a legacy
        optimizer. The singleton and the compatibility server share one owner.
        """
        if self._deployment_profile.name != "compatibility":
            return
        from .transport.tcp_transport import TCPTransport
        from ..core.coordinator import CoordinatorConfig

        if server_state is None or server_state.optimization_executor is None:
            raise RuntimeError("compatibility optimization executor was not initialized")
        self.executor = server_state.optimization_executor
        server_config = CoordinatorConfig(
            node_id=f"{self.node_id}-server", control_port=self.control_port,
            data_port=self.data_port, prefer_dpdk=False, tcp_fallback=True,
            is_server=True,
        )
        self.transport = TCPTransport(server_config)
        await self.transport.initialize()
        self.transport._operation_callback = self._handle_operation_request
        result_config = CoordinatorConfig(
            node_id=f"{self.node_id}-result-sender",
            control_port=self.control_port + self._central_config.network.result_port_offset,
            data_port=self.data_port + self._central_config.network.result_port_offset,
            prefer_dpdk=False, tcp_fallback=True, is_server=False,
        )
        self.result_transport = TCPTransport(result_config)
    
    async def _registration_worker(self, worker_name: str) -> None:
        """PHASE 2: Background worker for processing registration requests."""
        logger.debug(f"Registration worker {worker_name} started")
        
        while True:
            try:
                # Get registration request from queue
                request_data = await self._registration_queue.get()
                
                # Unpack request data
                request = request_data['request']
                response_future = request_data['future']
                client_addr = request_data.get('client_addr', 'unknown')
                
                try:
                    # Process registration
                    result = await self._handle_register_model_binary(request)
                    
                    # Send result back via future
                    if not response_future.done():
                        response_future.set_result(result)
                except asyncio.CancelledError:
                    # The registration body joins its blocking worker before
                    # propagating cancellation. Wake its charged connection now.
                    if not response_future.done():
                        response_future.set_result({
                            'status': 'error', 'code': 'REGISTRATION_CANCELLED',
                            'message': 'Registration worker stopped before publication',
                        })
                    raise
                except Exception as e:
                    logger.error(
                        f"Registration worker {worker_name} failed for {client_addr}: {e}",
                        exc_info=True
                    )
                    error_result = {
                        'status': 'error',
                        'message': f'Registration failed: {str(e)}'
                    }
                    if not response_future.done():
                        response_future.set_result(error_result)
                
                finally:
                    # Mark task as done
                    self._registration_queue.task_done()
                    # An idle coroutine otherwise keeps the last request (and
                    # possibly its large binary body) in frame locals after the
                    # connection has released its ingress reservation.
                    request_data = request = response_future = result = error_result = None
                    
            except asyncio.CancelledError:
                logger.info(f"Registration worker {worker_name} cancelled")
                break
            except Exception as e:
                logger.error(f"Registration worker {worker_name} error: {e}", exc_info=True)
                # Continue processing other requests

    async def _stop_registration_backend(self):
        """Resolve every queued owner and join active registration before close."""
        self._registration_stopping = True
        cancellation = None
        workers = list(self._registration_workers)
        for worker in workers:
            worker.cancel()
        joined = asyncio.gather(*workers, return_exceptions=True)
        while not joined.done():
            try:
                await asyncio.shield(joined)
            except asyncio.CancelledError as exc:
                cancellation = exc
        joined.result()
        self._registration_workers.clear()
        queue = self._registration_queue
        if queue is not None:
            while True:
                try:
                    item = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                try:
                    future = item['future']
                    if not future.done():
                        future.set_result({
                            'status': 'error', 'code': 'REGISTRATION_STOPPED',
                            'message': 'Server stopped before queued registration began',
                        })
                finally:
                    queue.task_done()
                    item = future = None
        if self._registration_executor is not None:
            self._registration_executor.shutdown(wait=True, cancel_futures=True)
            self._registration_executor = None
        self._registration_queue = None
        self._registration_locks.clear()
        if cancellation is not None:
            raise cancellation
    
    def _estimate_vram_usage(self, fingerprint: str, inputs: Dict) -> float:
        """
        Estimate VRAM usage for request (conservative heuristic).
        
        IMPORTANT: This is a CONSERVATIVE heuristic for Phase 1.
        Better to reject slightly early than to OOM.
        
        Strategy:
        1. Check cache for known models (use actual measured VRAM if available)
        2. Use input size as proxy if unknown (heuristic)
        3. Add conservative buffer for safety
        
        TODO (Phase 2+): Refine estimation using actual VMU telemetry
        - Log estimate vs actual VRAM usage
        - Build model-specific estimation functions
        - Use historical data for better accuracy
        """
        # Check if model is registered and has cached VRAM estimate
        if fingerprint and self._model_handler:
            try:
                model_ref = self._model_handler.model_cache.get_model_reference(fingerprint)
                if model_ref is not None:
                    cached_vram = getattr(model_ref, '_djinn_vram_gb', None)
                    if cached_vram is not None:
                        logger.debug(f"Using cached VRAM estimate for {fingerprint[:8]}: {cached_vram:.2f}GB")
                        return cached_vram
            except Exception as e:
                logger.debug(f"Could not get cached VRAM estimate: {e}")
        
        # Estimate from input size (heuristic - will be refined in Phase 2)
        try:
            import torch
            input_bytes = sum(
                t.numel() * t.element_size()
                for t in inputs.values()
                if isinstance(t, torch.Tensor)
            )

            # BUGFIX (2026-08-09, root-caused during the ASPLOS
            # statistical-rigor campaign): a decode-phase call's restored KV
            # cache (inputs['past_key_values']) is a HuggingFace Cache /
            # DynamicCache object, or a legacy tuple-of-tensors -- NOT a
            # torch.Tensor -- so the isinstance filter above silently skips
            # it entirely. That undercounts the DOMINANT real cost of any
            # decode call carrying meaningful context by orders of magnitude
            # (measured: ~1GB/session at 2048 tokens for this model, vs a
            # few KB for the actual new-token input_ids). This mechanism's
            # admission budget (`max_vram_gb`, fixed alongside this) would
            # still admit far too many concurrent decode requests without
            # this fix, since their estimated cost looked tiny regardless of
            # how much KV context they actually carried.
            kv_bytes = self._estimate_kv_cache_bytes(inputs.get('past_key_values'))

            # Conservative rule of thumb: 10x input size for activations
            # (This is rough - actual usage varies significantly by model architecture).
            # M7 CAVEAT: this input-size heuristic cannot bound operators with
            # data-dependent output shapes (torch.nonzero/unique, MoE routing,
            # sparse attention), whose peak allocation is not a function of input
            # bytes. A worst-case reservation for those requires the operation
            # graph and therefore lives in the meta-simulator's admission path
            # (see the scoped non-OOM guarantee in the design section); this
            # server-side estimate is a fail-closed heuristic, not the guarantee.
            #
            # KV cache bytes are NOT scaled 10x -- unlike a small input tensor
            # that explodes into much larger intermediate activations during
            # a forward pass, the KV cache is already the concrete,
            # already-materialized resident byte count.
            estimate_gb = (input_bytes * 10 + kv_bytes) / (1024**3)

            # Add conservative safety buffer (50% overhead)
            # Better to reject slightly early than to OOM
            final_estimate = estimate_gb * 1.5

            logger.debug(
                f"VRAM estimate for {fingerprint[:8] if fingerprint else 'unknown'}: "
                f"input={input_bytes/(1024**2):.1f}MB, kv_cache={kv_bytes/(1024**2):.1f}MB, "
                f"estimate={final_estimate:.2f}GB "
                f"(heuristic - will be refined with actual telemetry)"
            )

            return final_estimate
        except Exception as e:
            # FAIL CLOSED: never return a tiny "safe-looking" default here.
            # A bogus small estimate (previously 1.0GB) lets oversized work be
            # admitted and then OOM the device. Raise a typed error so the
            # admission path rejects the request (or reserves worst-case).
            logger.error(f"VRAM estimation failed (failing closed): {e}")
            from .meta_simulator import MemoryEstimationError
            raise MemoryEstimationError(
                f"VRAM estimation failed for "
                f"{fingerprint[:8] if fingerprint else 'unknown'}: {e}"
            ) from e

    def _estimate_kv_cache_bytes(self, kv_cache: Any) -> int:
        """
        Exact byte size of an ALREADY-MATERIALIZED KV cache object passed as
        inputs['past_key_values'] for a decode-phase call (added 2026-08-09,
        see _estimate_vram_usage's note on why this matters).

        Distinct from _estimate_kv_bytes above: that one is a hint/heuristic
        predictor for a FUTURE cache that doesn't exist yet (uses
        _expected_tokens + model architecture metadata). This one measures a
        cache that already exists in the current request, so exact
        byte-counting is both possible and more accurate than a heuristic.

        Handles a torch.Tensor, a legacy tuple/list of tensors, or a
        HuggingFace Cache/DynamicCache object -- reuses host_swap_pool_v2's
        existing, battle-tested Cache-format conversion rather than
        reimplementing the transformers-version-dependent unwrapping logic.
        """
        if kv_cache is None:
            return 0
        try:
            import torch
            from .host_swap_pool_v2 import _is_hf_cache, _dynamic_cache_to_legacy

            data = kv_cache
            if _is_hf_cache(data):
                data = _dynamic_cache_to_legacy(data)

            total = 0

            def _sum_bytes(obj):
                nonlocal total
                if isinstance(obj, torch.Tensor):
                    total += obj.numel() * obj.element_size()
                elif isinstance(obj, (tuple, list)):
                    for item in obj:
                        _sum_bytes(item)

            _sum_bytes(data)
            return total
        except Exception as e:
            # Fail OPEN here (return 0, not fail-closed like the outer
            # estimator): an unrecognized cache format is a genuine unknown,
            # but the downstream HBM-safety-margin check (the last-resort,
            # actual-free-memory gate immediately before dispatch) still
            # catches the case where this silently underestimates -- unlike
            # the outer estimator's own failure, where NO other layer would
            # have seen the request at all.
            logger.debug(f"KV cache size estimation failed (treating as 0): {e}")
            return 0

    def _estimate_kv_bytes(self, fingerprint: str, request: Dict) -> Optional[int]:
        """
        Estimate KV arena size (bytes) using semantic hints and model metadata.

        Uses model architecture information for accurate KV cache sizing when available.
        Falls back to heuristics if model metadata unavailable.
        """
        # First priority: explicit hint from client
        kv_cache_mb = request.get('_kv_cache_size_mb')
        if kv_cache_mb is not None:
            try:
                return int(float(kv_cache_mb) * 1024 * 1024)
            except (TypeError, ValueError):
                pass

        expected_tokens = request.get('_expected_tokens')
        if expected_tokens is not None:
            try:
                tokens = max(int(expected_tokens), 0)
                if tokens > 0:
                    # Try to get accurate estimate from model metadata
                    model_kv_bytes = self._estimate_kv_bytes_from_model(fingerprint, tokens)
                    if model_kv_bytes is not None:
                        return model_kv_bytes

                    # Fallback: heuristic of ~1 MB per token
                    return tokens * 1024 * 1024
            except (TypeError, ValueError):
                pass

        return None

    def _estimate_kv_bytes_from_model(self, fingerprint: str, expected_tokens: int) -> Optional[int]:
        """
        Estimate KV cache size using architecture metadata and runtime model info.
        """
        if not fingerprint or expected_tokens <= 0:
            return None

        per_token_cached = self._kv_per_token_cache.get(fingerprint)
        if per_token_cached is not None:
            return int(per_token_cached * expected_tokens * (1 + self._kv_overhead_ratio))

        registry = get_architecture_registry()
        base_config = registry.get_model_config(fingerprint) or {}
        runtime_config = self._gather_runtime_model_config(fingerprint)
        merged_config = normalize_config_sources(base_config, runtime_config)

        spec = build_transformer_kv_spec(merged_config)
        if not spec:
            return None

        per_token_bytes = kv_bytes_per_token(spec)
        self._kv_per_token_cache[fingerprint] = per_token_bytes
        total_kv_bytes = int(per_token_bytes * expected_tokens * (1 + self._kv_overhead_ratio))

        logger.debug(
            "KV cache estimate for %s: %d layers, %d heads (%d kv-heads), head_dim=%d, dtype=%d bytes "
            "-> %.1f MB for %d tokens",
            fingerprint[:8],
            spec.num_layers,
            spec.num_heads,
            spec.num_kv_heads,
            spec.head_dim,
            spec.dtype_bytes,
            total_kv_bytes / 1024**2,
            expected_tokens,
        )

        return total_kv_bytes

    def _gather_runtime_model_config(self, fingerprint: str) -> Dict[str, Any]:
        config: Dict[str, Any] = {}
        if not fingerprint:
            return config

        try:
            from .model_cache_v23 import get_model_cache_v23

            cache = get_model_cache_v23()
            model = cache.get_model(fingerprint)
            if model is None:
                return config
        except Exception as exc:
            logger.debug("Failed to load model %s for KV estimation: %s", fingerprint[:8], exc)
            return config

        hf_config = getattr(model, "config", None)
        config.update(self._extract_hf_config(hf_config))
        config.update(self._extract_module_config(model))

        dtype = self._infer_model_dtype(model)
        if dtype is not None:
            config["dtype"] = dtype
        return config

    @staticmethod
    def _extract_hf_config(hf_config: Any) -> Dict[str, Any]:
        if hf_config is None:
            return {}

        mapping = {
            "num_layers": ["num_hidden_layers", "n_layer", "num_layers"],
            "num_heads": ["num_attention_heads", "n_head", "num_heads"],
            "num_key_value_heads": ["num_key_value_heads", "n_head_kv", "num_kv_heads"],
            "hidden_size": ["hidden_size", "n_embd", "d_model", "embed_dim"],
            "head_dim": ["head_dim", "attention_head_size"],
        }

        normalized: Dict[str, Any] = {}
        for target, aliases in mapping.items():
            for attr in aliases:
                if hasattr(hf_config, attr):
                    value = getattr(hf_config, attr)
                    if value is not None:
                        normalized[target] = value
                        break

        torch_dtype = getattr(hf_config, "torch_dtype", None)
        if torch_dtype is not None:
            normalized["dtype"] = torch_dtype

        return normalized

    @staticmethod
    def _extract_module_config(model: Any) -> Dict[str, Any]:
        attributes = ["num_layers", "num_heads", "num_key_value_heads", "hidden_size", "head_dim"]
        config: Dict[str, Any] = {}
        for attr in attributes:
            if hasattr(model, attr):
                value = getattr(model, attr)
                if value is not None:
                    config[attr] = value
        return config

    @staticmethod
    def _infer_model_dtype(model: Any):
        try:
            first_param = next(model.parameters())
            return getattr(first_param, "dtype", None)
        except StopIteration:
            return None
        except Exception:
            return None

    async def start(self) -> bool:
        """Start the Djinn server."""
        try:
            if restore_diagnostics.maintenance_enabled:
                restore_diagnostics.worker = self
                restore_diagnostics.stopping = False
            import time
            start_time = time.time()
            logger.info(f"Starting Djinn server: {self.node_id}")
            logger.info(f"[STARTUP] T+0.0s: Initialization beginning")

            # 1. Discover capabilities
            logger.info("Discovering capabilities...")
            t1 = time.time()
            self.capabilities = CapabilityProvider.discover()
            # Construction precedes device discovery. Revalidate the bounded
            # dispatch profile before GPU initialization or accepting requests.
            from .residency_dispatch import serial_residency_dispatch
            serial_residency_dispatch(
                getattr(self._central_config, 'server', None), self.capabilities)
            t2 = time.time()
            logger.info(f"[STARTUP] T+{t2-start_time:.1f}s: Discovered {self.capabilities.gpu_count} GPUs ({(t2-t1)*1000:.0f}ms)")

            # Initialize global server state so warmup + diagnostics know which GPU to use
            server_state = None
            try:
                t1 = time.time()
                from .server_state import ServerState
                server_state = ServerState.get_instance()
                # After CUDA_VISIBLE_DEVICES is set, PyTorch sees only the selected GPU as ID 0
                # So always use gpu_id=0 for ServerState.initialize()
                logger.info(f"Using GPU ID 0 (after CUDA_VISIBLE_DEVICES restriction)")
                server_state.initialize(gpu_id=0, profile=self._deployment_profile)
                t2 = time.time()
                logger.info(f"[STARTUP] T+{t2-start_time:.1f}s: ServerState initialized with GPU 0 ({(t2-t1)*1000:.0f}ms)")
            except Exception as init_err:
                logger.warning(f"[STARTUP] ⚠️  Failed to initialize server state GPU context: {init_err}")
                import traceback
                logger.warning(traceback.format_exc())
                if self._deployment_profile.name != "compatibility":
                    raise

            t1 = time.time()
            if os.getenv("GENIE_SKIP_TCP_GATEWAY", "0") == "1":
                logger.info("Skipping built-in TCP gateway (GENIE_SKIP_TCP_GATEWAY=1)")
            else:
                # 2. Start TCP server for listening to incoming operation requests
                logger.info(f"[STARTUP] T+{t1-start_time:.1f}s: Starting TCP server for operation requests...")
                # Configure socket options for high-performance network transfer
                async def optimize_connection(reader, writer):
                    """Apply the common latency policy without defeating autotuning."""
                    sock = writer.get_extra_info('socket')
                    if sock:
                        try:
                            from djinn.wire.tcp_options import configure_low_latency
                            configure_low_latency(sock)
                            import socket
                            actual_sndbuf = sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
                            actual_rcvbuf = sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
                            logger.debug(
                                f"✅ Server TCP policy: NODELAY=1, autotuned SNDBUF={actual_sndbuf/(1024*1024):.1f}MB, "
                                f"RCVBUF={actual_rcvbuf/(1024*1024):.1f}MB"
                            )
                        except Exception as e:
                            logger.warning(f"⚠️  Failed to optimize server TCP socket: {e}")
                    await self._handle_connection(reader, writer)
                
                # ✅ FIX: Server's main TCP handler should listen on data_port for message-type protocol
                # This is where clients connect for REGISTER_MODEL, EXECUTE_MODEL, etc.
                ports_to_try = [self.data_port, self.control_port, 5557, 5558, 5559, 5560]
                self.tcp_server = None
                actual_port = None

                bind_host = os.getenv("GENIE_DATA_BIND_HOST", "0.0.0.0")
                for port in ports_to_try:
                    try:
                        self.tcp_server = await asyncio.start_server(
                            optimize_connection,
                            bind_host,
                            port
                        )
                        actual_port = port
                        break
                    except OSError as e:
                        if e.errno == 98:  # Address already in use
                            logger.warning(f"Port {port} in use, trying next port...")
                            continue
                        else:
                            raise

                if self.tcp_server is None:
                    raise RuntimeError(f"Could not bind to any port in {ports_to_try}")

                # Log which port we're using
                if actual_port != self.data_port:
                    logger.warning(f"TCP server bound to port {actual_port} instead of data_port {self.data_port}")
                t2 = time.time()
                logger.info(f"[STARTUP] T+{t2-start_time:.1f}s: TCP server listening on port {actual_port} ({(t2-t1)*1000:.0f}ms)")

            await self._start_compatibility_services(server_state)

            self.is_running = True
            # SessionManager's lease monitor is a background thread, whereas
            # KV teardown owns asyncio primitives on this server loop.  The
            # callback therefore only enqueues; this loop performs the same
            # authoritative idempotent close used by explicit finalization.
            session_manager = get_session_manager()
            if request_lifetime_v1_enabled():
                session_manager.register_acknowledged_cleanup_callback(
                    self._lease_cleanup_callback
                )
            else:
                session_manager.register_cleanup_callback(self._lease_cleanup_callback)
            self._lease_cleanup_task = asyncio.create_task(
                self._lease_cleanup_loop(),
                name="djinn-lease-resource-cleanup",
            )
            t3 = time.time()
            logger.info(f"\n🎉 Djinn server ready on {self.node_id}")
            logger.info(f"   Control plane: {self.control_port}")
            logger.info(f"   Data plane: {self.data_port}")
            logger.info(f"   GPUs: {len(self.capabilities.gpu_indices)}")
            logger.info(f"   Memory: {self.capabilities.total_memory_gb}GB")
            logger.info(f"[STARTUP] T+{t3-start_time:.1f}s: Core initialization complete")

            # Start background tasks
            logger.debug(f"[STARTUP] T+{time.time()-start_time:.1f}s: Starting background tasks...")
            asyncio.create_task(self._heartbeat_loop())
            if self._deployment_profile.name == "compatibility":
                asyncio.create_task(self._transfer_handler_loop())
            
            # ✅ Phase 3: Start health reporting to global coordinator
            logger.debug(f"[STARTUP] T+{time.time()-start_time:.1f}s: Starting health reporting...")
            await self._start_health_reporting()
            logger.debug(f"[STARTUP] T+{time.time()-start_time:.1f}s: Starting diagnostics server...")
            await self._start_diagnostics_server()

            total_time = time.time() - start_time
            logger.info(f"[STARTUP] ✅ Server startup complete in {total_time:.1f}s")
            return True

        except Exception as e:
            logger.error(f"Failed to start server: {e}")
            await self.stop()
            return False

    async def stop(self):
        """Stop the Djinn server."""
        logger.info(f"Stopping Djinn server: {self.node_id}")

        manager = get_session_manager()
        self._v1_stopping = True
        if restore_diagnostics.maintenance_enabled:
            await restore_diagnostics.shutdown()
        self._cancel_idle_park_wakeup()
        if request_lifetime_v1_enabled():
            with manager.lock:
                protected = [(sid, lease.epoch, lease) for sid, lease in manager.sessions.items()
                             if lease.protected_v1 and lease.state.value != 'cleaned']
            try:
                shutdown_timeout = float(os.environ.get(
                    "DJINN_REQUEST_SHUTDOWN_TIMEOUT_SECONDS", "120"))
                if not math.isfinite(shutdown_timeout) or shutdown_timeout <= 0:
                    raise ValueError(
                        "DJINN_REQUEST_SHUTDOWN_TIMEOUT_SECONDS must be positive and finite")
                shutdown_deadline = time.monotonic() + shutdown_timeout
                for sid, epoch, lease in protected:
                    remaining = shutdown_deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("V1 shutdown drain timed out")
                    await asyncio.wait_for(
                        self._close_v1_session(sid, epoch, expected_lease=lease),
                        timeout=remaining,
                    )
                idle_pass = getattr(self, '_idle_park_task', None)
                if idle_pass is not None and not idle_pass.done():
                    # A pass may still be joining a committed transfer or a
                    # device cache flush. Keep its GPU ownership intact while
                    # the same bounded shutdown waits for it to exit.
                    _, pending = await asyncio.wait(
                        (idle_pass,), timeout=max(0.0, shutdown_deadline - time.monotonic()))
                    if pending:
                        raise TimeoutError("V1 idle parking did not drain before shutdown")
                # Model-step replies have ownership independent of their
                # sessions. A transport still reading one must finish before
                # shutdown is allowed to drain its accounting.
                for step in self._model_step_ledger().records():
                    if step.senders:
                        raise RuntimeError('model-step response transport is still active')
                    if step.expiry is not None:
                        step.expiry.cancel()
                    self._retire_model_step(step)
                for attempt in self._capture_attempt_ledger().records():
                    if attempt.senders:
                        raise RuntimeError('capture-attempt response transport is still active')
                    if attempt.expiry is not None:
                        attempt.expiry.cancel()
                    self._retire_capture_attempt(attempt)
                # Bounded, not uninterruptible: shutdown has a deadline, and a
                # stuck release must not hold the process open past it. A cancel
                # landing mid-loop strands the charges after it -- acceptable at
                # shutdown, where the process is ending, but it is logged below
                # rather than silently lost.
                await self._drain_v1_output_charges()
            except asyncio.CancelledError:
                # stop() itself was cancelled. That is not an incomplete drain
                # and must not be reported as one: stop admission, then let the
                # cancellation propagate to whoever delivered it.
                # The release in flight was already popped from the dict
                # before it awaited, so it is invisible there; the drain
                # records it separately. Tenant VRAM accounting is an
                # in-process dict and dies with the process; only a
                # stop-then-start in one process would carry a leak forward.
                stranded = list(getattr(self, '_v1_output_charges', {}))
                in_flight = getattr(self, '_v1_draining_key', None)
                self._v1_draining_key = None
                if in_flight is not None:
                    stranded.insert(0, in_flight)
                if stranded:
                    logger.warning(
                        "Shutdown cancelled with %d retained-output charge(s) "
                        "still held: %s", len(stranded), stranded)
                self.is_running = False
                await self._close_ingress_listener()
                raise
            except Exception:
                # Reset and report the in-flight key here too. The drain clears
                # it on every non-cancellation exit, so it is normally None --
                # but anything else in this try can raise while it is set, and
                # a key left behind is what a later shutdown's cancel handler
                # would report as a stranded charge belonging to this one.
                in_flight = getattr(self, '_v1_draining_key', None)
                self._v1_draining_key = None
                logger.exception(
                    "V1 shutdown incomplete; cleanup service and owners remain "
                    "registered (in-flight charge: %s, still held: %s)",
                    in_flight, list(getattr(self, '_v1_output_charges', {})))
                # Owners could not be drained, so they are retained and their
                # cleanup service stays registered (D7). Admission must still
                # stop: an early return used to leave the listener open, so a
                # worker that failed its drain kept accepting connections.
                self.is_running = False
                await self._close_ingress_listener()
                return False
            except BaseException:
                # Neither an incomplete drain to report nor ours to swallow: a
                # KeyboardInterrupt or SystemExit out of a tenant policy must
                # propagate. But it escaped the handler above entirely, so the
                # listener stayed open and `is_running` stayed True -- a worker
                # interrupted mid-shutdown went on accepting connections -- and
                # the in-flight key survived to be reported by the NEXT
                # shutdown as a charge stranded by that one.
                in_flight = getattr(self, '_v1_draining_key', None)
                self._v1_draining_key = None
                logger.exception(
                    "V1 shutdown aborted (in-flight charge: %s, still held: %s)",
                    in_flight, list(getattr(self, '_v1_output_charges', {})))
                self.is_running = False
                await self._close_ingress_listener()
                raise

        self.is_running = False
        manager.unregister_cleanup_callback(self._lease_cleanup_callback)
        manager.unregister_acknowledged_cleanup_callback(self._lease_cleanup_callback)
        if self._lease_cleanup_task is not None:
            self._lease_cleanup_task.cancel()
            await asyncio.gather(self._lease_cleanup_task, return_exceptions=True)
            self._lease_cleanup_task = None

        await self._stop_registration_backend()

        # Server doesn't use control plane for basic operation
        # if self.control_plane:
        #     await self.control_plane.stop()

        # Server doesn't use coordinator for basic operation
        # if self.coordinator:
        #     await self.coordinator.stop()

        await self._close_ingress_listener()

        if hasattr(self, 'transport') and self.transport:
            if hasattr(self.transport, 'stop'):
                await self.transport.stop()

        if hasattr(self, 'result_transport') and self.result_transport:
            if self.result_transport.server:
                self.result_transport.server.close()
                await self.result_transport.server.wait_closed()
        
        # ✅ Phase 3: Stop health reporting
        if self._health_reporter:
            await self._health_reporter.stop()
        
        await self._stop_diagnostics_server()
        logger.info("✓ Server stopped")
        return True

    async def _drain_v1_output_charges(self):
        """Release every retained-output charge, naming the one in flight.

        ``_release_v1_output_charge`` pops its key before awaiting the tenant
        release, so a cancel landing there leaves a charge that no longer
        appears in the dict. ``_v1_draining_key`` is what the cancel handler
        reads to report it.
        """
        charges = getattr(self, '_v1_output_charges', {})
        failed = []
        for key in list(charges):
            # Deliberately no try/finally around the assignment: a finally
            # would clear this during the cancellation unwind, before stop()'s
            # handler reads it. The handler resets it after reporting.
            self._v1_draining_key = key
            try:
                await self._release_v1_output_charge(key)
            except asyncio.CancelledError:
                # Leave the key set: this is exactly the in-flight charge the
                # cancel handler exists to name.
                raise
            except Exception as exc:
                # One tenant policy raising must not strand every charge behind
                # it -- they are independent releases, and the process is going
                # away either way. Report at the end so stop() still returns
                # False for an incomplete drain.
                logger.warning(
                    "Retained-output charge %s failed to release: %r", key, exc)
                failed.append(key)
            self._v1_draining_key = None
        residual = list(charges)
        if residual:
            # Reserved after the snapshot above; not an error at shutdown,
            # but never silent.
            logger.warning("Retained-output charge(s) reserved during shutdown "
                           "drain were not released: %s", residual)
        if failed:
            raise RuntimeError(
                f"{len(failed)} retained-output charge(s) failed to release: {failed}")

    async def _close_ingress_listener(self):
        """Stop accepting connections. Idempotent; safe on a half-built server."""
        listener = getattr(self, 'tcp_server', None)
        if listener:
            listener.close()
            await listener.wait_closed()
            self.tcp_server = None

    async def _write_ingress_response(self, writer, message_type, body):
        """Keep small-frame behavior while bounding every response drain."""
        if not isinstance(body, bytes) or len(body) > RESPONSE_CHUNK_BYTES:
            return await write_bounded_response(writer, message_type, body)
        from djinn.wire.response_framing import RESPONSE_WRITE_TIMEOUT_SECONDS
        try:
            async with asyncio.timeout(RESPONSE_WRITE_TIMEOUT_SECONDS):
                writer.write(bytes([message_type]))
                writer.write(len(body).to_bytes(8, 'big'))
                writer.write(body)
                await writer.drain()
        except BaseException:
            abort_response(writer)
            raise

    def _route_profile(self):
        # Production binds once at construction; lightweight handler fixtures
        # use the same policy without constructing GPU/model services.
        profile = getattr(self, '_deployment_profile', None)
        if profile is None:
            from djinn.core.deployment_profile import configured_profile
            profile = self._deployment_profile = configured_profile()
        profile.check_configuration()
        return profile

    async def _handle_connection(self, reader, writer):
        """Handle incoming TCP connections for operation requests."""
        addr = writer.get_extra_info('peername')
        logger.info(f"TCP CONNECTION: New connection from {addr}")

        try:
            from .transport.protocol import MessageType
            idle_seconds = float(os.environ.get('DJINN_CONNECTION_IDLE_SECONDS', '300'))
            served = 0
            while True:
                try:
                    if served:
                        # A kept-alive connection between requests holds no
                        # request state; bound how long it may sit idle.
                        try:
                            async with asyncio.timeout(idle_seconds):
                                first_byte = await reader.readexactly(1)
                        except TimeoutError:
                            break
                    else:
                        first_byte = await reader.readexactly(1)
                except asyncio.IncompleteReadError as exc:
                    if not exc.partial:
                        break
                    raise
                served += 1
                msg_type_value = struct.unpack('B', first_byte)[0]

                logger.info(
                    f"📥 SERVER: Received first byte from {addr}: "
                    f"0x{msg_type_value:02x} ({msg_type_value})"
                )

                try:
                    msg_type = MessageType(msg_type_value)
                except ValueError:
                    raise ValueError(
                        f"Invalid protocol: 0x{msg_type_value:02x} is not supported"
                    )

                logger.info(
                    f"🔍 Detected message type: {msg_type.name} "
                    f"(0x{msg_type_value:02x}) from {addr}"
                )

                from .model_turnover import wire_request_scope
                from djinn.core.deployment_profile import ProfileConfigurationChanged, refusal_frame
                refusal = None
                try:
                    profile = self._route_profile()
                except ProfileConfigurationChanged as error:
                    # The private worker uses the same route-specific refusal
                    # framing as its supervisor, including raw subgraph errors.
                    refusal = refusal_frame(self._deployment_profile, msg_type,
                                            code=error.code, message=str(error))
                else:
                    if not profile.allows(msg_type):
                        refusal = refusal_frame(profile, msg_type)
                if refusal is not None:
                    async with asyncio.timeout(RESPONSE_CLOSE_TIMEOUT_SECONDS):
                        writer.write(refusal)
                        await writer.drain()
                    break
                with wire_request_scope(self, msg_type):
                    if msg_type == MessageType.CACHE_QUERY:
                        await self._handle_cache_query_raw(reader, writer, addr)
                        break
                    if msg_type == MessageType.EXECUTE_SUBGRAPH:
                        await self._handle_execute_subgraph_raw(reader, writer, addr)
                        break
                    keep_alive = await self._handle_message_type_protocol(
                        reader, writer, msg_type.value, addr
                    )
                if not keep_alive:
                    break

        except Exception as e:
            logger.error(f"Error handling connection from {addr}: {e}")
            # Send error response to client before closing connection
            try:
                from djinn.core.secure_serializer import SecureSerializer
                error_response = {
                    'status': 'error',
                    'message': str(e)
                }
                if getattr(e, 'code', None):
                    error_response['code'] = e.code
                error_bytes = SecureSerializer.serialize_response(error_response)
                await self._write_ingress_response(writer, MessageType.ERROR, error_bytes)
                logger.info("✅ Error response sent to client")
            except Exception as send_error:
                logger.debug(f"Could not send error response: {send_error}")
                # Fall through to close connection anyway
        finally:
            try:
                # Flush any buffered response bytes, then close. The client reads a
                # length-prefixed response, so an immediate close after drain is safe.
                # (Previously slept a fixed 0.1s here, needlessly throttling per-request
                # turnover under concurrency.)
                async with asyncio.timeout(RESPONSE_CLOSE_TIMEOUT_SECONDS):
                    if not writer.is_closing():
                        await writer.drain()
                        writer.close()
                    # Keep every await in the timeout body. Awaiting close in
                    # a finally after drain was cancelled can outlive the one
                    # timeout cancellation when close also stalls.
                    await writer.wait_closed()
            except asyncio.CancelledError:
                abort_response(writer)
                raise
            except Exception:
                abort_response(writer)
    
    async def _handle_message_type_protocol(self, reader, writer, msg_type, addr):
        """Handle new message type protocol (REGISTER_MODEL, EXECUTE_MODEL).
        
        Uses secure JSON + binary serialization (no pickle for security).
        """
        from djinn.core.secure_serializer import SecureSerializer
        from .transport.protocol import MessageType
        response_started = False
        remote_output_lease = None
        request_charge = 0
        admitted_renewal = False
        # Bound before the first read so the cleanup below is safe on paths
        # that are cancelled or fail before a request is ever deserialized.
        request = None
        from .request_admission import RequestBudget
        if not hasattr(self, "_request_budget"):
            self._request_budget = RequestBudget()
        from djinn.core.remote_tensor_contract import RENEWAL_MAX_BYTES, is_bounded_renewal
        from djinn.wire.control_frame import InvalidActivationControl, model_activation_control
        if not hasattr(self, "_request_control_budget"):
            self._request_control_budget = RequestBudget(
                capacity=int(os.environ.get("DJINN_WORKER_CONTROL_BUFFER_BYTES", 64 * 1024**2)),
                max_body=RENEWAL_MAX_BYTES)
        ingress_budget = self._request_budget
        profile_ingress = (
            msg_type == MessageType.REMOTE_TENSOR
            and bool(os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_DIR"))
        )
        body_started_ns = body_completed_ns = deserialize_started_ns = 0

        try:
            logger.info(f"📥 Handling message type 0x{msg_type:02x} from {addr}")
            
            # Read length (8 bytes, big-endian)
            # Use timeout for large reads to prevent hanging
            import asyncio
            try:
                logger.info(f"Reading message length header (msg_type=0x{msg_type:02x}) from {addr}...")
                length_bytes = await asyncio.wait_for(
                    reader.readexactly(8),
                    timeout=10.0  # 10s timeout for length header
                )
                length = int.from_bytes(length_bytes, 'big')
                
                # ✅ BUG FIX: Log the raw bytes for debugging protocol mismatches
                logger.debug(f"Length header bytes: {length_bytes.hex()} = {length} bytes ({length / (1024*1024):.2f} MB)")
                
                # Reserve before any body read or binary deserialization. Hold the
                # charge through dispatch and response publication, including errors.
                request_bytes = None
                model_renewal = (msg_type == MessageType.RELEASE_STATE
                                 and self._route_profile().activation_handle_control(msg_type))
                exact_release = msg_type == MessageType.RELEASE_ACTIVATION
                if exact_release:
                    if length > RENEWAL_MAX_BYTES:
                        raise InvalidActivationControl("activation release exceeds the control frame limit")
                    request_charge = ingress_budget.reserve(length)
                    request_bytes = await asyncio.wait_for(reader.readexactly(length), timeout=5.0)
                    request = model_activation_control(request_bytes, msg_type,
                                                       require_epoch=self._route_profile().lifetime_v1)
                    if request is None:
                        raise InvalidActivationControl("invalid activation release frame")
                elif model_renewal or msg_type == MessageType.REMOTE_TENSOR_RENEW:
                    ingress_budget = self._request_control_budget
                    request_charge = ingress_budget.reserve(length)
                    request_bytes = await asyncio.wait_for(reader.readexactly(length), timeout=5.0)
                    if model_renewal:
                        request = model_activation_control(request_bytes, msg_type)
                        admitted_renewal = request is not None
                    else:
                        admitted_renewal = is_bounded_renewal(request_bytes)
                    if not admitted_renewal:
                        if model_renewal:
                            raise InvalidActivationControl("invalid bounded session control frame")
                        raise ValueError("control frame requires bounded renewal")
                else:
                    request_charge = ingress_budget.reserve(length)
                from .transport.protocol import MessageType

                # ✅ INFO: For registration messages, log large payloads for debugging
                # Models like Llama-13B can be 26GB or larger, which is expected
                if msg_type == MessageType.REGISTER_MODEL and length > 1 * 1024 * 1024:  # > 1MB
                    logger.info(
                        f"📦 REGISTER_MODEL message detected: length={length} bytes ({length / (1024*1024):.1f} MB), "
                        f"will check for binary protocol"
                    )
                
                logger.info(
                    f"📊 Message length: {length} bytes ({length / (1024*1024):.1f} MB, "
                    f"msg_type=0x{msg_type:02x}) from {addr}"
                )
                
                # The aggregate reservation covers StreamReader assembly and
                # decoding. Use one deadline for the complete request, not a fresh
                # timeout for every fragment a slow sender chooses to provide.
                if request_bytes is None:
                    if profile_ingress:
                        body_started_ns = time.perf_counter_ns()
                    request_bytes = await asyncio.wait_for(
                        reader.readexactly(length), timeout=300.0
                    )
                    if profile_ingress:
                        body_completed_ns = time.perf_counter_ns()

                logger.info(f"Deserializing request (msg_type=0x{msg_type:02x})...")
                try:
                    from djinn.core.model_execution_serializer import ModelExecutionSerializer
                    if exact_release or model_renewal:
                        # Already decoded from a bounded, tensor-free control frame.
                        pass
                    elif msg_type == MessageType.RESUME_FROM_CHECKPOINT:
                        logger.info("🔍 Detected resume-from-checkpoint binary request")
                        session_id, fingerprint, modified_activation, layer_index, use_stored_activation, return_last_token_only = ModelExecutionSerializer.deserialize_resume_from_checkpoint_request(request_bytes)
                        request = {
                            'session_id': session_id,
                            'fingerprint': fingerprint,
                            'modified_activation': modified_activation,
                            'layer_index': layer_index,
                            'use_stored_activation': use_stored_activation,
                            'return_last_token_only': return_last_token_only,
                            '_binary_protocol': True,
                        }
                        self._ensure_request_id(request)
                    elif len(request_bytes) >= 1 and request_bytes[0] == 0x02:  # Protocol version
                        logger.info("🔍 Detected binary protocol message (v2.3)")
                        try:
                            # Try to detect if it's a breakpoint request by checking structure
                            # Breakpoint requests have specific metadata with breakpoint_layer_index field
                            is_breakpoint_request = False
                            try:
                                # Peek at metadata to detect breakpoint vs regular execute
                                if len(request_bytes) >= 9:
                                    metadata_len = int.from_bytes(request_bytes[1:5], 'big')
                                    if 9 + metadata_len <= len(request_bytes):
                                        metadata_json = request_bytes[9:9+metadata_len].decode('utf-8', errors='ignore')
                                        is_breakpoint_request = 'breakpoint_layer_index' in metadata_json
                            except:
                                pass  # If peek fails, try normal deserialization
                            
                            if is_breakpoint_request:
                                logger.info("🔍 Detected breakpoint request (binary protocol)")
                                fingerprint, inputs, breakpoint_layer_index, wait_for_resume, session_id, profile_id, exec_options = ModelExecutionSerializer.deserialize_execute_with_breakpoint_request(request_bytes)
                                request = {
                                    'fingerprint': fingerprint,
                                    'inputs': inputs,
                                    'breakpoint_layer_index': breakpoint_layer_index,
                                    'wait_for_resume': wait_for_resume,
                                    'session_id': session_id,
                                    'profile_id': profile_id,
                                    '_message_type': MessageType.EXECUTE_WITH_BREAKPOINT,
                                }
                                request['_binary_protocol'] = True
                                self._normalize_qos_metadata(request, exec_options)
                                self._ensure_request_id(request)
                                logger.info("✅ Breakpoint binary protocol request deserialized successfully")
                            else:
                                logger.info("🔍 Detected regular execute request (binary protocol)")
                                fingerprint, inputs, profile_id, exec_options = ModelExecutionSerializer.deserialize_execute_request(request_bytes)
                                request = {
                                    'fingerprint': fingerprint,
                                    'inputs': inputs,
                                    'profile_id': profile_id
                                }
                                request['_binary_protocol'] = True
                                self._normalize_qos_metadata(request, exec_options)
                                self._ensure_request_id(request)
                                self._attach_stage_metadata(request, exec_options)
                                if msg_type == MessageType.EXECUTE_MODEL and any(
                                        key in exec_options for key in ('model_step', 'capture_attempt')):
                                    import hashlib
                                    # Retries resend the exact serialized request;
                                    # compare the actual ingress bytes, not a
                                    # caller-supplied or partial input digest.
                                    digest = hashlib.sha256(request_bytes).hexdigest()
                                    if 'model_step' in exec_options:
                                        request['_model_step_digest'] = digest
                                    if 'capture_attempt' in exec_options:
                                        request['_capture_attempt_digest'] = digest
                                logger.info("✅ Binary protocol request deserialized successfully")
                            
                            # Store request for keep-alive decision
                        except Exception as binary_error:
                            logger.error(f"Binary protocol deserialization failed: {binary_error}", exc_info=True)
                            raise binary_error
                    else:
                        # ✅ SECOND: Try secure JSON protocol (v2.0+)
                        from djinn.core.secure_serializer import SecureSerializer
                        logger.info(f"🔍 Attempting SecureSerializer.deserialize_request() for msg_type=0x{msg_type:02x}, length={len(request_bytes)} bytes")
                        if profile_ingress:
                            deserialize_started_ns = time.perf_counter_ns()
                        request = SecureSerializer.deserialize_request(request_bytes)
                        if msg_type == MessageType.EXECUTE_MODEL and any(
                                k in request for k in ('model_step', '_model_step', '_model_step_digest',
                                                       'capture_attempt', '_capture_attempt', '_capture_attempt_digest',
                                                       'kv_read', '_kv_read', 'choice_ids', '_choice_ids',
                                                       'prepare_capture', '_prepare_capture',
                                                       'model_step_receipt', '_model_step_receipt')):
                            raise ValueError('model-step, capture-attempt and versioned reads require the binary model protocol')
                        if (profile_ingress
                                and type(request.get("_profile_tag")) is str):
                            completed_ns = time.perf_counter_ns()
                            request["_profile_worker_ingress_ms"] = (
                                body_completed_ns - body_started_ns
                            ) / 1e6
                            request["_profile_worker_deserialize_ms"] = (
                                completed_ns - deserialize_started_ns
                            ) / 1e6
                        self._normalize_qos_metadata(request)
                        self._ensure_request_id(request)
                        logger.info(f"✅ Request deserialized: type={request.get('type')}, has_weights_binary={'weights_binary' in request}, model_id={request.get('model_id', 'N/A')[:30]}, keys={list(request.keys())[:10]}")
                        # Store request for keep-alive decision
                except Exception as deserialize_error:
                    logger.error(f"Failed to deserialize request: {deserialize_error}")
                    # ✅ REMOVED: Pickle fallback code (dead code + security risk)
                    # Pickle fallback was disabled by default and never used.
                    # All clients now use secure JSON + binary protocol.
                    raise ValueError(
                        f"Failed to deserialize request with secure protocol: {deserialize_error}. "
                        "Legacy pickle protocol is not supported. Please upgrade client to use secure protocol."
                    )
                
            except asyncio.TimeoutError:
                logger.error(f"Timeout reading message from {addr} (type={msg_type:02x})")
                raise RuntimeError("Request timeout - payload too large or connection too slow")
            except asyncio.IncompleteReadError as e:
                # ✅ BUG FIX: Better error message for protocol mismatch detection
                partial_len = len(e.partial) if e.partial else 0
                expected_len = e.expected if e.expected else 0
                
                # Check if this is a suspicious round number (protocol mismatch indicator)
                SUSPICIOUS_SIZES = [
                    64 * 1024 * 1024,      # 64MB (2^26)
                    128 * 1024 * 1024,     # 128MB (2^27)
                    256 * 1024 * 1024,     # 256MB (2^28)
                ]
                
                if expected_len in SUSPICIOUS_SIZES and partial_len < 1000:
                    # This is almost certainly a protocol mismatch
                    logger.error(
                        f"⚠️  PROTOCOL MISMATCH detected from {addr}: "
                        f"Expected {expected_len} bytes ({expected_len / (1024*1024):.1f} MB, round number), "
                        f"but only got {partial_len} bytes. "
                        f"This indicates the client is using a different protocol or connection state is corrupted. "
                        f"Message type: 0x{msg_type:02x}. "
                        f"Closing connection and requesting client to reconnect."
                    )
                    # Close connection to force client to reconnect with clean state
                    try:
                        writer.close()
                        await writer.wait_closed()
                    except:
                        pass
                    raise ValueError(
                        f"Protocol mismatch: expected {expected_len} bytes (suspicious round number), "
                        f"got {partial_len} bytes. Connection closed. Please reconnect."
                    )
                elif expected_len > 100 * 1024 * 1024:  # > 100MB is suspicious
                    logger.error(
                        f"⚠️  Suspicious large expected size ({expected_len} bytes = {expected_len / (1024*1024):.1f} MB) "
                        f"suggests protocol mismatch. "
                        f"Got {partial_len} bytes. "
                        f"Check if binary protocol detection is working correctly or if there's leftover data."
                    )
                else:
                    logger.error(
                        f"Incomplete read from {addr}: got {partial_len} bytes, expected {expected_len} bytes "
                        f"({expected_len / (1024*1024):.1f} MB). "
                        f"Possible causes: protocol mismatch, connection closed, or leftover data."
                    )
                raise RuntimeError(
                    f"Incomplete read: connection closed during transfer "
                    f"(got {partial_len} bytes, expected {expected_len} bytes)"
                )
            
            logger.debug(f"✅ Received message type 0x{msg_type:02x} from {addr}, length={length} bytes")
            
            # Import protocol constants
            from .transport.protocol import MessageType
            
            # Log finalization messages specifically
            if msg_type == MessageType.REGISTER_MODEL_FINALIZE:
                logger.info(f"🔍 FINALIZE message detected at TCP level: type=0x{msg_type:02x}, length={length} bytes from {addr}")
            
            # Extract request ID for correlation (if present)
            request_id = request.get('_request_id', 'unknown')
            if request_id != 'unknown':
                logger.debug(f"Request ID: {request_id}")
            from djinn.wire.traffic_accounting import (
                frame_payload_sha256,
                record_application_frame,
                tensor_payload_bytes,
                traffic_receipts_enabled,
            )
            _traffic = traffic_receipts_enabled()
            if _traffic:
                record_application_frame(
                    endpoint="server",
                    direction="client_to_server",
                    message_type=int(msg_type),
                    serialized_frame_bytes=1 + 8 + len(request_bytes),
                    logical_tensor_payload_bytes=tensor_payload_bytes(request),
                    request_id=str(request_id),
                    frame_sha256=frame_payload_sha256(request_bytes),
                )

            target_worker = request.get('_worker_id')
            if target_worker is not None and target_worker != self.node_id:
                response = {
                    'status': 'error',
                    'code': 'WRONG_WORKER',
                    'reason': 'worker_identity_mismatch',
                    'message': (
                        f"request targets worker {target_worker!r}, "
                        f"but reached {self.node_id!r}"
                    ),
                }
                response_bytes = SecureSerializer.serialize_response(response)
                response_started = True
                await self._write_ingress_response(writer, MessageType.ERROR, response_bytes)
                return

            # These optional routes retain request bodies beyond dispatch or
            # accumulate chunks without transferred admission. Refuse before
            # scheduling effects until that backing ownership is supported.
            ingress_refusal = None
            if msg_type == MessageType.EXECUTE_MODEL and request.get('_async_mode', False):
                ingress_refusal = {
                    'status': 'error', 'code': 'UNSUPPORTED_ASYNC_INGRESS',
                    'message': 'Framed async execution requires retained-input admission; use synchronous execution',
                }
            elif msg_type in (MessageType.REGISTER_MODEL_CHUNKED, MessageType.REGISTER_MODEL_CHUNK,
                              MessageType.REGISTER_MODEL_FINALIZE):
                ingress_refusal = {
                    'status': 'error', 'code': 'UNSUPPORTED_CHUNKED_REGISTRATION',
                    'message': 'Chunked registration requires retained-body admission; use bounded complete registration',
                }
            elif (msg_type == MessageType.REGISTER_MODEL
                  and getattr(self, '_registration_stopping', False)):
                ingress_refusal = {
                    'status': 'error', 'code': 'REGISTRATION_STOPPED',
                    'message': 'Server registration backend is stopping',
                }
            
            # ✅ FIX: Initialize flow control variables
            # Check flow control AFTER deserialization so we can detect binary protocol
            client_id = f"{addr[0]}:{addr[1]}"
            credits_needed = max(1, length // (1024 * 1024))  # 1 credit per MB, min 1
            credits_acquired = False
            
            # ✅ Bypass flow control for chunk transfers and binary protocol (they're already rate-limited by client)
            # Chunk transfers are expected to be concurrent, and the client's semaphore already
            # limits concurrency. Server-side flow control would block legitimate parallel transfers.
            # Binary protocol (single large message) should also bypass flow control to avoid blocking.
            request_type = request.get('type', '')
            is_chunk_transfer = request_type in ['REGISTER_MODEL_CHUNK', 'REGISTER_MODEL_CHUNKED']
            is_binary_protocol = request.get('_binary_protocol', False) or 'weights_binary' in request
            
            if not is_chunk_transfer and not is_binary_protocol and not admitted_renewal:
                # ✅ Acquire flow control credits before processing (skip for chunk transfers)
                from .flow_control import RequestTooLargeError

                overload_message = 'Server overloaded, please retry'
                try:
                    try:
                        credits_acquired = await self.flow_controller.acquire(
                            size=credits_needed,
                            client_id=client_id,
                            timeout=5.0
                        )
                    except RequestTooLargeError as too_large:
                        # Never admissible, so "please retry" would be a lie that
                        # invites an infinite retry loop. Say what is actually wrong.
                        credits_acquired = False
                        overload_message = str(too_large)
                        logger.error(
                            "Rejecting request from %s: %s", client_id, too_large
                        )

                    if not credits_acquired:
                        # Server overloaded - send error response
                        logger.warning(f"Server overloaded, rejecting request from {client_id}")
                        error_response = {
                            'status': 'error',
                            'message': overload_message,
                            '_request_id': request.get('_request_id')
                        }
                        response_bytes = SecureSerializer.serialize_response(error_response)
                        response_len = len(response_bytes)
                        response_started = True
                        await self._write_ingress_response(writer, MessageType.ERROR, response_bytes)
                        return
                except Exception as flow_error:
                    logger.error(f"Flow control error: {flow_error}")
                    if response_started:
                        raise
                    # An admission failure must not become permission to execute.
                    raise
            else:
                # Chunk transfers and binary-protocol requests bypass flow control.
                #
                # This must stay False. It used to be set True with the comment
                # "Mark as acquired to skip release later", but the `finally` below
                # releases precisely WHEN the flag is true, so the comment described
                # the opposite of the effect: every bypassed request -- which is
                # every binary REGISTER_MODEL -- handed back credits it had never
                # taken. Because release() can only clamp against the GLOBAL
                # outstanding total, those phantom credits were taken out of
                # whatever another tenant genuinely held, so the pool reported free
                # capacity that was actually in flight, and the real holder's own
                # release was then clamped and left an unreturnable residual.
                logger.debug(f"Bypassing flow control for chunk transfer from {client_id}")
                credits_acquired = False
            
            # Handle based on message type
            logger.info(f"Processing message type 0x{msg_type:02x}...")
            try:
                if ingress_refusal is not None:
                    response = ingress_refusal
                elif msg_type == MessageType.REGISTER_MODEL:
                    # ✅ OPTIMIZATION: Check if this is direct binary protocol
                    has_weights_binary = 'weights_binary' in request
                    request_keys_sample = [k for k in list(request.keys())[:15] if k not in ['weights_binary', 'architecture_data']]  # Sample keys excluding large binary fields
                    logger.info(
                        f"   🔍 REGISTER_MODEL routing check: "
                        f"has_weights_binary={has_weights_binary}, "
                        f"model_id={request.get('model_id', 'N/A')[:40]}, "
                        f"model_class={request.get('model_class', 'N/A')[:60]}, "
                        f"sample_keys={request_keys_sample}"
                    )
                    if has_weights_binary:
                        logger.info(f"   ✅ Routing to _handle_register_model_binary() - binary protocol detected")
                        # PHASE 2: Use background queue for registration (non-blocking)
                        if self._registration_queue is not None:
                            # Queue for background processing
                            response_future = asyncio.Future()
                            try:
                                await self._registration_queue.put({
                                    'request': request,
                                    'future': response_future,
                                    'client_addr': addr
                                })
                                logger.debug(f"Registration queued for background processing (fingerprint={request.get('fingerprint', 'unknown')[:8]})")
                                # Wait for background worker to complete
                                cancellation = None
                                while not response_future.done():
                                    try:
                                        await asyncio.shield(response_future)
                                    except asyncio.CancelledError as exc:
                                        cancellation = exc
                                response = response_future.result()
                                if cancellation is not None:
                                    raise cancellation
                            except asyncio.QueueFull:
                                logger.warning("Registration queue full, falling back to synchronous processing")
                                response = await self._handle_register_model_binary(request)
                        else:
                            # Fallback to synchronous processing if queue not available
                            response = await self._handle_register_model_binary(request)
                    else:
                        logger.info(f"   ⚠️  Routing to _handle_register_model() - non-binary path (no weights_binary in request)")
                        response = await self._handle_register_model(request)
                elif msg_type == MessageType.EXECUTE_MODEL:
                    # Tell the V1 path that this request has a transport owner,
                    # so a blocking response keeps its retained-output charge
                    # until the bytes are actually written rather than dropping
                    # it at handler return while serialization still reads them.
                    request['_v1_transport_owned'] = True
                    response = await self._handle_execute_model(request)
                elif msg_type == MessageType.EXECUTE_WITH_BREAKPOINT:
                    response = await self._handle_execute_with_breakpoint(request)
                elif msg_type == MessageType.EXECUTE_STAGE:
                    response = await self._handle_execute_stage(request)
                elif msg_type == MessageType.INIT_MODEL:
                    response = await self._handle_init_model(request)
                elif msg_type == MessageType.WARMUP_GPU:
                    response = await self._handle_warmup_gpu(request)
                elif msg_type == MessageType.GET_CAPABILITIES:
                    response = await self._handle_get_capabilities(request)
                elif msg_type == MessageType.CACHE_QUERY:
                    response = await self._handle_cache_query(request)
                elif msg_type in (
                    MessageType.PERSIST_STATE,
                    MessageType.READ_STATE,
                    MessageType.WRITE_STATE,
                    MessageType.RELEASE_STATE,
                    MessageType.RELEASE_ACTIVATION,
                ):
                    response = await self._handle_persistent_state(msg_type, request)
                elif msg_type == MessageType.COMPARE_AND_SWAP_STATE:
                    response = await self._handle_compare_and_swap_state(request)
                elif msg_type == MessageType.EXECUTE_STATE_PROGRAM:
                    response = await self._handle_execute_state_program(request)
                elif msg_type == MessageType.TENSOR_PROCESS_ADOPT:
                    response = await self._handle_tensor_process_adopt(request)
                elif msg_type == MessageType.TENSOR_PROCESS_EXECUTE:
                    response = await self._handle_tensor_process_execute(request)
                elif msg_type in (MessageType.REMOTE_TENSOR, MessageType.REMOTE_TENSOR_RENEW):
                    response = await self._handle_remote_tensor(request)
                    remote_output_lease = response.pop('_remote_tensor_output_lease', None)
                elif msg_type == MessageType.FENCE:
                    response = await self._handle_fence(request)
                elif msg_type == MessageType.RESOURCE_REPORT:
                    response = await self._handle_resource_report(request)
                elif msg_type == MessageType.EXPORT_STATE:
                    response = await self._handle_export_state(request)
                elif msg_type == MessageType.IMPORT_STATE:
                    response = await self._handle_import_state(request)
                elif msg_type == MessageType.CLOSE_SESSION:
                    response = await self._handle_close_session(request)
                elif msg_type == MessageType.QUERY_RESULT:
                    response = await self._handle_query_result(request)
                elif msg_type == MessageType.SIGNAL_PHASE:
                    response = await self._handle_signal_phase(request)
                elif msg_type == MessageType.EXECUTE_BATCH:
                    response = await self._handle_execute_batch(request)
                elif msg_type == MessageType.RESUME_FROM_CHECKPOINT:
                    response = await self._handle_resume_from_checkpoint(request)
                elif msg_type == MessageType.REGISTER_MODEL_CHUNKED:
                    logger.info(f"Handling REGISTER_MODEL_CHUNKED message...")
                    response = await self._handle_register_model_chunked(request, reader, writer, addr)
                elif msg_type == MessageType.REGISTER_MODEL_CHUNK:
                    logger.info(f"📥 Handling REGISTER_MODEL_CHUNK message from {addr}...")
                    # ✅ OPTIMIZATION: Process chunk asynchronously (fire-and-forget)
                    # Don't wait for processing, send response immediately
                    # This allows client to send next chunk without waiting
                    response_task = asyncio.create_task(self._handle_register_model_chunk(request))
                    # Send immediate success response (chunk received, processing async)
                    response = {
                        'status': 'success',
                        'message': 'Chunk received (processing async)'
                    }
                    logger.info(f"✅ REGISTER_MODEL_CHUNK received (processing async)")
                elif msg_type == MessageType.REGISTER_MODEL_FINALIZE:
                    logger.info(f"Handling REGISTER_MODEL_FINALIZE message...")
                    response = await self._handle_register_model_finalize(request)
                else:
                    logger.warning(f"Unknown message type: 0x{msg_type:02x}")
                    response = {
                        'status': 'error',
                        'message': f'Unknown message type: {msg_type:02x}'
                    }
            finally:
                # ✅ Always release flow control credits
                if credits_acquired:
                    try:
                        await self.flow_controller.release(credits_needed, client_id=client_id)
                    except Exception as release_error:
                        logger.error(f"Error releasing flow control credits: {release_error}")
            
            # ✅ OPTIMIZATION: Skip response for fire-and-forget requests
            if request.get('_fire_and_forget', False) and ingress_refusal is None:
                logger.debug(f"Skipping response for fire-and-forget request (chunk_id={request.get('chunk_id', 'unknown')})")
                return  # Client closed connection, no response needed
            
            logger.info(f"Sending response (status={response.get('status', 'unknown')})...")
            # Add request ID to response for correlation
            if '_request_id' in request:
                response['_request_id'] = request['_request_id']
            
            # Send response (message type + length + serialized data)
            try:
                # Use binary protocol for EXECUTE_MODEL and EXECUTE_WITH_BREAKPOINT responses (2-3x faster)
                if msg_type == MessageType.EXECUTE_MODEL:
                    from djinn.core.model_execution_serializer import ModelExecutionSerializer
                    # Extract result, metrics, status from response dict
                    result = response.get('result')
                    metrics = dict(response.get('metrics', {}))
                    if response.get('code'):
                        metrics['error_code'] = response['code']
                    if response.get('reason'):
                        metrics['error_reason'] = response['reason']
                    if response.get('epoch') is not None:
                        metrics['epoch'] = response['epoch']
                    if os.environ.get('DJINN_MODEL_KEEP_ALIVE', '1') == '1':
                        # Capability, not a request: this worker keeps the
                        # connection open after a complete EXECUTE_MODEL frame,
                        # so the client may reuse it. Older workers omit it and
                        # their clients keep one connection per request.
                        metrics['connection_reusable'] = True
                    status = response.get('status', 'success')
                    response_bytes = request.get('_model_step_segments')
                    if response_bytes is None:
                        response_bytes = request.get('_capture_attempt_segments')
                    if response_bytes is None:
                        response_bytes = ModelExecutionSerializer.serialize_execute_response_segments(
                            result=result,
                            metrics=metrics,
                            status=status,
                            message=response.get('message')
                        )
                    logger.info("✅ Response serialized using binary protocol (EXECUTE_MODEL)")
                elif msg_type == MessageType.EXECUTE_WITH_BREAKPOINT:
                    # Use pre-serialized binary response from handler
                    if '_serialized_response' in response:
                        response_bytes = response['_serialized_response']
                        logger.info("✅ Response using pre-serialized binary protocol (EXECUTE_WITH_BREAKPOINT)")
                    else:
                        # Fallback: error response using binary protocol (same as success path)
                        from djinn.core.model_execution_serializer import ModelExecutionSerializer
                        response_bytes = ModelExecutionSerializer.serialize_execute_with_breakpoint_response(
                            result=None,
                            checkpoint_time_ms=0.0,
                            restore_time_ms=0.0,
                            checkpoint_size_mb=0.0,
                            overhead_percent=0.0,
                            metrics={},
                            status='error',
                            message=response.get('message', 'Breakpoint execution failed')
                        )
                        logger.warning("⚠️  Using error response with binary protocol (EXECUTE_WITH_BREAKPOINT)")
                elif msg_type == MessageType.RESUME_FROM_CHECKPOINT:
                    if '_serialized_response' in response:
                        response_bytes = response['_serialized_response']
                        logger.info("✅ Response using pre-serialized binary protocol (RESUME_FROM_CHECKPOINT)")
                    else:
                        response_bytes = ModelExecutionSerializer.serialize_resume_from_checkpoint_response(
                            result=None,
                            status=response.get('status', 'error'),
                            message=response.get('message', 'Resume from checkpoint failed')
                        )
                else:
                    # Use secure JSON protocol for other message types
                    from djinn.core.secure_serializer import SecureSerializer
                    if (
                        msg_type == MessageType.REMOTE_TENSOR
                        and os.environ.get(
                            'DJINN_REMOTE_TENSOR_SEGMENTED_RESPONSE', '1'
                        ) == '1'
                    ):
                        response_bytes = SecureSerializer.serialize_response_segments(
                            response
                        )
                    else:
                        response_bytes = SecureSerializer.serialize_response(response)
                response_len = len(response_bytes)
                if _traffic:
                    record_application_frame(
                        endpoint="server",
                        direction="server_to_client",
                        message_type=int(msg_type),
                        serialized_frame_bytes=1 + 8 + response_len,
                        logical_tensor_payload_bytes=tensor_payload_bytes(response),
                        request_id=str(request.get('_request_id', 'unknown')),
                        status=str(response.get('status', 'unknown')),
                        frame_sha256=(response_bytes.frame_sha256()
                                      if hasattr(response_bytes, 'frame_sha256')
                                      else frame_payload_sha256(response_bytes)),
                    )
                
                logger.debug(f"📤 Writing response: type=0x{msg_type:02x}, length={response_len} bytes ({response_len / (1024*1024):.2f} MB)")
                
                # ✅ DIAGNOSTIC: Log response size breakdown
                if msg_type == MessageType.EXECUTE_MODEL and 'result' in response:
                    result = response.get('result', {})
                    if isinstance(result, dict) and 'data' in result:
                        result_size = len(result.get('data', b''))
                        logger.info(f"🔍 [DIAGNOSTIC] Result tensor size: {result_size} bytes ({result_size / (1024*1024):.2f} MB)")
                
                # Keep the immutable serialized body and bound transport writes;
                # do not reconstruct it in another full-size outer-frame buffer.
                response_started = True
                await self._write_ingress_response(writer, msg_type, response_bytes)
                logger.debug("Flushing response...")
                logger.info(f"✅ Response flushed successfully ({response_len} bytes)")
                
                # For finalize, give extra time for client to read
                if msg_type == MessageType.REGISTER_MODEL_FINALIZE:
                    await asyncio.sleep(0.1)  # Small delay to ensure response is fully sent
                logger.info(f"✅ Response sent successfully")
                # Persistence is a protocol property, not a client-selected
                # option for arbitrary handlers. State-program invocations are
                # replay-safe by invocation ID; legacy RPCs retain the original
                # one-request-per-connection boundary.
                if (msg_type == MessageType.EXECUTE_MODEL
                        and os.environ.get('DJINN_MODEL_KEEP_ALIVE', '1') == '1'):
                    # A complete EXECUTE_MODEL frame leaves the stream at a
                    # message boundary, so the connection may carry the next
                    # request. The client never resends on it: a reused
                    # connection is only a transport, not a retry channel, and
                    # any failure (here or at the client) discards it. A client
                    # that closes after one exchange ends the loop at a clean EOF.
                    return True
                return bool(
                    request.get("_keep_alive", False)
                    and msg_type in (
                        MessageType.EXECUTE_STATE_PROGRAM,
                        MessageType.TENSOR_PROCESS_ADOPT,
                        MessageType.TENSOR_PROCESS_EXECUTE,
                    )
                )
            except (ConnectionResetError, BrokenPipeError, OSError) as conn_error:
                # ✅ Handle connection loss gracefully (expected for fire-and-forget)
                # Only log as debug, not error, since this is expected behavior
                logger.debug(f"Connection closed by client (expected for fire-and-forget): {conn_error}")
                if response_started:
                    abort_response(writer)
            except Exception as send_error:
                logger.error(f"Failed to send response: {send_error}")
                # Don't re-raise - connection might be closed, but we tried
                raise
            
        except asyncio.CancelledError:
            if response_started:
                abort_response(writer)
            raise
        except Exception as e:
            logger.error(f"Error handling message type {msg_type:02x} from {addr}: {e}")
            import traceback
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            if response_started:
                # Once any response bytes may have escaped, a second ERROR
                # frame would be interpreted as part of the incomplete body.
                abort_response(writer)
                return False
            # Send error response
            try:
                error_response = {
                    'status': 'error',
                    'message': str(e)
                }
                if isinstance(e, InvalidActivationControl):
                    error_response['code'] = e.code
                try:
                    error_bytes = SecureSerializer.serialize_response(error_response)
                except Exception as serialize_error:
                    # Should never happen, but log and use minimal error response
                    logger.error(f"Failed to serialize error response: {serialize_error}")
                    # Create minimal error response
                    minimal_error = {
                        'status': 'error',
                        'message': str(e)
                    }
                    error_bytes = SecureSerializer.serialize_response(minimal_error)
                error_len = len(error_bytes)
                await self._write_ingress_response(writer, MessageType.ERROR, error_bytes)
                logger.info("✅ Error response sent")
            except (ConnectionResetError, BrokenPipeError, OSError) as conn_error:
                # ✅ Handle connection loss gracefully (expected for fire-and-forget)
                logger.debug(f"Connection closed by client (expected for fire-and-forget): {conn_error}")
            except Exception as send_error:
                logger.error(f"Failed to send error response: {send_error}")
                # Connection might be closed, but we tried
        finally:
            step_send = (request.get('_model_step_send')
                         if isinstance(request, dict) else None)
            if step_send is not None:
                self._release_model_step_borrow(step_send)
            capture_send = (request.get('_capture_attempt_send')
                            if isinstance(request, dict) else None)
            if capture_send is not None:
                self._release_capture_attempt_borrow(capture_send)
            deferred = (request.get('_v1_transport_release_key')
                        if isinstance(request, dict) else None)
            if deferred is not None:
                # Scheduled rather than awaited: this block also runs under
                # cancellation, where a second cancel landing on an await would
                # strand the charge permanently.
                asyncio.create_task(self._release_v1_output_charge(deferred))
            ingress_budget.release(request_charge)
            if remote_output_lease is not None:
                # Remote tensor RPCs are one-shot. drain() alone can leave a
                # queued body: close flushes it, cancellation/error aborts it.
                from djinn.wire.response_framing import close_bounded_writer
                try:
                    await close_bounded_writer(writer)
                finally:
                    remote_output_lease.release()

    
    async def _handle_register_model_binary(self, request: Dict) -> Dict:
        from .model_turnover import run_registration
        return await run_registration(self, request, self._handle_register_model_binary_body)

    async def _run_registration_cpu(self, function, *args, **kwargs):
        """Join configured registration workers before releasing request ownership."""
        import contextvars
        from functools import partial

        future = asyncio.get_running_loop().run_in_executor(
            self._registration_executor, contextvars.copy_context().run,
            partial(function, *args, **kwargs),
        )
        cancellation = None
        while not future.done():
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError as exc:
                cancellation = exc
            except BaseException:
                break
        try:
            result = future.result()
        except BaseException as exc:
            if cancellation is not None:
                raise cancellation from exc
            raise
        if cancellation is not None:
            # Load/deserialization has no published effect. The returned CPU
            # object is discarded while the caller still owns its scope.
            raise cancellation
        return result

    def _registration_identity(self, request, *, kind, model_id=None):
        """Metadata binding in addition to full concrete bytes/pinned source."""
        import hashlib

        fingerprint = request.get('fingerprint')
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError('registration requires a nonempty fingerprint')
        descriptor = request.get('descriptor', {})
        if not isinstance(descriptor, dict):
            raise ValueError('registration descriptor must be a dictionary')
        model_class = request.get('model_class', descriptor.get('model_class'))
        if not isinstance(model_class, str) or not model_class:
            raise ValueError('registration requires a model class')
        if descriptor.get('model_class', model_class) != model_class:
            raise ValueError('top-level and descriptor model classes disagree')
        config = request.get('config', descriptor.get('config'))
        if 'config' in descriptor and descriptor['config'] != config:
            raise ValueError('top-level and descriptor configurations disagree')
        identity = {
            'schema': 'djinn.registration/v1', 'kind': kind,
            'model_id': model_id if model_id is not None else request.get('model_id'),
            'model_class': model_class, 'config': config, 'descriptor': descriptor,
        }
        if kind == 'concrete':
            architecture = request.get('architecture_data')
            if architecture is not None and not isinstance(architecture, (bytes, bytearray)):
                raise ValueError('binary architecture must be JSON bytes')
            identity['architecture_sha256'] = (
                hashlib.sha256(architecture).hexdigest() if architecture is not None else None)
        else:
            identity['revision'] = request.get('revision')
            policy = getattr(self, 'config', None)
            identity['load_dtype'] = getattr(policy, 'registration_dtype', None)
            identity['attention_implementation'] = getattr(
                policy, 'registration_attention_implementation', None)
        # Copy only protocol metadata, never tokens, request IDs or caller-owned
        # mutable dictionaries. Non-JSON metadata fails before publication.
        return json.loads(json.dumps(identity, sort_keys=True, allow_nan=False))

    @staticmethod
    def _registration_conflict(fingerprint):
        return {
            'status': 'error', 'code': 'MODEL_IDENTITY_CONFLICT',
            'message': f'Model {fingerprint[:8]} conflicts with its registered identity',
        }

    async def _handle_register_model_binary_body(self, request: Dict) -> Dict:
        """
        Handle model registration with direct binary protocol (optimized path).
        
        This is the fast path that avoids JSON overhead and intermediate dict structures.
        
        PHASE 2: Now includes deduplication locks and thread pool for CPU-bound work.
        """
        registration_start = time.time()
        try:
            fingerprint = request['fingerprint']
            
            # PHASE 2: Get or create lock for this fingerprint (deduplication)
            if fingerprint not in self._registration_locks:
                self._registration_locks[fingerprint] = asyncio.Lock()
            
            async with self._registration_locks[fingerprint]:
                # Offered binary state must be decoded and checked even when
                # this lookup fingerprint is already present.
                return await self._register_model_binary_impl(request, registration_start)
        except Exception as e:
            logger.error(f"Registration failed: {e}", exc_info=True)
            return {
                'status': 'error',
                'message': str(e)
            }
    
    async def _register_model_binary_impl(self, request: Dict, registration_start: float) -> Dict:
        """
        PHASE 2: Internal implementation of binary registration.
        
        This method handles the actual registration work, which can be run in:
        - Background worker (async)
        - Thread pool (CPU-bound HuggingFace loading)
        """
        fingerprint = request['fingerprint']
        descriptor = request['descriptor']
        weight_ids = request['weight_ids']
        weights_binary = request['weights_binary']
        architecture_data = request.get('architecture_data')
        identity = self._registration_identity(request, kind='concrete')
        
        logger.info(f"✅ PHASE 2: Received direct binary protocol registration ({len(weights_binary) / (1024*1024):.1f} MB)")
        
        # PHASE 2: Run CPU-bound deserialization in thread pool
        from djinn.core.weight_deserializer import deserialize_weights_binary
        
        deserialize_start = time.time()
        uncached_weights = await self._run_registration_cpu(
            deserialize_weights_binary, weights_binary)
        deserialize_time = (time.time() - deserialize_start) * 1000
        
        logger.info(f"✅ PHASE 2: Binary deserialization complete: {deserialize_time:.1f}ms for {len(uncached_weights)} weights")
        
        from .model_registration import publish_concrete_registration
        return await publish_concrete_registration(
            self, request, uncached_weights, registration_start)

    def _reconstruct_registration_model_sync(self, fingerprint, descriptor, architecture_data, state):
        """Prepare a private CPU model; never publish into a provisional cache."""
        from .model_security import ModelSecurityValidator
        from .model_cache_v23 import digest_state_dict

        ModelSecurityValidator().validate_model_registration(
            fingerprint=fingerprint, architecture_data=architecture_data, state_dict=state)
        # assign=True preserves offered dtypes/storage. Capture identity before
        # load hooks can mutate those shared input buffers.
        # Every path must agree on the mode, or two correct digests of the
        # same bytes compare unequal and a valid registration is refused as a
        # content conflict.
        from .model_cache_v23 import full_content_mode
        offered_digest = digest_state_dict(state, full_content_mode())
        registry = get_architecture_registry()
        # Do not let an old architecture cached under a reused fingerprint
        # replace the architecture offered by this transaction.
        staging_key = 'registration:' + uuid.uuid4().hex
        try:
            with torch.device('cpu'):
                model = registry.load_architecture(staging_key, architecture_data, descriptor)
                model.load_state_dict(state, strict=True, assign=True)
                model.eval()
            if offered_digest != digest_state_dict(model.state_dict(), full_content_mode()):
                raise ValueError('reconstructed state differs from offered binary weights')
            return model
        finally:
            registry.architecture_cache.pop(staging_key, None)
            registry.config_cache.pop(staging_key, None)

    @staticmethod
    def _publish_verified_registration(cache, fingerprint, model, model_id, identity):
        """Admit content and service identity in the cache's one publication."""
        if identity is None:
            raise ValueError('service registration requires a verified identity')
        from .host_load_admission import finish_host_load
        published = False
        try:
            published = cache.register_model(
                fingerprint, model, model_id, registration_identity=identity)
            return published
        finally:
            finish_host_load(model, published=published)
    
    def _load_huggingface_model_sync(self, model_id: str):
        """PHASE 2: Synchronous HuggingFace model loading (runs in thread pool)."""
        from transformers import AutoConfig, AutoModelForImageClassification, AutoModel, AutoModelForCausalLM, AutoModelForSeq2SeqLM
        
        config = AutoConfig.from_pretrained(model_id)
        model_type = getattr(config, "model_type", "")
        
        if model_type == "whisper":
            from transformers import WhisperForConditionalGeneration
            return WhisperForConditionalGeneration.from_pretrained(model_id)
        elif getattr(config, "is_encoder_decoder", False):
            return AutoModelForSeq2SeqLM.from_pretrained(model_id)
        elif model_type in {"resnet", "vit", "efficientnet", "convnext", "deit", "swin"}:
            return AutoModelForImageClassification.from_pretrained(model_id)
        else:
            try:
                return AutoModelForCausalLM.from_pretrained(model_id)
            except:
                try:
                    return AutoModelForImageClassification.from_pretrained(model_id)
                except:
                    return AutoModel.from_pretrained(model_id)
            logger.error(f"❌ Binary model registration failed: {e}")
            import traceback
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            return {
                'status': 'error',
                'message': str(e)
            }
    
    def _load_registration_model_sync(self, model_id, revision=None, hf_access_token=None):
        """Load a HuggingFace model for registration.

        Synchronous and CPU/IO-bound (a multi-GB checkpoint read): call it via
        run_in_executor so the asyncio event loop is not blocked. Mirrors the
        architecture detection the non-binary registration path has always used.
        """
        from transformers import (
            AutoConfig, AutoModel, AutoModelForCausalLM,
            AutoModelForSeq2SeqLM, AutoModelForImageClassification,
        )
        hf_common_kwargs = {}
        precision = getattr(getattr(self, 'config', None), 'registration_dtype', None)
        if precision not in (None, 'float16', 'float32'):
            raise ValueError('unsupported fixed registration precision')
        load_dtype = torch.float32 if precision == 'float32' else torch.float16
        fallback_precision = {'torch_dtype': load_dtype} if precision is not None else {}
        attention = getattr(getattr(self, 'config', None), 'registration_attention_implementation', None)
        if attention is not None:
            if attention not in {'eager', 'sdpa'}:
                raise ValueError('unsupported registration attention implementation')
            hf_common_kwargs['attn_implementation'] = attention
        if revision:
            hf_common_kwargs['revision'] = revision
        if hf_access_token:
            # Use 'token' (newer Transformers versions don't allow both).
            hf_common_kwargs['token'] = hf_access_token

        config = None
        try:
            config = AutoConfig.from_pretrained(model_id, **hf_common_kwargs)
            logger.info(
                "   AutoConfig loaded: model_type=%s is_encoder_decoder=%s",
                getattr(config, "model_type", "unknown"),
                getattr(config, "is_encoder_decoder", False),
            )
        except Exception as config_error:
            logger.warning(f"   Failed to load AutoConfig for {model_id}: {config_error}")

        model = None
        if config is not None:
            model_type = getattr(config, "model_type", "")
            if model_type == "whisper":
                from transformers import WhisperForConditionalGeneration
                model = WhisperForConditionalGeneration.from_pretrained(
                    model_id, torch_dtype=load_dtype, low_cpu_mem_usage=True, **hf_common_kwargs)
            elif getattr(config, "is_encoder_decoder", False):
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_id, torch_dtype=load_dtype, low_cpu_mem_usage=True, **hf_common_kwargs)
            elif model_type in {"resnet", "vit", "efficientnet", "convnext", "deit", "swin"}:
                try:
                    model = AutoModelForImageClassification.from_pretrained(
                        model_id, torch_dtype=load_dtype, low_cpu_mem_usage=True, **hf_common_kwargs)
                except Exception as vision_error:
                    logger.warning(f"   AutoModelForImageClassification failed ({vision_error}); falling back to AutoModel")
                    model = AutoModel.from_pretrained(model_id, low_cpu_mem_usage=True, **fallback_precision, **hf_common_kwargs)

        if model is None:
            try:
                # Decoder-only (GPT/Llama/etc) is the common case.
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, torch_dtype=load_dtype, low_cpu_mem_usage=True, **hf_common_kwargs)
            except Exception as causal_lm_error:
                # This is the common-case loader, so its failure is usually the
                # real root cause (e.g. a transient HF Hub error, a bad
                # revision, a network hiccup) -- log it now, matching the
                # config_error/vision_error blocks above and below. Without
                # this, the exception is discarded here (a bare `except
                # Exception:` with no `as` and no log statement previously)
                # and only the FALLBACKS' errors ever reach the log, which are
                # frequently misleading (e.g. AutoModelForImageClassification
                # complaining about the wrong model class for what is, in
                # fact, a perfectly valid causal-LM checkpoint that simply
                # failed to load for an unrelated transient reason).
                logger.warning(f"   AutoModelForCausalLM failed for {model_id}: {causal_lm_error}; trying fallbacks")
                try:
                    model = AutoModelForImageClassification.from_pretrained(
                        model_id, torch_dtype=load_dtype, low_cpu_mem_usage=True, **hf_common_kwargs)
                except Exception as vision_error:
                    logger.warning(f"   AutoModelForImageClassification failed ({vision_error}); falling back to AutoModel")
                    model = AutoModel.from_pretrained(model_id, low_cpu_mem_usage=True, **fallback_precision, **hf_common_kwargs)

        model.eval()
        logger.info(f"   Loaded model class: {model.__class__.__name__}")
        return model

    async def _handle_register_model(self, request: Dict) -> Dict:
        from .model_turnover import run_registration
        return await run_registration(self, request, self._handle_register_model_body)

    async def _handle_register_model_body(self, request: Dict) -> Dict:
        """Register a verified pinned ghost, or fully revalidate a local fixture.

        A fingerprint lookup alone is never evidence of checkpoint identity.
        Pinned hub descriptors permit bounded metadata-only retries after their
        first verified load. A mutable local directory requires a full reload
        and content check on every registration, preserving fixture support.
        """
        try:
            import re
            from pathlib import Path

            fingerprint = request.get('fingerprint', '')
            model_id = request.get('model_id', '')
            model_class = request.get('model_class', '')
            revision = request.get('revision')
            hf_access_token = request.get('hf_access_token')

            if any(key in request for key in ('weights_binary', 'uncached_weights', 'state_dict')):
                raise ValueError('offered concrete state requires binary registration')
            if not (isinstance(model_id, str) and model_id
                    and isinstance(model_class, str) and model_class.startswith('transformers.')):
                raise ValueError('ghost registration requires a HuggingFace model ID and class')
            local = Path(model_id).is_dir()
            if not local and (not isinstance(revision, str)
                              or re.fullmatch(r'[0-9a-f]{40}', revision) is None):
                return {
                    'status': 'error', 'code': 'UNPINNED_MODEL_REVISION',
                    'message': 'Ghost hub registration requires a full immutable 40-hex checkpoint revision',
                }
            if local and revision is not None:
                raise ValueError('local checkpoints cannot claim a hub revision')
            identity = self._registration_identity(
                request, kind='local_checkpoint' if local else 'pinned_checkpoint',
                model_id=str(Path(model_id).resolve()) if local else model_id)

            from .model_cache_v23 import get_model_cache_v23
            model_cache = get_model_cache_v23()

            # (2) Coalesce concurrent registrations of the same fingerprint. The
            # check-and-create is safe on the single-threaded loop (no await between).
            if fingerprint not in self._registration_locks:
                self._registration_locks[fingerprint] = asyncio.Lock()
            async with self._registration_locks[fingerprint]:
                # Unknown/unbound descriptors fail closed even if the lookup
                # fingerprint already exists through a different entry point.
                identity_match = model_cache.validate_cached_registration(
                    fingerprint, registration_identity=identity)
                if identity_match is False:
                    return self._registration_conflict(fingerprint)
                if identity_match is True and not local:
                    return {'status': 'success', 'fingerprint': fingerprint, 'message': 'already_registered'}

                logger.info(f"📝 Registering model {fingerprint[:8]} (v2.3, non-binary); loading {model_id} off the event loop")
                from .host_load_admission import load_with_host_admission
                model = await self._run_registration_cpu(
                    load_with_host_admission, self._load_registration_model_sync,
                    model_id, revision, hf_access_token,
                    floating_dtype_bytes=(2 if getattr(getattr(self, 'config', None), 'registration_dtype', None) == 'float16'
                                          else None))
                if not local:
                    observed_revision = getattr(getattr(model, 'config', None), '_commit_hash', None)
                    if observed_revision != revision:
                        raise ValueError('loaded checkpoint did not attest the requested immutable revision')

                if not self._publish_verified_registration(
                        model_cache, fingerprint, model, model_id, identity):
                    # A refused registration must be an error response. Returning
                    # success left the client believing the model was ready and turned
                    # the real failure into "not found in cache" one request later.
                    return self._registration_conflict(fingerprint)

                logger.info(f"✅ Model {fingerprint[:8]} registered in v2.3 cache")
                return {'status': 'success', 'fingerprint': fingerprint}

        except Exception as e:
            logger.error(f"Model registration failed: {e}")
            import traceback
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            return {
                'status': 'error',
                'message': str(e)
            }

    async def _handle_init_model(self, request: Dict) -> Dict:
        """Handle model initialization (warmup) request."""
        try:
            from .resilient_model_handler import ResilientModelHandler
            # Use shared handler instance to ensure model cache is shared
            if self._model_handler is None:
                self._model_handler = ResilientModelHandler(gpu_id=0)
                # Use executor's model_cache if available
                if hasattr(self.executor, 'model_cache') and self.executor.model_cache:
                    self._model_handler.model_cache = self.executor.model_cache
            return await self._model_handler._init_model(request)
        except Exception as e:
            logger.error(f"Model initialization failed: {e}")
            import traceback
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            return {
                'status': 'error',
                'message': str(e)
            }
    
    @cached_property
    def _async_response_contracts(self):
        """One process-local binding per accepted call, through result retention."""
        # Existing entries without a contract occupy capacity and remain queryable.
        return dict.fromkeys((*self._pending_tasks, *self._task_results))

    @staticmethod
    def _async_response_contract(request):
        from .hybrid_executor import request_tier
        return request_tier(request), request.get('_logits_reduction') or 'full'

    def _async_replay(self, key, contract):
        bindings = self._async_response_contracts
        if key not in bindings and key not in self._task_results and key not in self._pending_tasks:
            return None
        # A retained payload with no binding can still be queried by ID. A
        # retried EXECUTE needs evidence that the requested contract matches.
        if bindings.get(key) != contract:
            return self._v1_error('EXECUTION_ID_CONFLICT',
                                  'execution_id is already bound to a different output contract',
                                  execution_id=key[-1])
        if key in self._task_results:
            return self._task_results[key]
        return {'status': 'queued', 'execution_id': key[-1], 'metrics': {'execution_id': key[-1]},
                'message': 'Execution already queued; poll with QUERY_RESULT'}

    async def _cleanup_task(self, execution_key: tuple) -> None:
        """Expire a recorded outcome after the configured retention window."""
        await asyncio.sleep(self.execution_result_retention_seconds)
        async with self._task_lock:
            # Never delete pending work. Triple keys are V1 identities and keep
            # a compact replay marker after payload retention expires.
            if execution_key in self._task_results:
                self._task_results.pop(execution_key)
                self._async_response_contracts.pop(execution_key, None)
                if len(execution_key) == 3:
                    self._execution_tombstones[execution_key] = time.monotonic()
            logger.debug("Expired execution result %s", execution_key)
        await self._release_v1_output_charge(execution_key)

    @staticmethod
    def _execution_not_found(execution_id: str) -> Dict:
        return {
            'status': 'error',
            'code': 'EXECUTION_NOT_FOUND',
            'reason': 'not_found_or_expired',
            'execution_id': execution_id,
            'message': f'Execution {execution_id} was not found or its result expired',
        }
    
    async def _handle_query_result(self, request: Dict) -> Dict:
        """Query a caller-supplied async execution identifier."""
        execution_id = request.get('execution_id', '')
        if not isinstance(execution_id, str) or not execution_id:
            return {
                'status': 'error',
                'code': 'INVALID_EXECUTION_ID',
                'reason': 'invalid_execution_id',
                'message': 'execution_id must be a non-empty string',
            }
        session_id = request.get('session_id')
        if request_lifetime_v1_enabled():
            epoch = request.get('epoch')
            if (not isinstance(session_id, str) or not session_id
                    or isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0):
                return self._v1_error(
                    'QUERY_IDENTITY_REQUIRED',
                    'V1 query requires session_id and non-negative integer epoch')
            execution_key = (session_id, epoch, execution_id)
        else:
            epoch_error = self._accept_request_epoch(request, session_id)
            if epoch_error is not None:
                return epoch_error
            execution_key = (session_id, execution_id)

        logger.debug("Querying result for execution %s", execution_id)
        
        async with self._task_lock:
            # Check if result is ready
            if execution_key in self._task_results:
                result = self._task_results[execution_key]
                logger.info("✅ Result ready for execution %s", execution_id)
                return result
            
            # Check if task is still pending
            if execution_key in self._pending_tasks:
                task = self._pending_tasks[execution_key]
                if not task.done():
                    return {
                        'status': 'pending',
                        'execution_id': execution_id,
                        'message': 'Still executing, try again later'
                    }
            if execution_key in self._async_response_contracts and execution_key not in self._pending_tasks:
                # An accepted V1 call may still be publishing its owner task.
                return {'status': 'pending', 'execution_id': execution_id,
                        'message': 'Execution is being queued'}
            if execution_key in getattr(self, '_execution_tombstones', {}):
                return {
                    'status': 'error', 'code': 'EXECUTION_RESULT_EXPIRED',
                    'reason': 'result_expired', 'execution_id': execution_id,
                    'message': 'Execution completed but its retained payload expired',
                }
            
            # Task not found
            return self._execution_not_found(execution_id)

    @staticmethod
    def _stale_epoch_response(session_id: str, epoch: Any, message: str) -> Dict:
        return {
            'status': 'error',
            'code': 'STALE_EPOCH',
            'reason': 'stale_epoch',
            'session_id': session_id,
            'epoch': epoch,
            'message': message,
        }

    def _accept_request_epoch(
        self, request: Dict, session_id: Optional[str]
    ) -> Optional[Dict]:
        """Advance/check one session's optional epoch, returning an error response."""
        if 'epoch' not in request or request.get('epoch') is None:
            return None
        epoch = request.get('epoch')
        if not session_id:
            return {
                'status': 'error',
                'code': 'SESSION_ID_REQUIRED',
                'reason': 'missing_session_id',
                'message': 'an epoch-bearing request requires session_id',
            }

        from djinn.errors import StaleEpochError

        session_mgr = get_session_manager()
        try:
            if session_id not in session_mgr.sessions:
                session_mgr.create_session(session_id=session_id)
            session_mgr.accept_epoch(session_id, epoch)
            session_info = session_mgr.get_session_info(session_id)
            if session_info and session_info['state'] == 'cleaned':
                session_mgr.create_session(session_id=session_id)
        except StaleEpochError as exc:
            return self._stale_epoch_response(session_id, epoch, str(exc))
        except (TypeError, ValueError, RuntimeError) as exc:
            return {
                'status': 'error',
                'code': 'INVALID_EPOCH',
                'reason': 'invalid_epoch',
                'session_id': session_id,
                'epoch': epoch,
                'message': str(exc),
            }
        return None

    async def _handle_fence(self, request: Dict) -> Dict:
        """Monotonically fence a logical session at a caller-supplied epoch."""
        session_id = request.get('session_id')
        from .completion_safe_launch import offloop_enabled, offloop_session_busy
        if offloop_enabled() and offloop_session_busy(self, session_id):
            return {'status': 'error', 'code': 'OFFLOOP_SESSION_BUSY',
                    'message': 'fence requires this session request/close to finish'}
        if not session_id:
            return {
                'status': 'error',
                'code': 'SESSION_ID_REQUIRED',
                'reason': 'missing_session_id',
                'message': 'FENCE requires session_id',
            }
        if 'epoch' not in request:
            return {
                'status': 'error',
                'code': 'INVALID_EPOCH',
                'reason': 'invalid_epoch',
                'session_id': session_id,
                'message': 'FENCE requires epoch',
            }
        if request_lifetime_v1_enabled():
            epoch = request.get('epoch')
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
                return self._v1_error('INVALID_EPOCH', 'FENCE requires a non-negative integer epoch')
            manager = get_session_manager()
            with manager.lock:
                lease = manager.sessions.get(session_id)
                if (lease is None or lease.state.value != 'active'
                        or lease.resource_borrows or any(
                            record.hold.lease is lease for record in self._v1_requests.values())):
                    return self._v1_error(
                        'REQUEST_LIFETIME_SESSION_BUSY',
                        'V1 FENCE requires a live quiescent session')
                if lease.model_step_protocol and epoch != lease.epoch:
                    return self._v1_error(
                        'MODEL_STEP_FENCE_UNSUPPORTED',
                        'close and reopen a model-step session to advance its epoch')
                capture_ledger = getattr(self, '_capture_attempts', None)
                if (epoch != lease.epoch and capture_ledger is not None and
                        capture_ledger.current_for(session_id, lease.epoch) is not None):
                    return self._v1_error(
                        'CAPTURE_ATTEMPT_FENCE_UNSUPPORTED',
                        'close and reopen a protected capture session to advance its epoch')
                # The quiescence/protocol check and epoch update must be one
                # manager-locked transition, so a new request cannot be
                # admitted between the check and the fence.
                error = self._accept_request_epoch(request, session_id)
                if error is not None:
                    return error
                current = lease.epoch
            return {'status': 'success', 'session_id': session_id, 'epoch': current}
        error = self._accept_request_epoch(request, session_id)
        if error is not None:
            return error
        current = get_session_manager().get_session_info(session_id)['epoch']
        return {
            'status': 'success',
            'session_id': session_id,
            'epoch': current,
        }
    
    @restore_diagnostics.foreground_request()
    async def _handle_signal_phase(self, request: Dict) -> Dict:
        """Handle semantic phase signal from client for proactive KV management."""
        try:
            session_id = request.get('session_id')
            if request_lifetime_v1_enabled():
                from .owned_phase import handle_owned_phase
                # The phase hold protects its transition. Keep the actual KV
                # incarnation so a delayed reply can never warm a successor.
                session = _existing_activity_session(session_id)
                try:
                    if os.environ.get('DJINN_PARKED_PROBE') == '1':
                        from .bounded_dispatch import model_dispatch
                        async with model_dispatch(self).turn():
                            result = await handle_owned_phase(self, request)
                    else:
                        result = await handle_owned_phase(self, request)
                    if (result.get('status') == 'ok' and session is not None
                            and _existing_activity_session(session_id) is session):
                        owner = session._publication_lease
                        if owner is not None and owner.epoch == result['epoch']:
                            session.last_activity_monotonic = time.monotonic()
                            if restore_diagnostics.park_headroom and result.get("kv_action") == "evicted":
                                restore_diagnostics.explicit_park_finished(peek_kv_session_manager(), session)
                    return result
                finally:
                    if peek_kv_session_manager() is not None:
                        self._kick_idle_park()
            from .completion_safe_launch import offloop_enabled, offloop_session_busy
            if offloop_enabled() and offloop_session_busy(self, session_id):
                return {'status': 'error', 'code': 'OFFLOOP_SESSION_BUSY',
                        'message': 'phase changes require this session request/close to finish'}
            phase = request.get('phase', '').upper()
            estimated_resume_ms = request.get('estimated_resume_ms')
            
            if not session_id:
                return {'status': 'error', 'message': 'Missing session_id'}
            epoch_error = self._accept_request_epoch(request, session_id)
            if epoch_error is not None:
                return epoch_error
            
            logger.debug(f"Signal phase: {phase} for session {session_id[:12]}, "
                       f"estimated_resume_ms={estimated_resume_ms}")
            
            # Record signal reception
            try:
                from .memory_metrics import get_metrics
                metrics = get_metrics()
                metrics.record_semantic_signal(phase)
            except Exception as e:
                logger.debug(f"Could not record signal metric: {e}")
            
            # Mark session as signal-managed (skip 1-second timeout fallback)
            # TIER 2 OPTIMIZATION: Pass estimated_resume_ms for prefetch scheduling
            try:
                from .semantic_idle_detector import get_activity_tracker
                tracker = get_activity_tracker()
                if tracker:
                    tracker.mark_signal_managed(session_id, estimated_resume_ms or 0)
            except Exception as e:
                logger.debug(f"Could not mark signal-managed: {e}")
            
            # Delegate to AgentPhaseHandler
            from djinn.handlers.agent_handler import AgentPhaseHandler
            
            # Lazy-load handler instance
            if not hasattr(self, '_phase_handler'):
                self._phase_handler = AgentPhaseHandler()
                logger.info("Loaded AgentPhaseHandler for semantic scheduling")
            
            # Build hints dict
            hints = {}
            if estimated_resume_ms:
                hints['estimated_resume_ms'] = estimated_resume_ms
            
            # Delegate to handler
            response = await self._phase_handler.on_phase_signal(session_id, phase, hints)
            return response
        
        except Exception as e:
            logger.error(f"Signal phase handler error: {e}")
            return {'status': 'error', 'message': str(e)}
    
    def _handle_background_task_result(self, task: asyncio.Task, task_name: str) -> None:
        """
        Handle completion of fire-and-forget background tasks.
        
        HARDENED: Ensures exceptions in background tasks are logged, not silently swallowed.
        """
        try:
            # Check if task had an exception
            exc = task.exception()
            if exc is not None:
                logger.error(f"Background task '{task_name}' failed with exception: {exc}", exc_info=exc)
        except asyncio.CancelledError:
            logger.debug(f"Background task '{task_name}' was cancelled")
        except asyncio.InvalidStateError:
            # Task not done yet (shouldn't happen in done callback)
            pass
    
    async def _handle_execute_batch(self, request: Dict) -> Dict:
        """Handle batch execution request - execute multiple models/inputs in one pass."""
        if request_lifetime_v1_enabled():
            # Refused before any epoch or state mutation. This handler can
            # reach _accept_request_epoch, which creates, advances and
            # revives sessions, so refusing later would already have
            # destroyed an in-flight V1 request or resurrected a retired
            # identifier at its retired epoch (D2, D7).
            return self._v1_error(
                'REQUEST_LIFETIME_UNSUPPORTED',
                'batch execution is outside the V1 request-lifetime profile')
        try:
            # Extract batch requests
            batch_requests = request.get('batch', [])
            
            if not batch_requests:
                return {'status': 'error', 'message': 'Empty batch'}
            
            logger.info(f"📦 Executing batch of {len(batch_requests)} requests")
            
            # Group by model fingerprint for efficient execution
            by_model: Dict[str, List] = {}
            for i, req in enumerate(batch_requests):
                fp = req.get('fingerprint', '')
                if fp not in by_model:
                    by_model[fp] = []
                by_model[fp].append((i, req))
            
            # Execute each model's batch
            from .hybrid_executor import get_hybrid_executor
            from .model_cache_v23 import get_model_cache_v23
            
            results = {}
            session_mgr = get_session_manager()
            model_cache = get_model_cache_v23()
            executor = get_hybrid_executor()
            
            for fingerprint, indexed_reqs in by_model.items():
                # Get model
                model = model_cache.get_model(fingerprint)
                if model is None:
                    for idx, req in indexed_reqs:
                        results[idx] = {
                            'status': 'error',
                            'message': f'Model {fingerprint} not found'
                        }
                    continue
                
                # Stack inputs for batching
                import torch
                batch_inputs = {}
                for key in indexed_reqs[0][1].get('inputs', {}).keys():
                    # Stack all values for this key
                    values = [req[1]['inputs'][key] for _, req in indexed_reqs]
                    if isinstance(values[0], torch.Tensor):
                        batch_inputs[key] = torch.cat(values, dim=0)
                    else:
                        batch_inputs[key] = values[0]  # Use first value for non-tensors
                
                # Execute batch
                first_req = indexed_reqs[0][1]
                kv_bytes = self._estimate_kv_bytes(fingerprint, first_req)
                expected_tokens = first_req.get('_expected_tokens')
                session_id = session_mgr.create_session(
                    max_session_bytes=kv_bytes,
                    model_kv_bytes=kv_bytes,
                    expected_tokens=expected_tokens,
                )
                batch_output, metrics = await executor.execute_with_lazy_outputs(
                    model=model,
                    inputs=batch_inputs,
                    session_id=session_id,
                    return_lazy=False,
                    execution_phase=None
                )
                
                # Split batch output back to individual results
                batch_size = len(indexed_reqs)
                for i, (idx, req) in enumerate(indexed_reqs):
                    # Extract item i from batch output
                    if isinstance(batch_output, dict):
                        item_output = {k: v[i] if isinstance(v, torch.Tensor) else v 
                                      for k, v in batch_output.items()}
                    elif isinstance(batch_output, torch.Tensor):
                        item_output = batch_output[i]
                    else:
                        item_output = batch_output
                    
                    results[idx] = {
                        'status': 'success',
                        'result': item_output,
                        'metrics': {
                            'duration_ms': metrics.duration_ms / batch_size,  # Amortized
                            'batch_size': batch_size
                        }
                    }
                
                logger.info(f"✅ Batch execution complete: {len(indexed_reqs)} items, {metrics.duration_ms:.2f}ms total")
            
            return {
                'status': 'success',
                'batch_results': [results.get(i, {'status': 'error', 'message': 'Missing result'}) 
                                 for i in range(len(batch_requests))]
            }
        
        except Exception as e:
            logger.error(f"Batch execution failed: {e}")
            return {'status': 'error', 'message': str(e)}
    
    async def _handle_warmup_gpu(self, request: Dict) -> Dict:
        """Handle GPU warmup request (one-time, server-wide)."""
        try:
            from .server_state import ServerState
            server_state = ServerState.get_instance()
            success = server_state.warmup_gpu()
            
            if success:
                return {
                    'status': 'success',
                    'message': 'GPU warmed up successfully',
                    'already_warmed': server_state.is_gpu_warmed()
                }
            else:
                return {
                    'status': 'error',
                    'message': 'GPU warmup failed'
                }
        except Exception as e:
            logger.error(f"GPU warmup failed: {e}")
            import traceback
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            return {
                'status': 'error',
                'message': str(e)
            }

    async def _handle_get_capabilities(self, request: Dict) -> Dict:
        """Handle GET_CAPABILITIES request from client for initialization."""
        try:
            from djinn.wire.transport.protocol import (
                WIRE_PROTOCOL_MIN_VERSION,
                WIRE_PROTOCOL_VERSION,
            )
            client_min = request.get('protocol_min_version')
            client_max = request.get('protocol_max_version')
            if client_min is not None or client_max is not None:
                if (
                    isinstance(client_min, bool) or not isinstance(client_min, int)
                    or isinstance(client_max, bool) or not isinstance(client_max, int)
                    or client_min > client_max
                ):
                    return {
                        'status': 'error', 'code': 'INCOMPATIBLE_VERSION',
                        'reason': 'invalid_version_range',
                        'message': 'client protocol version range is invalid',
                    }
                negotiated = min(WIRE_PROTOCOL_VERSION, client_max)
                if negotiated < max(WIRE_PROTOCOL_MIN_VERSION, client_min):
                    return {
                        'status': 'error', 'code': 'INCOMPATIBLE_VERSION',
                        'reason': 'no_common_version',
                        'server_protocol_min_version': WIRE_PROTOCOL_MIN_VERSION,
                        'server_protocol_max_version': WIRE_PROTOCOL_VERSION,
                        'message': 'client and worker have no common wire protocol version',
                    }
            else:
                # Legacy clients are accepted during the draft transition and
                # receive the version range, but cannot claim negotiation.
                negotiated = None
            version_fields = {
                'protocol_min_version': WIRE_PROTOCOL_MIN_VERSION,
                'protocol_max_version': WIRE_PROTOCOL_VERSION,
                'protocol_version': negotiated,
                'deployment_profile': self._route_profile().manifest(),
            }
            if getattr(self, '_resource_reporter', None) is None:
                from .resource_report import ResourceReporter
                self._resource_reporter = ResourceReporter(
                    getattr(self, 'node_id', 'unknown')
                )
            version_fields['worker_generation'] = int(
                os.environ.get('DJINN_WORKER_GENERATION', '1')
            )
            version_fields['worker_process_epoch'] = self._resource_reporter.process_epoch
            # Return server capabilities gathered at startup
            if self.capabilities is None:
                logger.warning("Capabilities not yet initialized")
                return {
                    'status': 'success',
                    'gpu_count': 0,
                    'gpus': [],
                    'networks': [],
                    'total_memory_gb': 0,
                    'supported_transports': ['tcp'],
                    'hostname': 'unknown',
                    'node_id': getattr(self, 'node_id', 'unknown'),
                    **version_fields,
                }
            
            # Convert capabilities object to dict
            from dataclasses import asdict
            try:
                caps_dict = asdict(self.capabilities)
                caps_dict['node_id'] = self.node_id
                return {
                    'status': 'success',
                    **version_fields,
                    **caps_dict
                }
            except Exception:
                # Fallback: manual conversion
                return {
                    'status': 'success',
                    'gpu_count': getattr(self.capabilities, 'gpu_count', 0),
                    'gpus': getattr(self.capabilities, 'gpus', []),
                    'networks': getattr(self.capabilities, 'networks', []),
                    'total_memory_gb': getattr(self.capabilities, 'total_memory_gb', 0),
                    'supported_transports': ['tcp'],
                    'hostname': getattr(self.capabilities, 'hostname', 'unknown'),
                    'node_id': self.node_id,
                    **version_fields,
                }
        except Exception as e:
            logger.error(f"Failed to handle GET_CAPABILITIES: {e}")
            return {
                'status': 'error',
                'message': str(e)
            }

    async def _handle_resource_report(self, request: Dict) -> Dict:
        """Return a monotonic, qualified sample of registered resource owners."""
        if not hasattr(self, '_resource_reporter'):
            from .resource_report import ResourceReporter
            self._resource_reporter = ResourceReporter(self.node_id)
        runtime = getattr(self, '_remote_tensor_runtime', None)
        if runtime is not None:
            self._resource_reporter.register_provider('remote_tensor', runtime.inventory)
        sample = self._resource_reporter.sample(self)
        if isinstance(sample, dict):
            sample['pressure_park'] = self._pressure_park_report()
        return sample

    def _pressure_park_report(self) -> Dict:
        """Pressure-park counters, why sessions were not victims, and the most
        recent admission refusals (observability for unrelieved refusals)."""
        from .gpu_reservation import get_gpu_reservation_controller
        stats = getattr(self, '_pressure_park_stats', None) or {}
        report = {'parks': 0, 'bytes': 0, 'capture_bytes': 0, 'partial': 0, 'failed': 0, 'unrelieved': 0, **stats}
        report['skipped'] = dict(stats.get('skipped') or {})
        report['refusals'] = get_gpu_reservation_controller().refusal_log()[-60:]
        # Idle parks (G2) ride in this report so existing collectors keep them.
        report['idle_park'] = dict(getattr(self, '_idle_park_stats', None) or {})
        if restore_diagnostics.tracing or restore_diagnostics.mode != "off" or restore_diagnostics.park_headroom:
            report['kv_restore_diagnostics'] = dict(mode=restore_diagnostics.mode,
                tracing=restore_diagnostics.tracing, records=list(restore_diagnostics.records))
        report['server_park_waits'] = dict(getattr(self, '_server_park_waits', None) or {})
        preparations = getattr(self, '_preparations', None)
        if preparations is not None:
            report['preparations'] = preparations.report()
        return report

    async def _handle_export_state(self, request: Dict) -> Dict:
        """Export explicit state without changing source ownership."""
        if request_lifetime_v1_enabled():
            return self._v1_error(
                'REQUEST_LIFETIME_UNSUPPORTED',
                'state export is outside the V1 request-lifetime profile')
        session_id = request.get('session_id')
        if not session_id or 'epoch' not in request:
            return {
                'status': 'error', 'code': 'INVALID_TRANSFER',
                'message': 'EXPORT_STATE requires session_id and epoch',
            }
        epoch_error = self._accept_request_epoch(request, session_id)
        if epoch_error is not None:
            return epoch_error
        try:
            from .persistent_state_store import get_persistent_state_store
            store = get_persistent_state_store()
            action = request.get('action', 'prepare')
            if action == 'commit':
                return store.commit_export(
                    session_id, int(request['epoch']), request.get('bundle_digest')
                )
            if action == 'abort':
                return store.abort_export(
                    session_id, int(request['epoch']), request.get('bundle_digest')
                )
            if action != 'prepare':
                raise ValueError(f"unsupported export action {action!r}")
            bundle = store.export_session(
                session_id, int(request['epoch'])
            )
            return {
                'status': 'success', 'schema': bundle.schema,
                'session_id': bundle.session_id, 'epoch': bundle.epoch,
                'manifest': list(bundle.manifest),
                'bundle_digest': bundle.digest,
                'bundle_data': bundle.payload,
            }
        except Exception as exc:
            return {'status': 'error', 'code': 'STATE_EXPORT_FAILED', 'message': str(exc)}

    async def _handle_import_state(self, request: Dict) -> Dict:
        """Validate and atomically publish an exported explicit-state bundle."""
        if request_lifetime_v1_enabled():
            return self._v1_error(
                'REQUEST_LIFETIME_UNSUPPORTED',
                'state import is outside the V1 request-lifetime profile')
        session_id = request.get('session_id')
        if not session_id or 'epoch' not in request:
            return {
                'status': 'error', 'code': 'INVALID_TRANSFER',
                'message': 'IMPORT_STATE requires session_id and epoch',
            }
        epoch_error = self._accept_request_epoch(request, session_id)
        if epoch_error is not None:
            return epoch_error
        try:
            from .persistent_state_store import get_persistent_state_store
            from .state_transfer import STATE_TRANSFER_SCHEMA, StateTransferBundle
            if request.get('schema') != STATE_TRANSFER_SCHEMA:
                raise ValueError(f"unsupported state-transfer schema {request.get('schema')!r}")
            bundle = StateTransferBundle(
                schema=request['schema'], session_id=session_id,
                epoch=int(request['epoch']), manifest=tuple(request.get('manifest', [])),
                payload=request.get('bundle_data'), digest=request.get('bundle_digest'),
            )
            return get_persistent_state_store().import_session(bundle)
        except Exception as exc:
            return {'status': 'error', 'code': 'STATE_IMPORT_FAILED', 'message': str(exc)}

    def _handle_activation_control(self, msg_type, request, *, model_v1):
        """Operate on an existing model lease; never create, fence, or reopen it."""
        from djinn.wire.control_frame import model_activation_control_fields
        from .persistent_state_store import StateVersionConflict, StateOwnershipViolation, peek_persistent_state_store
        from .session_manager import SessionLeaseInvalid, StaleEpochError, get_session_manager

        if model_activation_control_fields(request, msg_type, require_epoch=model_v1) is None:
            return self._v1_error("INVALID_ACTIVATION_CONTROL", "invalid activation handle control")
        sid, epoch = request['session_id'], request.get('epoch')
        manager = get_session_manager()
        try:
            with manager.lock:
                lease = manager.sessions.get(sid)
                if lease is None or lease.protected_v1 != model_v1 or not lease.is_alive:
                    return self._v1_error("SESSION_NOT_FOUND", "model session is no longer live")
                if epoch != lease.epoch:
                    return self._v1_error("STALE_EPOCH", "activation control epoch does not match the live session")
                if request['type'] == 'LEASE_RENEW':
                    return {'status': 'success', 'released': manager.heartbeat(sid, expected_epoch=epoch)}
                # An exact release never creates, reopens, or fences a session.
                hold = None
                if model_v1:
                    hold = manager.admit_request(
                        sid, epoch, str(uuid.uuid4()), time.monotonic() + 30,
                        uses_vmu_arena=lease.uses_vmu_arena, model_step=lease.model_step_protocol)
            try:
                if hold is not None:
                    hold.grant_started()
                store = peek_persistent_state_store()
                released = False
                if store is not None:
                    with store.request_scope(hold) if hold is not None else nullcontext():
                        released = store.release(
                            state_id=request['state_id'], session_id=sid, expected_version=request['expected_version'],
                            expected_lease=lease, expected_epoch=epoch)
                return {'status': 'success', 'released': released, 'state_id': request['state_id'],
                        'session_id': sid, 'epoch': epoch, 'expected_version': request['expected_version']}
            finally:
                if hold is not None:
                    hold.release()
        except StateVersionConflict as exc:
            return self._v1_error("STATE_VERSION_CONFLICT", str(exc), state_id=exc.state_id,
                                  actual_version=exc.actual, expected_version=exc.expected)
        except StateOwnershipViolation as exc:
            return self._v1_error("STATE_OWNERSHIP", str(exc))
        except (SessionLeaseInvalid, StaleEpochError) as exc:
            return self._v1_error("STALE_EPOCH", str(exc))
        except MemoryError as exc:
            return self._v1_error("STATE_RECEIPT_CAPACITY", str(exc))
        except RuntimeError as exc:
            if str(exc) == 'REQUEST_LIFETIME_SESSION_BUSY':
                return self._v1_error("REQUEST_LIFETIME_SESSION_BUSY", str(exc))
            raise

    async def _handle_persistent_state(self, msg_type, request: Dict) -> Dict:
        """Serve the explicit persistent-state contract (0x13-0x16).

        The worker, not the client, is where ownership has to hold: a client-side
        check is only advice. A missing state is reported with reason
        'not_found' so the caller raises instead of reading zeros.

        There is deliberately no park/unpark message. Parking is a runtime
        decision and must not be reachable from a client request.
        """
        if request_lifetime_v1_enabled():
            if self._route_profile().activation_handle_control(msg_type):
                return self._handle_activation_control(msg_type, request, model_v1=True)
            return self._v1_error(
                'REQUEST_LIFETIME_UNSUPPORTED',
                'persistent-state RPC is outside the V1 request-lifetime profile')

        from .persistent_state_store import (
            StateNotFound,
            StateOwnershipViolation,
            get_persistent_state_store,
        )
        from .transport.protocol import MessageType

        if msg_type == MessageType.RELEASE_ACTIVATION:
            return self._handle_activation_control(msg_type, request, model_v1=False)
        if msg_type == MessageType.RELEASE_STATE and 'expected_version' in request:
            # Raw same-build compatibility callers may have added the version
            # to 0x16. The public exact client uses 0x22 for older-worker safety.
            fields = dict(request, type='RELEASE_ACTIVATION')
            if request.get('type') != 'RELEASE_STATE':
                return self._v1_error("INVALID_ACTIVATION_CONTROL", "invalid activation release")
            return self._handle_activation_control(MessageType.RELEASE_ACTIVATION, fields, model_v1=False)
        store = get_persistent_state_store()
        state_id = request.get('state_id')
        session_id = request.get('session_id')
        if not state_id or not session_id:
            return {
                'status': 'error',
                'message': 'state_id and session_id are required',
            }
        epoch_error = self._accept_request_epoch(request, session_id)
        if epoch_error is not None:
            return epoch_error

        try:
            if msg_type == MessageType.PERSIST_STATE:
                tensor = request.get('tensor')
                if not torch.is_tensor(tensor):
                    return {'status': 'error', 'message': 'PERSIST_STATE requires a tensor'}
                entry = store.persist(
                    state_id=state_id,
                    session_id=session_id,
                    tensor=tensor,
                    name=request.get('name'),
                )
                return {
                    'status': 'success', 'bytes': entry.nbytes, 'version': entry.version
                }

            if msg_type == MessageType.READ_STATE:
                tensor, version = store.read_versioned(
                    state_id=state_id, session_id=session_id
                )
                return {'status': 'success', 'tensor': tensor, 'version': version}

            if msg_type == MessageType.WRITE_STATE:
                tensor = request.get('tensor')
                if not torch.is_tensor(tensor):
                    return {'status': 'error', 'message': 'WRITE_STATE requires a tensor'}
                entry = store.write(
                    state_id=state_id, session_id=session_id, tensor=tensor
                )
                return {
                    'status': 'success', 'bytes': entry.nbytes, 'version': entry.version
                }

            if msg_type == MessageType.RELEASE_STATE:
                existed = store.release(state_id=state_id, session_id=session_id)
                return {'status': 'success', 'released': existed}

            return {
                'status': 'error',
                'message': f'unsupported persistent-state message 0x{int(msg_type):02x}',
            }

        except StateNotFound as exc:
            return {'status': 'error', 'reason': 'not_found', 'message': str(exc)}
        except StateOwnershipViolation as exc:
            return {'status': 'error', 'message': str(exc)}
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(f"Persistent-state operation failed: {exc}")
            return {'status': 'error', 'message': str(exc)}

    async def _handle_compare_and_swap_state(self, request: Dict) -> Dict:
        """Atomically publish a versioned set of explicit-state tensors."""
        if request_lifetime_v1_enabled():
            # Refused before any epoch or state mutation. This handler can
            # reach _accept_request_epoch, which creates, advances and
            # revives sessions, so refusing later would already have
            # destroyed an in-flight V1 request or resurrected a retired
            # identifier at its retired epoch (D2, D7).
            return self._v1_error(
                'REQUEST_LIFETIME_UNSUPPORTED',
                'versioned state transitions is outside the V1 request-lifetime profile')
        from .persistent_state_store import (
            StateNotFound,
            StateOwnershipViolation,
            StateTransitionCollision,
            StateVersionConflict,
            get_persistent_state_store,
        )

        session_id = request.get("session_id")
        tensors = request.get("tensors")
        expected_versions = request.get("expected_versions")
        transition_id = request.get("transition_id")
        transition_digest = request.get("transition_digest")
        if (
            not session_id
            or not transition_id
            or not transition_digest
            or request.get("epoch") is None
        ):
            return {
                "status": "error",
                "code": "INVALID_STATE_TRANSITION",
                "message": (
                    "session_id, epoch, transition_id, and transition_digest are required"
                ),
            }
        if not isinstance(tensors, dict) or not isinstance(expected_versions, dict):
            return {
                "status": "error",
                "code": "INVALID_STATE_TRANSITION",
                "message": "tensors and expected_versions must be dictionaries",
            }
        if set(tensors) != set(expected_versions) or not tensors:
            return {
                "status": "error",
                "code": "INVALID_STATE_TRANSITION",
                "message": "tensor and expected-version state IDs must match and be non-empty",
            }
        if any(not torch.is_tensor(tensor) for tensor in tensors.values()):
            return {
                "status": "error",
                "code": "INVALID_STATE_TRANSITION",
                "message": "every state transition value must be a tensor",
            }
        epoch_error = self._accept_request_epoch(request, session_id)
        if epoch_error is not None:
            return epoch_error
        try:
            from djinn.core.state_transition import state_transition_digest

            observed_digest = state_transition_digest(
                session_id=session_id,
                transition_id=transition_id,
                expected_versions=expected_versions,
                tensors=tensors,
            )
            if observed_digest != transition_digest:
                return {
                    "status": "error",
                    "code": "STATE_TRANSITION_DIGEST_MISMATCH",
                    "reason": "digest_mismatch",
                    "message": "state transition digest does not match its decoded bytes",
                }
            updates = {
                state_id: (expected_versions[state_id], tensor)
                for state_id, tensor in tensors.items()
            }
            session_manager = get_session_manager()
            store = get_persistent_state_store()
            # Staging a transition can include synchronized H2D copies. Keep
            # that blocking work off the asyncio request loop; the store still
            # owns validation, deterministic locking, the epoch guard, and the
            # single publication point inside this worker thread.
            from .owned_thread import run_owned_thread
            result, cancellation = await run_owned_thread(
                store.compare_and_swap_many,
                session_id=session_id,
                updates=updates,
                transition_id=transition_id,
                transition_digest=transition_digest,
                publication_guard=lambda: session_manager.publication_guard(
                    session_id, request["epoch"]
                ),
            )
            if cancellation is not None:
                raise cancellation
            return result
        except StateVersionConflict as exc:
            return {
                "status": "error",
                "code": "STATE_VERSION_CONFLICT",
                "reason": "version_conflict",
                "state_id": exc.state_id,
                "expected_version": exc.expected,
                "actual_version": exc.actual,
                "message": str(exc),
            }
        except StateTransitionCollision as exc:
            return {
                "status": "error",
                "code": "STATE_TRANSITION_COLLISION",
                "reason": "transition_id_collision",
                "message": str(exc),
            }
        except StateNotFound as exc:
            return {"status": "error", "reason": "not_found", "message": str(exc)}
        except StateOwnershipViolation as exc:
            return {"status": "error", "reason": "ownership", "message": str(exc)}
        except (TypeError, ValueError) as exc:
            return {
                "status": "error",
                "code": "INVALID_STATE_TRANSITION",
                "message": str(exc),
            }

    async def _handle_execute_state_program(self, request: Dict) -> Dict:
        """Execute a bounded declarative DAG and atomically publish its outputs."""
        # An experimental worker may explicitly install a registered-transition
        # dispatcher.  The ordinary worker has no such route; never interpret a
        # remote request as permission to install one.  This opt-in hook keeps the
        # framed worker dispatch and its admission path available to experiments
        # without changing the existing state-program implementation or profile.
        dispatcher = getattr(self, "_experimental_registered_dispatch", None)
        if dispatcher is not None and request.get("_experimental_registered_transition") is True:
            return await dispatcher(request)
        if request_lifetime_v1_enabled():
            # Refused before any epoch or state mutation. This handler can
            # reach _accept_request_epoch, which creates, advances and
            # revives sessions, so refusing later would already have
            # destroyed an in-flight V1 request or resurrected a retired
            # identifier at its retired epoch (D2, D7).
            return self._v1_error(
                'REQUEST_LIFETIME_UNSUPPORTED',
                'state-program execution is outside the V1 request-lifetime profile')
        from .persistent_state_store import (
            StateNotFound,
            StateOwnershipViolation,
            StateTransitionCollision,
            StateVersionConflict,
            get_persistent_state_store,
        )
        from .state_program_executor import (
            InvalidStateProgram,
            execute_state_program,
            execute_state_program_batch,
        )

        session_id = request.get("session_id")
        if not session_id or request.get("epoch") is None:
            return {
                "status": "error",
                "code": "INVALID_STATE_PROGRAM",
                "message": "session_id and epoch are required",
            }
        epoch_error = self._accept_request_epoch(request, session_id)
        if epoch_error is not None:
            return epoch_error
        session_manager = get_session_manager()
        try:
            from .gpu_serialization import gpu_execution_guard

            executor_fn = (
                execute_state_program_batch
                if "steps" in request
                else execute_state_program
            )
            async with gpu_execution_guard(phase="state_program"):
                worker = asyncio.create_task(
                    asyncio.to_thread(
                        executor_fn,
                        store=get_persistent_state_store(),
                        executor=self._get_subgraph_executor(),
                        request=request,
                        publication_guard=lambda: session_manager.publication_guard(
                            session_id, request["epoch"]
                        ),
                    ),
                )
                try:
                    return await asyncio.shield(worker)
                except asyncio.CancelledError as cancellation:
                    # Cancelling to_thread's awaiter does not stop its thread.
                    # Preserve this task as a join handle and keep the GPU guard
                    # until work finishes, even under repeated caller cancellation.
                    joined = asyncio.gather(worker, return_exceptions=True)
                    while not joined.done():
                        try:
                            await asyncio.shield(joined)
                        except asyncio.CancelledError:
                            pass
                    # Retrieve a possible worker error without replacing the
                    # caller's cancellation. This is completion, not immediate abort.
                    joined.result()
                    raise cancellation
        except StateVersionConflict as exc:
            return {
                "status": "error",
                "code": "STATE_VERSION_CONFLICT",
                "reason": "version_conflict",
                "state_id": exc.state_id,
                "expected_version": exc.expected,
                "actual_version": exc.actual,
                "message": str(exc),
            }
        except StateTransitionCollision as exc:
            return {
                "status": "error",
                "code": "STATE_TRANSITION_COLLISION",
                "reason": "transition_id_collision",
                "message": str(exc),
            }
        except StateNotFound as exc:
            return {"status": "error", "reason": "not_found", "message": str(exc)}
        except StateOwnershipViolation as exc:
            return {"status": "error", "reason": "ownership", "message": str(exc)}
        except InvalidStateProgram as exc:
            return {
                "status": "error",
                "code": "INVALID_STATE_PROGRAM",
                "reason": "invalid_program",
                "message": str(exc),
            }

    async def _handle_remote_tensor(self, request):
        """Opt-in bounded operator handles; separate from Tensor Process replay."""
        profile = self._route_profile()
        from djinn.wire.transport.protocol import MessageType
        if not profile.allows(MessageType.REMOTE_TENSOR):
            return self._v1_error('PROFILE_UNSUPPORTED', 'profile refuses remote tensor sessions')
        expected = request.get('expected_profile')
        if expected is not None and (type(expected) is not str or expected != profile.name):
            return self._v1_error('PROFILE_MISMATCH', 'worker deployment profile mismatch')
        if (os.environ.get('DJINN_REMOTE_TENSOR', '0') != '1'
                or not request_lifetime_v1_enabled()):
            return self._v1_error('REMOTE_TENSOR_UNSUPPORTED',
                                  'remote tensor extension requires explicit opt-in and V1')
        from .session_manager import get_session_manager
        from .remote_tensor_runtime import RemoteTensorRuntime
        from .gpu_serialization import gpu_serialization_enabled
        from djinn.core.remote_tensor_contract import SCHEMA, configured_max_bytes
        if not gpu_serialization_enabled() or request.get('schema') != SCHEMA:
            return {'error': 'remote tensor requires serialization and matching schema'}
        runtime = getattr(self, '_remote_tensor_runtime', None)
        if runtime is None:
            runtime = RemoteTensorRuntime(get_session_manager(),
                'cuda:0' if torch.cuda.is_available() else 'cpu',
                max_bytes=configured_max_bytes(),
                worker_capacity_bytes=(int(os.environ['DJINN_REMOTE_TENSOR_WORKER_BYTES'])
                    if 'DJINN_REMOTE_TENSOR_WORKER_BYTES' in os.environ else None),
                host_capacity_bytes=(int(os.environ['DJINN_REMOTE_TENSOR_HOST_BYTES'])
                    if 'DJINN_REMOTE_TENSOR_HOST_BYTES' in os.environ else None))
            self._remote_tensor_runtime = runtime
        reporter = getattr(self, '_resource_reporter', None)
        if reporter is not None:
            reporter.register_provider('remote_tensor', runtime.inventory)
        flush_timeout = request.get('profile_flush_timeout')
        if 'profile_flush_timeout' in request:
            from djinn.core import remote_tensor_profile
            if (request.get('op') != 'stats' or '_profile_tag' in request
                    or type(flush_timeout) not in (int, float)
                    or not 0 <= flush_timeout <= 1 or not math.isfinite(flush_timeout)
                    or not remote_tensor_profile.enabled()):
                return {'error': 'invalid remote profile flush request', 'error_type': 'ValueError'}
        if request.get('op') == 'close':
            try:
                from djinn.core.remote_tensor_contract import CLOSE_SCHEMA
                from .session_manager import SessionState
                if request.get('close_schema', CLOSE_SCHEMA) != CLOSE_SCHEMA:
                    raise ValueError('remote close schema mismatch')
                lease = runtime.authenticate_close(request)
                response = await self._handle_close_session(request, expected_lease=lease)
                if response.get('status') != 'success':
                    return response
                with runtime.manager.lock:
                    coordinator = runtime.manager.close_coordinator_for(lease)
                    if (lease.state is not SessionState.CLEANED or coordinator is None
                            or not coordinator.phase2_done.is_set()
                            or coordinator.phase2_error is not None):
                        raise RuntimeError('remote cleanup is not confirmed')
                    response.update(
                        close_schema=CLOSE_SCHEMA, close_disposition='cleaned',
                        close_identity=dict(session_id=lease.session_id, epoch=lease.epoch,
                                            worker_epoch=runtime.worker_epoch))
                return response
            except Exception as error:
                return {'error': str(error), 'error_type': type(error).__name__}
        response = await runtime.handle(request)
        if request.get('op') == 'open' and response.get('status') == 'success':
            response['deployment_profile'] = profile.manifest()
        if flush_timeout is not None and response.get('status') == 'success':
            # The authenticated stats request has released the GPU guard and
            # request custody. Diagnostic delivery is a bounded control action,
            # never a prerequisite for executing or publishing tensor work.
            response['worker_profile_flush'] = await remote_tensor_profile.flush_async(flush_timeout)
        return response

    def _ensure_tensor_process_runtime(self):
        runtime = getattr(self, "_tensor_process_runtime", None)
        if runtime is not None:
            return runtime
        from .persistent_state_store import get_persistent_state_store
        from .resource_report import ResourceReporter
        from .session_manager import get_session_manager
        from .tensor_process_runtime import TensorProcessRuntime

        sessions = get_session_manager()
        store = get_persistent_state_store()
        reporter = getattr(self, "_resource_reporter", None)
        if reporter is None:
            reporter = ResourceReporter(getattr(self, "node_id", "unknown"))
            self._resource_reporter = reporter
        runtime = TensorProcessRuntime(
            device=store.device,
            sessions=sessions,
            store=store,
            worker_generation=int(os.environ.get("DJINN_WORKER_GENERATION", "1")),
            worker_process_epoch=reporter.process_epoch,
            worker_id=str(getattr(self, "node_id", "unknown")),
        )
        self._tensor_process_runtime = runtime
        return runtime

    async def _handle_tensor_process_adopt(self, request: Dict) -> Dict:
        if request_lifetime_v1_enabled():
            return self._v1_error(
                'REQUEST_LIFETIME_UNSUPPORTED',
                'tensor-process adoption is outside the V1 request-lifetime profile')
        session_id = request.get("session_id")
        epoch_request = dict(request)
        if "epoch" not in epoch_request and request.get("session_epoch") is not None:
            epoch_request["epoch"] = request["session_epoch"]
        if not session_id or epoch_request.get("epoch") is None:
            return {
                "status": "error",
                "code": "UNKNOWN_IDENTITY",
                "message": "session_id and session_epoch are required",
            }
        epoch_error = self._accept_request_epoch(epoch_request, session_id)
        if epoch_error is not None:
            return epoch_error
        return await self._run_tensor_process("adopt", request)

    async def _handle_tensor_process_execute(self, request: Dict) -> Dict:
        if request_lifetime_v1_enabled():
            return self._v1_error(
                'REQUEST_LIFETIME_UNSUPPORTED',
                'tensor-process execution is outside the V1 request-lifetime profile')
        session_id = request.get("session_id")
        epoch_request = dict(request)
        if "epoch" not in epoch_request and request.get("session_epoch") is not None:
            epoch_request["epoch"] = request["session_epoch"]
        if not session_id or epoch_request.get("epoch") is None:
            return {
                "status": "error",
                "code": "UNKNOWN_IDENTITY",
                "message": "session_id and session_epoch are required",
            }
        epoch_error = self._accept_request_epoch(epoch_request, session_id)
        if epoch_error is not None:
            return epoch_error
        return await self._run_tensor_process("execute", request)

    async def _run_tensor_process(self, op: str, request: Dict) -> Dict:
        from .gpu_serialization import gpu_execution_guard
        from .tensor_process_runtime import TensorProcessError
        from .compiler_selective_capsule import (
            SelectiveCertificationError, SelectiveExecutionError,
        )
        from .guarded_semantic_capsule import CapsuleGuardMismatch
        from .persistent_state_store import StateTransitionCollision, StateVersionConflict
        from djinn.errors import StaleEpochError

        runtime = self._ensure_tensor_process_runtime()
        method = runtime.adopt if op == "adopt" else runtime.execute
        try:
            async with gpu_execution_guard(phase=f"tensor_process_{op}"):
                # Same GPU lock already serializes device work; a thread hop
                # added milliseconds without extra concurrency. Keep the
                # event-loop wait on the guard, run the Tensor Process body
                # on this worker thread.
                return method(request)
        except TensorProcessError as exc:
            return {"status": "error", "code": exc.code, "message": str(exc)}
        except StaleEpochError as exc:
            return self._stale_epoch_response(
                request.get("session_id"), request.get("session_epoch"), str(exc),
            )
        except StateTransitionCollision as exc:
            return {
                "status": "error",
                "code": "STATE_TRANSITION_COLLISION",
                "reason": "transition_id_collision",
                "message": str(exc),
            }
        except StateVersionConflict as exc:
            return {
                "status": "error",
                "code": "STALE_DATA_VERSION",
                "message": str(exc),
            }
        except (SelectiveCertificationError, SelectiveExecutionError, CapsuleGuardMismatch) as exc:
            return {
                "status": "error",
                "code": "TENSOR_PROCESS_REFUSED",
                "message": str(exc),
            }

    def _get_subgraph_executor(self):
        """Lazily build the subgraph executor this server reuses per request."""
        executor = getattr(self, '_subgraph_executor', None)
        if executor is None:
            from .subgraph_executor import SubgraphExecutor

            executor = SubgraphExecutor(gpu_id=0)
            self._subgraph_executor = executor
        return executor

    async def _handle_execute_subgraph_raw(self, reader, writer, addr):
        """Execute a client-captured subgraph and return its output tensor.

        This is the worker half of ``LazyTensor.materialize()``. The byte was
        already being sent by DjinnCoordinator.execute_remote_subgraph, but no
        handler existed, so materialization could only ever have worked against
        a test double.

        Framing, matching the client's reader exactly:
            request  [0x03][8-byte length][FastSerializer subgraph payload]
            result   [0x04][4-byte profiling length][profiling JSON]
                           [4-byte tensor length][serialized tensor]
            error    [0x05][4-byte length][utf-8 message]
        """
        from contextlib import ExitStack

        borrow_stack = ExitStack()
        try:
            length_bytes = await asyncio.wait_for(reader.readexactly(8), timeout=30.0)
            length = int.from_bytes(length_bytes, 'big')
            if length > 8 * 1024 * 1024 * 1024:
                raise ValueError(f"Subgraph payload too large: {length} bytes")

            payload = await asyncio.wait_for(
                reader.readexactly(length), timeout=300.0
            )
            logger.info(
                f"📥 Handling EXECUTE_SUBGRAPH ({length} bytes) from {addr}"
            )

            if request_lifetime_v1_enabled():
                # This route bypasses the typed dispatch chain and borrows
                # persistent state by a client-supplied session id, so a guard
                # on the typed handlers never sees it. Refuse after the frame
                # is consumed (so the peer is not left mid-write) and before
                # deserialization or any borrow (D7: refuse bypass routes
                # before they touch a protected session).
                from djinn.wire.transport.protocol import SubgraphReplyType
                refusal = (b"REQUEST_LIFETIME_UNSUPPORTED: subgraph execution is "
                           b"outside the V1 request-lifetime profile")
                writer.write(bytes([SubgraphReplyType.ERROR]))
                writer.write(len(refusal).to_bytes(4, 'big'))
                writer.write(refusal)
                await writer.drain()
                return

            from djinn.wire.fast_serialization import FastSerializer
            from djinn.wire.serialization import serialize_tensor

            message, input_tensors = FastSerializer.deserialize_subgraph(payload)

            # The executor keys its tensor context by int object id, but the
            # output id arrives as a string through the metadata JSON. Left as a
            # string it misses every entry and raises KeyError after the whole
            # subgraph has already run.
            output_id = message.output_id
            if isinstance(output_id, str) and output_id.lstrip('-').isdigit():
                output_id = int(output_id)

            # Inputs the client referenced instead of sending: resolve them from
            # this worker's persistent-state store. Ownership is checked per
            # reference, and a parked value is restored here, so designated state
            # is consumed in place with no round trip and no bytes leaving.
            state_inputs = getattr(message, 'state_inputs', None) or {}
            if state_inputs:
                from .persistent_state_store import get_persistent_state_store

                store = get_persistent_state_store()
                for tensor_id_str, reference in state_inputs.items():
                    input_tensors[tensor_id_str] = borrow_stack.enter_context(
                        store.borrow_for_execution(
                            state_id=reference['state_id'],
                            session_id=reference['session_id'],
                        )
                    )
                logger.info(
                    f"🔗 Resolved {len(state_inputs)} persistent-state input(s) locally"
                )

            subgraph_request = {
                'operations': message.operations,
                'output_id': output_id,
                'input_tensors': input_tensors,
            }
            from djinn.wire.traffic_accounting import (
                frame_payload_sha256,
                record_application_frame,
                tensor_payload_bytes,
            )
            traffic_request_id = str(getattr(message, 'graph_id', None) or 'subgraph')
            record_application_frame(
                endpoint="server",
                direction="client_to_server",
                message_type=0x03,
                serialized_frame_bytes=1 + 8 + len(payload),
                logical_tensor_payload_bytes=tensor_payload_bytes(input_tensors),
                request_id=traffic_request_id,
                frame_sha256=frame_payload_sha256(payload),
            )

            executor = self._get_subgraph_executor()
            start = time.time()
            # Executed inline: the dispatcher and its CUDA context are not known
            # to be thread-safe, and correctness matters more here than keeping
            # this connection's accept loop free.
            result = executor.execute(subgraph_request, input_tensors)
            duration_ms = (time.time() - start) * 1000.0
            # Record completion of all worker-local uses as soon as execution
            # returns. The state store keeps CUDA storage pinned behind events;
            # response serialization and socket backpressure need not extend the
            # logical borrow lifetime.
            borrow_stack.close()

            if not torch.is_tensor(result):
                raise TypeError(
                    f"subgraph executor returned {type(result).__name__}, expected a tensor"
                )

            profiling_json = json.dumps({'server_execute_ms': duration_ms}).encode('utf-8')
            tensor_bytes = serialize_tensor(result)
            record_application_frame(
                endpoint="server",
                direction="server_to_client",
                message_type=0x03,
                serialized_frame_bytes=(
                    1 + 4 + len(profiling_json) + 4 + len(tensor_bytes)
                ),
                logical_tensor_payload_bytes=tensor_payload_bytes(result),
                request_id=traffic_request_id,
                status="success",
                frame_sha256=frame_payload_sha256(profiling_json, tensor_bytes),
            )

            # NOT `.transport.protocol` (djinn/server/transport/protocol.py) --
            # that module is a backward-compat shim that only re-exports
            # MessageType (see its own docstring), not SubgraphReplyType,
            # which lives solely in the canonical djinn.wire.transport.protocol.
            # The wrong import here silently ImportError'd every successful
            # EXECUTE_SUBGRAPH_RAW reply, which the broad `except Exception`
            # below then reported as if execution itself had failed.
            from djinn.wire.transport.protocol import SubgraphReplyType
            writer.write(bytes([SubgraphReplyType.RESULT]))
            writer.write(len(profiling_json).to_bytes(4, 'big'))
            writer.write(profiling_json)
            writer.write(len(tensor_bytes).to_bytes(4, 'big'))
            writer.write(tensor_bytes)
            await writer.drain()

            logger.info(
                f"✅ EXECUTE_SUBGRAPH complete in {duration_ms:.1f}ms "
                f"({len(message.operations)} ops, result {tuple(result.shape)})"
            )

        except Exception as e:
            logger.error(f"Subgraph execution failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            try:
                error_bytes = str(e).encode('utf-8')
                # Same wrong-shim-module bug as the RESULT path above -- this
                # is the fallback error reply, and it had the identical
                # ImportError, so a genuine execution failure ALSO sent
                # nothing back, leaving the client blocked on readexactly(1)
                # until the connection closed ("0 bytes read on a total of
                # 1 expected bytes").
                from djinn.wire.transport.protocol import SubgraphReplyType
                writer.write(bytes([SubgraphReplyType.ERROR]))
                writer.write(len(error_bytes).to_bytes(4, 'big'))
                writer.write(error_bytes)
                await writer.drain()
            except Exception as send_error:
                logger.error(f"Failed to send subgraph error response: {send_error}")
        finally:
            # Also releases partially resolved inputs and failed executions.
            borrow_stack.close()

    async def _handle_cache_query_raw(self, reader, writer, addr):
        """Handle CACHE_QUERY with raw JSON protocol (not secure protocol)."""
        try:
            logger.info(f"📥 Handling CACHE_QUERY (raw JSON protocol) from {addr}")

            # Read length (8 bytes, big-endian)
            length_bytes = await asyncio.wait_for(
                reader.readexactly(8),
                timeout=10.0
            )
            length = int.from_bytes(length_bytes, 'big')

            # Validate length
            if length > 1024 * 1024:  # 1MB limit for JSON
                raise ValueError(f"Cache query too large: {length} bytes")

            # Read JSON data
            json_bytes = await asyncio.wait_for(
                reader.readexactly(length),
                timeout=10.0
            )

            # Parse JSON
            request = json.loads(json_bytes.decode('utf-8'))

            # Handle the cache query
            response = await self._handle_cache_query(request)

            # Send response as JSON
            response_json = json.dumps(response).encode('utf-8')
            response_length = len(response_json).to_bytes(8, 'big')

            writer.write((0x04).to_bytes(1, 'big'))  # CACHE_QUERY response type
            writer.write(response_length)
            writer.write(response_json)
            await writer.drain()

            logger.info(f"✅ CACHE_QUERY response sent to {addr}")

        except Exception as e:
            logger.error(f"Cache query failed: {e}")
            error_response = {
                'status': 'error',
                'message': str(e)
            }
            try:
                response_json = json.dumps(error_response).encode('utf-8')
                response_length = len(response_json).to_bytes(8, 'big')

                writer.write((0x04).to_bytes(1, 'big'))  # CACHE_QUERY response type
                writer.write(response_length)
                writer.write(response_json)
                await writer.drain()
            except Exception as send_error:
                logger.error(f"Failed to send error response: {send_error}")

    async def _handle_cache_query(self, request: Dict) -> Dict:
        """Handle cache query request - check which tensor identifiers are cached."""
        try:
            identifiers = request.get('identifiers', [])
            if not isinstance(identifiers, list) or not all(
                isinstance(identifier, str) for identifier in identifiers
            ):
                raise ValueError("identifiers must be a list of strings")
            # Check GPU cache for each identifier
            cached_identifiers = []
            from .server_state import ServerState

            server_state = ServerState.get_instance()
            if server_state and server_state.gpu_cache:
                cache = server_state.gpu_cache
                for identifier in identifiers:
                    # Check if identifier is in cache (legacy or new format)
                    if hasattr(cache, 'cache_new') and identifier in cache.cache_new:
                        cached_identifiers.append(identifier)
            return {
                'status': 'success',
                'cached_identifiers': cached_identifiers
            }
        except Exception as e:
            logger.error(f"Cache query failed: {e}")
            return {
                'status': 'error',
                'message': str(e)
            }

    def _normalize_qos_metadata(self, request: Dict, extras: Optional[Dict[str, Any]] = None) -> None:
        """Normalize QoS hints and semantic hints provided by client metadata."""
        extras = extras or {}
        if request_lifetime_v1_enabled():
            for key in ('_session_prompt', '_execution_phase'):
                if key in request or key in extras:
                    raise ValueError(f"{key} is reserved; use its public spelling")
        raw_qos = extras.get('qos_class') or request.get('_qos_class') or request.get('qos_class')
        if raw_qos:
            request['_qos_class'] = str(raw_qos).strip().lower()

        deadline = extras.get('deadline_ms')
        if deadline is None:
            deadline = request.get('_deadline_ms', request.get('deadline_ms'))
        if deadline is not None:
            try:
                request['_deadline_ms'] = int(deadline)
                request['_offer_deadline'] = time.monotonic() + int(deadline) / 1000
            except (TypeError, ValueError):
                pass
        request_timeout = extras.get('request_timeout_ms')
        if request_timeout is None:
            request_timeout = request.get('request_timeout_ms')
        if request_timeout is not None:
            request['_request_timeout_ms'] = request_timeout
        
        # Phase 3: Extract semantic hints from extras or request
        if request_lifetime_v1_enabled():
            supplied_phase = 'execution_phase' in extras or 'execution_phase' in request
            execution_phase = (extras['execution_phase'] if 'execution_phase' in extras
                               else request.get('execution_phase'))
            if supplied_phase and (not isinstance(execution_phase, str) or not execution_phase.strip()):
                raise ValueError('execution_phase must be a nonempty string')
        else:
            execution_phase = extras.get('execution_phase') or request.get('execution_phase')
        if execution_phase:
            request['_execution_phase'] = str(execution_phase).strip().lower()
        
        priority = extras.get('priority') or request.get('priority')
        if priority is not None:
            # Priority can be int (enum value) or string
            try:
                request['_priority'] = int(priority)
            except (TypeError, ValueError):
                # Try to map string to enum value
                priority_map = {'background': 0, 'normal': 1, 'interactive': 2, 'realtime': 3}
                request['_priority'] = priority_map.get(str(priority).lower(), 1)
        
        kv_cache_size_mb = extras.get('kv_cache_size_mb') or request.get('kv_cache_size_mb')
        if kv_cache_size_mb is not None:
            try:
                request['_kv_cache_size_mb'] = float(kv_cache_size_mb)
            except (TypeError, ValueError):
                pass
        
        expected_tokens = extras.get('expected_tokens') or request.get('expected_tokens')
        if expected_tokens is not None:
            try:
                request['_expected_tokens'] = int(expected_tokens)
            except (TypeError, ValueError):
                pass
        
        # OSDI FIX: Extract generation parameters for causal LM workloads
        # This enables fair comparison with native PyTorch .generate() baseline
        use_generate = extras.get('use_generate') or request.get('use_generate')
        if 'generation_projection' in extras or 'generation_projection' in request:
            projection = (extras['generation_projection'] if 'generation_projection' in extras
                          else request['generation_projection'])
            from .generation_projection import generation_projection_mode
            mode = generation_projection_mode({'generation_projection': projection})
            if mode != 'full' and not use_generate:
                raise ValueError('GENERATION_PROJECTION_UNSUPPORTED: named projection requires use_generate')
        if use_generate:
            generation_params = {'use_generate': True}
            # `extras.get(k) or request.get(k)` silently dropped every FALSY
            # value: do_sample=False, top_k=0 and stop_on_eos=False all vanished,
            # so a client could not turn an option off -- only omit it, which
            # means something different once a default is non-false. Presence is
            # decided by `is None`, not by truthiness.
            for key in ['max_new_tokens', 'temperature', 'top_p', 'top_k',
                        'do_sample', 'pad_token_id', 'num_beams',
                        'stop_on_eos', 'eos_token_id', 'generation_projection']:
                value = extras.get(key)
                if value is None:
                    value = request.get(key)
                if value is not None:
                    generation_params[key] = value
            if generation_params:
                request['_generation_params'] = generation_params

        # Opt-in structured generation response. Off by default: the existing
        # payload sanitizer prefers `logits` over `generated_ids`, so flipping
        # this on for everyone would change what every current caller receives.
        gen_response = extras.get('generation_response')
        if gen_response is None:
            gen_response = request.get('generation_response')
        if gen_response is not None:
            request['_generation_response'] = bool(gen_response)

        # What the client claims its prompt contains on a continuation:
        # "delta" (new tokens only -- the historical default) or "full" (the
        # whole conversation every turn). V1 treats deltas literally and
        # validates full prefixes; compatibility mode retains its old heuristic.
        if request_lifetime_v1_enabled():
            # Only the normalized public field may select the V1 contract;
            # rejecting an old internal spelling avoids silently interpreting
            # a previously full-prompt request as a literal delta.
            supplied = 'session_prompt' in extras or 'session_prompt' in request
            prompt_mode = (extras['session_prompt'] if 'session_prompt' in extras
                           else request.get('session_prompt'))
            if supplied and prompt_mode is None:
                raise ValueError("session_prompt must be 'delta' or 'full', not null")
        else:
            prompt_mode = extras.get('session_prompt') or request.get('session_prompt')
        if prompt_mode is not None:
            normalized = str(prompt_mode).strip().lower()
            if normalized not in ('delta', 'full'):
                raise ValueError(
                    f"session_prompt must be 'delta' or 'full', got {prompt_mode!r}")
            request['_session_prompt'] = normalized

    def _attach_stage_metadata(self, request: Dict, extras: Optional[Dict[str, Any]]) -> None:
        """Attach stage-execution metadata derived from serializer extras."""
        if not extras:
            return
        if 'patch_grid' in extras:
            if not self._route_profile().patch_grid:
                raise ValueError('patch grid is unavailable on this worker')
            from djinn.core.patch_grid_contract import SCHEMA, validate_grid
            if extras.get('stage') != SCHEMA:
                raise ValueError('missing required patch grid protocol marker')
            validate_grid(extras['patch_grid'])
            request['_patch_grid'] = extras['patch_grid']
        stage = extras.get('stage')
        if stage and '_patch_grid' not in request:
            request['_stage'] = stage
        stage_opts = extras.get('stage_options')
        if stage_opts:
            request['_stage_options'] = stage_opts
        state_handle = extras.get('state_handle')
        if state_handle:
            request['_state_handle'] = state_handle
        session_id = extras.get('session_id')
        if session_id:
            request['_session_id'] = session_id
        if extras.get('session_finalize'):
            request['_session_finalize'] = bool(extras.get('session_finalize'))
        execution_id = extras.get('execution_id')
        if execution_id is not None:
            request['execution_id'] = execution_id
        if extras.get('async_mode') is not None:
            request['_async_mode'] = bool(extras.get('async_mode'))
        if extras.get('epoch') is not None:
            request['epoch'] = extras.get('epoch')
        if 'model_step' in extras:
            request['_model_step'] = extras['model_step']
        if 'model_step_receipt' in extras:
            request['_model_step_receipt'] = extras['model_step_receipt']
        if 'prepare_capture' in extras:
            request['_prepare_capture'] = extras['prepare_capture']
        if 'capture_attempt' in extras:
            request['_capture_attempt'] = extras['capture_attempt']
        if extras.get('kv_probe') is True:
            # Step 4c: a continuation on the session's stored prefix that
            # never publishes (hooks allowed). Only a literal true marks one.
            request['_kv_probe'] = True
        if 'kv_read' in extras:
            request['_kv_read'] = extras['kv_read']
        if 'choice_ids' in extras:
            request['_choice_ids'] = extras['choice_ids']
        if extras.get('_worker_id') is not None:
            request['_worker_id'] = extras.get('_worker_id')
        # djinn.capture_activation / djinn.patch_activation directives. Each names
        # a module and a persistent-state id; the state store enforces ownership,
        # so a directive naming another tenant's state is refused there rather
        # than here.
        activation_directives = extras.get('activation_directives')
        if activation_directives:
            request['_activation_directives'] = activation_directives
        if extras.get('continuation') is not None:
            from .continuation_contract import validate_request
            request['_continuation'] = validate_request(extras['continuation'])
        # Opt-in response reduction (djinn.last_token_logits). Never inferred: the
        # client must ask, and the descriptor reports what was actually done so the
        # client can verify rather than assume.
        logits_reduction = extras.get('logits_reduction')
        if logits_reduction:
            request['_logits_reduction'] = str(logits_reduction)
        # Exactness tier (djinn.exactness). Validated before execution, where an
        # unknown value or an unsupported combination is refused with a type.
        tier = extras.get('exactness')
        if tier is not None:
            request['_exactness'] = tier

    def _ensure_request_id(self, request: Dict) -> None:
        """Attach a request identifier if the client did not supply one."""
        if '_request_id' not in request:
            request['_request_id'] = uuid.uuid4().hex[:12]

    def _classify_qos(self, request: Dict) -> QoSClass:
        """Derive QoS class from request metadata with deadline heuristics."""
        # Phase 3: Check semantic hints priority first
        priority = request.get('_priority')
        if priority is not None:
            # Map Priority enum to QoSClass
            # Priority: BACKGROUND=0, NORMAL=1, INTERACTIVE=2, REALTIME=3
            priority_to_qos = {
                0: QoSClass.BATCH,      # BACKGROUND -> BATCH
                1: QoSClass.BATCH,      # NORMAL -> BATCH
                2: QoSClass.INTERACTIVE, # INTERACTIVE -> INTERACTIVE
                3: QoSClass.REALTIME,   # REALTIME -> REALTIME
            }
            qos_from_priority = priority_to_qos.get(priority)
            if qos_from_priority:
                logger.debug(f"Using QoS class from semantic priority: {qos_from_priority.value}")
                return qos_from_priority
        
        explicit = QoSClass.from_string(request.get('_qos_class'))
        if explicit:
            return explicit

        deadline = request.get('_deadline_ms')
        if isinstance(deadline, (int, float)):
            if deadline <= 25:
                return QoSClass.REALTIME
            if deadline <= 250:
                return QoSClass.INTERACTIVE
            return QoSClass.BATCH
    
    def _extract_past_key_values(self, execution_result: Any) -> Optional[Any]:
        """Extract past_key_values from execution outputs."""
        if execution_result is None:
            logger.warning("⚠️ execution_result is None")
            return None

        if isinstance(execution_result, dict):
            logger.debug(f"dict result keys: {list(execution_result.keys())}")
            # An empty DynamicCache is falsy; select by presence, not truth.
            kv = None
            for name in ('past_key_values', 'past_key_value', 'pkv'):
                if execution_result.get(name) is not None:
                    kv = execution_result[name]
                    break
            if kv is not None:
                logger.info(f"✅ Extracted past_key_values from dict: type={type(kv)}, shape={getattr(kv, 'shape', 'N/A')}")
            return kv

        if hasattr(execution_result, 'past_key_values'):
            kv = getattr(execution_result, 'past_key_values')
            logger.info(f"✅ Extracted past_key_values from attr: type={type(kv)}, shape={getattr(kv, 'shape', 'N/A')}")
            return kv

        if isinstance(execution_result, (list, tuple)) and len(execution_result) >= 2:
            candidate = execution_result[1]
            if isinstance(candidate, (list, tuple)):
                logger.info(f"✅ Extracted past_key_values from tuple[1]")
                return candidate

        logger.warning(f"⚠️ Could not extract past_key_values from result type={type(execution_result)}")
        return None

    @staticmethod
    def _absorbed_token_ids(kv_session, inputs, execution_result, kv_cache,
                            *, reconciliation=None):
        """The full token history the newly stored cache covers, or None.

        Composed from what was actually FED to the model (post-trim, so the
        prefix the session already held is not counted twice) plus what the
        model generated -- minus its last token, which by the generation
        contract is deliberately left out of the returned KV and handed to the
        client as ``pending_suffix``.

        Returns None whenever the result cannot be established exactly.
        Recording a wrong history is far worse than recording none: the next
        continuation trims against it, so an overcount silently deletes real
        tokens from the conversation. The length is cross-checked against the
        cache itself, and a disagreement means None.
        """
        from .multi_tenant.kv_session_manager import kv_seq_length

        fed = inputs.get('input_ids') if isinstance(inputs, dict) else None
        if not torch.is_tensor(fed) or fed.dim() != 2 or fed.shape[0] != 1:
            return None

        pieces = []
        if inputs.get('past_key_values') is not None:
            prior = getattr(kv_session, 'token_ids', None)
            if prior is None:
                # A continuation whose history was recovered from the client's
                # declared full prompt: that prompt IS the history, so the
                # session can be recorded and verified again from here on.
                recovered = (reconciliation or {}).get('_djinn_recovered_prompt')
                if not torch.is_tensor(recovered):
                    # Otherwise any composition would be missing its own prefix.
                    return None
                pieces.append(recovered.detach().cpu().reshape(-1))
            else:
                pieces.append(prior.detach().cpu().reshape(-1))
                pieces.append(fed.detach().cpu().reshape(-1))
        else:
            pieces.append(fed.detach().cpu().reshape(-1))

        if isinstance(execution_result, dict):
            generated = execution_result.get('generated_ids')
            if torch.is_tensor(generated):
                if generated.dim() == 2 and generated.shape[0] != 1:
                    return None
                flat = generated.detach().cpu().reshape(-1)
                if flat.numel():
                    # The final generated token is the client-owned pending
                    # suffix; it was never fed back, so its KV does not exist.
                    pieces.append(flat[:-1])
            elif generated is not None:
                return None

        try:
            absorbed = torch.cat([piece.to(torch.long) for piece in pieces])
        except Exception:  # pragma: no cover - defensive; mismatched pieces
            logger.debug("Could not compose absorbed history", exc_info=True)
            return None

        covered = kv_seq_length(kv_cache)
        if covered is not None and covered != int(absorbed.numel()):
            logger.error(
                "Session %s: composed a %d-token history for a cache covering "
                "%d; recording the history as unknown rather than trimming a "
                "later continuation against a wrong length.",
                getattr(kv_session, 'session_id', '?')[:12],
                int(absorbed.numel()), covered)
            return None
        return absorbed

    def _v1_detach_vmu(self):
        """The VMU whose Data arena this response might be aliasing."""
        try:
            return get_session_manager().vmu
        except Exception:  # pragma: no cover - defensive
            return None

    async def _reserve_v1_output_charge(self, request, plan, tenant_id):
        """Charge the retained output exactly what detachment will allocate.

        Both charges are taken before the copy runs, so an owner at its limit is
        refused rather than discovering the overage after allocating. Device and
        host bytes go to the policies that actually govern them: CUDA copies to
        the tenant VRAM policy, host copies to the worker-wide host payload
        budget, which is the ledger that already admits and reports
        participating host owners. Billing host bytes against a VRAM quota
        would be a plain mis-charge in the other direction.
        """
        key = request.get('_v1_record_key')
        # The retained payload, not merely the copies detachment will make. A
        # response whose tensors the allocator already owns needs no copy and
        # was therefore charged nothing, while occupying memory for the whole
        # retention window -- see _v1_retained_footprint.
        value = request.pop('_v1_retained_value', _V1_NO_VALUE)
        if value is not _V1_NO_VALUE:
            cuda_bytes, host_bytes = _v1_retained_footprint(value, plan)
        else:
            cuda_bytes, host_bytes = plan.cuda_bytes, plan.host_bytes
        amount_gb = cuda_bytes / float(1024**3)
        request['_v1_output_host_bytes'] = host_bytes
        if key is None or (amount_gb == 0 and host_bytes == 0):
            return
        if not hasattr(self, '_v1_output_charges'):
            self._v1_output_charges = {}

        host_lease = None
        if host_bytes:
            from djinn.backend.runtime.host_memory import (
                HostMemoryRejected, get_host_memory_budget)
            try:
                budget = get_host_memory_budget()
                if plan.host_bytes == 0 and value is not _V1_NO_VALUE:
                    tensors = []
                    _walk_v1_tensors(value, lambda t: tensors.append(t)
                                     if t.device.type == 'cpu' else None)
                    host_lease = budget.retain(
                        'request_lifetime_v1', 'v1_retained_output', tensors)
                    request['_v1_host_output_committed'] = True
                else:
                    host_lease = budget.reserve(
                        'request_lifetime_v1', 'v1_retained_output', int(host_bytes))
            except HostMemoryRejected as exc:
                raise V1OutputAdmissionRefused(
                    f'V1_OUTPUT_ADMISSION_REFUSED: {exc}') from exc

        if amount_gb:
            try:
                admitted, reason = await self.tenant_resource_policy.reserve_memory(
                    tenant_id, amount_gb)
                if not admitted:
                    raise V1OutputAdmissionRefused(
                        f'V1_OUTPUT_ADMISSION_REFUSED: {reason}')
            except BaseException:
                if host_lease is not None:
                    host_lease.release()
                raise

        self._v1_output_charges[key] = (
            self.tenant_resource_policy, tenant_id, amount_gb, host_lease)

    async def _commit_v1_output_charge(self, request, plan, result=_V1_NO_VALUE):
        """Bind the charge to the complete detached response's CPU storages.

        Reservation covers both copied views and already-independent outputs.
        Commit the final payload so shared backing is deduplicated, without
        accidentally retaining the source arena that a view was copied from.
        The optional-result fallback serves explicit copy-plan callers.
        """
        key = request.get('_v1_record_key')
        charge = getattr(self, '_v1_output_charges', {}).get(key)
        if charge is None or charge[3] is None:
            return
        host_lease = charge[3]
        if request.pop('_v1_host_output_committed', False):
            return
        tensors = [tensor for tensor in plan.copied_tensors
                   if tensor.device.type == 'cpu']
        if result is not _V1_NO_VALUE:
            tensors = []
            _walk_v1_tensors(result, lambda t: tensors.append(t)
                             if t.device.type == 'cpu' else None)
        try:
            host_lease.commit(tensors)
        except BaseException as exc:
            # Release BOTH charges. Popping the entry while releasing only the
            # host lease stranded the tenant VRAM reservation permanently,
            # because _release_v1_output_charge could no longer find it.
            policy, tenant_id, amount_gb, _ = charge
            self._v1_output_charges.pop(key, None)
            host_lease.release()
            if amount_gb:
                await policy.release_memory(tenant_id, amount_gb)
            raise V1OutputAdmissionRefused(
                f'V1_OUTPUT_ADMISSION_REFUSED: retained output could not be '
                f'committed within its reservation: {exc}') from exc

    async def _release_v1_output_charge(self, key):
        charge = getattr(self, '_v1_output_charges', {}).pop(key, None)
        if charge is None:
            return
        policy, tenant_id, amount_gb, host_lease = charge
        if host_lease is not None:
            # The lease covers CPU copies only (commit filters to device 'cpu'),
            # so no CUDA event is recorded against it; device copies are fenced
            # before the charge is committed. Release is therefore immediate.
            host_lease.release()
        if amount_gb:
            await policy.release_memory(tenant_id, amount_gb)

    async def _run_with_qos(self, request: Dict) -> Dict:
        """Execute request via QoS scheduler if enabled, with tenant resource checks."""
        self._note_session_activity(request)
        self._kick_idle_park()            # make room while this request waits (G2)
        # Extract tenant_id from request (default to 'default' for backward compatibility)
        tenant_id = request.get('tenant_id', 'default')
        fingerprint = request.get('fingerprint', '')
        inputs = request.get('inputs', {})
        
        # Estimate VRAM needed. Estimation fails CLOSED: if we cannot produce a
        # trustworthy estimate, reject admission rather than admitting work with
        # a tiny default that could OOM the device.
        from .meta_simulator import MemoryEstimationError
        try:
            vram_estimate = self._estimate_vram_usage(fingerprint, inputs)
        except MemoryEstimationError as e:
            logger.warning(
                f"Request rejected for tenant {tenant_id}: VRAM estimation "
                f"failed ({e}) "
                f"(fingerprint={fingerprint[:8] if fingerprint else 'unknown'})"
            )
            return {
                'status': 'error',
                'error': 'ResourceQuotaError',
                'code': 'ADMISSION_ERROR',
                'reason': 'vram_estimation_failed',
                'message': f'Admission rejected: VRAM estimation failed: {e}',
            }
        
        # Record VRAM usage (observability)
        try:
            from ..core.observability import record_vram_usage
            usage_bytes = int(vram_estimate * 1024 * 1024 * 1024)  # Convert GB to bytes
            record_vram_usage(tenant_id, 'estimated', usage_bytes)
        except Exception as e:
            logger.debug(f"Failed to record VRAM usage metric: {e}")
        
        # Check tenant admission. live_free_vram_gb grounds the estimate
        # tracking in the GPU's actual current state (see check_admission's
        # docstring) -- best-effort: if unavailable, fall through to
        # estimate-only admission rather than blocking the request.
        live_free_vram_gb = None
        try:
            if torch.cuda.is_available():
                _free_bytes, _ = torch.cuda.mem_get_info()
                live_free_vram_gb = _free_bytes / (1024**3)
        except Exception as e:
            logger.debug(f"Could not read live GPU memory for admission check: {e}")

        # Admission and reservation are one transaction. Splitting these calls
        # lets queued contenders all pass against the same usage snapshot.
        can_admit, reason = await self.tenant_resource_policy.admit_and_reserve(
            tenant_id,
            vram_estimate,
            live_free_vram_gb=live_free_vram_gb,
        )
        
        if not can_admit:
            logger.warning(
                f"Request rejected for tenant {tenant_id}: {reason} "
                f"(fingerprint={fingerprint[:8] if fingerprint else 'unknown'})"
            )
            return {
                'status': 'error',
                'error': 'ResourceQuotaError',
                'code': 'RESOURCE_EXHAUSTED',
                'reason': 'tenant_resource_admission',
                'message': reason,
            }
        
        in_flight = None
        try:
            # Classify QoS
            qos_class = self._classify_qos(request) or self._default_qos_class
            request['_resolved_qos_class'] = qos_class.value
            
            hold = request.get('_v1_hold')

            def v1_revocation_check():
                """Per-decode-step stop signal for the owning request.

                Pure host state -- a monotonic clock and two flags -- so it adds
                no device synchronisation to the decode loop. Returns the
                terminal reason to record, or None to keep generating.
                """
                if time.monotonic() >= hold.deadline_monotonic:
                    return 'deadline'
                if hold.state == 'revoked' or hold.lease.hard_revoked:
                    return 'revoked'
                return None

            def install_v1_revocation():
                """Give the generation loop a way to stop between tokens.

                A deadline the runtime can only enforce after the work finishes
                is not an enforceable deadline. This is the one place in the
                request where control returns to Python often enough to act on
                it; a single non-generation forward has no equivalent point and
                remains bounded by its own duration.
                """
                if hold is None:
                    return
                # Travels WITH the request. Installing it into
                # inputs['_generation_params'] here reached only requests that
                # already carried that dict; the ordinary path builds it later,
                # inside _execute_model_impl, from top-level hints -- which is
                # the shape every real generation client sends. The hook was
                # therefore absent from exactly the requests it exists for, and
                # the controls that inject it directly could not see that.
                request['_v1_revocation_check'] = v1_revocation_check
                params = request.get('inputs', {}).get('_generation_params')
                if isinstance(params, dict):
                    params['_revocation_check'] = v1_revocation_check

            async def execute_with_timing():
                # This callback is the scheduler STARTED boundary. It also
                # serves the inline route so both profiles have one transition.
                if hold is not None:
                    hold.grant_started()
                install_v1_revocation()
                from .completion_safe_launch import offloop_enabled, offloop_execution_scope
                if offloop_enabled():
                    session_id = request.get('_session_id') or request.get('session_id')
                    with offloop_execution_scope(self, session_id, request_owner):
                        return await self._execute_model_impl(request)
                return await self._execute_model_impl(request)

            request_owner = asyncio.current_task()
            if not self.qos_scheduler:
                request['_scheduler_queue_latency_ms'] = 0.0
                result = await execute_with_timing()
                if hold is not None:
                    plan = _plan_v1_detach(result, self._v1_detach_vmu())
                    # The charge is against what will be RETAINED, so the
                    # payload has to be visible to it, not just the copy plan.
                    request['_v1_retained_value'] = result
                    await self._reserve_v1_output_charge(request, plan, tenant_id)
                    result = _detach_v1_output(result, plan)
                    await _await_uninterruptibly(
                        _fence_detached_outputs(plan.fence_events))
                    await self._commit_v1_output_charge(request, plan, result)
                    request['_v1_output_detached'] = True
                return result

            metadata = {
                'request_id': request.get('_request_id'),
                'fingerprint': fingerprint,
                'deadline_ms': request.get('_deadline_ms'),
                'tenant_id': tenant_id,
                # Phase 3: Include semantic hints in scheduler metadata
                'execution_phase': request.get('_execution_phase'),
                'priority': request.get('_priority'),
                'kv_cache_size_mb': request.get('_kv_cache_size_mb'),
                'expected_tokens': request.get('_expected_tokens'),
            }
            
            # PHASE 1.5 FIX: Store request reference in metadata so scheduler can update it
            metadata['_request_ref'] = request
            from .completion_safe_launch import offloop_enabled
            completion_safe = offloop_enabled() or hold is not None

            scheduler_options = {'completion_safe': True} if completion_safe else {}
            result = await self.qos_scheduler.run(
                qos_class,
                execute_with_timing,
                metadata=metadata,
                **scheduler_options,
            )
            if hold is not None:
                plan = _plan_v1_detach(result, self._v1_detach_vmu())
                request['_v1_retained_value'] = result
                await self._reserve_v1_output_charge(request, plan, tenant_id)
                result = _detach_v1_output(result, plan)
                await _await_uninterruptibly(
                    _fence_detached_outputs(plan.fence_events))
                await self._commit_v1_output_charge(request, plan, result)
                request['_v1_output_detached'] = True
            return result
        except asyncio.CancelledError as exc:
            from .completion_safe_launch import (
                offloop_enabled, assert_gpu_completion_known, GpuCompletionUnknown)
            if offloop_enabled():
                # The scheduler has joined its real work before returning
                # cancellation. Unknown CUDA completion still takes precedence.
                if isinstance(exc.__cause__, GpuCompletionUnknown):
                    # Preserve the original launch and fence failures together.
                    in_flight = exc.__cause__
                    raise exc.__cause__
                # If this raises, in_flight stays None; that is safe only
                # because the same fault makes quarantine_if_completion_unknown
                # skip the release below entirely. The coupling is deliberate.
                assert_gpu_completion_known()
            raise
        except BaseException as exc:
            # Captured explicitly rather than read back through sys.exc_info()
            # in the finally: that reports the innermost exception being
            # *handled* anywhere up the frame chain, which is not the same as
            # "an exception is propagating out of this try".
            in_flight = exc
            raise
        finally:
            self._note_session_activity(request)
            if '_v1_hold' not in request:
                self._kick_idle_park()
            from .completion_safe_launch import quarantine_if_completion_unknown
            compact_output = request.pop('_compact_host_output', None)
            if compact_output is not None and not quarantine_if_completion_unknown(compact_output):
                compact_output.release()
            host_output = request.pop('_cohort_host_output', None)
            if host_output is not None and not quarantine_if_completion_unknown(host_output):
                host_output.release()
            cohort_owner = request.pop('_cpu_cohort_output_owner', None)
            if cohort_owner is not None:
                await _await_uninterruptibly(cohort_owner.close())
            from .completion_safe_launch import quarantine_if_completion_unknown
            unknown_completion = quarantine_if_completion_unknown(
                (self.tenant_resource_policy, tenant_id, vram_estimate))
            async def release_tenant_charge():
                await self.tenant_resource_policy.release_resources(tenant_id, vram_estimate)
                # Keep observability inside the joined finalizer as well.
                try:
                    from ..core.observability import record_vram_usage
                    usage = await self.tenant_resource_policy.get_current_usage(tenant_id)
                    usage_bytes = int(usage['vram_used_gb'] * 1024 * 1024 * 1024)
                    record_vram_usage(tenant_id, 'current', usage_bytes)
                except Exception as e:
                    logger.debug(f"Failed to record VRAM usage after release: {e}")
            if not unknown_completion:
                # Uninterruptible: this runs while the task may already be
                # unwinding from a cancellation, and a second cancellation
                # landing on the release strands the tenant reservation.
                #
                # Raising inside a ``finally`` replaces whatever is already
                # propagating. If a genuine execution error is in flight, it
                # must win: a cancel that happens to coincide with the tenant
                # release turned a real model failure into REQUEST_CANCELLED
                # and dropped it. Only when nothing (or a cancellation) is in
                # flight does the deferred cancellation get re-raised.
                # A deadline or close that lands during this cleanup does not
                # rewrite an outcome that already happened: the in-flight error
                # is the request's real disposition, and it is reported as such.
                keep_original = (in_flight is not None
                                 and not isinstance(in_flight, asyncio.CancelledError))
                await _await_uninterruptibly(
                    release_tenant_charge(), reraise_deferred=not keep_original)

    async def _close_session_resources(
        self, session_id: str, *, expected_epoch=None, expected_lease=None,
    ) -> Dict[str, int]:
        if request_lifetime_v1_enabled() and expected_epoch is not None:
            return await self._close_v1_session(
                session_id, expected_epoch, expected_lease=expected_lease)
        from .completion_safe_launch import offloop_enabled, close_offloop_session
        if offloop_enabled():
            return await close_offloop_session(
                self, session_id,
                lambda caller: self._close_session_resources_impl(
                    session_id, closing_task=caller))
        return await self._close_session_resources_impl(session_id)

    async def _close_v1_session(self, session_id, epoch, *, expected_lease=None,
                                wait_terminal=True):
        """Drive or join the one close for this exact incarnation.

        All four causes -- soft expiry, explicit CLOSE, self-finalization and
        shutdown -- converge on a single ``SessionCloseCoordinator``. Whoever
        arrives first owns phase 1; later arrivals contribute their authority
        and then join. That is what makes a hard CLOSE meeting a running expiry
        drain an *upgrade*: it revokes the incarnation and cancels the owners
        the graceful drain was politely waiting for, instead of queueing behind
        work only CLOSE was allowed to take away.

        ``wait_terminal`` is False for exactly one caller, the elected
        self-finalizer: it is itself the outstanding terminal obligation, so
        waiting for phase 2 here would be waiting for itself. Every external
        caller waits for the complete close, which is what lets a successful
        CLOSE mean the identifier is genuinely retired.
        """
        from .session_manager import PHASE_CLEANED, PHASE_STATE_DRAINED

        manager = get_session_manager()
        with manager.lock:
            lease = manager.sessions.get(session_id)
            if lease is None:
                raise RuntimeError('SESSION_NOT_FOUND')
            if expected_lease is not None and lease is not expected_lease:
                raise RuntimeError('SESSION_INCARNATION_CHANGED')
            if lease.epoch != epoch:
                from djinn.errors import StaleEpochError
                raise StaleEpochError(
                    f'session {session_id} epoch {epoch} does not match {lease.epoch}')
        caller = asyncio.current_task()
        matching = [record for record in self._v1_requests.values()
                    if record.hold.lease is lease]
        elected = next((record for record in matching if record.self_finalizing), None)
        self_close = elected is not None and elected.owner is caller
        empty = {"kv_bytes": 0, "persistent_states": 0, "pending_refs": 0,
                 "pending_executions_cancelled": 0}

        # Repeated CLOSE of an exact identity that already finished is an
        # acknowledgement, not a second teardown.
        finished = manager.close_coordinator_for(lease)
        if finished is not None and finished.phase2_done.is_set():
            if finished.phase2_error is not None:
                raise finished.phase2_error
            if getattr(self, '_capture_attempts', None) is not None:
                self._retire_capture_session(lease, epoch)
            return empty

        # Declare the cause before cancelling anything: an executing request
        # must not be able to commit between the decision to close and the
        # cancellation that enforces it.
        running = manager.begin_close(lease, expected_epoch=epoch, hard=not self_close)
        if (window := getattr(self, '_preparations', None)) is not None:
            idle = window.take_idle(lease, epoch)
            if idle is not None:
                idle.release()

        # Ownership of the close starts HERE, with the transition that made the
        # session unreclaimable by anything else. `begin_close` has already put
        # the lease into CLOSE_DRAINING, which the lease monitor deliberately
        # skips; if this coroutine is cancelled before an independently owned
        # cleanup task exists, the session is stranded with its arena allocated
        # and nobody responsible for it. The task used to be created only after
        # the owner revocation below had been awaited, so a cancel landing in
        # that await lost the session permanently.
        close_task = None
        if running is None:
            tasks = getattr(self, '_v1_close_tasks', None)
            if tasks is None:
                tasks = self._v1_close_tasks = {}
            close_key = (id(lease), epoch)
            close_task = tasks.get(close_key)
            if close_task is None:
                async def finish():
                    try:
                        return await self._close_session_resources_impl(
                            session_id, closing_task=caller, protected_v1=True,
                            expected_epoch=epoch, graceful=self_close)
                    finally:
                        tasks.pop(close_key, None)
                close_task = tasks[close_key] = asyncio.create_task(finish())

        if not self_close:
            # The elected self-finalizer is deliberately exempt. D5: "Later
            # external CLOSE callers join phase 2 and cannot cancel/reclassify
            # the elected finalizer." It has already chosen a terminal outcome
            # and is parked in its own phase 1; cancelling it there erased a
            # committed result, left the finalizing client with no response at
            # all, and -- through the join below -- killed this closer too.
            records = [record for record in self._v1_requests.values()
                       if record.hold.lease is lease
                       and record.owner is not caller
                       and record is not elected]
            for record in records:
                if record.owner is not None:
                    record.owner.cancel()
            if records:
                # Shielded: the cleanup task above already owns the session, and
                # a cancel delivered here must not abandon the revocation
                # half-done. The caller's cancellation is still honoured -- it
                # propagates out of this await.
                await asyncio.shield(asyncio.gather(
                    *(record.owner for record in records if record.owner is not None),
                    return_exceptions=True))

        if running is not None:
            # Another cause already owns phase 1. Our contribution was the
            # revocation above, which is precisely what unblocks its drain.
            await running.waiter(PHASE_STATE_DRAINED)
            result = empty
        else:
            # Created above, before any await a cancellation could land on.
            result = await asyncio.shield(close_task)

        if wait_terminal:
            coordinator = manager.close_coordinator_for(lease)
            if coordinator is not None:
                await coordinator.waiter(PHASE_CLEANED)
            if (elected is not None and elected.owner is not caller
                    and elected.owner is not None):
                # Join without inheriting its outcome. The finalizer owns its own
                # terminal disposition, including a failure or a cancellation
                # delivered by some other authority; surfacing that here would
                # turn an unrelated request's fate into this CLOSE's fate.
                await asyncio.gather(
                    asyncio.shield(elected.owner), return_exceptions=True)
            if getattr(self, '_capture_attempts', None) is not None:
                self._retire_capture_session(lease, epoch)
        return result

    async def _close_session_resources_impl(
        self, session_id: str, *, closing_task=None, protected_v1=False,
        expected_epoch=None, cleanup_ticket=False, graceful=False,
    ) -> Dict[str, int]:
        """Idempotently close every runtime-owned resource for one session.

        This is the authoritative explicit-close path. It completes before the
        finalizing execution response is sent, so a successful close is a real
        lifecycle barrier rather than a request to eventual maintenance.
        """
        closed = {
            "kv_bytes": 0,
            "persistent_states": 0,
            "pending_refs": 0,
            "pending_executions_cancelled": 0,
        }
        failures = []

        # A finalizing request may itself be the async task for this session;
        # retain that one so it can publish its terminal response. Every other
        # still-pending execution is no longer valid once the session closes.
        current_task = closing_task or asyncio.current_task()
        tasks_to_cancel = []
        if not cleanup_ticket:
            async with self._task_lock:
                for execution_key, task in list(self._pending_tasks.items()):
                    if execution_key[0] == session_id and task is not current_task:
                        self._pending_tasks.pop(execution_key, None)
                        if len(execution_key) == 2:
                            self._async_response_contracts.pop(execution_key, None)
                        tasks_to_cancel.append(task)
            for task in tasks_to_cancel:
                task.cancel()
            if tasks_to_cancel:
                await asyncio.gather(*tasks_to_cancel, return_exceptions=True)
            closed["pending_executions_cancelled"] = len(tasks_to_cancel)

        if protected_v1 or cleanup_ticket:
            from .owned_phase import drain_owned_phases
            manager = get_session_manager()
            with manager.lock:
                phase_lease = manager.sessions.get(session_id)
                if (phase_lease is not None and expected_epoch is not None
                        and phase_lease.epoch != expected_epoch):
                    raise RuntimeError('SESSION_INCARNATION_CHANGED')
            if phase_lease is not None:
                await drain_owned_phases(self, phase_lease)
                remote_tensors = getattr(self, "_remote_tensor_runtime", None)
                if remote_tensors is not None:
                    await remote_tensors.drain_and_release(phase_lease)

        try:
            from .multi_tenant.kv_session_manager import close_existing_kv_session

            closed["kv_bytes"] = int(
                await close_existing_kv_session(session_id)
            )
        except Exception as exc:
            failures.append(f"kv: {exc}")

        try:
            from .persistent_state_store import peek_persistent_state_store
            store = peek_persistent_state_store()
            continuation = getattr(store, '_continuation_executor', None)
            if continuation is not None:
                # Do not take this lock around KV close (it owns the same
                # non-reentrant guard). Fence R9 backing + metadata together.
                from .gpu_serialization import gpu_execution_guard
                async with gpu_execution_guard(phase='continuation_close'):
                    closed['persistent_states'] = int(store.release_session(session_id))
                    closed['continuation_records'] = continuation.release_session_metadata(session_id)
            elif store is not None:
                closed['persistent_states'] = int(store.release_session(session_id))
        except Exception as exc:
            failures.append(f"persistent_state: {exc}")

        try:
            from .semantic_idle_detector import peek_activity_tracker

            tracker = peek_activity_tracker()
            if tracker is not None:
                tracker.unregister_session(session_id)
        except Exception as exc:
            failures.append(f"activity: {exc}")

        if failures and protected_v1 and not cleanup_ticket:
            # A resource this close owned did not release. Freeing the arena now
            # would hand storage back while something still references it, and
            # marking the incarnation CLEANED would let a replacement take the
            # identifier on the strength of a close that failed. Retain both.
            error = RuntimeError(
                f"session close incomplete for {session_id}: " + "; ".join(failures))
            get_session_manager().quarantine_close(
                session_id, expected_epoch=expected_epoch, error=error)
            raise error

        try:
            manager = get_session_manager()
            if cleanup_ticket:
                closed["pending_refs"] = 0
            elif protected_v1:
                closed["pending_refs"] = int(await asyncio.to_thread(
                    manager.kill_session, session_id,
                    expected_epoch=expected_epoch,
                    skip_acknowledged_callbacks=True,
                    graceful=graceful,
                ))
            else:
                closed["pending_refs"] = int(manager.kill_session(session_id))
        except Exception as exc:
            failures.append(f"session_manager: {exc}")

        if failures:
            raise RuntimeError(
                f"session close incomplete for {session_id}: " + "; ".join(failures)
            )
        return closed

    async def _handle_close_session(self, request: Dict, *, expected_lease=None) -> Dict:
        """Acknowledge only after the complete idempotent lifecycle barrier."""
        session_id = request.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            return {
                "status": "error",
                "code": "INVALID_SESSION_ID",
                "reason": "invalid_session_id",
                "message": "session_id must be a non-empty string",
            }
        if request_lifetime_v1_enabled():
            epoch = request.get('epoch')
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
                return self._v1_error(
                    'INVALID_EPOCH', 'V1 CLOSE requires a non-negative integer epoch')
            try:
                closed = await self._close_session_resources(
                    session_id, expected_epoch=epoch,
                    **({'expected_lease': expected_lease} if expected_lease is not None else {}))
            except Exception as exc:
                code = 'STALE_EPOCH' if exc.__class__.__name__ == 'StaleEpochError' else 'SESSION_CLOSE_FAILED'
                return self._v1_error(code, str(exc), session_id=session_id, epoch=epoch)
        else:
            epoch_error = self._accept_request_epoch(request, session_id)
            if epoch_error is not None:
                return epoch_error
            closed = await self._close_session_resources(session_id)
        return {
            "status": "success",
            "session_id": session_id,
            "closed": closed,
        }

    async def _lease_cleanup_loop(self) -> None:
        """Drain lease/client-death cleanup requests on the server event loop."""
        next_reconciliation = time.monotonic()
        try:
            while True:
                drained = False
                while True:
                    try:
                        cleanup_item = self._lease_cleanup_queue.get_nowait()
                    except queue.Empty:
                        break
                    drained = True
                    try:
                        if hasattr(cleanup_item, 'lease') and hasattr(cleanup_item, 'acknowledge'):
                            ticket = cleanup_item
                            session_id = ticket.session_id
                            manager = get_session_manager()
                            with manager.lock:
                                if manager.sessions.get(session_id) is not ticket.lease:
                                    raise RuntimeError('stale cleanup ticket')
                            try:
                                await self._close_session_resources_impl(
                                    session_id, cleanup_ticket=True)
                            except BaseException as exc:
                                ticket.acknowledge(exc)
                                raise
                            else:
                                ticket.acknowledge()
                        else:
                            session_id = cleanup_item
                            await self._close_session_resources(session_id)
                    except Exception:
                        if (hasattr(cleanup_item, 'acknowledge')
                                and not cleanup_item.callback_completed.is_set()):
                            cleanup_item.acknowledge(
                                RuntimeError('lease cleanup callback failed'))
                        # SessionManager leaves failed cleanup in DEAD state and
                        # retries it on its next monitor pass. Do not falsely
                        # mark this lifecycle barrier complete.
                        logger.exception(
                            "Lease resource cleanup incomplete for %s",
                            getattr(cleanup_item, 'session_id', cleanup_item)
                        )
                if time.monotonic() >= next_reconciliation:
                    next_reconciliation = time.monotonic() + 5.0
                    try:
                        await cleanup_existing_kv_resources()
                    except Exception:
                        logger.exception("Bounded KV orphan reconciliation failed")
                await asyncio.sleep(0 if drained else 0.1)
        except asyncio.CancelledError:
            raise

    async def _try_cpu_decode_cohort(self, request, model, model_cache, inputs):
        """Narrow opt-in public V1 adapter; None selects the existing executor.

        Only explicit single-token continuations of pinned Qwen2 enter this
        experimental path, including server-retained semantic KV. CUDA needs
        its own opt-in and memory budget. Initial prefill, sampling and EOS
        stopping retain their existing routes.
        """
        if (os.environ.get('DJINN_CPU_DECODE_COHORT', '0') != '1'
                and os.environ.get('DJINN_CUDA_DECODE_COHORT', '0') != '1'):
            return None
        # Only tenants that opted into tolerance may run the experimental batch
        # path. Its solo numerical and token comparisons run during qualification.
        from .hybrid_executor import request_tier
        if request_tier(request) != 'tolerance':
            return None
        hold = request.get('_v1_hold')
        params = inputs.get('_generation_params') or {}
        if (hold is None or request.get('_execution_phase') not in (None, '', 'decode', 'llm_decode', 'prefill', 'llm_prefill')
                or request.get('_continuation') or request.get('_activation_directives')
                or set(inputs) != {'input_ids', 'past_key_values', '_generation_params'}
                or not params.get('use_generate') or params.get('do_sample', False)
                or params.get('stop_on_eos', False)
                or isinstance(params.get('top_p', 1.0), bool)
                or params.get('top_p', 1.0) != 1.0
                or type(params.get('num_beams', 1)) is not int
                or params.get('num_beams', 1) != 1):
            return None
        # Unknown generation controls cannot silently change semantics.
        if set(params) - {'use_generate', 'max_new_tokens', 'do_sample', 'temperature',
                         'top_p', 'top_k', 'num_beams', 'stop_on_eos', 'pad_token_id',
                         'eos_token_id', '_revocation_check', 'generation_projection'}:
            return None
        from .generation_projection import generation_projection_mode
        generation_projection_mode(params)
        allow_cuda = os.environ.get('DJINN_CUDA_DECODE_COHORT', '0') == '1'
        limit = int(os.environ.get('DJINN_COHORT_MAX_KV_BYTES', str(64 * 1024**2)))
        from .decode_cohort import DecodeMember, _validate
        steps = params.get('max_new_tokens', 50)
        cache_value = inputs['past_key_values']
        if hasattr(cache_value, 'to_legacy_cache'):
            inputs = dict(inputs, past_key_values=cache_value.to_legacy_cache())
        pending_cap = int(os.environ.get('DJINN_COHORT_MAX_PENDING_TOKENS', '1'))
        member = DecodeMember(hold.lease.session_id, hold.epoch,
                              inputs['input_ids'], inputs['past_key_values'])
        try:
            _validate(model, (member,), steps, limit, allow_cuda=allow_cuda, max_pending_tokens=pending_cap)
        except (ValueError, TypeError, AttributeError):
            return None
        from .qos.decode_coordinator import DecodeCoordinator
        from djinn.backend.runtime.host_memory import get_host_memory_budget
        coordinator = getattr(self, '_cpu_decode_coordinator', None)
        if coordinator is None:
            coordinator = self._cpu_decode_coordinator = DecodeCoordinator(
                budget=get_host_memory_budget(), allow_cuda=allow_cuda, max_pending_tokens=pending_cap,
                max_members=int(os.environ.get('DJINN_COHORT_MAX_MEMBERS', '8')),
                wait_seconds=float(os.environ.get('DJINN_COHORT_WAIT_SECONDS', '0')),
                bypass_singletons=True,
                cache_layout=os.environ.get('DJINN_COHORT_CACHE_LAYOUT', 'dynamic'),
                device_policy=self.tenant_resource_policy, max_packed_kv_bytes=limit,
                workspace_bytes=int(os.environ.get('DJINN_COHORT_WORKSPACE_BYTES', str(16 * 1024**2))))
        started = time.perf_counter()
        owner = await coordinator.submit(hold=hold, model=model, cache=model_cache,
            fingerprint=request.get('fingerprint', ''), inputs=inputs, steps=steps,
            tenant_id=request.get('tenant_id', 'default'),
            qos_class=request.get('_resolved_qos_class'))
        if owner is None:
            return None
        request['_cpu_cohort_output_owner'] = owner
        output = owner.result
        generated_ids, final_logits = output.generated_ids, output.final_logits
        if final_logits.device.type == 'cuda':
            # Wire-v2 accepts completed CPU outputs only. Admit the D2H payload
            # before allocating it; retain both tiers through the completion join.
            host_lease = get_host_memory_budget().reserve('decode_cohort', 'wire_output',
                generated_ids.numel() * generated_ids.element_size()
                + final_logits.numel() * final_logits.element_size())
            request['_cohort_host_output'] = host_lease
            from .completion_safe_launch import run_completion_safe
            from .gpu_serialization import gpu_execution_guard
            device = final_logits.device
            async with gpu_execution_guard(phase='cohort_wire_output'):
                generated_ids, final_logits = await run_completion_safe(
                    lambda: (output.generated_ids.cpu(), output.final_logits.cpu()),
                    lambda: torch.cuda.synchronize(device), cuda_device=device)
            host_lease.commit([generated_ids, final_logits])
        from .hybrid_executor import ExecutionMetrics, _resolve_eos_ids, eos_position_from_sequence
        eos_ids = _resolve_eos_ids(model, params)
        result = {'generated_ids': generated_ids,
                  'past_key_values': output.past_key_values, 'logits': final_logits,
                  'requested_new_tokens': steps, 'generated_token_count': steps,
                  'stop_reason': 'max_new_tokens', 'stop_on_eos': False,
                  'eos_position': eos_position_from_sequence(generated_ids, eos_ids),
                  'eos_index_convention': 'index into generated_ids, 0-based',
                  'eos_token_ids': eos_ids, 'pending_suffix': generated_ids[..., -1:],
                  'cached_generated_tokens': steps - 1}
        if params.get('generation_projection') == 'qwen2_last_position_v1':
            result['generation_projection'] = {'mode': 'qwen2_last_position_v1',
                'cohort_single_position': inputs['input_ids'].shape[1] == 1, 'projected_positions': steps}
        return result, ExecutionMetrics(
            duration_ms=(time.perf_counter() - started) * 1000,
            memory_peak_mb=0, memory_persistent_mb=0, memory_volatile_mb=0,
            activations_count=0, output_refs_count=0, success=True,
            plan_summary={'executor': 'experimental_decode_cohort',
                          'memory_telemetry': 'not_measured',
                          'cohort_members': len(owner._group.members),
                          'pending_tokens': inputs['input_ids'].shape[1],
                          'cache_layout': owner._group.owner.result.cache_layout,
                          'phase_seconds': dict(owner._group.owner.result.phase_seconds),
                          'packed_input_bytes': owner._group.owner.result.packed_input_bytes,
                          'detached_output_bytes': owner._group.owner.result.detached_output_bytes,
                          'device_quota_bytes': (owner._group.device_budget.capacity
                              if owner._group.device_budget is not None else 0)})

    async def _execute_model_impl(self, request: Dict) -> Dict:
        """Run either a normal step or the opt-in combined parked read."""
        refusal = self._exactness_refusal(request)
        if refusal is not None:
            return refusal
        if '_patch_grid' in request:
            from .patch_grid import execute_grid
            return await execute_grid(self, request)
        options = request.get('_stage_options') or {}
        spec = options.get('parked_probe')
        if os.environ.get('DJINN_PARKED_PROBE') != '1' and 'parked_probe' not in options:
            return await self._execute_model_steps(request)
        from .bounded_dispatch import dispatch_hint, model_dispatch
        tokens = _input_token_count(request.get('inputs', {}))
        deadline = request.get('_offer_deadline', 0.0)
        hint = 'ordinary'
        if request.get('_kv_probe') and 0 < tokens <= 16 and 0 < request.get('_deadline_ms', 0) <= 250:
            hint = 'short'
        elif request.get('_kv_probe') and tokens > 16:
            hint = 'long_read'
        with dispatch_hint(hint, deadline):
            if 'parked_probe' in options:
                from .parked_probe import execute_parked_probe
                return await execute_parked_probe(self, request, spec)
            if (not options and request.get('_kv_probe')
                    and getattr(getattr(self, '_deployment_profile', None), 'placement_reads', False)):
                from .parked_probe import automatic_ticket, execute_parked_probe
                ticket = automatic_ticket(request)
                if ticket is not None:
                    result = await execute_parked_probe(self, request, {
                        'mode': 'parked_read', 'ticket': ticket.as_dict()})
                    # The adapter can decline an unsupported model/cache before launch.
                    # Preserve the ordinary worker's handling of these models and parks.
                    if result.get('code') != 'PARKED_PROBE_UNSUPPORTED':
                        return result
            async with model_dispatch(self).turn():
                return await self._execute_model_steps(request)

    async def _execute_model_steps(self, request, parked=None):
        path = os.environ.get('DJINN_PUBLIC_PREFIX_MANIFEST')
        if path and parked is None:
            from .public_prefix import PublicPrefixIndex, match
            public_id = match(path, request)
            if public_id is not None:
                if not hasattr(self, '_public_prefix_index'):
                    self._public_prefix_index = PublicPrefixIndex()
                async with self._public_prefix_index.opening(public_id):
                    return await self._execute_model_steps_inner(request, parked, public_id)
        return await self._execute_model_steps_inner(request, parked)

    async def _execute_model_steps_inner(self, request, parked, public_id=None):
        opening = None
        opening_hit = False
        private_opening = False
        executor_start = time.time()
        provisional_controller = provisional_step = None
        try:
            fingerprint = request.get('fingerprint', '')
            inputs = request.get('inputs', {})
            profile_id = request.get('profile_id')
            
            # Phase 3: Log semantic hints if available
            execution_phase = request.get('_execution_phase')
            priority = request.get('_priority')
            session_id_from_client = request.get('_session_id')  # Client-provided session ID for decode persistence
            
            # Phase 3: Track activity for semantic idle detection
            # NOTE: We'll register after updating KV to avoid race conditions
            activity_tracker_temp = None
            try:
                from .semantic_idle_detector import get_activity_tracker
                activity_tracker_temp = get_activity_tracker()
                # Don't register yet - do it after KV is updated
            except Exception as e:
                logger.debug(f"Activity tracking error: {e}")
            
            if execution_phase or priority is not None:
                logger.info(
                    f"🚀 Executing model {fingerprint[:8]} via HybridExecutor (v2.3) "
                    f"[phase={execution_phase}, priority={priority}, session={session_id_from_client[:12] if session_id_from_client else 'new'}]..."
                )
            else:
                logger.info(f"🚀 Executing model {fingerprint[:8]} via HybridExecutor (v2.3)...")
            
            session_finalize = bool(request.get('_session_finalize'))
            session_id: Optional[str] = None
            # Get v2.3 components
            if logger.isEnabledFor(logging.DEBUG):
                try:
                    vmu_metrics = get_vmu().get_metrics().to_dict()
                    logger.debug(
                        "VMU metrics: text_used=%.2f%%, data_reserved=%.2f%%, stack_used=%.2f%%, sessions=%d",
                        (vmu_metrics["text_used_bytes"] / vmu_metrics["text_capacity_bytes"] * 100)
                        if vmu_metrics["text_capacity_bytes"] else 0.0,
                        (vmu_metrics["data_reserved_bytes"] / vmu_metrics["data_capacity_bytes"] * 100)
                        if vmu_metrics["data_capacity_bytes"] else 0.0,
                        (vmu_metrics["stack_allocated_bytes"] / vmu_metrics["stack_capacity_bytes"] * 100)
                        if vmu_metrics["stack_capacity_bytes"] else 0.0,
                        vmu_metrics["active_sessions"],
                    )
                except Exception as metric_exc:
                    logger.debug("Unable to collect VMU metrics: %s", metric_exc)
            from .hybrid_executor import get_hybrid_executor, HybridExecutor
            from .model_cache_v23 import get_model_cache_v23
            from .state_publication import (
                CompletedState, StateCompletion, StatePublicationConflict,
                independently_owned_state, state_overlaps_vmu,
            )
            
            # Get or reuse session
            session_mgr = get_session_manager()
            v1_hold = request.get('_v1_hold')
            # For semantic phases, reuse client-provided session_id to persist state
            phase_alias = (execution_phase or "").strip().lower()
            decode_phases = {'decode', 'llm_decode'}
            prefill_phases = {'prefill', 'llm_prefill'}
            
            continuation = request.get('_continuation')
            if v1_hold is not None:
                # V1 admission already established and borrowed this exact
                # arena, including for an ordinary non-semantic forward.
                session_id = v1_hold.lease.session_id
            if continuation is not None:
                from .continuation_contract import ContinuationError, validate_request
                continuation = validate_request(continuation)
                if (not isinstance(session_id_from_client, str) or not session_id_from_client
                        or phase_alias in decode_phases.union(prefill_phases)
                        or request.get('_generation_params') or request.get('use_generate')
                        or request.get('_activation_directives')):
                    raise ContinuationError('explicit owner and non-KV/non-generation execution required')
                inputs = dict(inputs)
                inputs['_continuation'] = continuation
                inputs['_continuation_fingerprint'] = fingerprint

            if v1_hold is not None:
                # V1 admission already created, protected and borrowed this
                # exact incarnation, so none of the selection below applies.
                # Falling through to it overwrote `session_id` for every
                # ordinary forward -- the case this profile is scoped to -- with
                # a freshly created anonymous session, reserving a second
                # unprotected arena per request and pointing all downstream KV,
                # publication and response identity at a session nobody owned.
                pass
            elif continuation is not None:
                # Refresh active leases or explicitly start a cleaned identity's
                # new incarnation. Merely finding a tombstone is not a live lease.
                session_id = session_mgr.create_session(session_id=session_id_from_client)
            elif phase_alias in decode_phases.union(prefill_phases) and session_id_from_client:
                if session_id_from_client not in session_mgr.sessions:
                    logger.debug(f"Creating session {session_id_from_client[:12]} for phase {execution_phase}")
                    session_id = session_mgr.create_session(
                        session_id=session_id_from_client,
                    )
                else:
                    session_id = session_id_from_client
                    logger.debug(f"Reusing session {session_id[:12]} for phase {execution_phase}")
            else:
                session_id = session_mgr.create_session()
            
            # Semantic KV requests carry the exact lease observed at admission.
            # This refuses stale publication; it does not pin an active lease.
            session_publication_guard = nullcontext
            if v1_hold is not None:
                session_publication_guard = lambda: session_mgr.request_publication_guard(v1_hold)
                session_publication_guard.lease = v1_hold.lease
                session_publication_guard.manager = session_mgr
            elif phase_alias in prefill_phases.union(decode_phases):
                session_publication_guard = session_mgr.capture_request_publication_guard(
                    session_id)

            if continuation is not None and v1_hold is not None:
                inputs['_continuation_request_hold'] = v1_hold
                inputs['_continuation_publication_guard'] = session_publication_guard
                inputs['_continuation_capture_observer'] = lambda handle: request.__setitem__(
                    '_v1_pending_capture', handle)

            kv_manager = None
            kv_session = None
            restore_task = None  # ✅ TIER 3: Start restore task early
            # Metadata the KV reconciliation produces for the code after
            # execution; never part of what the model is called with.
            reconciliation = {}
            exact_read = request.get('_kv_read')
            gpu_index = self.capabilities.gpu_indices[0] if (self.capabilities and self.capabilities.gpu_indices) else 0

            if phase_alias in prefill_phases.union(decode_phases) and session_id:
                if str(getattr(session_mgr.vmu, 'device', 'cuda:0')) == 'cpu':
                    gpu_index = -1
                kv_manager = get_kv_session_manager()
                if request.get('_kv_probe') and session_id not in getattr(kv_manager, '_sessions', {}):
                    # A refused probe must not create a session or claim its owner.
                    return self._v1_error(
                        'PROBE_REQUIRES_SESSION_KV',
                        'a probe continues stored session KV; this session has none')
                if parked is None:
                    kv_session = await kv_manager.get_or_create(
                        session_id, gpu_index, publication_guard=session_publication_guard)
                else:
                    kv_session = parked.session
                if v1_hold is not None:
                    with session_publication_guard():
                        step = request.get('_model_step_record')
                        if step is not None and kv_session.content_version != step.identity.base_version:
                            return self._v1_error('MODEL_STEP_VERSION_CONFLICT',
                                'KV version differs from the expected step version')
                        identity = (fingerprint, request.get('tenant_id', 'default'))
                        previous = getattr(kv_session, '_v1_model_owner', None)
                        if ((exact_read is not None and previous != identity)
                                or (previous is not None and previous != identity)):
                            return self._v1_error('KV_OWNER_MISMATCH',
                                'session KV belongs to another model or tenant')
                        if exact_read is not None and kv_session.content_version != exact_read['version']:
                            return self._v1_error('KV_READ_VERSION_CONFLICT',
                                'session KV does not match the requested version')
                        if not request.get('_kv_probe'):
                            kv_session._v1_model_owner = identity
                # Any continuation, not only a single-token decode. The KV
                # BIND below was deliberately generalized to prefill-phase
                # continuations -- "a tool result commonly contains several
                # tokens and is therefore classified as prefill, but it is
                # still a continuation" -- and the restore that has to precede
                # it was left on decode only. The asymmetry is unreachable
                # while a client always signals COMPUTE before resuming, because
                # that path restores explicitly; it bites the moment dormancy is
                # INFERRED rather than declared, which is precisely the arm that
                # exists to answer "Djinn is told when sessions go idle".
                # Symptom: the session is evicted by the idle detector, nothing
                # ever restores it, and the next multi-token turn is refused
                # with "no authoritative KV cache for a continuation" -- state
                # parked and then unreachable.
                if parked is None and phase_alias in decode_phases.union(prefill_phases):
                    if (kv_session.is_swapped and request.get('_kv_probe')
                            and not _server_parked(kv_session)):
                        # Review 2 (F1): restoring here would make a parked
                        # session resident (ticket consumed, guarantee held)
                        # behind the client's back - even for a probe refused
                        # later. A probe needs resident KV: COMPUTE first.
                        return self._v1_error(
                            'PROBE_REQUIRES_RESIDENT_KV',
                            'KV parked; a probe needs a successful COMPUTE first')
                    if kv_session.is_swapped:
                        logger.debug(
                            "Continuation (%s): session %s KV cache swapped out; "
                            "scheduling async restore", phase_alias or "unknown",
                            session_id[:12] if session_id else "unknown",
                        )
                        # ✅ TIER 3: Start restore immediately (async), will wait later
                        restore_task = asyncio.create_task(
                            kv_manager.restore_kv_from_host(
                                session_id, publication_guard=session_publication_guard)
                        )
                        logger.debug(f"Restore task scheduled (async) for {session_id[:12]}")

            # Get model from cache (this happens in parallel with restore)
            try:
                model_cache = get_model_cache_v23()
                model = model_cache.get_model(fingerprint)
            except BaseException:
                # The restore was scheduled above and is awaited below; a raise
                # in between used to abandon it -- never awaited, never
                # cancelled -- while the request unwound and released its arena
                # borrow, leaving an H2D copy in flight into reclaimable memory.
                if restore_task is not None and not restore_task.done():
                    restore_task.cancel()
                    # Suppress mode: the lookup's error is the disposition; a
                    # cancel landing on this join must not downgrade it.
                    await _await_uninterruptibly(
                        asyncio.gather(restore_task, return_exceptions=True),
                        reraise_deferred=False)
                raise
            
            # ✅ TIER 3: Wait for restore to complete (if scheduled)
            # SAFETY (added 2026-08-08, same incident as the HBM-safety-margin
            # check above): a failed restore (OOM -> host_swap_pool_v2 returns
            # None/0 bytes, caught gracefully there) used to be logged here at
            # [CRITICAL] level and then IGNORED -- execution fell through and
            # decode ran with a missing/incomplete KV cache. That malformed
            # input is what was actually corrupting the model's internal cache
            # state and triggering the "device-side assert triggered" crash
            # (observed inside transformers' cache_utils.py torch.cat, not the
            # forward pass itself) that the HBM-margin check above does not
            # cover, because pinned (which never restores) was fully protected
            # by that check alone while djinn (which restores constantly)
            # still crashed. "Fail loud" was a comment here, not enforced
            # control flow -- reject cleanly instead of proceeding into the
            # model with corrupted state.
            restore_failed = False
            if restore_task is not None:
                try:
                    bytes_restored = await restore_task
                    if bytes_restored == 0:
                        logger.error(
                            "[CRITICAL] Restore returned 0 bytes for %s - swap may have failed",
                            session_id[:12] if session_id else "unknown",
                        )
                        restore_failed = True
                except SessionLeaseInvalid:
                    raise
                except Exception as restore_exc:
                    from .gpu_reservation import GpuReservationRejected

                    if not isinstance(restore_exc, GpuReservationRejected):
                        logger.error(
                            "[CRITICAL] Decode phase: failed to restore KV cache for session %s: %s",
                            session_id[:12] if session_id else "unknown",
                            restore_exc,
                            exc_info=True,
                        )
                        restore_failed = True
                    else:
                        # Pressure-driven parking (design_pressure_park): park
                        # idle resident sessions of other tenants, then retry.
                        from .owned_phase import _capacity_refusal
                        refusal, restored = restore_exc, False
                        _forget_frames(refusal)
                        while (_capacity_refusal(refusal)
                               and await self._pressure_park(exclude_session=session_id, record=request,
                                                              **({'demand': refusal.park_demand}
                                                                 if hasattr(refusal, 'park_demand') else {}))):
                            try:
                                bytes_restored = await kv_manager.restore_kv_from_host(
                                    session_id, publication_guard=session_publication_guard)
                                restored = True
                                break
                            except GpuReservationRejected as again:
                                refusal = again
                                _forget_frames(refusal)
                        if not restored:
                            return refusal.response()
                        if bytes_restored == 0:
                            restore_failed = True
                finally:
                    # The awaited task keeps its exception, whose traceback
                    # holds this frame: drop the task (later code only asks
                    # whether a restore was attempted).
                    restore_task = _RESTORE_ATTEMPTED
                if restore_failed:
                    return {
                        'status': 'error',
                        'code': 'KV_RESTORE_FAILED',
                        'reason': 'kv_restore_failed',
                        'message': (
                            f"KV cache restore failed for session "
                            f"{session_id[:12] if session_id else 'unknown'} (likely GPU "
                            f"OOM during restore) -- rejecting rather than proceeding "
                            f"with a missing/corrupted cache, which can crash the "
                            f"whole server via a downstream CUDA device-side assert."
                        ),
                    }

            # Bind computation to the exact committed version before borrowing
            # its cache. Even a transfer fallback must not overwrite a newer
            # concurrent publication or a close/recreated KV incarnation.
            kv_publication_identity = None
            completed_kv_state = None
            kv_probe = bool(request.get('_kv_probe'))   # step 4c: never publishes
            if kv_probe and (kv_manager is None or kv_session is None):
                return self._v1_error(
                    'PROBE_REQUIRES_SESSION_KV',
                    'a probe continues stored session KV; this session has none')
            if kv_manager is not None and kv_session is not None:
                kv_publication_identity = await kv_manager.capture_publication_identity(
                    session_id, publication_guard=session_publication_guard)
                if kv_publication_identity.instance is not kv_session:
                    return self._v1_error(
                        'KV_PUBLICATION_REFUSED',
                        'KV incarnation changed before continuation binding')

            # Every subsequent model call in a named session is a continuation,
            # including a multi-token tool result classified as prefill. Attach
            # the authoritative KV based on session history, never token count.
            if phase_alias in prefill_phases.union(decode_phases) and kv_manager and kv_session:
                # BUGFIX (2026-08-08): the original version of this check
                # rejected ANY decode-phase call with no KV cache, but
                # "decode phase" is a client-side heuristic based purely on
                # sequence length (seq_len==1 -> "decode", see
                # djinn/frontend/core/lazy_tensor.py's PhaseDetector) -- it
                # has no idea whether this session ever had real context to
                # restore. A single-token call against a session that was
                # NEVER swapped (e.g. this harness's own preregistration
                # probe, `model(input_ids=one_token(0))` against a brand-new
                # session) legitimately has no cache and never will --
                # that's not a failure, there was nothing to restore. Only
                # reject when a restore was actually expected: the session
                # WAS swapped (kv_session.is_swapped) or this call actually
                # attempted one (restore_task is not None) and it came back
                # empty anyway. Getting this wrong turned a contained,
                # pre-existing defect into cascading near-total session
                # failure (DIRECTION_MEMO item 11) -- confirmed live: a
                # djinn N=80 trial got stuck with has_kv==1 for its entire
                # duration while every other session hit this rejection.
                # What the server did with this session's state, reported back
                # on every execution. Until now the only way a client could
                # learn this was the answer to an explicit COMPUTE signal --
                # which meant an arm that does NOT signal (inferred dormancy)
                # could never measure state survival at all, and the harness
                # correctly reported None rather than guess. The server always
                # knew; it simply never said.
                request['_kv_state_action'] = (
                    'parked_read' if parked is not None else 'restored' if restore_task is not None
                    else 'already_resident' if kv_session.kv_cache is not None
                    else 'no_kv_state')
                # A probe's inline patch values are hook sources, not model
                # conditioning: set them aside for the strict prompt check and
                # hand them back to the executor (which pops them before the
                # model call). Publishing steps never carry them (validator).
                probe_values = {}
                if kv_probe and isinstance(inputs, dict):
                    from .activation_hooks import VALUE_INPUT_PREFIX
                    probe_values = {key: inputs[key] for key in list(inputs)
                                    if isinstance(key, str) and key.startswith(VALUE_INPUT_PREFIX)}
                    inputs = {k: v for k, v in inputs.items() if k not in probe_values}
                inputs, state_error = _bind_session_kv(
                    inputs,
                    kv_session,
                    restore_attempted=restore_task is not None,
                    prompt_mode=request.get('_session_prompt', 'delta'),
                    strict_session=request_lifetime_v1_enabled(),
                    lend_append=not kv_probe and getattr(kv_session, 'public_opening', None) is None,
                    parked_prefix=None if parked is None else parked.pairs,
                )
                if inputs is not None and probe_values:
                    inputs = {**inputs, **probe_values}
                if inputs is not None:
                    # The reconciliation's own metadata must never reach the
                    # model: the forward path splats these straight into
                    # `gpu_model(**gpu_inputs)`, so an extra key is an
                    # unexpected keyword argument and a hard failure. Kept
                    # aside here, where the code that needs it still can.
                    reconciliation = {key: inputs.pop(key) for key in list(inputs)
                                      if key.startswith('_djinn_')}
                if state_error is None and kv_probe and kv_session.kv_cache is None and parked is None:
                    return self._v1_error(
                        'PROBE_REQUIRES_SESSION_KV',
                        'a probe continues stored session KV; this session has none')
                if state_error is not None:
                    logger.error(
                        "[CRITICAL] Session %s has no KV cache for continuation (swapped=%s)",
                        session_id[:12] if session_id else "unknown",
                        kv_session.is_swapped,
                    )
                    return state_error
                elif kv_session.kv_cache is None:
                    # Never swapped, no restore attempted -- a genuinely
                    # fresh single-token call (e.g. the registration probe
                    # above). Nothing to attach; let it proceed exactly as
                    # before this fix existed.
                    logger.debug(
                        "Decode phase: session %s has no KV cache but none was expected "
                        "(never swapped, no restore attempted) -- proceeding without context",
                        session_id[:12] if session_id else "unknown",
                    )
                else:
                    logger.debug(
                        "Decode phase: session %s KV cache type=%s",
                        session_id[:12] if session_id else "unknown",
                        type(kv_session.kv_cache).__name__,
                    )
            
            if model is None:
                return {
                    'status': 'error',
                    'message': f'Model {fingerprint} not found in cache. Register it first.'
                }
            
            # OSDI FIX: Pass generation parameters for causal LM fair comparison
            # This enables model.generate() instead of model.forward() when requested
            # Check for generation hints (use_generate, max_new_tokens, etc.)
            generation_params = {}
            if request.get('use_generate'):
                generation_params['use_generate'] = True
                # Extract generation parameters from request
                if 'max_new_tokens' in request:
                    generation_params['max_new_tokens'] = request['max_new_tokens']
                if 'pad_token_id' in request:
                    generation_params['pad_token_id'] = request['pad_token_id']
                # Pass any other generation-related params (top_k, temperature, etc.)
                # stop_on_eos/eos_token_id are opt-in: the forward loop reports
                # EOS unconditionally but only STOPS when asked, because stopping
                # changes token counts and every prior throughput number was
                # measured against a loop that always ran to max_new_tokens.
                for key in ['top_k', 'top_p', 'temperature', 'do_sample', 'num_beams',
                            'stop_on_eos', 'eos_token_id', 'generation_projection']:
                    if key in request:
                        generation_params[key] = request[key]
                
            if generation_params or request.get('_generation_params'):
                inputs = dict(inputs)  # Ensure we don't modify the original
                if generation_params:
                    inputs['_generation_params'] = generation_params
                elif request.get('_generation_params'):
                    inputs['_generation_params'] = request.get('_generation_params')
                # The per-token deadline/revocation check, installed on the dict
                # that the generation loop will actually read. Built here rather
                # than upstream, so upstream can only leave it on the request.
                revocation = request.get('_v1_revocation_check')
                if revocation is not None and isinstance(
                        inputs.get('_generation_params'), dict):
                    inputs['_generation_params']['_revocation_check'] = revocation

            # Ride the same channel as _generation_params: an instruction about
            # the forward pass, carried in the input dict and popped by the
            # executor before the model is called. Copy first -- the executor pops
            # this key, which would otherwise mutate the deserialized request.
            if request.get('_activation_directives'):
                inputs = dict(inputs)
                inputs['_activation_directives'] = request['_activation_directives']
                if v1_hold is not None:
                    # Captures and patch reads bind to this request's lease
                    # and epoch through the store's request scope (step 4b).
                    inputs['_activation_request_hold'] = v1_hold

            # Execute via HybridExecutor
            executor = get_hybrid_executor()
            layer_probe = False
            retained_probe = kv_probe and v1_hold is not None
            from .activation_hooks import ordinary_patch_read_enabled
            preserve_patch = (retained_probe and parked is None and type(executor) is HybridExecutor
                              and ordinary_patch_read_enabled(request))
            from . import split_kv
            from .hybrid_executor import OutputHeadPlan, last_position_head_enabled
            source_opening = getattr(kv_session, "public_opening", None)
            bound_cache = inputs.get("past_key_values")
            probe_source = None
            split_forward = None
            split_state = type(bound_cache) is split_kv.SplitKV
            if split_state or (getattr(source_opening, "split", False) and not kv_probe):
                from .public_prefix import execution_key
                plain_split = (v1_hold is not None and type(executor) is HybridExecutor
                               and split_kv.compatible(model)
                               and source_opening is not None
                               and execution_key(source_opening.key[0], model, kv_session.gpu_id) == source_opening.key
                               and not any(request.get(k) for k in (
                                   "_generation_params", "use_generate", "_continuation", "_stage",
                                   "_capture_attempt", "_generation_response", "_session_finalize"))
                               and (kv_probe or (request.get("_model_step_record") is not None
                                   and not request.get("_activation_directives")
                                   and request.get("_logits_reduction") == "last_token"
                                   and last_position_head_enabled(request)))
                               and not inputs.get("_generation_params")
                               and _input_token_count(inputs) > 0)
                if not plain_split:
                    return self._v1_error("SESSION_CACHE_UNSUPPORTED", "split KV requires the qualified Llama forward")
                split_source = bound_cache if split_state else split_kv.SplitKV(source_opening, ())
                split_forward = split_kv.SplitForward(split_source, _input_token_count(inputs), kv_probe)
                inputs["past_key_values"] = split_forward
                layer_probe = kv_probe
            elif parked is not None:
                if type(executor) is not HybridExecutor:
                    return self._v1_error('PARKED_PROBE_UNSUPPORTED', 'unqualified prefix or model')
                probe_source = parked.pairs
            elif (retained_probe and type(executor) is HybridExecutor and request.get('_exactness') != 'bitwise'
                    and os.environ.get('DJINN_PROBE_LAYER_KV', '0') == '1'):
                probe_source = bound_cache
            if request.get('_model_step_record') is not None and type(executor) is not HybridExecutor:
                return self._v1_error('MODEL_STEP_UNSUPPORTED',
                    'model-step replay requires the qualified native executor')

            def bind_probe_cache():
                from .probe_kv import HostProbeKV, prepare_probe_kv
                cache = prepare_probe_kv(model, probe_source, _input_token_count(inputs),
                                         device=executor.vmu.device, host_backed=parked is not None)
                inputs['past_key_values'] = cache
                return isinstance(cache, HostProbeKV) if parked is not None else cache is not probe_source

            class _ForwardRefusal(Exception):
                """Carry an admission refusal out of the guarded forward."""
                def __init__(self, response: Dict, before_launch: bool = False):
                    self.response = response
                    # True only when refused at admission, before any GPU work
                    # of this attempt (pressure parking may then retry it).
                    self.before_launch = before_launch

            launch_state = {'started': False}

            head_plan = OutputHeadPlan.for_request(model, inputs, request, compact=(
                type(executor) is HybridExecutor and v1_hold is not None
                and request.get('_logits_reduction') == 'last_token'
                and os.environ.get('DJINN_COMPACT_LAST_LOGITS', '1') == '1'))

            forward_guard_metrics = None

            async def _run_forward():
                nonlocal completed_kv_state, provisional_controller, provisional_step, opening, opening_hit, private_opening
                nonlocal layer_probe, forward_guard_metrics
                launch_state['started'] = False
                forward_guard_metrics = None
                cohort = await self._try_cpu_decode_cohort(request, model, model_cache, inputs)
                if cohort is not None:
                    return cohort
                # Serialize GPU forward and scoped model hooks with KV placement.
                # The executor reuses its compute stream; copy streams still need
                # ordering. This guard is a correctness boundary, not a claim that
                # concurrent GPU execution could never improve throughput.
                from .gpu_reservation import (
                    GpuReservationRejected,
                    get_gpu_reservation_controller,
                )
                from .gpu_serialization import gpu_execution_guard

                # The physical-memory decision and launch are one transaction
                # under the same guard as KV restore/eviction. There is no
                # polling or retry path: a refusal occurs before launch and is
                # returned as a typed, prospectively classifiable boundary.
                controller = get_gpu_reservation_controller()
                step_trace = None
                if os.environ.get("DJINN_STEP_ADMISSION_TRACE") == "1":
                    step_trace = dict(event="step_admission", session=session_id, phase=execution_phase,
                                      tokens=_input_token_count(inputs), queue_enter=time.monotonic())
                    request['_step_admission'] = step_trace
                wait_start = time.monotonic()
                guard_timing = ({} if retained_probe or step_trace is not None
                                or getattr(getattr(self, '_deployment_profile', None), 'placement_reads', False)
                                else None)
                queue_timeout = None
                if request.get('_deadline_ms') is not None:
                    queue_timeout = max(0.001, float(request['_deadline_ms']) / 1000.0)
                try:
                    guard_options = dict(phase=execution_phase or "unknown", timeout_seconds=queue_timeout,
                                         timing=guard_timing)
                    if (request.get('_deadline_ms') or 0) > 0 and os.environ.get('DJINN_PARKED_PROBE') == '1':
                        guard = gpu_execution_guard(deadline=request.get('_offer_deadline'), **guard_options)
                    else:
                        guard = gpu_execution_guard(**guard_options)
                    handoff_enabled = os.environ.get("DJINN_PREFILL_HANDOFF")
                    if handoff_enabled:
                        from .prefill_handoff import configured_path
                        handoff_enabled = configured_path()
                    if handoff_enabled and probe_source is not None:
                        # A speculative handoff needs scratch geometry for its fit check.
                        # A peer may still own hooks here. Requalify at actual dispatch.
                        layer_probe = bind_probe_cache()
                    reader_candidate = False
                    exact_handoff = (handoff_enabled and os.environ.get('DJINN_EXACT_READ_HANDOFF') == '1')
                    if (exact_handoff and parked is None and retained_probe and layer_probe
                            and request.get('_kv_read') is not None
                            and not request.get('_activation_directives')
                            and 0 < _input_token_count(inputs) <= 178
                            and 0 < (request.get('_deadline_ms') or 0) <= 179):
                        from . import prefill_handoff
                        from .gpu_serialization import guard_has_waiters, parked_reader_guard
                        from .probe_kv import ProbeKV
                        window = prefill_handoff.current()
                        probe_cache = inputs.get('past_key_values')
                        if (window is not None and window.model is model and type(probe_cache) is ProbeKV
                                and window.owner_deadline and not guard_has_waiters()):
                            resident_image = kv_session.kv_cache
                            identity = request['_kv_read']

                            def fits_exact(attempt):
                                with session_publication_guard():
                                    if (getattr(kv_manager, '_sessions', {}).get(session_id) is not kv_session
                                            or kv_session.kv_cache is not resident_image
                                            or kv_session.is_swapped
                                            or kv_session.content_version != identity['version']
                                            or getattr(kv_session, '_v1_model_owner', None) !=
                                               (fingerprint, request.get('tenant_id', 'default'))):
                                        return False
                                if guard_has_waiters() or not prefill_handoff.owner_can_yield(
                                        window, window.owner_deadline, attempt, .179):
                                    return False
                                controller = get_gpu_reservation_controller()
                                bounds = _plan_step_admission(controller, model, inputs, session_id, 'probe',
                                    fingerprint, gpu_index, last_token_only=head_plan.one_row_workspace,
                                    read_only_probe=True)
                                allowance = int(os.environ.get('DJINN_EXACT_HANDOFF_WORKSPACE_BYTES', '0'))
                                if allowance < 256 << 20:
                                    return False
                                required = max(bounds.reservation_kwargs['required_bytes'],
                                               allowance + probe_cache.scratch_bytes())
                                attempt.update(reader_tokens=_input_token_count(inputs),
                                               scratch_bytes=probe_cache.scratch_bytes(),
                                               workspace_allowance=allowance)
                                return prefill_handoff.physical_fit(
                                    gpu_index, required, controller.safety_margin_bytes, attempt)

                            reader_candidate = True
                            deadline = min(request['_offer_deadline'], v1_hold.deadline_monotonic)
                            guard = parked_reader_guard(window, session_id, deadline, fits_exact,
                                                        fallback_deadline=False, **guard_options)
                    if (handoff_enabled and parked is not None and layer_probe
                            and not request.get('_capture_attempt') and request.get('_logits_reduction') == 'last_token'
                            and 0 < _input_token_count(inputs) <= 16
                            and 0 < (request.get('_deadline_ms') or 0) <= 250):
                        from . import prefill_handoff
                        from .gpu_serialization import guard_has_waiters, parked_reader_guard
                        window = prefill_handoff.current()
                        if (window is not None and window.model is model
                                and prefill_handoff.one_layer_row(request.get('_activation_directives'))):
                            reader_candidate = True
                            def fits(attempt):
                                controller = get_gpu_reservation_controller()
                                bounds = _plan_step_admission(controller, model, inputs, session_id, 'probe',
                                    fingerprint, gpu_index, last_token_only=head_plan.one_row_workspace,
                                    read_only_probe=True)
                                required = max(bounds.reservation_kwargs['required_bytes'] + parked.donor_bytes,
                                    prefill_handoff.read_workspace(parked.pairs, parked.donor_bytes))
                                return (not guard_has_waiters() and prefill_handoff.physical_fit(
                                    gpu_index, required, controller.safety_margin_bytes, attempt))
                            guard = parked_reader_guard(window, session_id, request.get('_offer_deadline'),
                                                       fits, **guard_options)
                    # Plan a stateless step before waiting for the guard, so the
                    # guard is not held while planning. Reused under the guard only
                    # if no controller state it read changed (plan_version) and the
                    # request carries no KV; anything else is planned under the
                    # guard exactly as before.
                    early_plan = None
                    plan_version = getattr(controller, 'plan_version', None)
                    if (callable(plan_version) and inputs.get('past_key_values') is None
                            and parked is None and split_forward is None
                            and os.environ.get('DJINN_PLAN_BEFORE_GUARD', '1') == '1'):
                        try:
                            early_version = plan_version()
                            early_plan = (early_version, _plan_step_admission(
                                controller, model, inputs, session_id,
                                'probe' if kv_probe else execution_phase, fingerprint, gpu_index,
                                last_token_only=head_plan.one_row_workspace, read_only_probe=retained_probe))
                        except Exception:
                            early_plan = None   # plan under the guard, where errors are handled
                    if (preserve_patch and exact_read is not None and not handoff_enabled
                            and request.get('_exactness') != 'bitwise'
                            and getattr(getattr(self, '_deployment_profile', None), 'placement_reads', False)):
                        from .gpu_serialization import gpu_guard_idle
                        if not gpu_guard_idle():
                            from .parked_probe import resident_read_guard
                            guard = resident_read_guard(guard, request, kv_session)
                    async with guard:
                        borrowed = reader_candidate and prefill_handoff.is_reader()
                        if step_trace is not None:
                            step_trace["guard_acquired"] = time.monotonic()
                            if exact_handoff and request.get('_kv_read') is not None:
                                step_trace['handoff_granted'] = borrowed
                        request['_gpu_guard_queue_latency_ms'] = (
                            time.monotonic() - wait_start
                        ) * 1000.0
                        request['_queue_latency_ms'] = (
                            request.get('_scheduler_queue_latency_ms', 0.0)
                            + request['_gpu_guard_queue_latency_ms']
                        )
                        with session_publication_guard():
                            pass  # Refuse an owner invalidated while awaiting admission.
                        if probe_source is not None:
                            # The previous owner has now removed its temporary model hooks.
                            # Genuine external hooks still require stock cache semantics.
                            layer_probe = bind_probe_cache()
                            if not layer_probe and (parked is not None or borrowed):
                                code = 'PARKED_PROBE_UNSUPPORTED' if parked is not None else 'KV_READ_UNSUPPORTED'
                                raise _ForwardRefusal(self._v1_error(code, 'unqualified prefix or model'))
                        if parked is None and not preserve_patch and request.get('_activation_directives'):
                            # Parked states this step's patches name are restored here,
                            # admitted before launch (a refusal is retriable), not
                            # on demand inside the forward (named_restore).
                            from .named_restore import named_patch_states, restore_named_states
                            restored_named = await restore_named_states(session_id, named_patch_states(
                                request['_activation_directives'], session_id))
                            if restored_named is not None and step_trace is not None:
                                step_trace['named_restore_bytes'] = restored_named.get('moved_bytes', 0)
                        from .kv_append import kv_tokens as _kv_tokens
                        if (early_plan is not None and early_plan[0] == controller.plan_version()
                                and inputs.get('past_key_values') is None):
                            plan = early_plan[1]
                        else:
                            plan = _plan_step_admission(controller, model, inputs, session_id,
                                                        'probe' if kv_probe else execution_phase,
                                                        fingerprint, gpu_index,
                                                        last_token_only=head_plan.one_row_workspace,
                                                        read_only_probe=retained_probe)
                        public_key = hit = private_turn = None
                        split_opening = False
                        if (public_id is not None and head_plan.compact and last_position_head_enabled(request)
                                and kv_session is not None and kv_session.content_version == 0
                                and not kv_session.had_authoritative_kv and plan.step_kv is not None
                                and plan.step_context == 0 and plan.generation_steps == 1):
                            from .public_prefix import execution_key, protect_opening
                            public_key = execution_key(public_id, model, gpu_index)
                            if public_key is not None:
                                hit = self._public_prefix_index.residents.get(public_key)
                                if hit is not None and not hit.owners:
                                    hit = None
                                physical = os.environ.get("DJINN_KV_PHYSICAL_PLACEMENT") == "1"
                                if physical and hit is None:
                                    private_turn = plan.reservation_kwargs.get("next_turn")
                                split_opening = (physical and split_kv.enabled() and split_kv.compatible(model)
                                                 and (hit is None or getattr(hit, "split", False)))
                                if split_opening:
                                    kw = plan.reservation_kwargs
                                    turn = kw["next_turn"]
                                    suffix = split_kv.profile(model, plan.step_tokens, 0, plan.next_tokens)
                                    kw["next_turn"] = (turn[0] - turn[2] + suffix.transient,
                                                       suffix.persistent, suffix.transient, turn[3])
                                    if hit is not None:
                                        kw.update(required_bytes=0, persistent_bytes=0, durable_bytes=0)
                                elif not protect_opening(plan, hit, hit.size if hit else plan.step_kv.first,
                                                         physical=physical):
                                    public_key = hit = None
                        active_opening = getattr(kv_session, 'public_opening', None)
                        if (active_opening is not None and split_forward is None
                                and not kv_probe and plan.step_kv is not None):
                            # The old prefix may survive publication in another session.
                            kw = plan.reservation_kwargs
                            extra = active_opening.size
                            kw['persistent_bytes'] += extra
                            kw['required_bytes'] -= min(extra,plan.step_kv.transient)
                        # Never trust a client-supplied budget (review: an input key).
                        inputs.pop('_activation_capture_budget', None)
                        budget = plan.reservation_kwargs.get('durable_bytes', 0)
                        if budget:
                            # The step's admission covered this many capture bytes
                            # as durable growth; capture sites draw on it.
                            inputs['_activation_capture_budget'] = int(budget)
                        step_tokens, step_context = plan.step_tokens, plan.step_context
                        step_kv, next_tokens = plan.step_kv, plan.next_tokens
                        batch_size = plan.batch_size
                        if (step_tokens and step_kv is None and v1_hold is not None
                                and phase_alias in prefill_phases.union(decode_phases)
                                and torch.cuda.is_available()):
                            raise _ForwardRefusal(self._v1_error(
                                'RESOURCE_EXHAUSTED',
                                'KV allocation geometry is unknown for this stateful request'))
                        reservation_kwargs = plan.reservation_kwargs
                        if borrowed:
                            reservation_kwargs = dict(reservation_kwargs, borrowed_read=True)
                        if parked is not None:
                            reservation_kwargs = dict(reservation_kwargs)
                            reservation_kwargs['required_bytes'] += parked.donor_bytes
                            parked.metrics.update(guard_acquired=time.monotonic(),
                                transient_bytes=reservation_kwargs['required_bytes'],
                                kv_scratch_bytes=inputs['past_key_values'].scratch_bytes(),
                                donor_bytes=parked.donor_bytes)
                        if step_trace is not None:
                            reservation_kwargs = dict(reservation_kwargs, restore_trace=step_trace)
                        if public_key is not None and private_turn is not None:
                            from .kv_placement_policy import admit_cold_opening
                            reservation = admit_cold_opening(controller, reservation_kwargs, private_turn)
                        else:
                            reservation = controller.reservation(**reservation_kwargs)
                        with model_cache.placement_lease(fingerprint, expected_model=model) as model_placement, \
                                reservation as admission, \
                                (parked.completion(executor.vmu.device) if parked is not None else nullcontext()), \
                                (split_forward.retain_until_complete() if split_forward is not None else nullcontext()):
                            if admission is False:
                                public_key = None
                                private_opening = True
                            launch_state['started'] = True
                            if step_trace is not None:
                                step_trace["executor_enter"] = time.monotonic()
                            if request.get('_offer_deadline'):
                                request['_forward_started'] = time.monotonic()
                            if hit is not None:
                                opening = hit
                                opening.pending += 1
                                opening_hit = True
                                result, measured = hit.reply()
                            else:
                                result, measured = await executor.execute_with_lazy_outputs(
                                    model=model,
                                    inputs=inputs,
                                    session_id=session_id,
                                    return_lazy=False,
                                    execution_phase=execution_phase,
                                    **({'borrowed_read': True} if borrowed else {}),
                                    **({'preserve_patch_placement': True} if preserve_patch else {}),
                                    **({'opening_handoff': True}
                                       if handoff_enabled and type(executor) is HybridExecutor and v1_hold is not None
                                       and not kv_probe and phase_alias in prefill_phases and step_context == 0
                                       and step_tokens >= 1024 and kv_manager is not None
                                       and any(sid != session_id and (s.park_ticket is not None
                                               or (exact_handoff and s.kv_cache is not None and not s.is_swapped))
                                               for sid, s in list(kv_manager._sessions.items())) else {}),
                                    **({'opening_handoff_deadline': request.get('_offer_deadline')}
                                       if exact_handoff and request.get('_offer_deadline') else {}),
                                    **({'opening_timeline_path': os.environ['DJINN_PREFILL_TIMELINE']}
                                       if os.environ.get('DJINN_PREFILL_TIMELINE')
                                       and type(executor) is HybridExecutor and v1_hold is not None
                                       and phase_alias in prefill_phases and not kv_probe
                                       and step_context == 0 and step_tokens > 1 else {}),
                                    **({'graph_replay': True, 'graph_placement': model_placement}
                                       if os.environ.get('DJINN_GRAPH_REPLAY') == '1'
                                       and type(executor) is HybridExecutor and v1_hold is not None
                                       and phase_alias not in prefill_phases | decode_phases
                                       and kv_publication_identity is None and not kv_probe
                                       and not borrowed and not preserve_patch and continuation is None
                                       and public_key is None
                                       else {}),
                                    **({'output_head_plan': head_plan} if head_plan.compact else {}),
                                    **({'compact_choice_ids': request['_choice_ids']}
                                       if head_plan.compact and '_choice_ids' in request and public_id is None
                                       else {}),
                                )
                            if split_forward is not None:
                                if not getattr(measured, "success", False):
                                    raise StatePublicationConflict("split forward did not complete")
                                if split_forward.layer != len(split_forward.base):
                                    raise StatePublicationConflict("split forward visited an incomplete layer set")
                                result["past_key_values"] = None if kv_probe else split_forward.seal()
                                if step_trace is not None:
                                    step_trace.update(split_kv=True, split_scratch_bytes=step_kv.transient,
                                                      split_suffix_bytes=step_kv.persistent,
                                                      measured_peak_mb=measured.memory_peak_mb)
                        if step_trace is not None:
                            step_trace.update(executor_return=time.monotonic(),
                                              device_complete=getattr(measured, '_device_complete_at', None),
                                              launch_context=getattr(measured, '_launch_context', None))
                        compact_host_output = getattr(measured, '_compact_output_lease', None)
                        if compact_host_output is not None:
                            request['_compact_host_output'] = compact_host_output
                        measured_peak = (int(max(0.0, measured.memory_peak_mb) * 1024**2)
                                         if getattr(measured, '_allocator_telemetry_valid', False)
                                         else None)
                        observe_shape = getattr(controller, 'observe_workspace_shape', None)
                        # Probes learn under their own phase key ('probe'): their
                        # peak (captures, the prefix copy) neither raises nor
                        # inherits what publishing steps reserve.
                        learn_phase = 'probe' if kv_probe else execution_phase
                        if callable(observe_shape) and step_tokens:
                            # Admission reserves learned workspace plus this
                            # step's forecast KV allocation (persistent). Learn
                            # the peak minus that forecast, so a step of this
                            # shape reserves exactly the observed peak again.
                            # Whatever was live at the peak, the sum is covered;
                            # learning the whole peak would count KV twice.
                            # Subtract only the KV live after the first forward:
                            # a regrow in a later generation forward may not be
                            # live at the measured peak, and subtracting it could
                            # learn too little workspace for this shape.
                            observe_shape(learn_phase, step_tokens, step_context,
                                          _workspace_from_peak(
                                              measured_peak,
                                              None if step_kv is None else step_kv.first))
                        else:
                            if measured_peak is not None:
                                controller.observe_workspace(learn_phase, measured_peak)
                        # Only the audited native producer can issue this
                        # metadata-publication capability. Cohort/custom paths
                        # retain the joined transfer fallback for now.
                        if (type(executor) is HybridExecutor
                                and kv_publication_identity is not None
                                and measured.success and not kv_probe):
                            produced_kv = self._extract_past_key_values(result)
                            vmu_overlap = state_overlaps_vmu(produced_kv, executor.vmu)
                            if vmu_overlap is True:
                                raise StatePublicationConflict(
                                    'KV output aliases VMU-managed storage; '
                                    'same-device placement cannot transfer its ownership')
                            target = torch.device('cpu' if kv_session.gpu_id < 0
                                                  else f'cuda:{kv_session.gpu_id}')
                            if independently_owned_state(produced_kv, target, executor.vmu,
                                                         overlap=vmu_overlap):
                                if target.type == 'cpu':
                                    proof = StateCompletion.cpu()
                                else:
                                    proof = StateCompletion.from_event(
                                        measured._state_completion_event, target)
                                completed_kv_state = CompletedState.capture(
                                    kv_publication_identity, produced_kv,
                                    owner=result, completion=proof, vmu=executor.vmu)
                        if (public_key is not None and opening is None and completed_kv_state is not None
                                and set(result) == {'logits','past_key_values'}
                                and result['logits'].device.type == 'cpu' and result['logits'].ndim == 3
                                and tuple(result['logits'].shape[:2]) == (1,1)
                                and getattr(measured, '_compact_original_sequence_length', None) == step_tokens):
                            from .public_prefix import ResidentOpening
                            opening = ResidentOpening(public_key, result, measured._state_completion_event, step_tokens)
                            opening.split = split_opening
                            if opening.split:
                                for pair in split_kv.pairs(opening.cache):
                                    for tensor in pair:
                                        split_kv.dense_span(tensor)
                            opening.pending += 1
                        if split_opening and public_key is not None and opening is None:
                            raise StatePublicationConflict("split-priced opening produced no validated public base")
                        begin_step = getattr(controller, 'begin_session_step', None)
                        if (callable(begin_step) and session_id and kv_manager and not kv_probe
                                and phase_alias in prefill_phases.union(decode_phases)
                                and getattr(measured, 'success', True)):
                            produced_kv = self._extract_past_key_values(result)
                            if produced_kv is not None:
                                # The next turn's KV cost from the produced cache.
                                # The next forward receives a private wrapper with
                                # the append update (a legacy tuple included), so
                                # replay it as such.
                                if type(produced_kv) is split_kv.SplitKV:
                                    base = produced_kv.opening.length
                                    next_kv = split_kv.profile(
                                        model, base, produced_kv.get_seq_length() - base, next_tokens)
                                elif opening is not None and opening.split:
                                    next_kv = split_kv.profile(model, opening.length, 0, next_tokens)
                                else:
                                    next_kv = _next_turn_kv(produced_kv, next_tokens, model, batch_size,
                                                            plan.generation_steps)
                                if opening is not None and not opening.split:
                                    from .kv_append import growth_split, KVGrowth
                                    private = _request_private_session_kv(produced_kv, lend_append=False)
                                    stock = growth_split(private, next_tokens, model=model, batch_size=batch_size)
                                    if stock is None:
                                        raise StatePublicationConflict('private next-turn dimensions are unavailable')
                                    next_kv = KVGrowth(stock.peak, stock.persistent + opening.size, stock.first)
                                provisional_controller = controller
                                provisional_step = begin_step(
                                    session_id, execution_phase, step_tokens,
                                    _kv_tokens(produced_kv),
                                    0 if next_kv is None else next_kv.peak,
                                    next_tokens=next_tokens, step_context=step_context,
                                    next_growth_bytes=(None if next_kv is None
                                                       else max(0, next_kv.persistent)),
                                    device=gpu_index,
                                    generation_steps=plan.generation_steps)
                        return result, measured
                except GpuReservationRejected as rejection:
                    raise _ForwardRefusal(
                        rejection.response(),
                        before_launch=not launch_state['started']) from rejection
                finally:
                    if guard_timing and 'released' in guard_timing:
                        # The last forward attempt, on one monotonic clock.
                        # The legacy queue metric above includes pre-queue work.
                        queued = guard_timing['queued']
                        acquired = guard_timing['acquired']
                        forward_guard_metrics = {
                            'gpu_guard_prepare_ms': (queued - wait_start) * 1000,
                            'gpu_guard_wait_ms': (acquired - queued) * 1000,
                            'gpu_guard_scope_ms': (guard_timing['released'] - acquired) * 1000,
                        }
                    if step_trace is not None:
                        step_trace["guard_exit"] = time.monotonic()
                        restore_diagnostics.records.append(step_trace)

            # One guard is the admission queue for every GPU-bearing phase.
            # A separate prefill semaphore would be redundant and its private
            # ``_value`` was not a stable or authoritative safety signal.
            try:
                execution_result, execution_metrics = await _run_forward()
                if kv_probe:
                    # Review 2 (F1): the probe's (prefix + new) KV copy is never
                    # published; drop it now instead of at request exit, so it
                    # does not hold GPU memory the ledger no longer accounts for.
                    _drop_probe_kv(execution_result)
            except _ForwardRefusal as _rej:
                # Pressure-driven parking (design_pressure_park): the refusal
                # happened before any GPU work; park idle resident sessions of
                # other tenants (LRU, exact IO_WAIT transition) and retry.
                from .owned_phase import _capacity_refusal
                refusal, admitted = _rej, False

                def retriable(rejection):
                    # Only a capacity refusal at admission, before this attempt's
                    # GPU work (a refusal from inside the forward, e.g. a capture's
                    # own check, is final). Its frames hold nothing worth keeping;
                    # drop them (also for a final refusal, which is answered from
                    # this frame) so neither pins memory.
                    ok = rejection.before_launch and _capacity_refusal(rejection.__cause__)
                    _forget_frames(rejection)
                    return ok
                def relieve(rejection):
                    return self._pressure_park(exclude_session=session_id, record=request,
                                               **({'demand': rejection.__cause__.park_demand}
                                                  if hasattr(rejection.__cause__, 'park_demand') else {}))

                ok = retriable(refusal)
                while ok and await relieve(refusal):
                    try:
                        execution_result, execution_metrics = await _run_forward()
                        if kv_probe:
                            _drop_probe_kv(execution_result)
                        admitted = True
                        break
                    except _ForwardRefusal as again:
                        refusal = again
                        ok = retriable(refusal)
                from .memory_wait import request_deadline, retry_until_deadline
                wait_deadline = request_deadline(request) if ok and not admitted else None
                if wait_deadline is not None:
                    # Opt-in (DJINN_MEMORY_WAIT_MS): memory was short before launch and
                    # nothing more could be parked; wait, earliest deadline first, for
                    # a release instead of refusing at once (memory_wait).
                    async def attempt():
                        result = await _run_forward()
                        if kv_probe:
                            _drop_probe_kv(result[0])
                        return result

                    async def relieve_again(rejection):
                        await relieve(rejection)

                    try:
                        execution_result, execution_metrics = await retry_until_deadline(
                            attempt, wait_deadline, first_refusal=refusal,
                            refused=lambda exc: isinstance(exc, _ForwardRefusal) and retriable(exc),
                            relieve=relieve_again)
                        admitted = True
                    except _ForwardRefusal as final:
                        refusal = final
                if not admitted:
                    return refusal.response
            except StatePublicationConflict as exc:
                return self._v1_error('KV_PUBLICATION_REFUSED', str(exc))

            with session_publication_guard():
                pass  # Also covers outputs without an extracted KV cache.

            choice = None
            if '_choice_ids' in request:
                from djinn.core.choice_read import select_choice, select_choice_scores
                try:
                    if getattr(execution_metrics, '_choice_scores_gathered', False):
                        choice, _ = select_choice_scores(execution_result.get('choice_scores'),
                                                         request['_choice_ids'])
                    else:
                        logits = self._sanitize_result_payload(execution_result)
                        descriptor = self._describe_result_payload(execution_result, logits) or {}
                        vocab = getattr(getattr(model, 'config', None), 'vocab_size', None)
                        if (descriptor.get('payload_field') != 'logits'
                                or not torch.is_tensor(logits) or logits.ndim != 3
                                or (type(vocab) is int and logits.shape[-1] != vocab)):
                            raise ValueError('model output lacks vocabulary logits')
                        choice, _ = select_choice(logits, request['_choice_ids'])
                except ValueError as exc:
                    return self._v1_error('KV_CHOICE_INVALID', str(exc))

            publication_started = time.perf_counter()
            # Step 4c (I9): a probe's candidate KV is never installed; it is
            # dropped with the request, and the session keeps its cache,
            # history, version and retained charge.
            if kv_manager and phase_alias in prefill_phases.union(decode_phases) and not kv_probe:
                kv_cache = self._extract_past_key_values(execution_result)
                if kv_cache is not None:
                    try:
                        absorbed = self._absorbed_token_ids(
                            kv_session, inputs, execution_result, kv_cache,
                            reconciliation=reconciliation)
                        if v1_hold is not None:
                            from .multi_tenant.kv_session_manager import kv_seq_length
                            # Publication must establish a reusable cache and an
                            # exact history, not merely report successful logits.
                            # The returned wrapper is only a validation probe;
                            # the completion receipt remains bound to kv_cache.
                            covered = kv_seq_length(kv_cache)
                            if type(kv_cache) is split_kv.SplitKV:
                                if (completed_kv_state is None or split_forward is None
                                        or kv_cache.opening is not source_opening):
                                    raise StatePublicationConflict("split KV lacks its bound completion")
                                pairs = kv_cache.tail
                                layer_length = covered - kv_cache.opening.length
                            else:
                                _request_private_session_kv(kv_cache, lend_append=False)
                                pairs = (list(kv_cache) if type(kv_cache) is tuple else
                                         list(zip(kv_cache.key_cache, kv_cache.value_cache)))
                                layer_length = covered
                            config = getattr(model, 'config', None)
                            expected_layers = getattr(config, 'num_hidden_layers', None)
                            if expected_layers is None:
                                expected_layers = getattr(config, 'n_layer', None)
                            if (type(expected_layers) is not int or expected_layers <= 0
                                    or len(pairs) != expected_layers):
                                raise ValueError('semantic KV output has an unsupported or incomplete layer count')
                            attention_heads = getattr(config, 'num_attention_heads', None)
                            kv_heads = getattr(config, 'num_key_value_heads', attention_heads)
                            hidden_size = getattr(config, 'hidden_size', None)
                            head_dim = getattr(config, 'head_dim', None)
                            if head_dim is None and type(hidden_size) is int and type(attention_heads) is int and attention_heads > 0:
                                head_dim = hidden_size // attention_heads
                            if any(
                                key.ndim != 4 or key.shape[0] != 1 or value.shape != key.shape
                                or value.device != key.device or value.dtype != key.dtype
                                or key.shape[-2] != layer_length
                                or (type(kv_heads) is int and key.shape[1] != kv_heads)
                                or (type(head_dim) is int and key.shape[-1] != head_dim)
                                for key, value in pairs
                            ):
                                raise ValueError('semantic KV layers have inconsistent geometry')
                            if (type(kv_cache) is not tuple
                                    and getattr(kv_cache, '_seen_tokens', covered) != covered):
                                raise ValueError('semantic KV token counter does not match its length')
                            if (covered is None or covered <= 0 or absorbed is None
                                    or int(absorbed.numel()) != covered):
                                raise ValueError('semantic KV output has no verifiable nonempty history')
                        await kv_manager.update_kv(
                            session_id, kv_cache,
                            publication_guard=session_publication_guard,
                            expected_identity=kv_publication_identity,
                            completed_state=completed_kv_state,
                            absorbed_token_ids=absorbed,
                            history_trusted=bool(
                                reconciliation.get('_djinn_history_trusted')),
                            model_step=request.get('_model_step_record'),
                            **({'public_opening': opening} if opening is not None else
                               {'public_opening': kv_cache.opening} if type(kv_cache) is split_kv.SplitKV else {}),
                            **({'retention_policy': self.tenant_resource_policy,
                                'tenant_id': request.get('tenant_id', 'default')}
                               if v1_hold is not None else {}))
                        if opening is not None:
                            self._public_prefix_index.residents[opening.key] = opening
                        if provisional_step is not None:
                            provisional_controller.commit_session_step(provisional_step)
                            provisional_step = None
                        logger.debug(f"✅ KV cache stored for session {session_id[:12]}")
                    except SessionLeaseInvalid:
                        raise
                    except StatePublicationConflict as e:
                        return self._v1_error('KV_PUBLICATION_REFUSED', str(e))
                    except Exception as e:
                        if v1_hold is not None:
                            return self._v1_error('KV_PUBLICATION_REFUSED', str(e))
                        logger.warning(f"⚠️ Failed to store KV cache: {e}")
                else:
                    if v1_hold is not None:
                        return self._v1_error(
                            'KV_PUBLICATION_REFUSED',
                            'stateful semantic execution produced no KV cache')
                    logger.debug(f"⚠️ No KV cache found in execution result for session {session_id[:12]}")
            
            publication_ms = (time.perf_counter() - publication_started) * 1000
            # ✅ CRITICAL FIX: Register activity REGARDLESS of KV extraction success
            # Activity tracking (idle detection) is orthogonal to KV caching
            # Sessions must be registered even if KV extraction failed
            if (activity_tracker_temp and session_id_from_client and execution_phase
                    and not request.get('_kv_probe')):   # a probe is not tenant activity
                try:
                    # record_operation auto-registers first-seen sessions (inline,
                    # under its own lock), so an explicit register_session is redundant.
                    activity_tracker_temp.record_operation(
                        session_id_from_client, publication_guard=session_publication_guard)
                    logger.info(f"✅ Session {session_id_from_client[:12]} registered for idle tracking (phase={execution_phase})")
                except SessionLeaseInvalid:
                    raise
                except Exception as e:
                    logger.debug(f"Activity tracker registration error: {e}")
            
            executor_time = (time.time() - executor_start) * 1000.0
            # PHASE 1.5 FIX: Log slow executions for investigation
            if executor_time > 1000.0:
                logger.warning(
                    f"⚠️  Slow execution detected: executor_time={executor_time:.2f}ms, "
                    f"hybrid_executor_reported={execution_metrics.duration_ms:.2f}ms, "
                    f"fingerprint={fingerprint[:8]}"
                )
            else:
                logger.info(
                    f"✅ Execution complete: executor_time={executor_time:.2f}ms, "
                    f"hybrid_executor_reported={execution_metrics.duration_ms:.2f}ms"
                )
            
            generation_contract = self._build_generation_contract(
                execution_result, request.get('_generation_response'))
            result_payload = self._sanitize_result_payload(execution_result)
            result_descriptor = self._describe_result_payload(
                execution_result, result_payload
            )
            # Reduce AFTER describing, so the descriptor records the original
            # sequence length and the client can tell what it is no longer seeing.
            result_payload, result_descriptor = self._apply_logits_reduction(
                result_payload,
                result_descriptor,
                request.get('_logits_reduction'),
            )
            if request.get('_exactness') is not None:
                # Reached only through _exactness_refusal, on the ordinary
                # forward, where the head gate honoured the named tier.
                result_descriptor = dict(result_descriptor or {})
                result_descriptor['exactness_tier'] = request['_exactness']
            if exact_read is not None and choice is None:
                descriptor = result_descriptor or {}
                vocab = getattr(getattr(model, 'config', None), 'vocab_size', None)
                if (descriptor.get('payload_field') != 'logits'
                        or descriptor.get('payload_reduction') != 'last_token'
                        or not torch.is_tensor(result_payload) or result_payload.ndim != 3
                        or tuple(result_payload.shape[:2]) != (1, 1)
                        or result_payload.shape[2] < 1 or not result_payload.is_floating_point()
                        or (type(vocab) is int and result_payload.shape[2] != vocab)):
                    return self._v1_error('KV_READ_INVALID_OUTPUT',
                                          'exact read did not produce one vocabulary logits row')
            original_length = getattr(execution_metrics, '_compact_original_sequence_length', None)
            if original_length is not None and not getattr(execution_metrics, '_choice_scores_gathered', False):
                if (not result_descriptor or result_descriptor.get('payload_field') != 'logits'
                        or result_descriptor.get('payload_reduction') != 'last_token'):
                    raise RuntimeError('compact logits lost their response descriptor')
                result_descriptor['original_sequence_length'] = original_length
            if choice is not None:
                result_payload = torch.tensor([choice], dtype=torch.int64, device='cpu')
                result_descriptor = {'payload_field': 'token_id', 'payload_reduction': 'choice'}
                if request.get('_exactness') is not None:
                    result_descriptor['exactness_tier'] = request['_exactness']
            vmu_stats = get_vmu().get_stats()
            
            # INSTRUMENTATION: Extract queue latency from request metadata
            queue_latency_ms = request.get('_queue_latency_ms', 0.0)
            
            response_metrics = {
                'duration_ms': getattr(execution_metrics, 'duration_ms', 0.0),
                'executor_time_ms': executor_time,  # INSTRUMENTATION: Total executor time
                **({'public_prefix_hit': opening_hit} if opening is not None else {}),
                **({'public_prefix_private_fallback': True} if private_opening else {}),
                # Sum of disjoint scheduler and forward-GPU admission waits.
                # Excludes ingress, restore and response publication/transport.
                'queue_latency_ms': queue_latency_ms,
                # Sessions of other tenants this request parked to fit (design_pressure_park P5).
                'pressure_parked': list(request.get('_pressure_parked') or []),
                'scheduler_queue_latency_ms': request.get('_scheduler_queue_latency_ms', 0.0),
                'gpu_guard_queue_latency_ms': request.get('_gpu_guard_queue_latency_ms', 0.0),
                'memory_peak_mb': getattr(execution_metrics, 'memory_peak_mb', 0.0),
                'executor': 'hybrid_v23',
                'session_id': session_id,
                'vmu_persistent_mb': vmu_stats.get('persistent_allocated_mb', 0.0),
                'vmu_volatile_mb': vmu_stats.get('volatile_allocated_mb', 0.0),
                'vmu_total_mb': vmu_stats.get('vmu_total_allocated_mb', 0.0),
                'plan_summary': getattr(execution_metrics, 'plan_summary', None),
                'qos_class': request.get('_resolved_qos_class', self._default_qos_class.value),
                # restored / already_resident / no_kv_state, or None when this
                # execution was not a session continuation at all.
                'kv_state_action': request.get('_kv_state_action'),
            }
            if forward_guard_metrics is not None:
                response_metrics.update(forward_guard_metrics)
            timing_breakdown = getattr(execution_metrics, 'timing_breakdown', None)
            if kv_probe:
                response_metrics['probe_kv_mode'] = 'host_layer_scratch' if parked is not None else 'layer_scratch' if layer_probe else 'stock'
            if exact_read is not None:
                # Certify observations made under the exact live request hold,
                # never the identity echoed by the caller.
                with session_publication_guard():
                    reporter = getattr(self, '_resource_reporter', None)
                    live = getattr(kv_manager, '_sessions', {}).get(session_id)
                    if (v1_hold is None or live is not kv_session or reporter is None
                            or reporter.process_epoch != exact_read['worker_epoch']
                            or live.content_version != exact_read['version']
                            or getattr(live, '_v1_model_owner', None) !=
                               (fingerprint, request.get('tenant_id', 'default'))):
                        return self._v1_error('KV_READ_VERSION_CONFLICT',
                                              'session identity changed before read completion')
                    response_metrics['kv_read'] = dict(worker_epoch=reporter.process_epoch,
                                                       version=live.content_version)
            if exact_read is not None or choice is not None or os.environ.get('DJINN_REMOTE_PATH_TRACE') == '1':
                response_metrics['kv_publication_ms'] = publication_ms
            logits_d2h_bytes = getattr(execution_metrics, '_logits_d2h_bytes', None)
            if logits_d2h_bytes is not None:
                response_metrics['logits_d2h_bytes'] = logits_d2h_bytes
            elif opening_hit:
                response_metrics['logits_d2h_bytes'] = 0
            if request.get('_forward_started'):
                response_metrics['dispatch_times'] = dict(start=request['_forward_started'], terminal=time.monotonic(), deadline=request['_offer_deadline'])
            if '_step_admission' in request:
                response_metrics['step_admission'] = request['_step_admission']
            if timing_breakdown:
                response_metrics['timing_breakdown_ms'] = timing_breakdown
            if result_descriptor:
                response_metrics['output_descriptor'] = result_descriptor
            # Report captured activations so the client can build a handle for
            # state whose shape and dtype only the worker knew. The activation
            # values themselves stay here: only this descriptor travels.
            activation_captures = getattr(
                execution_metrics, 'activation_captures', None
            )
            if activation_captures:
                response_metrics['activation_captures'] = activation_captures
            activation_reads = getattr(execution_metrics, 'activation_reads', None)
            if activation_reads:
                response_metrics['activation_reads'] = activation_reads
            # D6a: values of captures the client marked "return" travel as extra
            # tensors keyed "activation:<state_id>" next to the model output
            # ("output"); only when asked, so other responses keep their shape.
            result_payload = self._attach_returned_activations(
                result_payload, getattr(execution_metrics, 'activation_values', None))
            omitted = getattr(execution_metrics, 'activation_values_omitted', None)
            if omitted:
                response_metrics['activation_values_omitted'] = omitted
            continuation_result = getattr(execution_metrics, 'continuation', None)
            if continuation_result is not None:
                response_metrics['continuation'] = continuation_result

            if request.get('_model_step_receipt') == 'version_only':
                result_payload = None
                response_metrics.pop('output_descriptor', None)
                response_metrics['model_step_receipt'] = 'version_only'

            response = {
                'status': 'success',
                'result': result_payload,
                'metrics': response_metrics
            }
            if generation_contract is not None:
                # Carried inside `metrics` because that is the only part of the
                # response the wire protocol serialises as free-form JSON
                # (serialize_execute_response takes result/metrics/status/message
                # and nothing else). Everything in the contract is ints, strings
                # and lists, so it survives json.dumps intact. Also exposed at
                # top level for in-process callers that never touch the wire.
                # `result` keeps whatever the sanitizer chose, so forward-only
                # and existing generation callers are unaffected.
                response_metrics['generation'] = generation_contract
                response['generation'] = generation_contract
            with session_publication_guard():
                return response

        except SessionLeaseInvalid as exc:
            # Identifier-only finalization could destroy a replacement lease.
            # Expiry cleanup already owns the stale lease; do not adopt/retry it.
            session_finalize = False
            return exc.response()

        except Exception as e:
            from .qos.decode_coordinator import CohortAborted
            if isinstance(e, CohortAborted):
                return {'status': 'error', 'code': e.code, 'message': str(e)}
            from djinn.backend.runtime.host_memory import HostMemoryRejected
            if isinstance(e, HostMemoryRejected):
                return self._v1_error('V1_OUTPUT_ADMISSION_REFUSED', str(e))
            from .activation_hooks import ActivationDirectiveError
            from .persistent_state_store import (ActivationHandleCapacityError, StateNotFound,
                                                 StateOwnershipViolation, StateVersionConflict)
            if isinstance(e, StateNotFound) and _is_missing_state(e):
                # A directive named state this worker does not hold (e.g. a capture
                # whose producing step failed). Typed like the parked-probe route;
                # in-flight frames are released exactly as on the generic path. Only
                # the store's "state <id> not found" lookup is typed: other
                # StateNotFound raises (publication races, an inactive session or
                # lease) keep the generic, logged path.
                logger.warning("Model execution refused: %s", e.args[0] if e.args else e)
                from .completion_safe_launch import release_completed_error_frames
                release_completed_error_frames(e)
                return self._v1_error('STATE_NOT_FOUND', str(e.args[0]) if e.args else str(e))
            if isinstance(e, ActivationHandleCapacityError):
                return self._v1_error('STATE_RECEIPT_CAPACITY', str(e))
            if isinstance(e, StateVersionConflict):
                from .completion_safe_launch import release_completed_error_frames
                result = {'status': 'error', 'code': 'STATE_VERSION_CONFLICT', 'message': str(e),
                          'metrics': {'state_id': e.state_id, 'expected_version': e.expected,
                                      'actual_version': e.actual}}
                release_completed_error_frames(e)
                return result
            if isinstance(e, StateOwnershipViolation) and any(
                    'expected_version' in item for group in (request.get('_activation_directives') or {}).values()
                    for item in group):
                return {'status': 'error', 'code': 'STATE_OWNERSHIP_VIOLATION', 'message': str(e)}
            if isinstance(e, ActivationDirectiveError):
                # Review 2 (F1): a directive the model cannot satisfy (unknown
                # module, shape/dtype mismatch, missing value) is a typed
                # refusal of this request; nothing it captured was published.
                return {'status': 'error', 'code': 'ACTIVATION_DIRECTIVE_INVALID', 'message': str(e)}
            logger.error(f"Model execution failed: {e}")
            import traceback
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            message = str(e)
            from .completion_safe_launch import release_completed_error_frames
            release_completed_error_frames(e)
            return {
                'status': 'error',
                'message': message
            }
        finally:
            if opening is not None:
                opening.pending -= 1
            if provisional_step is not None:
                provisional_controller.abort_session_step(provisional_step)
            if session_id:
                # A guarantee granted at admission (new session) for a step that
                # never committed must not stay in the ledger.
                try:
                    from .gpu_reservation import get_gpu_reservation_controller as _grc
                    _grc().drop_if_not_resident(session_id)
                except Exception:
                    pass
            if session_finalize and session_id and request.get('_v1_hold') is None:
                try:
                    # uninterruptible-exempt: the close path identifies "the
                    # finalizing request's own task" by asyncio.current_task() and
                    # excludes it from what it cancels and joins. The uninterruptible
                    # helper runs its argument in a NEW task, so wrapping this made
                    # the close cancel and join itself under a shield that absorbed
                    # the cancel -- an uncancellable hang on the normal self-finalize
                    # path. Its cancellation contract is owned by close_offloop_session.
                    await self._close_session_resources(session_id)
                    logger.debug(f"Session {session_id[:12]} finalized per client request")
                except Exception as cleanup_exc:
                    logger.warning(f"Failed to finalize session {session_id}: {cleanup_exc}")
    
    @staticmethod
    def _attach_returned_activations(payload, returned):
        """D6a: returned captures as "activation:<state_id>" tensors beside "output"."""
        if not returned:
            return payload
        merged = dict(payload) if isinstance(payload, dict) else {'output': payload}
        for state_id, value in returned.items():
            merged[f'activation:{state_id}'] = value
        return merged

    def _describe_result_payload(self, result, payload):
        """Describe what the sanitized payload represents.

        ``_sanitize_result_payload`` deliberately reduces the model output, often
        to a bare tensor, and never includes KV. That leaves the client unable to
        tell WHICH field of WHICH output class it received, so ordinary Hugging
        Face code like ``outputs.logits`` has nothing to reconstruct from. This
        descriptor travels in the response metrics and changes no payload bytes,
        so older clients are unaffected.

        Returns a JSON-safe dict, or None when there is nothing useful to say.
        """
        descriptor = {}

        result_type = type(result)
        module_name = getattr(result_type, '__module__', '') or ''
        logger.debug(
            "Describing result payload: result=%s.%s payload=%s",
            module_name,
            result_type.__name__,
            type(payload).__name__,
        )
        # Only name a class the client can be expected to reconstruct.
        if module_name.startswith('transformers.'):
            descriptor['output_class'] = result_type.__name__
            descriptor['output_module'] = module_name

        # HuggingFace ModelOutput subclasses OrderedDict, so mapping access
        # covers both plain dicts and real HF outputs.
        fields = None
        if isinstance(result, dict):
            fields = result
        elif hasattr(result, 'keys'):
            try:
                fields = {key: result[key] for key in result.keys()}
            except Exception:  # pragma: no cover - defensive
                fields = None

        if fields is not None:
            if torch.is_tensor(payload):
                for name, value in fields.items():
                    if value is payload:
                        descriptor['payload_field'] = name
                        break
            # Be explicit that KV was intentionally kept server-side, so a
            # client never reads a withheld field as a genuine absence.
            withheld = [
                name
                for name, value in fields.items()
                if value is not None
                and name in ('past_key_values', 'past_key_value', 'pkv')
            ]
            if withheld:
                descriptor['withheld_fields'] = sorted(withheld)
        elif torch.is_tensor(payload) and getattr(result, 'logits', None) is payload:
            descriptor['payload_field'] = 'logits'

        return descriptor or None

    def _apply_logits_reduction(self, payload, descriptor, reduction):
        """Apply an opt-in response reduction, and report what was applied.

        The warm request path is response-serialization-bound: full-sequence logits
        for a 512-token prompt are 51 MB, which is most of the measured latency,
        while a client that samples the next token needs one row. This slices; it
        does not recompute, so the retained values are bit-identical to the
        corresponding rows of the unreduced result.

        Applied only when the client asked and only when the payload really is a
        (batch, sequence, vocab) logits tensor -- identified from the descriptor
        rather than guessed, so a bare tensor of unknown meaning is never sliced.
        The descriptor always reports the outcome, including refusals, because a
        client that cannot distinguish "reduced" from "not reduced" cannot trust
        either the payload or a measurement taken from it.

        Returns:
            ``(payload, descriptor)``, both possibly unchanged.
        """
        if not reduction or reduction == 'full':
            return payload, descriptor

        descriptor = dict(descriptor or {})

        if reduction != 'last_token':
            logger.warning(
                "Ignoring unsupported logits_reduction %r; returning full logits",
                reduction,
            )
            descriptor['payload_reduction'] = 'full'
            descriptor['payload_reduction_refused'] = f'unsupported: {reduction}'
            return payload, descriptor

        if descriptor.get('payload_field') != 'logits' or not torch.is_tensor(payload):
            # e.g. a generation request whose payload is generated_ids. Say so
            # rather than reducing something whose meaning is not logits.
            descriptor['payload_reduction'] = 'full'
            descriptor['payload_reduction_refused'] = 'payload is not a logits tensor'
            return payload, descriptor

        if payload.dim() != 3:
            descriptor['payload_reduction'] = 'full'
            descriptor['payload_reduction_refused'] = (
                f'logits have {payload.dim()} dimensions, expected 3'
            )
            return payload, descriptor

        original_length = int(payload.shape[1])
        # Slice keeping the sequence dimension, so logits[:, -1, :] means the same
        # thing to the client whether or not the reduction was applied.
        reduced = payload[:, -1:, :].contiguous()
        descriptor['payload_reduction'] = 'last_token'
        descriptor['original_sequence_length'] = original_length
        logger.debug(
            "Reduced logits from %s to %s for transfer",
            tuple(payload.shape),
            tuple(reduced.shape),
        )
        return reduced, descriptor

    GENERATION_CONTRACT_VERSION = "generation/1"

    def _build_generation_contract(self, result, requested) -> Optional[Dict[str, Any]]:
        """Client-facing generation result, or None when not requested.

        Opt-in on purpose. `_sanitize_result_payload` prefers `logits` over
        `generated_ids`, so a generation request currently returns logits and
        the generated tokens never reach the client at all. Rather than change
        that preference for every existing caller, this adds a separate,
        explicitly requested structure.

        Carries the cache/pending boundary, because the caller cannot infer it:
        the decode loop leaves the LAST generated token out of the returned KV,
        so that token is client-owned and must head the next request's suffix.

        Never contains KV tensors. `generated_ids` and `pending_suffix` are
        plain int lists so the token IDs survive serialisation exactly -- history
        is never decoded to text and retokenised.
        """
        if not requested:
            return None
        if not isinstance(result, dict) or 'generated_ids' not in result:
            raise ValueError(
                "generation_response was requested but this execution produced no "
                "generated_ids; it is a forward-only result. Send use_generate "
                "with max_new_tokens, or drop generation_response."
            )
        # SINGLE SEQUENCE ONLY. This contract flattens token tensors to one list
        # while generated_token_count reports a sequence length; for batch > 1
        # those two disagree and eos_position becomes ambiguous (whose EOS?).
        # Reject rather than return something whose meaning depends on a shape
        # the caller cannot see. Batching is not redesigned here.
        gen_t = result.get('generated_ids')
        if torch.is_tensor(gen_t) and gen_t.dim() > 1 and gen_t.shape[0] != 1:
            raise ValueError(
                f"generation_response supports batch size 1 only; got batch "
                f"{gen_t.shape[0]}. generated_token_count and eos_position have "
                "no unambiguous meaning across a batch."
            )

        def ids(t):
            if t is None:
                return []
            if torch.is_tensor(t):
                return [int(x) for x in t.detach().reshape(-1).tolist()]
            return [int(x) for x in t]

        generated = ids(result.get('generated_ids'))
        pending = ids(result.get('pending_suffix'))
        contract = {
            'contract': self.GENERATION_CONTRACT_VERSION,
            'generated_ids': generated,
            'requested_new_tokens': result.get('requested_new_tokens'),
            'generated_token_count': result.get('generated_token_count', len(generated)),
            'stop_reason': result.get('stop_reason'),
            'eos_position': result.get('eos_position'),
            'eos_index_convention': result.get(
                'eos_index_convention', 'index into generated_ids, 0-based'),
            'stop_on_eos': result.get('stop_on_eos'),
            'eos_token_ids': result.get('eos_token_ids', []),
            # The caller must resend exactly this, ahead of any new tokens.
            'pending_suffix': pending,
            'cached_generated_tokens': result.get('cached_generated_tokens'),
        }
        if 'generation_projection' in result:
            # Adapter-owned host-only counts; no KV, logits or parameter handles.
            contract['projection'] = dict(result['generation_projection'])
        return contract

    def _sanitize_result_payload(self, result):
        """
        Convert execution result into a serialization-friendly structure.
        
        ⚠️ IMPORTANT: Never send KV cache to client - it stays on server for semantic scheduler
        
        Preference order:
            1. Direct tensor
            2. Dict containing tensors (e.g., {'logits': ...}) - EXCLUDING past_key_values
            3. Attributes on common output objects (e.g., HuggingFace)
            4. First tensor found in list/tuple structures
        """
        if torch.is_tensor(result):
            return result
        
        if isinstance(result, dict):
            # ✅ CRITICAL: Exclude past_key_values from client response
            # KV stays server-side for semantic scheduler to manage
            tensor_items = {
                k: v for k, v in result.items() 
                if torch.is_tensor(v) and k not in ('past_key_values', 'past_key_value', 'pkv')
            }
            # Prefer a bare tensor for the common single-output case so the
            # client receives a real torch.Tensor (with .shape), matching
            # execute_model's declared return type. A 1-key dict (e.g. just
            # 'logits' for a causal-LM) is unwrapped; genuine multi-tensor
            # dicts are preserved unchanged.
            if 'logits' in tensor_items:
                return tensor_items['logits']
            if 'generated_ids' in tensor_items:
                return tensor_items['generated_ids']
            if len(tensor_items) == 1:
                return next(iter(tensor_items.values()))
            if tensor_items:
                return tensor_items
            if 'logits' in result and torch.is_tensor(result['logits']):
                return result['logits']
            if 'generated_ids' in result and torch.is_tensor(result['generated_ids']):
                return result['generated_ids']
        
        logits = getattr(result, 'logits', None)
        if torch.is_tensor(logits):
            return logits
        
        if isinstance(result, (list, tuple)):
            for item in result:
                if torch.is_tensor(item):
                    return item
                if isinstance(item, dict):
                    tensor_items = {
                        k: v for k, v in item.items() 
                        if torch.is_tensor(v) and k not in ('past_key_values', 'past_key_value', 'pkv')
                    }
                    if tensor_items:
                        return tensor_items
        
        return result

    @staticmethod
    def _exactness_refusal(request: Dict) -> Optional[Dict]:
        """Refuse a tier the request names but this path cannot honour.

        The bitwise tier is honoured only on the ordinary forward, where the
        output head then runs on every position and a last-token reduction
        slices the result. Paths that project or batch differently (patch
        grids, continuations, generation, parked probes) are refused rather
        than silently run at a weaker tier.
        """
        if '_exactness' not in request:
            return None
        from .hybrid_executor import EXACTNESS_TIERS
        tier = request.get('_exactness')
        if tier not in EXACTNESS_TIERS:
            return DjinnServer._v1_error('EXACTNESS_UNSUPPORTED',
                                    f'unknown exactness tier {tier!r}', step_executed=False)
        if tier != 'bitwise':
            return None
        options = request.get('_stage_options') or {}
        blocking = [name for name, present in (
            ('patch_grid', '_patch_grid' in request),
            ('continuation', request.get('_continuation') is not None),
            ('generation', bool(request.get('use_generate') or request.get('_generation_params')
                                or (request.get('inputs') or {}).get('_generation_params'))),
            ('parked_probe', 'parked_probe' in options),
        ) if present]
        if blocking:
            return DjinnServer._v1_error('EXACTNESS_UNSUPPORTED',
                                    f"the bitwise tier is not supported with {', '.join(blocking)}",
                                    step_executed=False)
        return None

    @staticmethod
    def _v1_error(code: str, message: str, **fields) -> Dict:
        return {'status': 'error', 'code': code,
                'reason': code.lower(), 'message': message, **fields}

    def _model_step_ledger(self):
        # __new__-constructed test workers use the same bounded implementation.
        if not hasattr(self, '_model_steps'):
            from .model_step import ModelStepLedger
            self._model_steps = ModelStepLedger()
        return self._model_steps

    def _capture_attempt_ledger(self):
        if not hasattr(self, '_capture_attempts'):
            from .capture_attempt import CaptureAttemptLedger
            self._capture_attempts = CaptureAttemptLedger()
        return self._capture_attempts

    def _release_model_step_retired(self, retired):
        if retired is None:
            return
        key, response, segments, metadata_lease = retired
        # Keep response and segment owners alive until after the ledger lock has
        # been released; destructors must not run under metadata locks.
        if key is not None:
            asyncio.create_task(self._release_v1_output_charge(key))
        if metadata_lease is not None:
            metadata_lease.release()

    def _release_model_step_borrow(self, record):
        self._release_model_step_retired(
            self._model_step_ledger().release_borrow(record))

    def _retire_model_step(self, record):
        self._release_model_step_retired(self._model_step_ledger().retire(record))

    def _release_capture_attempt_borrow(self, record):
        self._release_model_step_retired(self._capture_attempt_ledger().release_borrow(record))

    def _retire_capture_attempt(self, record):
        self._release_model_step_retired(self._capture_attempt_ledger().retire(record))

    def _retire_capture_session(self, lease, epoch):
        record = self._capture_attempt_ledger().current_for(lease.session_id, epoch)
        if record is not None and record.terminal and getattr(record, '_capture_lease', None) is lease:
            if record.expiry is not None:
                record.expiry.cancel()
            self._retire_capture_attempt(record)

    def _schedule_model_step_expiry(self, record):
        async def expire():
            await asyncio.sleep(self.execution_result_retention_seconds)
            self._retire_model_step(record)
        coroutine = expire()
        try:
            record.expiry = asyncio.create_task(coroutine)
        except Exception:
            coroutine.close()
            # Keep the charged payload if the optional timer cannot start.
            logger.exception('Model-step retention timer unavailable')

    def _schedule_capture_attempt_expiry(self, record):
        async def expire():
            await asyncio.sleep(self.execution_result_retention_seconds)
            self._retire_capture_attempt(record)
        coroutine = expire()
        try:
            record.expiry = asyncio.create_task(coroutine)
        except Exception:
            coroutine.close()
            logger.exception('Capture-attempt retention timer unavailable')

    @staticmethod
    def _model_step_metrics(record):
        return {
            'worker_epoch': record.identity.worker_epoch,
            'sequence': record.identity.sequence,
            'base_version': record.identity.base_version,
            'version': record.state.version,
            'effect': 'committed' if record.committed else 'not_committed',
        }

    def _finish_model_step(self, request, record, result, *, send=True):
        return self._finish_replayable_attempt(request, record, result, kind='model_step', send=send)

    def _finish_capture_attempt(self, request, record, result, *, send=True):
        return self._finish_replayable_attempt(request, record, result, kind='capture_attempt', send=send)

    def _finish_replayable_attempt(self, request, record, result, *, kind, send=True):
        """Retain a bounded response without relabeling an already committed effect."""
        from djinn.core.model_execution_serializer import ModelExecutionSerializer
        if kind == 'model_step':
            ledger, prefix = self._model_step_ledger(), 'MODEL_STEP'
            schedule = self._schedule_model_step_expiry
        elif kind == 'capture_attempt':
            ledger, prefix = self._capture_attempt_ledger(), 'CAPTURE_ATTEMPT'
            schedule = self._schedule_capture_attempt_expiry
        else:  # pragma: no cover - internal caller bug
            raise ValueError('unknown replayable attempt type')
        if not isinstance(result, dict):
            message = 'model step did not produce a response' if kind == 'model_step' else 'capture did not produce a response'
            result = self._v1_error(prefix + '_RESULT_UNAVAILABLE', message)
        result = dict(result)
        if result.get('status', 'success') == 'success' and not record.committed:
            message = ('semantic step produced no committed KV transition' if kind == 'model_step'
                       else 'capture produced no committed transition')
            result = self._v1_error(prefix + '_NOT_COMMITTED', message)
        metrics = dict(result.get('metrics') or {})
        metrics[kind] = self._model_step_metrics(record)
        result['metrics'] = metrics

        def encode(value):
            metadata = dict(value.get('metrics') or {})
            if value.get('code'):
                metadata['error_code'] = value['code']
            if value.get('reason'):
                metadata['error_reason'] = value['reason']
            # The segmented serializer may allocate for non-contiguous values.
            # Until those copies are pre-admitted, only already-owned contiguous
            # response tensors are eligible for replay.
            tensors = []
            _walk_v1_tensors(value.get('result'), lambda tensor: tensors.append(tensor))
            if any(t.device.type != 'cpu' or not t.is_contiguous()
                   or t.is_conj() or t.is_neg() for t in tensors):
                raise ValueError('replay requires completed contiguous CPU outputs')
            return ModelExecutionSerializer.serialize_execute_response_segments(
                result=value.get('result'), metrics=metadata,
                status=value.get('status', 'success'), message=value.get('message'))

        try:
            segments = encode(result)
        except Exception as exc:
            result = self._v1_error(
                prefix + ('_OUTPUT_UNAVAILABLE' if record.committed else '_RESULT_UNAVAILABLE'),
                f'response could not be retained: {exc}')
            result['metrics'] = {kind: self._model_step_metrics(record)}
            try:
                segments = encode(result)
            except Exception:
                # Even a broken serializer cannot erase the state transition or
                # leave the close coordinator waiting for a terminal outcome.
                ledger.finish(record, None, None, None)
                return result
        from djinn.backend.runtime.host_memory import HostMemoryRejected, get_host_memory_budget
        # Tensor storage is already charged by the V1 output owner. Keep the
        # independently allocated immutable wire metadata charged as well.
        metadata_bytes = _model_step_metadata_footprint(result, segments)
        try:
            metadata_lease = get_host_memory_budget().reserve(
                kind, 'retained_wire_metadata', metadata_bytes)
        except HostMemoryRejected:
            # The effect marker is still sufficient to prevent replay. The
            # short error is sent by the ordinary transport, not retained.
            result = self._v1_error(prefix + '_OUTPUT_UNAVAILABLE',
                'response retention budget was exhausted')
            result['metrics'] = {kind: self._model_step_metrics(record)}
            ledger.finish(record, None, None, None)
            return result
        key = request.get('_v1_record_key')
        retained_key = (key if result.get('result') is not None
                        and key in getattr(self, '_v1_output_charges', {}) else None)
        ledger.finish(record, result, segments, retained_key, metadata_lease)
        schedule(record)
        if send and request.get('_v1_transport_owned'):
            if not ledger.borrow(record):
                raise RuntimeError('attempt response was retired before initial transport')
            request['_' + kind + '_send'] = record
            request['_' + kind + '_segments'] = segments
        return result

    def _validate_v1_request(self, request: Dict):
        """Normalize the selected profile before legacy epoch mutation."""
        supplied = request.get('session_id')
        internal = request.get('_session_id')
        if supplied is not None and internal is not None and supplied != internal:
            return None, None, self._v1_error(
                'SESSION_ID_CONFLICT', 'session_id and _session_id disagree')
        session_id = internal if internal is not None else supplied
        if not isinstance(session_id, str) or not session_id:
            return None, None, self._v1_error(
                'SESSION_ID_REQUIRED', 'V1 execution requires an explicit session_id')
        epoch = request.get('epoch')
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            return None, None, self._v1_error(
                'INVALID_EPOCH', 'V1 execution requires a non-negative integer epoch')
        phase = request.get('_execution_phase')
        phase = phase.strip().lower() if isinstance(phase, str) else ''
        if request.get('_session_prompt') is not None and phase not in {
                'prefill', 'decode', 'llm_prefill', 'llm_decode'}:
            return None, None, self._v1_error(
                'SESSION_PHASE_REQUIRED',
                'session_prompt requires a supported semantic KV execution phase')
        if '_kv_read' in request or '_choice_ids' in request:
            error = self._validate_choice_read(request, phase)
            if error is not None:
                return None, None, error
        if '_model_step_receipt' in request:
            step = request.get('_model_step')
            if (request['_model_step_receipt'] != 'version_only'
                    or not request.get('_binary_protocol') or self._route_profile().name != 'model-v1'
                    or not isinstance(step, dict) or step.get('base_version') != 0
                    or phase not in {'prefill', 'llm_prefill'} or request.get('_session_prompt') != 'delta'
                    or request.get('_logits_reduction') != 'last_token'
                    or set(request.get('inputs', {})) != {'input_ids'}
                    or any(request.get(key) for key in ('_choice_ids', '_kv_probe', '_async_mode',
                        '_session_finalize', '_stage', '_stage_options', '_continuation',
                        '_activation_directives', '_capture_attempt', '_patch_grid',
                        '_generation_params', 'use_generate'))):
                return None, None, self._v1_error('MODEL_STEP_RECEIPT_UNSUPPORTED',
                                                  'version-only receipt requires a clean committed opening')
        continuation = request.get('_continuation')
        if continuation is not None:
            from .continuation_contract import ContinuationError, validate_request
            try:
                continuation = validate_request(continuation)
            except ContinuationError as exc:
                return None, None, self._v1_error('REQUEST_LIFETIME_UNSUPPORTED', str(exc))
            if (continuation['op'] not in {'forward', 'capture', 'resume'}
                    or (request.get('_execution_phase') or '').lower() in
                    {'prefill', 'decode', 'llm_prefill', 'llm_decode'}
                    or request.get('_generation_params') or request.get('use_generate')
                    or request.get('inputs', {}).get('_generation_params')):
                return None, None, self._v1_error(
                    'REQUEST_LIFETIME_UNSUPPORTED',
                    'V1 continuation supports non-generation forward/capture/resume only')
            request['_continuation'] = continuation
        directives = request.get('_activation_directives')
        if '_patch_grid' in request:
            from .patch_grid import validate_call
            try:
                if not self._route_profile().patch_grid:
                    raise ValueError('worker has not enabled patch grids')
                validate_call(request)
            except ValueError as exc:
                return None, None, self._v1_error('PATCH_GRID_INVALID', str(exc))
        if directives is not None:
            error = self._v1_activation_directive_error(request, directives, session_id)
            if error is not None:
                return None, None, self._v1_error('REQUEST_LIFETIME_UNSUPPORTED', error)
        if request.get('_kv_probe'):
            error = self._v1_probe_error(request)
            if error is not None:
                return None, None, self._v1_error('REQUEST_LIFETIME_UNSUPPORTED', error)
        unsupported = (
            request.get('_stage') is not None
            or request.get('breakpoint_layer_index') is not None
        )
        if unsupported:
            return None, None, self._v1_error(
                'REQUEST_LIFETIME_UNSUPPORTED',
                'V1 supports forward/generation, semantic KV and bounded continuation')
        request['session_id'] = request['_session_id'] = session_id
        return session_id, epoch, None

    def _v1_activation_directive_error(self, request: Dict, directives, session_id):
        """Why V1 refuses these activation directives, or None (step 4b).

        Allowed only with the profile's opt-in, only for this request's own
        session, and not combined with generation, semantic KV phases or a
        continuation. Store operations then run under the request hold
        (request_scope), so captures bind to its lease and epoch.
        """
        if not self._route_profile().v1_activation_directives:
            return 'V1 supports forward/generation, semantic KV and bounded continuation'
        if not isinstance(directives, dict) or set(directives) - {'capture', 'patch'}:
            return 'activation directives must be a mapping of capture/patch lists'
        items = []
        for group in ('capture', 'patch'):
            listed = directives.get(group) or []
            if not isinstance(listed, list):
                return 'activation directives must supply lists for capture and patch'
            items.extend(listed)
        if not items:
            return 'activation directives are empty'
        if any(not isinstance(item, dict) or item.get('session_id') != session_id for item in items):
            return 'activation directives must name this request\'s own session'
        # Fail closed on fields the hooks would ignore (e.g. "where": "input"
        # used to capture the module's output silently).
        allowed = {'capture': {'module', 'state_id', 'session_id', 'name', 'positions', 'output_index', 'return', 'expected_version'},
                   'patch': {'module', 'state_id', 'session_id', 'value', 'positions', 'output_index', 'expected_version'}}
        for group, fields in allowed.items():
            for item in directives.get(group) or []:
                unknown = sorted(set(item) - fields)
                if unknown:
                    return f'unsupported {group} directive field(s): {", ".join(map(str, unknown))}'
                if item.get('positions') is not None:
                    from djinn.core.activation_positions import normalize_activation_positions
                    try:
                        normalize_activation_positions(item['positions'])
                    except ValueError as exc:
                        return f'invalid {group} positions: {exc}'
                if 'expected_version' in item:
                    from djinn.wire.transport.protocol import LEASE_RENEW_STATE_ID
                    expected = item['expected_version']
                    if type(expected) is not int or expected < (-1 if group == 'capture' else 0):
                        return 'invalid expected activation version'
                    if (not isinstance(item.get('state_id'), str) or not item['state_id']
                            or item['state_id'] == LEASE_RENEW_STATE_ID or item.get('value') is not None):
                        return 'expected_version requires a stored activation'
        captures = directives.get('capture') or []
        if len(captures) > 1 and any('expected_version' in c for c in captures):
            if (any(c.get('expected_version') != -1 for c in captures)
                    or len({c['state_id'] for c in captures}) != len(captures)):
                return 'a conditional capture bank must create distinct absent names'
        for item in directives.get('patch') or []:
            if (item.get('state_id') is None) == (item.get('value') is None):
                return 'a patch directive names exactly one of state_id or an inline value'
            if item.get('value') is not None and not isinstance(item['value'], str):
                return 'an inline patch value is named by a string'
        for item in directives.get('capture') or []:
            if not isinstance(item.get('return', False), bool):
                return 'capture "return" must be a boolean'
        phase = (request.get('_execution_phase') or '').strip().lower()
        # A hooked forward must never become session state: semantic phases
        # are allowed only on a probe (step 4c), which leaves the prefix KV untouched.
        semantic = {'decode', 'llm_decode'} if request.get('_kv_probe') else {
            'prefill', 'decode', 'llm_prefill', 'llm_decode'}
        if (request.get('_continuation') is not None or request.get('_generation_params')
                or request.get('use_generate') or request.get('inputs', {}).get('_generation_params')
                or phase in semantic):
            return 'V1 activation directives support plain forwards and probes only'
        return None

    async def _pressure_park(self, *, exclude_session, record=None, demand=None):
        """Park one idle resident session of another tenant to relieve memory pressure.

        design_pressure_park_20261201: least recently used first; only an
        ACTIVE, protected, quiescent V1 session with resident KV is eligible;
        the park is the owned IO_WAIT transition itself (exact, lease-bound).
        Returns the parked session id, or None when nothing eligible remains or
        this request already parked DJINN_PRESSURE_PARK_MAX sessions.
        """
        if os.environ.get('DJINN_PRESSURE_PARK', '1') != '1':
            return None
        limit = int(os.environ.get('DJINN_PRESSURE_PARK_MAX', '4'))
        parked = record.setdefault('_pressure_parked', []) if isinstance(record, dict) else []
        if len(parked) >= limit:
            return None
        from .multi_tenant.kv_session_manager import get_kv_session_manager
        from .owned_phase import handle_owned_phase
        kv, manager = get_kv_session_manager(), get_session_manager()   # module-level binding
        sessions = getattr(kv, '_sessions', {}) or {}
        def resident(sid, sess):
            # Resident and not being parked. A background park keeps kv_cache set
            # until it commits and holds the session's operation gate until then;
            # its outcome record (background_park) is written only when it finishes
            # and outlives a later restore, so it never means "in flight" (G2).
            return (getattr(sess, 'kv_cache', None) is not None and not getattr(sess, 'is_swapped', False)
                    and not kv.session_operation_busy(sid) and not _client_ticket_outstanding(sess))
        # Least recently ACTIVE first: KV last_access is set when a request starts,
        # so a session whose long request just ended looked idle (busywait_20261201).
        min_idle = float(os.environ.get('DJINN_IDLE_PARK_MIN_IDLE_MS', '100')) / 1000.0
        clock_offset = time.monotonic() - time.time()

        candidates = sorted(
            (_last_session_activity(sess, clock_offset), sid) for sid, sess in list(sessions.items())
            if sid != exclude_session and sid not in parked and resident(sid, sess))
        stats = self.__dict__.setdefault('_pressure_park_stats',
                                         {'parks': 0, 'bytes': 0, 'failed': 0, 'unrelieved': 0})
        skipped = stats.setdefault('skipped', {})

        def skip(reason):
            skipped[reason] = skipped.get(reason, 0) + 1
        # Why other resident sessions were not victims (observability only).
        # Counted per victim search, not per distinct session: a session that
        # stays busy is counted again by every search, and sessions after the
        # chosen victim in LRU order are not inspected.
        idle_parking = getattr(self, '_idle_parking', None) or {}
        for sid, sess in list(sessions.items()):
            if (sid != exclude_session and sid not in parked and getattr(sess, 'kv_cache', None) is not None
                    and not getattr(sess, 'is_swapped', False) and kv.session_operation_busy(sid)):
                # An idle park's copy in flight is never a victim (G2 review: a
                # second park here would relabel it 'client'); nor is any other
                # session whose KV operation runs or waits.
                skip('idle_parking' if sid in idle_parking else 'operation_in_progress')
            elif (sid != exclude_session and sid not in parked and getattr(sess, 'kv_cache', None) is not None
                    and not getattr(sess, 'is_swapped', False) and _client_ticket_outstanding(sess)):
                skip('client_ticket_outstanding')
        waiters = getattr(self, '_server_park_waiters', None) or {}

        def ordered():
            # Recency is a preference, not a filter: sessions active within min_idle
            # (judged now, per candidate) are tried only after every longer-idle one,
            # so pressure is still relieved.
            recent = []
            for _last, sid in candidates:
                sess = sessions.get(sid)
                if sess is not None and time.monotonic() - _last_session_activity(sess, clock_offset) < min_idle:
                    skip('recently_active')
                    recent.append(sid)
                    continue
                yield sid
            yield from recent
        if demand is not None:
            from .kv_placement_policy import rank_victims
            ranked = rank_victims(candidates, sessions, demand, time.monotonic() - min_idle)
            victim_order = (sid for _, sid in ranked)
        else:
            victim_order = ordered()
        for sid in victim_order:
            if sessions.get(sid) is None or not resident(sid, sessions[sid]):
                continue          # the candidate list is a snapshot; re-check before acting
            if sid in waiters:
                skip('request_waiting')         # its client's request is waiting for a park
                continue
            reason, epoch = _lease_park_check(manager, sid)
            if reason is not None:
                skip(reason)
                continue
            # The KV commit records its own origin. A subsequent capture refusal
            # cannot annul that ticket or turn it into an unsolicited client park.
            result = await handle_owned_phase(self, {'session_id': sid, 'epoch': epoch, 'phase': 'IO_WAIT'},
                                              origin='pressure')
            reply = result if isinstance(result, dict) else {}
            progress = reply if reply.get('status') == 'ok' else reply.get('progress') or {}
            if reply.get('code') == 'PHASE_TRANSITION_PARTIAL':
                stats['partial'] = stats.get('partial', 0) + 1
            captures = progress.get('persistent_state') or {}
            stats['capture_bytes'] = stats.get('capture_bytes', 0) + int(captures.get('moved_bytes') or 0)
            placement = progress.get('kv_placement') or {}
            moved = int(placement.get('moved_bytes') or 0)
            session = sessions.get(sid)
            ticket = getattr(session, 'park_ticket', None)
            if (placement.get('outcome') != 'moved' or moved <= 0 or ticket is None
                    or not session.is_swapped or session.park_origin != 'pressure'
                    or ticket.lease_epoch != epoch or placement.get('ticket') != ticket.as_dict()):
                # No current committed KV move by this call: preserve client or
                # successor ownership and never spend its nominal bytes.
                stats['failed'] += 1
                continue
            stats['parks'] += 1
            stats['bytes'] += moved
            released = int(placement.get('freed_device_bytes', moved))
            stats['released_kv_bytes'] = stats.get('released_kv_bytes', 0) + released
            parked.append(sid)
            logger.info("Pressure park: %s (for %s)", sid[:12], str(exclude_session)[:12])
            return sid
        stats['unrelieved'] += 1          # a refusal nothing more could be parked for
        return None

    async def _wait_out_server_parks(self, session_id, deadline):
        """Wait (holding nothing) while this session is held only by server parks.

        A server-initiated park (pressure or idle) holds the session briefly, or
        while it waits for the GPU lock; a client whose request arrives then did
        nothing wrong. Runs BEFORE de-duplication and admission, so both see the
        state after the park. Bounded by the request's deadline and by
        DJINN_SERVER_PARK_WAIT_MS; stops at shutdown. Any other holder (another
        request of the session, a client phase) is left to admission, which
        refuses BUSY at once as before. While waiting, and until the caller
        calls the returned function after admission, the session is marked so
        neither parker picks it (busywait_20261201).
        """
        from .owned_phase import server_park_holds
        manager = get_session_manager()
        bound = float(os.environ.get('DJINN_SERVER_PARK_WAIT_MS', '5000')) / 1000.0
        give_up = min(deadline, time.monotonic() + bound)
        waiters = self.__dict__.setdefault('_server_park_waiters', {})
        stats = self.__dict__.setdefault('_server_park_waits', {'waits': 0, 'seconds': 0.0})
        started, waited = time.monotonic(), False

        def done():
            if waited:
                waiters[session_id] = waiters.get(session_id, 1) - 1
                if waiters[session_id] <= 0:
                    waiters.pop(session_id, None)
        try:
            while not getattr(self, '_v1_stopping', False) and time.monotonic() < give_up:
                parks = server_park_holds(self)
                with manager.lock:
                    lease = manager.sessions.get(session_id)
                    live = [hold for hold in (lease.request_holds.values() if lease is not None else ())
                            if not hold.released]
                    server_only = bool(live) and all(hold in parks for hold in live)
                if not server_only:
                    break
                if not waited:
                    waited = True
                    stats['waits'] += 1
                    waiters[session_id] = waiters.get(session_id, 0) + 1
                await asyncio.sleep(min(0.005, max(0.0, give_up - time.monotonic())))
        except BaseException:
            done()
            raise
        finally:
            if waited:
                stats['seconds'] += time.monotonic() - started
        return done

    def _note_session_activity(self, request) -> None:
        """Record model request activity on the KV incarnation its hold owns."""
        hold = request.get('_v1_hold')
        owner = hold.lease if hold is not None else None
        sid = owner.session_id if owner is not None else request.get('_session_id') or request.get('session_id')
        session = _existing_activity_session(sid)
        if (session is not None and session._publication_lease is owner
                and (hold is None or owner.epoch == hold.epoch)):
            session.last_activity_monotonic = time.monotonic()

    def _cancel_idle_park_wakeup(self) -> None:
        wakeup = self.__dict__.pop('_idle_park_wakeup', None)
        if wakeup is not None:
            wakeup.cancel()

    def _discharge_v1_obligation(self, hold) -> None:
        # The QoS finalizer still has this request's hold and terminal obligation.
        # Re-evaluate idle eligibility once the outcome is published and both
        # protections can actually be gone.
        hold.manager.discharge_terminal_obligation(hold)
        self._kick_idle_park()

    def _kick_idle_park(self) -> None:
        """Schedule one idle-park pass (single flight; never awaited by a request).

        design G2 (gap_20261201/PLAN.md): keep the free memory the next
        admission needs by parking idle sessions between requests, so that
        pressure parking inside a request becomes the exception.
        """
        try:
            self._cancel_idle_park_wakeup()  # the pass rechecks current demand and recency
            if os.environ.get('DJINN_IDLE_PARK', '1') != '1' or getattr(self, '_v1_stopping', False):
                return
            self._idle_park_dirty = True
            task = getattr(self, '_idle_park_task', None)
            if task is None or task.done():
                self._idle_park_task = asyncio.get_running_loop().create_task(self._idle_park_pass())
        except Exception:                 # observability-grade: a kick never fails a request
            logger.debug("idle park kick failed", exc_info=True)

    def _idle_park_driver_free(self) -> Optional[int]:
        """Driver-free device bytes (what admission counts without flushing)."""
        try:
            return int(torch.cuda.mem_get_info()[0])
        except Exception:
            return None

    async def _idle_park_flush(self, demand, stats, force=False) -> Optional[int]:
        """Flush the allocator cache under the GPU lock when driver-free memory is
        below the admission demand (admission counts driver-free bytes only and
        would flush inside the next request).

        Off the request path only: skipped while anyone holds or waits for the
        GPU lock, and empty_cache runs on a worker thread so the event loop keeps
        serving. Returns driver-free bytes after a flush that ran, else None. A
        flush that frees < 64 MiB backs further flushes off for 2 s (``force``,
        the pass's follow-up flush after parking a shortfall, ignores it).
        """
        try:
            before = self._idle_park_driver_free()
            if before is None or before >= demand:
                return None
            if not force and time.monotonic() < getattr(self, '_idle_flush_backoff_until', 0.0):
                stats['flush_backoff'] = stats.get('flush_backoff', 0) + 1
                return None
            from .gpu_serialization import gpu_execution_guard, gpu_guard_idle
            if not gpu_guard_idle():
                stats['flush_busy'] = stats.get('flush_busy', 0) + 1
                return None
            device = torch.cuda.current_device()

            def flush():
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
            started = time.monotonic()
            if restore_diagnostics.mode == "on" and restore_diagnostics.supported_worker():
                # The normal idle parker can flush too. Share the speculative
                # cooldown, foreground priority and thread-join discipline.
                from .gpu_serialization import try_maintenance_guard
                if started < restore_diagnostics.next_allowed or restore_diagnostics.busy():
                    return None
                async with try_maintenance_guard() as acquired:
                    if not acquired:
                        return None
                    sample = dict(event="idle_flush", device=device, driver_free_bytes=before)
                    try:
                        await restore_diagnostics.flush_under_guard(device, sample)
                    finally:
                        restore_diagnostics.records.append(sample)
            else:
                async with gpu_execution_guard(phase='idle_flush'):
                    await asyncio.to_thread(flush)
            after = self._idle_park_driver_free()
            stats['flushes'] = stats.get('flushes', 0) + 1
            stats['flush_s'] = stats.get('flush_s', 0.0) + time.monotonic() - started
            if after is None or after - before < (64 << 20):
                self._idle_flush_backoff_until = time.monotonic() + 2.0
            return after
        except Exception:
            stats['flush_errors'] = stats.get('flush_errors', 0) + 1
            logger.debug("idle flush failed", exc_info=True)
            return None

    def _idle_park_free_bytes(self) -> Optional[int]:
        """Driver-free plus allocator-cached bytes (what admission can reach by flushing)."""
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return None
        try:
            free = int(torch.cuda.mem_get_info()[0])
            cached = int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated())
            return free + max(0, cached)
        except Exception:
            return None

    async def _idle_park_pass(self) -> None:
        """Park least recently used idle sessions until free memory covers the
        largest recent admission demand plus one spare session's KV.

        Victims pass the same lease check as pressure parking, have no KV
        operation running or waiting, no outstanding client ticket, and have been
        idle for at least DJINN_IDLE_PARK_MIN_IDLE_MS. The park is the owned
        IO_WAIT transition in background mode with origin 'idle', which moves
        only the KV (persistent entries stay resident): the victim's hold ends
        once its ticket is minted, and a later request on it waits for the commit
        instead of being refused. The pass waits for each commit; once the target
        is met it flushes the allocator cache off the request path if admission
        would otherwise have to (DESIGN_idle_park_v2).
        """
        from .gpu_reservation import get_gpu_reservation_controller
        from .multi_tenant.kv_session_manager import get_kv_session_manager
        from .owned_phase import handle_owned_phase
        stats = self.__dict__.setdefault('_idle_park_stats', {
            'passes': 0, 'scheduled': 0, 'parks': 0, 'bytes': 0, 'failed': 0,
            'unconfirmed': 0, 'no_victim': 0, 'errors': 0})
        from .kv_placement_policy import recoverable_bytes, resident_backing_groups
        from .gpu_serialization import gpu_guard_idle
        from .split_kv_state import SplitKV
        physical = os.environ.get('DJINN_KV_PHYSICAL_PLACEMENT') == '1'
        retain_shared = os.environ.get('DJINN_KV_RETAIN_SHARED_IDLE') == '1'
        pending = self.__dict__.setdefault('_idle_parking', {})   # sid -> (park_id, bytes, started)
        min_idle = float(os.environ.get('DJINN_IDLE_PARK_MIN_IDLE_MS', '100')) / 1000.0
        backoff = self.__dict__.setdefault('_idle_park_backoff', {})     # sid -> retry-after time
        manager = get_session_manager()
        from .completion_safe_launch import GpuCompletionUnknown, assert_gpu_completion_known
        # Coalesce kicks: the pass reads driver free memory (about 0.5 ms of
        # loop time), and a kick lands before the response is encoded and
        # written. Victims must be idle for DJINN_IDLE_PARK_MIN_IDLE_MS (100 ms),
        # so starting a few ms later changes no parking decision; it moves the
        # pass off the reply path, and kicks arriving meanwhile join this pass.
        coalesce = float(os.environ.get('DJINN_IDLE_PARK_COALESCE_MS', '20')) / 1000.0
        if coalesce > 0:
            await asyncio.sleep(coalesce)
        try:
            while getattr(self, '_idle_park_dirty', False) and not getattr(self, '_v1_stopping', False):
                self._cancel_idle_park_wakeup()
                self._idle_park_dirty = False
                stats['passes'] += 1
                kv = get_kv_session_manager()
                sessions = getattr(kv, '_sessions', {}) or {}
                now = time.monotonic()
                for sid, until in list(backoff.items()):
                    if until <= now or sid not in sessions:
                        backoff.pop(sid, None)
                tried = set()
                driver_only, flushed, shortfall, parked_since = False, False, 0, 0
                while not getattr(self, '_v1_stopping', False):
                    now = time.monotonic()
                    clock_offset = now - time.time()
                    try:
                        # A faulted worker parks synchronously (KV_PARK_INDETERMINATE):
                        # never from here.
                        assert_gpu_completion_known()
                    except GpuCompletionUnknown:
                        break
                    free = self._idle_park_free_bytes()
                    demand = get_gpu_reservation_controller().recent_demand()
                    if free is None or demand <= 0:
                        break
                    resident = {sid: sess for sid, sess in list(sessions.items())
                                if sess.kv_cache is not None and not sess.is_swapped}
                    backing_groups = resident_backing_groups(resident) if retain_shared else {}
                    spare = max((int(getattr(sess, 'bytes_used', 0) or 0) for sess in resident.values()),
                                default=0)
                    if driver_only:
                        # After a short flush, parks free into the allocator cache, so
                        # driver-free memory cannot show progress: park exactly the
                        # measured shortfall, flush once more, and stop (v2 re-review).
                        if parked_since >= shortfall:
                            if not pending:
                                await self._idle_park_flush(demand, stats, force=True)
                            break
                    elif free >= demand + spare:
                        # Parked KV returns to the allocator cache, which admission
                        # reaches only by flushing inside a request: flush here,
                        # off the request path, once nothing is in flight.
                        if not pending and not flushed:
                            flushed = True
                            after = await self._idle_park_flush(demand, stats)
                            if after is not None and after < demand:
                                # Cached bytes the flush could not return (partly used
                                # segments) are not free: park the shortfall (v2 review).
                                driver_only, shortfall = True, demand - after
                                stats['flush_short'] = stats.get('flush_short', 0) + 1
                                continue
                        break
                    victim = None
                    earliest = None
                    candidates = sorted((_last_session_activity(sess, clock_offset), sid)
                                        for sid, sess in resident.items())
                    if physical or retain_shared:
                        candidates.sort(key=lambda item: recoverable_bytes(resident[item[1]]) == 0)
                    eligible = {}
                    for last, sid in candidates:
                        sess = resident[sid]
                        if (sid in tried or sid in pending or _client_ticket_outstanding(sess)
                                or sid in (getattr(self, '_server_park_waiters', None) or {})
                                or backoff.get(sid, 0.0) > now
                                or kv.session_operation_busy(sid)):
                            continue
                        reason, epoch = _lease_park_check(manager, sid)
                        if reason is not None:
                            continue
                        size = int(getattr(sess, 'bytes_used', 0) or 0)
                        if size <= 0:
                            continue
                        if last + min_idle > now:
                            wake = last + min_idle
                            earliest = wake if earliest is None else min(earliest, wake)
                            continue
                        eligible[sid] = (epoch, size)
                    drainable = {}
                    if retain_shared:
                        for key, members in backing_groups.items():
                            opening = resident[members[0]].public_opening
                            drainable[key] = (opening.owners == len(members) and not opening.pending
                                              and all(sid in eligible for sid in members))
                    for last, sid in candidates:
                        if sid not in eligible:
                            continue
                        sess = resident[sid]
                        opening = getattr(sess, 'public_opening', None)
                        shared_only = (opening is not None and opening.owners > 1
                                       and sess.bytes_used == opening.size
                                       and not (type(sess.kv_cache) is SplitKV and sess.kv_cache.tail))
                        busy_gpu = retain_shared and shared_only and not gpu_guard_idle()
                        if (retain_shared and shared_only
                                and (not (driver_only or free < demand)
                                     or not drainable.get(id(opening), False) or busy_gpu)):
                            if busy_gpu and (driver_only or free < demand):
                                # An in-flight forward temporarily consumes its
                                # workspace. Wait for it to finish and measure
                                # headroom again before draining shared owners.
                                wake = now + max(0.05, min_idle)
                                earliest = wake if earliest is None else min(earliest, wake)
                            stats['retained_shared'] = stats.get('retained_shared', 0) + 1
                            observer = getattr(self, '_idle_park_observer', None)
                            if observer is not None:
                                members = backing_groups.get(id(opening), ())
                                observer('skip_shared', sid, members=members,
                                         ineligible=tuple(peer for peer in members if peer not in eligible),
                                         free=free, demand=demand, pending=opening.pending,
                                         owners=opening.owners, gpu_busy=busy_gpu)
                            continue
                        victim = (sid, *eligible[sid])
                        observer = getattr(self, '_idle_park_observer', None)
                        if observer is not None:
                            observer('park_candidate', sid, free=free, demand=demand,
                                     recoverable=recoverable_bytes(sess))
                        break
                    if victim is None:
                        stats['no_victim'] += 1
                        if earliest is not None and (driver_only or free < demand):
                            # Wake only for unmet admission demand and an otherwise
                            # eligible resident. The normal pass rechecks all ownership
                            # and memory conditions; a timer never authorizes a park.
                            self._idle_park_wakeup = asyncio.get_running_loop().call_later(
                                max(0.0, earliest - time.monotonic()), self._kick_idle_park)
                        break
                    sid, epoch, size = victim
                    tried.add(sid)
                    result = await handle_owned_phase(
                        self, {'session_id': sid, 'epoch': epoch, 'phase': 'IO_WAIT',
                               'kv_park': 'background'}, origin='idle')
                    result = result if isinstance(result, dict) else {}
                    placement = result.get('kv_placement') or {}
                    if result.get('status') == 'ok' and result.get('kv_action') == 'parking':
                        park_id = placement.get('park_id')
                        pending[sid] = (park_id, size, now)
                        stats['scheduled'] = stats.get('scheduled', 0) + 1
                        try:
                            await kv.join_session_operations(sid)
                        finally:
                            pending.pop(sid, None)
                        outcome = kv.background_park_outcome(sid, park_id)
                        if outcome is None or outcome[1] != 'moved':
                            # The image may have failed, or the session may already
                            # have closed/reopened. A ticket alone proves no release.
                            counter = 'unconfirmed' if outcome is None else 'failed'
                            stats[counter] = stats.get(counter, 0) + 1
                            backoff[sid] = time.monotonic() + 5.0
                            continue
                        stats['parks'] += 1
                        # This is the session's resident KV charge; the copy
                        # payload can exclude unused append capacity.
                        receipt = getattr(resident[sid], 'last_park_release', None)
                        size = receipt[1] if receipt and receipt[0] == park_id else 0
                        stats['bytes'] += size
                        parked_since += size
                    elif (result.get('status') == 'ok' and result.get('kv_action') == 'evicted'
                          and int(result.get('kv_bytes') or 0) > 0):
                        # A synchronous fallback stamped its origin at KV commit.
                        stats['parks'] += 1
                        released = int(placement.get('freed_device_bytes', 0) or 0)
                        stats['bytes'] += released
                        parked_since += released
                    else:
                        stats['failed'] += 1
                        backoff[sid] = time.monotonic() + 5.0
        except Exception:
            stats['errors'] += 1
            logger.warning("idle park pass failed", exc_info=True)

    def _v1_probe_error(self, request: Dict):
        """Why V1 refuses this probe, or None (step 4c).

        A probe continues the session's stored prefix with new tokens and leaves
        its KV untouched. Capture directives may publish named activations. The
        probe carries no model step, generation or continuation, and sends a
        delta prompt.
        """
        if '_kv_read' not in request and not self._route_profile().v1_activation_directives:
            return 'V1 probes need the activation-directive opt-in'
        phase = (request.get('_execution_phase') or '').strip().lower()
        if phase not in {'prefill', 'llm_prefill'}:
            return 'a V1 probe is a prefill-phase continuation'
        if (request.get('_continuation') is not None or request.get('_generation_params')
                or request.get('use_generate') or request.get('inputs', {}).get('_generation_params')):
            return 'a V1 probe carries no generation or continuation'
        if '_model_step' in request or '_capture_attempt' in request:
            return 'a V1 probe uses activation directives and cannot carry a model step or capture attempt'
        if request.get('_session_prompt') not in (None, 'delta'):
            return 'a V1 probe sends new tokens only (delta prompt)'
        if request.get('_session_finalize') or request.get('_async_mode'):
            # Red team R1: finalize closed the session even when the probe was
            # refused (bypassing the model-step protocol and the owner check);
            # async replay would return a retained result instead of rerunning.
            return 'a V1 probe cannot close its session or run asynchronously'
        return None

    def _validate_choice_read(self, request, phase):
        from djinn.core.choice_read import patch_handles, token_ids

        directives = request.get('_activation_directives')
        if directives and not (
                '_kv_read' in request and '_choice_ids' not in request
                and self._route_profile().v1_activation_directives
                and patch_handles(directives, request.get('_session_id') or request.get('session_id')) is not None):
            return self._v1_error('KV_READ_UNSUPPORTED', 'exact patched reads require versioned session handles')

        if (not request.get('_binary_protocol') or self._route_profile().name != 'model-v1'
                or phase not in {'prefill', 'llm_prefill'} or request.get('_session_prompt') != 'delta'
                or request.get('_logits_reduction') != 'last_token'
                or any(request.get(key) for key in ('_async_mode', '_session_finalize',
                    '_stage', '_stage_options', '_continuation',
                    '_capture_attempt', '_patch_grid', '_generation_params', 'use_generate'))
                or set(request.get('inputs', {})) != {'input_ids'}):
            return self._v1_error('KV_READ_UNSUPPORTED', 'requires binary model-v1 delta prefill with token IDs')
        if '_kv_read' in request:
            identity = request['_kv_read']
            if (not request.get('_kv_probe') or '_model_step' in request
                    or not isinstance(identity, dict) or set(identity) != {'worker_epoch', 'version'}
                    or type(identity['version']) is not int or identity['version'] < 1):
                return self._v1_error('KV_READ_INVALID', 'requires an exact worker epoch and committed version')
            reporter = getattr(self, '_resource_reporter', None)
            if reporter is None or identity['worker_epoch'] != reporter.process_epoch:
                return self._v1_error('KV_READ_WORKER_EPOCH', 'worker incarnation differs from the requested epoch')
        elif '_model_step' not in request or request.get('_kv_probe'):
            return self._v1_error('KV_CHOICE_INVALID', 'choice selection requires a model step or an exact-version read')
        if '_choice_ids' in request:
            try:
                request['_choice_ids'] = token_ids(request['_choice_ids'])
            except ValueError as exc:
                return self._v1_error('KV_CHOICE_INVALID', str(exc))
        return None

    def _v1_deadline(self, request: Dict, *, started_at=None) -> float:
        default_ms = int(os.environ.get(
            'DJINN_REQUEST_TIMEOUT_DEFAULT_MS', '1800000'))
        maximum_ms = int(os.environ.get(
            'DJINN_REQUEST_TIMEOUT_MAX_MS', '3600000'))
        if default_ms <= 0 or maximum_ms <= 0 or default_ms > maximum_ms:
            raise ValueError('invalid V1 server request-timeout configuration')
        value = request.get('_request_timeout_ms', request.get('request_timeout_ms'))
        if value is None:
            value = default_ms
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError('request_timeout_ms must be a positive integer')
        if value > maximum_ms:
            raise ValueError('request_timeout_ms exceeds the server maximum')
        return (time.monotonic() if started_at is None else started_at) + value / 1000.0

    def _on_v1_deadline(self, record: _V1RequestRecord) -> None:
        """Total-deadline timer: revoke this request, not its session.

        The deadline is per-request authority. It withdraws permission to
        commit and cancels the offending work, but a healthy incarnation must
        survive it -- letting one slow request destroy a session's KV would be
        a worse failure than the overrun itself.

        The timer only accelerates enforcement. An inline model can block the
        loop past its own deadline, so ``grant_request_started`` and
        ``check_request_authority`` remain the authoritative checks and
        re-evaluate the monotonic deadline whenever the timer was delayed.
        """
        record.deadline_handle = None
        if record.hold.released:
            return
        record.deadline_expired = True
        try:
            get_session_manager().revoke_request_hold(
                record.hold, reason='request_deadline_exceeded')
        except Exception:
            logger.exception("V1 deadline revocation failed for %s", record.key)
        owner = record.owner
        if owner is not None and not owner.done():
            owner.cancel()

    async def _enter_v1_owner(self, request, record, started, execution_id):
        """Transfer cleanup custody only after entering the owner's coroutine."""
        record.owner_started = True
        started.set_result(True)
        # No intervening await: cancellation is first delivered inside the
        # existing owner/retained-result cleanup scopes below.
        if execution_id is not None:
            return await self._run_and_record_execution(
                record.key, execution_id, request, v1_record=record)
        return await self._run_v1_owned(request, record)

    async def _finalize_v1_before_start(self, record, result, *, retain_result):
        """Parent-owned rollback for work that never entered its coroutine.

        No tenant or output charge can have been acquired before owner entry.
        This path must never release a started request's possibly-live storage.
        Keep the terminal obligation until the replay disposition is recorded.
        """
        if record.owner_started:
            raise RuntimeError('started V1 owner cannot use prestart rollback')
        if record.prestart_finalized:
            return
        record.cancel_deadline()
        record.hold.release()
        # Run in the submitting task: even failure to create a task must be
        # recoverable without allocating another task for mandatory rollback.
        while True:
            try:
                async with self._task_lock:
                    if record.prestart_finalized:
                        return
                    if self._pending_tasks.get(record.key) is record.owner:
                        self._pending_tasks.pop(record.key, None)
                    if retain_result:
                        self._task_results[record.key] = result
                    if self._v1_requests.get(record.key) is record:
                        self._v1_requests.pop(record.key, None)
                    record.prestart_finalized = True
                break
            except asyncio.CancelledError:
                # The caller's cancellation is re-raised by its owning handler
                # after rollback. Repeated cancellation cannot lose the result.
                continue
        self._discharge_v1_obligation(record.hold)
        if retain_result:
            self._schedule_v1_result_cleanup(record.key)

    def _schedule_v1_result_cleanup(self, key):
        cleanup = self._cleanup_task(key)
        try:
            asyncio.create_task(cleanup)
        except Exception:
            cleanup.close()
            # Retain both the result and its independent memory charge if the
            # optional timer cannot start. Losing replay protection or releasing
            # storage quota while the result stays live would be incorrect.
            # The retained entry still consumes the bounded replay-entry budget.
            logger.exception('V1 result retention timer unavailable')

    def _v1_prestart_result(self, record, error=None):
        if record.deadline_expired:
            return self._v1_error(
                'REQUEST_DEADLINE_EXCEEDED', 'request expired before owner startup')
        if error is None or isinstance(error, asyncio.CancelledError):
            return self._v1_error(
                'REQUEST_CANCELLED', 'request was cancelled before owner startup')
        return self._v1_error(
            'REQUEST_START_FAILED', f'request owner could not start: {error}')

    async def _run_v1_owned(self, request: Dict, record: _V1RequestRecord) -> Dict:
        """Logical parent: owns QoS completion, outcome choice and resource hold."""
        request['_v1_hold'] = record.hold
        request.pop('_v1_pending_capture', None)
        result = None
        if record.owner is None:
            record.owner = asyncio.current_task()
        window = getattr(self, '_preparations', None)
        preparation = window.resume(record.hold) if window is not None and window.sessions else None
        try:
            from .completion_safe_launch import offloop_enabled, offloop_request_scope
            if offloop_enabled():
                with offloop_request_scope(self, record.hold.lease.session_id):
                    result = await self._run_with_qos(request)
            else:
                result = await self._run_with_qos(request)
            # Final success authority is checked after QoS child/slot/tenant
            # cleanup. A pre-start admission refusal remains its original typed
            # refusal and has no session mutation to publish.
            if not isinstance(result, dict) or result.get('status') == 'success':
                record.hold.check()
            attempt = request.get('_capture_attempt_record')
            if attempt is not None and isinstance(result, dict) and result.get('status') == 'success':
                pending = request.get('_v1_pending_capture')
                continuation = (result.get('metrics') or {}).get('continuation') or {}
                if pending is None or continuation.get('handle') != pending:
                    result = self._v1_error('CAPTURE_ATTEMPT_NOT_COMMITTED',
                        'successful capture did not report its request-owned handle')
                else:
                    from .model_step import ModelStepError
                    from .capture_attempt import capture_error
                    try:
                        # The captured state is complete and passed output
                        # admission. Bind the attempt effect to the same exact
                        # live incarnation before relinquishing the hold.
                        with get_session_manager().request_publication_guard(record.hold):
                            attempt.validate_publication(attempt.identity.base_version)
                            attempt.committed_publication(attempt.identity.base_version + 1)
                    except ModelStepError as exc:
                        error = capture_error(exc)
                        result = self._v1_error(error.code, str(error))
        except V1OutputAdmissionRefused as exc:
            # The work itself succeeded; only its retained output was refused.
            # That is a typed refusal, not an unhandled server fault.
            result = self._v1_error('V1_OUTPUT_ADMISSION_REFUSED', str(exc))
        except SessionLeaseInvalid as exc:
            result = (
                self._v1_error('REQUEST_DEADLINE_EXCEEDED',
                               'request exceeded its total deadline')
                if record.deadline_expired else exc.response()
            )
        except asyncio.CancelledError:
            if not record.deadline_expired:
                result = self._v1_error(
                    'REQUEST_CANCELLED', 'request was revoked before terminal commit')
            else:
                result = self._v1_error(
                    'REQUEST_DEADLINE_EXCEEDED',
                    'request exceeded its total deadline')
        finally:
            record.cancel_deadline()
            if preparation is not None:
                if (not preparation.captured and (request.get('_activation_directives') or {}).get('capture')
                        and result is not None and result.get('status') == 'success'):
                    preparation.captured = True
                    preparation.between_requests()
                else:
                    preparation.release()
            if request.get('_session_finalize'):
                record.self_finalizing = True
            from .completion_safe_launch import quarantine_if_completion_unknown
            if not quarantine_if_completion_unknown(record.hold):
                # A newly captured handle belongs to this attempt until its
                # successful result survives deadline and output admission.
                # Keep the exact request borrow through cancellation-safe rollback.
                handle = request.pop('_v1_pending_capture', None)
                if handle is not None and (not isinstance(result, dict)
                                           or result.get('status') != 'success'):
                    async def rollback_capture():
                        from .continuation_executor import get_continuation_executor
                        from .gpu_serialization import gpu_execution_guard
                        async with gpu_execution_guard(phase='continuation_rollback'):
                            get_continuation_executor().abort_capture(
                                record.hold.lease.session_id, handle)
                        # Release inside the shielded cleanup task: the helper
                        # may re-raise a deferred cancellation after it returns.
                        record.hold.release()
                    cleanup = asyncio.ensure_future(rollback_capture())
                    await _await_uninterruptibly(cleanup, reraise_deferred=False)
                    # Suppress repeated caller cancellation, never a cleanup
                    # failure: result() rethrows it with the borrow retained.
                    cleanup.result()
                else:
                    record.hold.release()

        if request.get('_session_finalize'):
            try:
                # Phase 1 only. This request is the terminal obligation phase 2
                # waits for, so awaiting the full close here would deadlock on
                # itself -- the cycle D5 exists to prevent.
                await self._close_v1_session(
                    record.hold.lease.session_id,
                    record.hold.epoch,
                    expected_lease=record.hold.lease,
                    wait_terminal=False,
                )
                if time.monotonic() >= record.hold.deadline_monotonic:
                    result = self._v1_error(
                        'REQUEST_DEADLINE_EXCEEDED',
                        'request deadline expired before terminal commit')
            except Exception as exc:
                result = self._v1_error(
                    'SESSION_CLEANUP_FAILED', f'session finalization failed: {exc}')
        return result
    
    @restore_diagnostics.foreground_request(forward=True)
    async def _handle_execute_model(self, request: Dict) -> Dict:
        """Handle model execution request - uses HybridExecutor (v2.3) with async execution."""
        if (('_kv_read' in request or '_choice_ids' in request or '_model_step_receipt' in request)
                and not request_lifetime_v1_enabled()):
            return self._v1_error('KV_READ_UNSUPPORTED',
                                  'exact reads and choices require the model-v1 request hold')
        if '_prepare_capture' in request:
            if (request['_prepare_capture'] is not True or '_model_step' not in request
                    or not getattr(getattr(self, '_deployment_profile', None), 'placement_reads', False)
                    or not request_lifetime_v1_enabled()):
                return self._v1_error('PREPARATION_UNSUPPORTED', 'capture preparation requires a model-v1-placement opening')
            from .preparation import PreparationWindow
            if not hasattr(self, '_preparations'):
                profile = self._deployment_profile
                self._preparations = PreparationWindow(profile.preparation_slots, profile.preparation_bytes)
            grant = self._preparations.opening()
            try:
                result = await self._handle_execute_model_v1(request, preparation=grant)
                if grant.lease is not None and result.get('status') == 'success':
                    grant.between_requests()
                return result
            finally:
                if grant.timer is None:
                    grant.release()
        if request_lifetime_v1_enabled():
            return await self._handle_execute_model_v1(request)
        from .completion_safe_launch import offloop_enabled, offloop_request_scope
        if offloop_enabled():
            with offloop_request_scope(self, request.get('_session_id') or request.get('session_id')):
                return await self._handle_execute_model_body(request)
        return await self._handle_execute_model_body(request)

    async def _handle_execute_model_v1(self, request: Dict, *, preparation=None) -> Dict:
        started_at = time.monotonic()
        if getattr(self, '_v1_stopping', False):
            return self._v1_error('SERVER_DRAINING', 'server is draining V1 requests')
        session_id, epoch, error = self._validate_v1_request(request)
        if error is not None:
            # An invalid compact-write envelope is rejected for every
            # byte-identical replay before a ledger entry can exist.
            if (error.get('code') in {'KV_CHOICE_INVALID', 'KV_READ_UNSUPPORTED'}
                    and '_choice_ids' in request and '_model_step' in request
                    and '_kv_read' not in request):
                from .model_step import ModelStepError, ModelStepIdentity
                reporter = getattr(self, '_resource_reporter', None)
                raw_sid = request.get('_session_id') or request.get('session_id')
                raw_epoch = request.get('epoch')
                try:
                    if (reporter is None or not isinstance(raw_sid, str) or not raw_sid
                            or type(raw_epoch) is not int or raw_epoch < 0):
                        raise ValueError('invalid session identity')
                    identity = ModelStepIdentity.parse(request['_model_step'], raw_sid,
                                                       raw_epoch, reporter.process_epoch)
                except (ValueError, ModelStepError):
                    pass
                else:
                    error['metrics'] = {'model_step_pre_admission': dict(
                        worker_epoch=reporter.process_epoch, sequence=identity.sequence,
                        base_version=identity.base_version)}
            return error
        async_mode = bool(request.get('_async_mode', False))
        profile = getattr(self, '_deployment_profile', None)
        phase = request.get('_execution_phase')
        if (getattr(profile, 'name', None) == 'model-v1'
                and os.environ.get('DJINN_MODEL_STEP_REQUIRED', '1') == '1'
                and phase in {'prefill', 'decode', 'llm_prefill', 'llm_decode'}
                and '_model_step' not in request and not request.get('_kv_probe')):
            return self._v1_error('MODEL_STEP_REQUIRED',
                'semantic KV requires the negotiated model-step client')
        step_identity = None
        step_record = None
        step_digest = None
        capture_identity = None
        capture_record = None
        capture_digest = None
        if '_model_step' in request and '_capture_attempt' in request:
            return self._v1_error('CAPTURE_ATTEMPT_UNSUPPORTED',
                'semantic model steps and generic capture attempts cannot be combined')
        if '_model_step' in request:
            from .model_step import ModelStepError, ModelStepIdentity
            reporter = getattr(self, '_resource_reporter', None)
            if (async_mode or not request.get('_binary_protocol')
                    or getattr(profile, 'name', None) != 'model-v1'
                    or phase not in {'prefill', 'decode', 'llm_prefill', 'llm_decode'}
                    or request.get('_session_prompt') not in {'delta', 'full'}
                    or request.get('_session_finalize')
                    or reporter is None):
                return self._v1_error('MODEL_STEP_UNSUPPORTED',
                    'model_step requires synchronous binary semantic KV with an explicit prompt mode')
            step_digest = request.get('_model_step_digest')
            if not isinstance(step_digest, str) or len(step_digest) != 64:
                return self._v1_error('MODEL_STEP_INVALID', 'model-step ingress digest is unavailable')
            try:
                step_identity = ModelStepIdentity.parse(
                    request['_model_step'], session_id, epoch, reporter.process_epoch)
            except ModelStepError as exc:
                return self._v1_error(exc.code, str(exc))
            try:
                disposition, prior = self._model_step_ledger().inspect(step_identity, step_digest)
                if preparation is not None:
                    if step_identity.base_version != 0 or phase not in {'prefill', 'llm_prefill'}:
                        return self._v1_error('PREPARATION_UNSUPPORTED', 'capture preparation requires an opening')
                    if disposition == 'new':
                        from .completion_safe_launch import GpuCompletionUnknown
                        from .kv_append import growth_split
                        from .model_cache_v23 import get_model_cache_v23
                        ids = (request.get('inputs') or {}).get('input_ids')
                        if not torch.is_tensor(ids) or ids.ndim != 2 or ids.shape[0] != 1:
                            return self._v1_error('PREPARATION_UNSUPPORTED', 'capture preparation requires one prefix')
                        model = get_model_cache_v23().get_model(request.get('fingerprint'))
                        estimate = growth_split(None, ids.shape[1], model=model)
                        try:
                            deadline = self._v1_deadline(request, started_at=started_at)
                            if (request.get('_deadline_ms') or 0) > 0 and '_offer_deadline' in request:
                                deadline = min(deadline, request['_offer_deadline'])
                            await preparation.acquire(estimate.persistent if estimate else None, deadline)
                        except asyncio.TimeoutError:
                            return self._v1_error('REQUEST_DEADLINE_EXCEEDED', 'deadline waiting to prepare the prefix')
                        except GpuCompletionUnknown as exc:
                            return self._v1_error('GPU_COMPLETION_UNKNOWN', str(exc))
                        except ValueError as exc:
                            return self._v1_error('REQUEST_ADMISSION_REFUSED', str(exc))
                        # Another identical RPC could have committed while this one waited.
                        disposition, prior = self._model_step_ledger().inspect(step_identity, step_digest)
            except ModelStepError as exc:
                # Say whether this attempt provably never ran, and the session's
                # state, so a refused writer is not left with an unresolvable step.
                result = self._v1_error(exc.code, str(exc))
                result['metrics'] = self._model_step_ledger().refusal_metrics(step_identity, exc.code)
                return result
            if disposition == 'pending':
                return self._v1_error('MODEL_STEP_PENDING', 'the original attempt is still running')
            if disposition == 'expired':
                result = self._v1_error('MODEL_STEP_RESULT_EXPIRED',
                    'the attempt completed but its retained response expired')
                result['metrics'] = {'model_step': self._model_step_metrics(prior)}
                return result
            if disposition == 'replay':
                if request.get('_v1_transport_owned'):
                    if not self._model_step_ledger().borrow(prior):
                        return self._v1_error('MODEL_STEP_RESULT_EXPIRED', 'the retained response expired')
                    request['_model_step_send'] = prior
                    request['_model_step_segments'] = prior.segments
                return dict(prior.response)
        if '_capture_attempt' in request:
            from .model_step import ModelStepError
            from .capture_attempt import parse_identity, capture_error
            reporter = getattr(self, '_resource_reporter', None)
            continuation = request.get('_continuation') or {}
            if (async_mode or not request.get('_binary_protocol')
                    or getattr(profile, 'name', None) != 'model-v1'
                    or phase != 'generic' or continuation.get('op') != 'capture'
                    or request.get('_session_finalize') or reporter is None):
                return self._v1_error('CAPTURE_ATTEMPT_UNSUPPORTED',
                    'capture attempts require synchronous binary model-v1 generic capture')
            capture_digest = request.get('_capture_attempt_digest')
            if not isinstance(capture_digest, str) or len(capture_digest) != 64:
                return self._v1_error('CAPTURE_ATTEMPT_INVALID', 'capture ingress digest is unavailable')
            try:
                capture_identity = parse_identity(request['_capture_attempt'], session_id, epoch,
                                                  reporter.process_epoch)
                disposition, prior = self._capture_attempt_ledger().inspect(capture_identity, capture_digest)
            except ModelStepError as exc:
                error = capture_error(exc)
                return self._v1_error(error.code, str(error))
            if disposition != 'new':
                manager = get_session_manager()
                with manager.lock:
                    lease = getattr(prior, '_capture_lease', None)
                    live = (lease is not None and manager.sessions.get(session_id) is lease
                            and lease.epoch == epoch and lease.is_alive)
                if not live:
                    result = self._v1_error('CAPTURE_ATTEMPT_SESSION_CLOSED',
                        'the captured handle no longer belongs to a live session')
                    result['metrics'] = {'capture_attempt': self._model_step_metrics(prior)}
                    return result
            if disposition == 'pending':
                return self._v1_error('CAPTURE_ATTEMPT_PENDING', 'the original capture is still running')
            if disposition == 'expired':
                result = self._v1_error('CAPTURE_ATTEMPT_RESULT_EXPIRED',
                    'the capture completed but its retained response expired')
                result['metrics'] = {'capture_attempt': self._model_step_metrics(prior)}
                return result
            if disposition == 'replay':
                if request.get('_v1_transport_owned'):
                    if not self._capture_attempt_ledger().borrow(prior):
                        return self._v1_error('CAPTURE_ATTEMPT_RESULT_EXPIRED', 'the retained response expired')
                    request['_capture_attempt_send'] = prior
                    request['_capture_attempt_segments'] = prior.segments
                return dict(prior.response)
        execution_id = request.get('execution_id') if async_mode else None
        if async_mode and (not isinstance(execution_id, str) or not execution_id):
            return self._v1_error(
                'INVALID_EXECUTION_ID',
                'async execution requires a non-empty caller-supplied execution_id')
        logical_id = (f'model-step-{step_identity.sequence}' if step_identity is not None
                      else f'capture-attempt-{capture_identity.sequence}' if capture_identity is not None
                      else execution_id or request.get('_request_id') or uuid.uuid4().hex)
        key = (session_id, epoch, logical_id)
        contract = self._async_response_contract(request) if async_mode else None
        if not hasattr(self, '_v1_requests'):
            self._v1_requests = {}
        if not hasattr(self, '_execution_tombstones'):
            self._execution_tombstones = {}

        # A server park of this session is waited out first, so de-duplication
        # and admission below see the state after it (busywait_20261201).
        try:
            deadline = self._v1_deadline(request, started_at=started_at)
        except ValueError as exc:
            return self._v1_error('REQUEST_ADMISSION_REFUSED', str(exc), session_id=session_id, epoch=epoch)
        release_wait_marker = await self._wait_out_server_parks(session_id, deadline)
        try:
            if getattr(self, '_v1_stopping', False):
                return self._v1_error('SERVER_DRAINING', 'server is draining V1 requests')

            # Deduplication is historical and therefore precedes lease admission.
            async with self._task_lock:
                if async_mode:
                    replay = self._async_replay(key, contract)
                    if replay is not None:
                        return replay
                    if key in self._v1_requests:
                        return self._v1_error('EXECUTION_ID_CONFLICT',
                                              'execution_id belongs to an active synchronous request',
                                              execution_id=execution_id)
                if async_mode and key in self._execution_tombstones:
                    return self._v1_error(
                        'EXECUTION_RESULT_EXPIRED',
                        'execution already completed and its retained payload expired',
                        execution_id=execution_id)
                replay_limit = int(os.environ.get(
                    'DJINN_EXECUTION_REPLAY_MAX_ENTRIES', '4096'))
                reclaimable_tombstones = sum(
                    1 for marker in self._execution_tombstones
                    if len(marker) == 3 and marker[0] == session_id
                    and marker[1] < epoch
                )
                if async_mode and replay_limit >= 0 and (
                    len(self._execution_tombstones) + len(self._async_response_contracts)
                    - reclaimable_tombstones >= replay_limit
                ):
                    return self._v1_error(
                        'EXECUTION_REPLAY_CAPACITY',
                        'execution replay metadata capacity is exhausted')

            if time.monotonic() >= deadline:
                return self._v1_error('REQUEST_DEADLINE_EXCEEDED', 'request expired before admission',
                                      session_id=session_id, epoch=epoch)
            try:
                hold = get_session_manager().admit_request(
                    session_id, epoch, logical_id, deadline,
                    **({'model_step': True} if step_identity is not None else
                       {'probe': True} if request.get('_kv_probe') else {}))
            except Exception as exc:
                code = ('STALE_EPOCH' if exc.__class__.__name__ == 'StaleEpochError'
                        else 'PROBE_REQUIRES_SESSION_KV' if str(exc) == 'PROBE_REQUIRES_SESSION_KV'
                        else 'REQUEST_ADMISSION_REFUSED')
                return self._v1_error(code, str(exc), session_id=session_id, epoch=epoch)
        finally:
            release_wait_marker()     # kept through admission: no park can slip in between
        record = _V1RequestRecord(key=key, hold=hold)
        request['_v1_record_key'] = key
        if step_identity is not None:
            from .model_step import ModelStepError
            try:
                step_record, previous = self._model_step_ledger().begin(step_identity, step_digest)
            except ModelStepError as exc:
                hold.release()
                return self._v1_error(exc.code, str(exc))
            request['_model_step_record'] = step_record
            if preparation is not None:
                preparation.lease, preparation.epoch = hold.lease, hold.epoch
            if previous is not None:
                if previous.expiry is not None:
                    previous.expiry.cancel()
                self._retire_model_step(previous)
        if capture_identity is not None:
            from .model_step import ModelStepError
            from .capture_attempt import capture_error
            try:
                capture_record, previous = self._capture_attempt_ledger().begin(capture_identity, capture_digest)
            except ModelStepError as exc:
                hold.release()
                error = capture_error(exc)
                return self._v1_error(error.code, str(error))
            capture_record._capture_lease = hold.lease
            request['_capture_attempt_record'] = capture_record
            if previous is not None:
                if previous.expiry is not None:
                    previous.expiry.cancel()
                self._retire_capture_attempt(previous)

        def finish_selected(result, *, send=True):
            if step_record is not None:
                return self._finish_model_step(request, step_record, result, send=send)
            if capture_record is not None:
                return self._finish_capture_attempt(request, capture_record, result, send=send)
            return result
        # Admission creates two obligations with different lifetimes: a session
        # storage borrow (released when execution stops touching the arena) and
        # a terminal outcome record (discharged when the result or tombstone is
        # durably stored). Only the second gates identifier reuse.
        manager = get_session_manager()
        manager.register_terminal_obligation(hold)
        record.deadline_handle = asyncio.get_running_loop().call_later(
            max(0.0, deadline - time.monotonic()), self._on_v1_deadline, record)
        started = asyncio.get_running_loop().create_future()
        owner_coroutine = None
        try:
            if async_mode:
                # No await between the replay check, acquiring the hold, and this
                # claim. A contended registry lock must not reopen the ID.
                self._async_response_contracts[key] = contract
            async with self._task_lock:
                # A strictly newer admitted epoch makes older compact replay
                # markers permanently inadmissible. Retained payloads keep their
                # independent result-retention lifetime.
                obsolete = [marker for marker in self._execution_tombstones
                            if len(marker) == 3 and marker[0] == session_id
                            and marker[1] < epoch]
                for marker in obsolete:
                    self._execution_tombstones.pop(marker, None)
                self._v1_requests[key] = record
                owner_coroutine = self._enter_v1_owner(
                    request, record, started, execution_id)
                owner = asyncio.create_task(owner_coroutine)
                record.owner = owner
                if async_mode:
                    self._pending_tasks[key] = owner

                def notify_unstarted(completed):
                    if not started.done():
                        started.set_result(False)

                owner.add_done_callback(notify_unstarted)
        except BaseException as exc:
            if owner_coroutine is not None and record.owner is None:
                owner_coroutine.close()
            elif record.owner is not None:
                # Publication itself can fail after a task was allocated. Stop
                # that still-unstarted task before parent rollback releases its
                # hold; otherwise it could begin using already-released state.
                record.owner.cancel()
                await _await_uninterruptibly(
                    asyncio.gather(record.owner, return_exceptions=True),
                    reraise_deferred=False)
                if record.owner_started:
                    # A custom eager task factory may already have transferred
                    # custody. Its normal owner cleanup, not prestart rollback,
                    # remains authoritative.
                    if ((step_record is not None and not step_record.terminal)
                            or (capture_record is not None and not capture_record.terminal)):
                        try:
                            terminal_result = record.owner.result()
                        except BaseException:
                            terminal_result = self._v1_error(
                                'REQUEST_START_FAILED',
                                'the started owner ended before its outcome was delivered')
                        # The owner may already have committed before parent
                        # publication failed. Retain its real result when one
                        # exists, or an effect-aware failure, before discharging
                        # the exact session's terminal obligation.
                        finish_selected(terminal_result, send=False)
                    if not async_mode:
                        record.cancel_deadline()
                        self._v1_requests.pop(key, None)
                        self._discharge_v1_obligation(hold)
                        if (key in getattr(self, '_v1_output_charges', {})
                                and not (step_record is not None and step_record.charge_key == key)
                                and not (capture_record is not None and capture_record.charge_key == key)):
                            asyncio.create_task(self._release_v1_output_charge(key))
                    raise
            result = self._v1_prestart_result(record, exc)
            await self._finalize_v1_before_start(
                record, result, retain_result=async_mode)
            if isinstance(exc, Exception):
                return finish_selected(result)
            finish_selected(result, send=False)
            raise

        try:
            try:
                entered = await asyncio.shield(started)
            except asyncio.CancelledError:
                owner.cancel()
                await _await_uninterruptibly(
                    asyncio.gather(owner, return_exceptions=True),
                    reraise_deferred=False)
                if not record.owner_started:
                    await self._finalize_v1_before_start(
                        record, self._v1_prestart_result(record),
                        retain_result=async_mode)
                raise
            if not entered:
                error = None if owner.cancelled() else owner.exception()
                result = self._v1_prestart_result(record, error)
                await self._finalize_v1_before_start(
                    record, result, retain_result=async_mode)
                return finish_selected(result)

            if async_mode:
                return {'status': 'queued', 'execution_id': execution_id,
                        'metrics': {'execution_id': execution_id},
                        'message': 'Execution queued, poll with QUERY_RESULT for status'}

            # The owner is a child task, never the caller. In blocking mode the
            # caller is the connection handler, and making *it* the owner meant
            # a CLOSE or deadline cancelled a whole connection, joined it, and
            # then waited on that client's response write before returning --
            # transport completion is separate from resource release (D6).
            # Scoping the owner to a child keeps revocation request-sized. If
            # the connection itself goes away, the child is cancelled and joined
            # rather than orphaned.
            try:
                result = await owner
                return finish_selected(result)
            except asyncio.CancelledError:
                if not owner.done():
                    owner.cancel()
                    await _await_uninterruptibly(
                        asyncio.gather(owner, return_exceptions=True))
                raise
        finally:
            if step_record is not None and not step_record.terminal:
                self._finish_model_step(request, step_record, self._v1_error(
                    'MODEL_STEP_OUTPUT_UNAVAILABLE',
                    'the request ended before its output was retained'), send=False)
            if capture_record is not None and not capture_record.terminal:
                self._finish_capture_attempt(request, capture_record, self._v1_error(
                    'CAPTURE_ATTEMPT_OUTPUT_UNAVAILABLE',
                    'the capture ended before its output was retained'), send=False)
            if not async_mode and not record.prestart_finalized:
                # Nothing in here may await: a second cancellation arriving in
                # this block would otherwise leave the obligation undischarged
                # and phase 2 waiting forever on a request that is already gone.
                record.cancel_deadline()
                self._v1_requests.pop(key, None)
                # The outcome has been chosen and handed to the caller, so this
                # request owes nothing further and must stop holding the
                # identifier's close open.
                self._discharge_v1_obligation(hold)
                if (key in getattr(self, '_v1_output_charges', {})
                        and not (step_record is not None and step_record.charge_key == key)
                        and not (capture_record is not None and capture_record.charge_key == key)):
                    # A blocking request retains no result, so its output charge
                    # ends with the request rather than on the retained-result
                    # timer, which used to hold tenant quota for the whole
                    # retention window against nothing at all. When a transport
                    # owns the response, the charge outlives this frame by
                    # exactly the serialization and write, because those still
                    # read the detached tensors.
                    if request.get('_v1_transport_owned'):
                        request['_v1_transport_release_key'] = key
                    else:
                        asyncio.create_task(self._release_v1_output_charge(key))

    async def _handle_execute_model_body(self, request: Dict) -> Dict:
        from .model_turnover import execution_refusal
        refusal = execution_refusal(request)
        if refusal is not None:
            return refusal
        session_id = request.get('_session_id') or request.get('session_id')
        epoch_error = self._accept_request_epoch(request, session_id)
        if epoch_error is not None:
            return epoch_error
        # Check if client supports async mode (opt-in via request flag)
        async_mode = request.get('_async_mode', False)
        
        if not async_mode:
            # Blocking mode for backward compatibility (default)
            return await self._run_with_qos(request)
        
        # Async mode uses a caller-supplied stable identity so a transport retry
        # cannot execute the same logical request twice.
        execution_id = request.get('execution_id')
        if not isinstance(execution_id, str) or not execution_id:
            return {
                'status': 'error',
                'code': 'INVALID_EXECUTION_ID',
                'reason': 'invalid_execution_id',
                'message': 'async execution requires a non-empty caller-supplied execution_id',
            }
        execution_key = (session_id, execution_id)
        contract = self._async_response_contract(request)

        async with self._task_lock:
            replay = self._async_replay(execution_key, contract)
            if replay is not None:
                return replay
            task = asyncio.create_task(
                self._run_and_record_execution(execution_key, execution_id, request)
            )
            self._pending_tasks[execution_key] = task
            self._async_response_contracts[execution_key] = contract
        
        # Return immediately with task_id
        logger.info("📋 Execution %s queued (non-blocking)", execution_id)
        return {
            'status': 'queued',
            'execution_id': execution_id,
            'metrics': {'execution_id': execution_id},
            'message': 'Execution queued, poll with QUERY_RESULT for status'
        }

    async def _run_and_record_execution(
        self, execution_key: tuple, execution_id: str, request: Dict,
        *, v1_record: Optional[_V1RequestRecord] = None,
    ) -> Dict:
        """Execute once, atomically publish its outcome, then start retention."""
        try:
            if v1_record is not None:
                result = await self._run_v1_owned(request, v1_record)
            else:
                result = await self._run_with_qos(request)
        except asyncio.CancelledError as exc:
            if v1_record is None:
                raise
            result = self._v1_error(
                'REQUEST_CANCELLED', f'execution {execution_id} was cancelled')
        except Exception as exc:
            logger.error("Execution %s failed: %s", execution_id, exc)
            result = {'status': 'error', 'message': str(exc)}

        if v1_record is None:
            async with self._task_lock:
                self._pending_tasks.pop(execution_key, None)
                self._task_results[execution_key] = result
                logger.info("✅ Result stored for execution %s", execution_id)
            asyncio.create_task(self._cleanup_task(execution_key))
            return result

        # Recording a V1 outcome is not interruptible. A cancel delivered while
        # this is parked on _task_lock used to destroy the task here, which lost
        # the tombstone D6 requires for "cancellation during result insertion"
        # and, worse, skipped the discharge below -- leaving an obligation that
        # phase 2 waits on forever, an identifier that can never be reused, and
        # an external CLOSE blocked on a phase 2 that will never complete.
        # `_close_v1_session` cancels owners before it touches _task_lock, so it
        # delivers the cancel into exactly this window.
        #
        # The owner performs insertion directly. Allocating a separate task for
        # mandatory cleanup could itself fail before a finally scope existed,
        # stranding the terminal obligation. _store_v1_outcome only awaits lock
        # acquisition; once acquired, publication is one non-suspending block.
        while True:
            try:
                await self._store_v1_outcome(execution_key, execution_id, result)
                break
            except asyncio.CancelledError:
                continue
        # Strictly after successful insertion: this discharge permits phase 2
        # to mark the incarnation CLEANED, and hence allows public-ID reuse.
        # An actual publication failure retains the obligation rather than
        # claiming an outcome exists. No await can interrupt this acknowledgement.
        v1_record.cancel_deadline()
        self._discharge_v1_obligation(v1_record.hold)
        self._schedule_v1_result_cleanup(execution_key)
        return result

    async def _store_v1_outcome(self, execution_key, execution_id, result) -> None:
        """Publish one V1 outcome atomically against the task registry."""
        async with self._task_lock:
            self._pending_tasks.pop(execution_key, None)
            self._task_results[execution_key] = result
            self._v1_requests.pop(execution_key, None)
            logger.info("✅ Result stored for execution %s", execution_id)

    async def _handle_execute_with_breakpoint(self, request: Dict) -> Dict:
        """Handle breakpoint execution request - uses BreakpointExecutor."""
        if request_lifetime_v1_enabled():
            return self._v1_error(
                'REQUEST_LIFETIME_UNSUPPORTED',
                'breakpoint execution is outside the V1 request-lifetime profile')
        try:
            from .breakpoint_executor import get_breakpoint_executor
            from .model_cache_v23 import get_model_cache_v23
            from .session_manager import get_session_manager
            
            # Extract breakpoint-specific fields from request
            fingerprint = request.get('fingerprint')
            if not fingerprint:
                return {'status': 'error', 'message': 'fingerprint required'}
            
            breakpoint_layer_index = request.get('breakpoint_layer_index', 0)
            wait_for_resume = request.get('wait_for_resume', True)
            return_activation = request.get('return_activation', True)
            return_last_token_only = request.get('return_last_token_only', False)
            inputs = request.get('inputs', {})
            session_id_provided = request.get('session_id')
            
            logger.info(f"[Breakpoint RPC] wait_for_resume={wait_for_resume} (type={type(wait_for_resume).__name__})")
            
            # Create/reuse session
            session_mgr = get_session_manager()
            if session_id_provided:
                session_id = session_id_provided
                if session_id not in session_mgr.sessions:
                    session_id = session_mgr.create_session(session_id=session_id)
            else:
                session_id = session_mgr.create_session()
            
            # Get model from cache
            model_cache = get_model_cache_v23()
            model = model_cache.get_model(fingerprint)
            if model is None:
                return {
                    'status': 'error',
                    'message': f'Model {fingerprint} not found in cache. Register it first.'
                }
            
            # Get breakpoint executor
            executor = get_breakpoint_executor()
            
            logger.info(
                f"[{session_id}] Executing model with breakpoint at layer {breakpoint_layer_index} (wait_for_resume={wait_for_resume})..."
            )
            
            # Execute with breakpoint
            model_output, metrics = executor.execute_with_breakpoint(
                session_id=session_id,
                model=model,
                inputs=inputs,
                breakpoint_layer_index=breakpoint_layer_index,
                wait_for_resume=wait_for_resume,
                return_activation=return_activation,
                return_last_token_only=return_last_token_only,
            )
            
            # Serialize response using breakpoint-specific serializer
            checkpoint_time_ms = metrics.get('checkpoint_time_ms', 0.0)
            restore_time_ms = metrics.get('restore_time_ms', 0.0)
            checkpoint_size_mb = metrics.get('checkpoint_size_mb', 0.0)
            overhead_percent = metrics.get('overhead_percent', 0.0)

            # Filter metrics to only include JSON-serializable values (exclude tensors)
            serializable_metrics = {
                k: v for k, v in metrics.items()
                if k != 'model_output' and isinstance(v, (int, float, str, bool, type(None)))
            }

            logger.debug(f"[{session_id}] Serializing breakpoint response:")
            logger.debug(f"  model_output type: {type(model_output).__name__}")
            if isinstance(model_output, dict):
                logger.debug(f"  model_output keys: {list(model_output.keys())}")
                for k, v in model_output.items():
                    logger.debug(f"    {k}: {type(v).__name__}, shape={getattr(v, 'shape', 'N/A')}")
            logger.debug(f"  serializable_metrics: {list(serializable_metrics.keys())}")

            response_data = ModelExecutionSerializer.serialize_execute_with_breakpoint_response(
                result=model_output,
                checkpoint_time_ms=checkpoint_time_ms,
                restore_time_ms=restore_time_ms,
                checkpoint_size_mb=checkpoint_size_mb,
                overhead_percent=overhead_percent,
                metrics=serializable_metrics,
                status='success',
            )
            logger.info(f"[{session_id}] Serialized response ({len(response_data)} bytes)")
            
            logger.info(
                f"✅ Breakpoint execution complete for {session_id}:\n"
                f"   Checkpoint: {checkpoint_time_ms:.1f}ms\n"
                f"   Restore: {restore_time_ms:.1f}ms\n"
                f"   Overhead: {overhead_percent:.1f}%"
            )
            
            # Return serialized response (will be sent as binary by dispatcher)
            return {
                'status': 'success',
                '_serialized_response': response_data,
            }
            
        except Exception as e:
            logger.error(f"❌ Breakpoint execution failed: {e}", exc_info=True)
            return {
                'status': 'error',
                'message': str(e)
            }

    async def _handle_resume_from_checkpoint(self, request: Dict) -> Dict:
        """Handle resume-from-checkpoint requests for activation steering."""
        if request_lifetime_v1_enabled():
            # Refused before any epoch or state mutation. This handler can
            # reach _accept_request_epoch, which creates, advances and
            # revives sessions, so refusing later would already have
            # destroyed an in-flight V1 request or resurrected a retired
            # identifier at its retired epoch (D2, D7).
            return self._v1_error(
                'REQUEST_LIFETIME_UNSUPPORTED',
                'resume-from-checkpoint is outside the V1 request-lifetime profile')
        try:
            from .breakpoint_executor import get_breakpoint_executor
            from .model_cache_v23 import get_model_cache_v23
            from .session_manager import get_session_manager

            session_id = request.get('session_id')
            fingerprint = request.get('fingerprint')
            layer_index = request.get('layer_index')
            modified_activation = request.get('modified_activation')
            use_stored_activation = request.get('use_stored_activation', False)
            return_last_token_only = request.get('return_last_token_only', False)

            if not session_id or not fingerprint:
                return {'status': 'error', 'message': 'session_id and fingerprint required'}
            if layer_index is None:
                return {'status': 'error', 'message': 'layer_index required'}
            
            # If not using stored activation, activation tensor is required
            if not use_stored_activation and modified_activation is None:
                return {'status': 'error', 'message': 'modified_activation tensor required when use_stored_activation=False'}

            # Ensure session exists
            session_mgr = get_session_manager()
            if session_id not in session_mgr.sessions:
                return {'status': 'error', 'message': f'session {session_id} not found'}

            # Fetch model
            model_cache = get_model_cache_v23()
            model = model_cache.get_model(fingerprint)
            if model is None:
                return {'status': 'error', 'message': f'Model {fingerprint} not found in cache'}

            executor = get_breakpoint_executor()

            activation_info = (
                "using stored server-side activation" if use_stored_activation
                else f"activation_shape={tuple(modified_activation.shape)}"
            )
            logger.info(
                f"[{session_id}] Resuming from checkpoint via RPC "
                f"(layer={layer_index}, {activation_info}, return_last_token_only={return_last_token_only})"
            )

            model_output, metrics = executor.resume_from_modified_activation(
                session_id=session_id,
                model=model,
                layer_index=layer_index,
                modified_activation=modified_activation,
                return_last_token_only=return_last_token_only,
            )

            serialized = ModelExecutionSerializer.serialize_resume_from_checkpoint_response(
                result=model_output,
                metrics=metrics,
                status='success',
            )

            return {
                'status': 'success',
                '_serialized_response': serialized,
            }

        except Exception as e:
            logger.error(f"❌ Resume-from-checkpoint handler failed: {e}", exc_info=True)
            serialized = ModelExecutionSerializer.serialize_resume_from_checkpoint_response(
                result=None,
                status='error',
                message=str(e),
            )
            return {
                'status': 'error',
                'message': str(e),
                '_serialized_response': serialized,
            }

    async def _handle_execute_stage(self, request: Dict) -> Dict:
        """Execute a semantic stage (encoder/decoder) request."""
        if request_lifetime_v1_enabled():
            # Refused before any epoch or state mutation. This handler can
            # reach _accept_request_epoch, which creates, advances and
            # revives sessions, so refusing later would already have
            # destroyed an in-flight V1 request or resurrected a retired
            # identifier at its retired epoch (D2, D7).
            return self._v1_error(
                'REQUEST_LIFETIME_UNSUPPORTED',
                'stage execution is outside the V1 request-lifetime profile')
        try:
            from .hybrid_executor import get_hybrid_executor, StageType
            from .model_cache_v23 import get_model_cache_v23
            from .state_cache import StageHandle
            from .session_manager import get_session_manager

            fingerprint = request.get('fingerprint')
            if not fingerprint:
                return {'status': 'error', 'message': 'fingerprint required'}

            stage_name = (request.get('_stage') or request.get('stage') or '').lower()
            if not stage_name:
                return {'status': 'error', 'message': 'stage metadata missing'}

            try:
                stage = StageType(stage_name)
            except ValueError:
                return {'status': 'error', 'message': f'Unsupported stage: {stage_name}'}

            inputs = request.get('inputs', {})
            session_mgr = get_session_manager()
            session_id = request.get('_session_id') or request.get('session_id')
            if not session_id:
                session_id = session_mgr.create_session()

            state_payload = request.get('_state_handle')
            state_handle = StageHandle.from_dict(state_payload) if state_payload else None
            stage_options = request.get('_stage_options') or {}

            model_cache = get_model_cache_v23()
            model = model_cache.get_model(fingerprint)
            if model is None:
                return {
                    'status': 'error',
                    'message': f'Model {fingerprint} not found in cache'
                }

            executor = get_hybrid_executor()
            result = await executor.execute_stage(
                model=model,
                stage=stage,
                inputs=inputs,
                session_id=session_id,
                state_handle=state_handle,
                state_options=stage_options,
            )

            response: Dict[str, Any] = {
                'status': 'success',
                'stage': stage.value,
                'session_id': session_id,
            }
            if result.state_handle is not None:
                response['state_handle'] = result.state_handle.to_dict()
            if result.outputs is not None:
                response['result'] = self._sanitize_result_payload(result.outputs)
            return response

        except Exception as e:
            logger.error(f"Stage execution failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                'status': 'error',
                'message': str(e)
            }
    
    async def _handle_register_model_chunked(
        self,
        request: Dict,
        reader: Optional[asyncio.StreamReader] = None,
        writer: Optional[asyncio.StreamWriter] = None,
        addr: Optional[tuple] = None,
    ) -> Dict:
        """Stage immutable registration metadata without publishing a model."""
        try:
            total_chunks = request['total_chunks']
            if type(total_chunks) is not int or total_chunks <= 0:
                raise ValueError('total_chunks must be a positive integer')
            registration = {key: request[key] for key in (
                'fingerprint', 'descriptor', 'weight_ids', 'model_id',
                'model_class', 'config', 'revision') if key in request}
            # Copy metadata before any later request can mutate a caller's dict.
            registration = json.loads(json.dumps(registration, allow_nan=False))
            architecture = request.get('architecture_data')
            if architecture is not None and not isinstance(architecture, (bytes, bytearray)):
                raise ValueError('binary architecture must be JSON bytes')
            registration['architecture_data'] = None if architecture is None else bytes(architecture)
            self._registration_identity(registration, kind='concrete')
            names = registration.get('weight_ids')
            if (not isinstance(names, (list, dict))
                    or any(not isinstance(name, str) or not name for name in names)
                    or len(set(names)) != len(names)):
                raise ValueError('chunked registration requires unique state names')
            fingerprint = registration['fingerprint']
            if not hasattr(self, '_chunked_registrations'):
                self._chunked_registrations = {}
            previous = self._chunked_registrations.get(fingerprint)
            if previous is not None:
                if (previous['registration'] == registration
                        and previous['total_chunks'] == total_chunks):
                    return {'status': 'success', 'message': 'chunked registration already initialized'}
                if (previous['finalizing']
                        or any(not task.done() for task in previous['deserialization_tasks'].values())):
                    raise ValueError('cannot replace a chunk upload while it is in use')
            self._chunked_registrations[fingerprint] = {
                'registration': registration, 'total_chunks': total_chunks,
                'deserialized_chunks': {}, 'deserialization_tasks': {},
                'chunk_digests': {}, 'finalize_lock': asyncio.Lock(),
                'finalizing': False, 'start_time': time.time(),
            }
            return {'status': 'success',
                    'message': f'Chunked registration initialized, expecting {total_chunks} chunks'}
        except Exception as exc:
            logger.error('Chunked registration header failed: %s', exc)
            return {'status': 'error', 'message': str(exc)}

    async def _handle_register_model_chunk(self, request: Dict) -> Dict:
        """Decode one staged chunk; finalization joins every accepted producer."""
        try:
            fingerprint = request['fingerprint']
            state = getattr(self, '_chunked_registrations', {}).get(fingerprint)
            if state is None:
                raise ValueError(f'Chunked registration not initialized for {fingerprint}')
            if state['finalizing']:
                raise ValueError('chunk upload is being finalized')
            total_chunks, chunk_id = request['total_chunks'], request['chunk_id']
            if type(total_chunks) is not int or total_chunks != state['total_chunks']:
                raise ValueError('chunk count differs from registration header')
            if type(chunk_id) is not int or not -1 <= chunk_id < total_chunks:
                raise ValueError('chunk_id is outside the registration range')
            if chunk_id == -1:
                architecture = request.get('architecture_data')
                if not isinstance(architecture, (bytes, bytearray)):
                    raise ValueError('binary architecture must be JSON bytes')
                architecture = bytes(architecture)
                old = state['registration']['architecture_data']
                if old is not None and old != architecture:
                    raise ValueError('architecture differs from staged registration')
                state['registration']['architecture_data'] = architecture
                return {'status': 'success', 'chunk_id': chunk_id}
            payload = request.get('chunk_data_binary')
            if not isinstance(payload, (bytes, bytearray)):
                raise ValueError('No chunk_data_binary provided (binary protocol required)')
            payload = bytes(payload)
            import hashlib
            digest = hashlib.sha256(payload).hexdigest()
            previous = state['deserialization_tasks'].get(chunk_id)
            if previous is not None:
                if not previous.done() or state['deserialized_chunks'].get(chunk_id) is not None:
                    if state['chunk_digests'][chunk_id] != digest:
                        raise ValueError('chunk identity reused with different bytes')
                    return {'status': 'success', 'chunk_id': chunk_id, 'total_chunks': total_chunks}

            async def deserialize():
                from djinn.core.weight_deserializer import deserialize_weights_binary
                try:
                    weights = await self._run_registration_cpu(deserialize_weights_binary, payload)
                    state['deserialized_chunks'][chunk_id] = weights
                except Exception as exc:
                    logger.error('Chunk %s deserialization failed: %s', chunk_id, exc)
                    state['deserialized_chunks'][chunk_id] = None

            state['chunk_digests'][chunk_id] = digest
            state['deserialization_tasks'][chunk_id] = asyncio.create_task(deserialize())
            return {'status': 'success', 'chunk_id': chunk_id, 'total_chunks': total_chunks}
        except Exception as exc:
            logger.error('Chunk registration failed: %s', exc)
            return {'status': 'error', 'message': str(exc)}

    async def _handle_register_model_finalize(self, request: Dict) -> Dict:
        """Publish complete offered state through the canonical registration owner.

        Upload state survives refusals, returned errors and exceptions. Nothing
        is reserialized or substituted with independently loaded hub weights.
        """
        try:
            fingerprint = request['fingerprint']
            state = getattr(self, '_chunked_registrations', {}).get(fingerprint)
            if state is None:
                raise ValueError(f'Chunked registration not initialized for {fingerprint}')
            async with state['finalize_lock']:
                if self._chunked_registrations.get(fingerprint) is not state:
                    if state.get('response', {}).get('status') == 'success':
                        return dict(state['response'])
                    raise ValueError('chunk upload was replaced before finalization')
                state['finalizing'] = True
                try:
                    registration = state['registration']
                    for key in registration:
                        if key in request and request[key] != registration[key]:
                            raise ValueError(f'finalization changes staged {key}')
                    # Accepted chunk tasks own their CPU work. Cancellation must
                    # join them before allowing upload replacement or retry.
                    from .completion_safe_launch import await_uninterruptibly
                    tasks = tuple(state['deserialization_tasks'].values())
                    if tasks:
                        await await_uninterruptibly(asyncio.gather(*tasks, return_exceptions=True))
                    chunks = state['deserialized_chunks']
                    missing = [index for index in range(state['total_chunks'])
                               if chunks.get(index) is None]
                    if missing:
                        raise ValueError(f'Missing or failed chunks: {missing}')
                    weights = {}
                    for index in range(state['total_chunks']):
                        chunk = chunks[index]
                        if weights.keys() & chunk.keys():
                            raise ValueError('state name occurs in more than one chunk')
                        weights.update(chunk)

                    # assign=True reconstruction may expose offered CPU storage
                    # to model load hooks. A failed hook must not turn a retry
                    # into registration of silently changed upload bytes. Keep a
                    # digest, not a second full payload or tensor image.
                    from .model_cache_v23 import digest_state_dict, full_content_mode
                    if any(not torch.is_tensor(value) or value.device.type != 'cpu'
                           for value in weights.values()):
                        raise ValueError('staged chunk state is no longer a CPU upload')
                    digest_mode = state.setdefault('content_digest_mode', full_content_mode())
                    digest = await self._run_registration_cpu(digest_state_dict, weights, digest_mode)
                    if state.setdefault('content_digest', digest) != digest:
                        raise ValueError('staged chunk state changed after an earlier finalization attempt')

                    from .model_registration import publish_concrete_registration
                    from .model_turnover import run_registration
                    async def publish(concrete_request):
                        # Use the same lock as binary/ghost registration. The
                        # placement wrapper must precede this lock on both paths.
                        lock = self._registration_locks.setdefault(fingerprint, asyncio.Lock())
                        async with lock:
                            return await publish_concrete_registration(
                                self, concrete_request, weights, state['start_time'])
                    response = await run_registration(self, registration, publish)
                    if response.get('status') == 'success':
                        state['response'] = dict(response)
                        del self._chunked_registrations[fingerprint]
                    return response
                finally:
                    state['finalizing'] = False
        except Exception as exc:
            logger.error('Chunked registration finalization failed: %s', exc, exc_info=True)
            return {'status': 'error', 'message': str(exc)}

    async def _heartbeat_loop(self):
        """Send periodic heartbeats to connected clients."""
        while self.is_running:
            try:
                # Send heartbeat to all connected clients
                await asyncio.sleep(30)  # Every 30 seconds
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Heartbeat error: {e}")
    
    async def _start_health_reporting(self):
        """Start health reporting to global fleet coordinator (Phase 3)."""
        try:
            # Check if global coordinator is enabled
            fleet_config = self._central_config.fleet
            if not fleet_config.enable_global_coordinator:
                logger.debug("Global fleet coordinator disabled, skipping health reporting")
                return
            
            # Get global coordinator from coordinator if available
            global_coordinator = None
            if self.coordinator and hasattr(self.coordinator, 'global_coordinator'):
                global_coordinator = self.coordinator.global_coordinator
            
            if not global_coordinator:
                logger.debug("Global coordinator not available, skipping health reporting")
                return
            
            # Get server address (host:port format)
            import socket
            hostname = socket.gethostname()
            server_address = f"{hostname}:{self.data_port}"
            
            # Create and start health reporter
            from ..fleet.server_reporter import ServerHealthReporter
            self._health_reporter = ServerHealthReporter(
                server_address=server_address,
                global_coordinator=global_coordinator,
                report_interval=30.0  # Report every 30 seconds
            )
            
            await self._health_reporter.start()
            logger.info(f"✅ Started health reporting to global coordinator")
        except Exception as e:
            logger.warning(f"⚠️  Failed to start health reporting: {e}")
            import traceback
            logger.debug(f"Traceback: {traceback.format_exc()}")

    async def _start_diagnostics_server(self) -> None:
        """Expose VMU metrics over a lightweight HTTP endpoint for experiments."""
        if os.getenv("GENIE_DISABLE_DIAGNOSTICS", "false").lower() == "true":
            logger.info("Diagnostics server disabled via GENIE_DISABLE_DIAGNOSTICS")
            return

        if self._diagnostics_server is not None:
            return

        metrics_port = getattr(self._central_config.network, "metrics_port", None)
        if not metrics_port:
            logger.debug("No diagnostics port configured; skipping diagnostics server")
            return

        host = os.getenv("GENIE_DIAGNOSTICS_HOST", "0.0.0.0")
        self._diagnostics_server = DiagnosticsServer(
            self._collect_vmu_metrics_snapshot,
            host=host,
            port=metrics_port,
        )

        try:
            await self._diagnostics_server.start()
        except OSError as exc:
            logger.warning("Failed to start diagnostics server on %s:%s: %s", host, metrics_port, exc)
            self._diagnostics_server = None

    async def _stop_diagnostics_server(self) -> None:
        if not self._diagnostics_server:
            return
        await self._diagnostics_server.stop()
        self._diagnostics_server = None

    def _collect_vmu_metrics_snapshot(self) -> Dict[str, Any]:
        """Observe existing owners; a metrics request never constructs one.

        Optional owner modules are not imported by this path. Their public peek
        methods return only an already published instance. Absence is explicit,
        and one unavailable provider does not hide other diagnostic data.
        """
        snapshot: Dict[str, Any] = {
            "node_id": self.node_id, "timestamp": time.time(),
            "status": "uninitialized", "vmu": {},
            "summary": self._summarize_vmu_metrics({}), "owners": {},
        }
        try:
            vmu = peek_vmu()
            snapshot["owners"]["vmu"] = "initialized" if vmu is not None else "uninitialized"
            if vmu is not None:
                metrics = vmu.get_metrics().to_dict()
                snapshot.update(status="ok", vmu=metrics,
                                summary=self._summarize_vmu_metrics(metrics))
        except Exception as exc:
            snapshot.update(status="error", error=str(exc))
            snapshot["owners"]["vmu"] = "error"

        semantic_metrics = {}
        providers = (
            ("activity_tracker", "djinn.server.semantic_idle_detector", "peek_activity_tracker", "get_stats"),
            ("swap_pool", "djinn.server.host_swap_pool_v2", "peek_swap_pool", "get_stats"),
            ("plan_cache", "djinn.server.meta_simulator", "peek_meta_simulator", "get_cache_stats"),
        )
        for name, module_name, peek_name, stats_name in providers:
            try:
                module = sys.modules.get(module_name)
                owner = getattr(module, peek_name)() if module is not None else None
                snapshot["owners"][name] = "initialized" if owner is not None else "uninitialized"
                if owner is not None:
                    value = getattr(owner, stats_name)()
                    if name == "plan_cache":
                        snapshot[name] = value
                    else:
                        semantic_metrics[name] = value
            except Exception as exc:
                snapshot["owners"][name] = "error"
                logger.debug("Could not observe %s metrics: %s", name, exc)
        snapshot["semantic_scheduler"] = semantic_metrics
        try:
            scheduler = getattr(self, "qos_scheduler", None)
            if scheduler is not None:
                snapshot["scheduler"] = {
                    "lifo_switches": scheduler.stats.get("lifo_switches", 0),
                    "lifo_scheduled": scheduler.stats.get("lifo_scheduled", 0),
                    "fifo_scheduled": scheduler.stats.get("fifo_scheduled", 0),
                    "max_concurrency": scheduler._max_concurrency,
                }
        except Exception as exc:
            snapshot["owners"]["scheduler"] = "error"
            logger.debug("Could not observe scheduler metrics: %s", exc)
        return snapshot

    @staticmethod
    def _summarize_vmu_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
        def pct(used: int, capacity: int) -> float:
            if not capacity:
                return 0.0
            return round((used / capacity) * 100.0, 2)

        summary = {
            "text_utilization_pct": pct(
                metrics.get("text_used_bytes", 0),
                metrics.get("text_capacity_bytes", 0),
            ),
            "data_utilization_pct": pct(
                metrics.get("data_reserved_bytes", 0),
                metrics.get("data_capacity_bytes", 0),
            ),
            "stack_utilization_pct": pct(
                metrics.get("stack_allocated_bytes", 0),
                metrics.get("stack_capacity_bytes", 0),
            ),
            "active_sessions": float(metrics.get("active_sessions", 0)),
            "models_loaded": float(metrics.get("models_loaded", 0)),
        }
        return summary

    async def _transfer_handler_loop(self):
        """Handle incoming transfer requests and execute operations."""
        while self.is_running:
            try:
                # Check for completed transfers from coordinator
                # In a real implementation, this would integrate with control_plane
                # to get notified of completed transfers

                # For now, we'll poll the coordinator for completed transfers
                # This is a simplified implementation - in practice you'd use callbacks
                if hasattr(self.coordinator, 'active_transfers'):
                    for transfer_id, transfer in list(self.coordinator.active_transfers.items()):
                        # Check if transfer is complete (simplified check)
                        # In practice, this would be handled by proper callbacks

                        # For demo purposes, we'll execute a simple operation on received tensors
                        try:
                            # Get received tensor (this would be implemented properly in coordinator)
                            # tensor = await self.coordinator.receive_tensor(transfer_id, transfer.metadata)

                            # Get operation from metadata
                            operation = transfer.metadata.get('operation', 'aten::relu')

                            # Execute operation (simplified - would need actual tensor)
                            print(f"Executing {operation} for transfer {transfer_id}")

                            # In a real implementation, you'd:
                            # 1. Receive the actual tensor
                            # 2. Execute the operation using the executor
                            # 3. Send the result back to the client

                        except Exception as e:
                            logger.error(f"Error executing operation for {transfer_id}: {e}")

                await asyncio.sleep(0.1)  # Small delay to avoid busy waiting
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Transfer handler error: {e}")

    async def _handle_operation_request(
        self,
        transfer_id: str,
        tensor_or_tensors,  # Can be single tensor or list of tensors
        metadata: Dict
    ):
        """
        Execute operation on received tensor(s) and send result back.

        This is called when a client sends a remote operation request.

        Args:
            transfer_id: Unique transfer identifier
            tensor_or_tensors: Single tensor or list of tensors from multi-tensor protocol
            metadata: Operation metadata
        """
        import traceback
        import numpy as np

        from .model_turnover import enabled as turnover_enabled
        profile = getattr(self, '_deployment_profile', None)
        if profile is not None and profile.name != "compatibility":
            raise RuntimeError("PROFILE_UNSUPPORTED: legacy transfer execution is outside this profile")
        if turnover_enabled():
            raise RuntimeError(
                "RING_TURNOVER_PROFILE_UNSUPPORTED: legacy tensor transfer execution "
                "is outside the selected ghost-model turnover profile")

        logger.info(f"OPERATION REQUEST: transfer_id={transfer_id}")
        logger.info(f"OPERATION REQUEST: metadata={metadata}")
        logger.info(f"OPERATION REQUEST: metadata keys={list(metadata.keys())}")

        operation = metadata.get('operation')
        result_id = metadata.get('result_id')
        source_node = metadata.get('source_node', 'unknown')

        # Use client_port if provided (more reliable than source_node)
        client_port = metadata.get('client_port')
        logger.debug(f"Received metadata keys: {list(metadata.keys())}")
        logger.debug(f"Original source_node: {source_node}")
        logger.debug(f"Client port from metadata: {client_port}")

        # Always try to use client_port if available, otherwise use hardcoded for testing
        client_port = metadata.get('client_port')
        logger.info(f"OPERATION REQUEST: transfer_id={transfer_id}")
        logger.info(f"OPERATION REQUEST: metadata={metadata}")
        logger.info(f"OPERATION REQUEST: metadata keys={list(metadata.keys())}")
        logger.info(f"OPERATION REQUEST: original source_node={source_node}")
        logger.info(f"OPERATION REQUEST: client_port={client_port}")

        # Always use the correct client port for localhost connections
        if ':' in source_node:
            client_ip = source_node.split(':')[0]
        else:
            client_ip = '127.0.0.1'  # localhost

        # Use client_port from metadata if available (preferred method)
        client_port = metadata.get('client_port')
        if client_port:
            source_node = f"{client_ip}:{client_port}"
            logger.info(f"OPERATION REQUEST: Using client_port {client_port} from metadata")
        else:
            # Fallback: use the same port as the server for localhost
            source_node = f"{client_ip}:{self.data_port}"
            logger.info(f"OPERATION REQUEST: No client_port in metadata, using server data port {self.data_port}")

        if not all([operation, result_id]):
            logger.warning(f"Missing critical metadata for {transfer_id}: op={operation}, result_id={result_id}")
            return

        try:
            # Handle both single and multi-tensor inputs
            if isinstance(tensor_or_tensors, list):
                tensors = tensor_or_tensors
                logger.info(f"🔧 Executing {operation} on {len(tensors)} tensors: {[t.shape for t in tensors]}")
            else:
                tensors = [tensor_or_tensors]
                logger.info(f"🔧 Executing {operation} on {tensor_or_tensors.shape}")

            # Create subgraph request for the executor
            subgraph_request = {
                'operations': [{
                    'op_id': 0,
                    'operation': operation,
                    'inputs': list(range(len(tensors))),  # Input indices
                    'kwargs': {}
                }],
                'output_id': 0,
                'semantic_metadata': {}  # Add basic semantic metadata
            }

            # Prepare input data dictionary
            input_data = {str(i): tensor for i, tensor in enumerate(tensors)}

            # Call executor with proper signature
            result, stats = await self.executor.execute(
                subgraph_request=subgraph_request,
                input_data=input_data,
                model_id=None,  # Single operation, no model context
                timeout=30.0
            )

            logger.info(f"📤 Sending result {result.shape} to {source_node}")

            # ✅ Send success result with result_id
            result_metadata = create_result_metadata(
                result_id=result_id,
                original_transfer=transfer_id,
                result=result
            ).to_dict()

            # ✅ FIX: Use client's listening port from metadata (not source_node)
            client_port = metadata.get('client_port')
            if client_port:
                # Get client IP from source_node or use localhost
                if ':' in source_node:
                    client_ip = source_node.split(':')[0]
                else:
                    client_ip = '127.0.0.1'  # localhost
                result_target = f"{client_ip}:{client_port}"
                logger.info(f"📤 Sending result {result.shape} to {result_target}")
            else:
                logger.error(f"Missing client_port in metadata for {transfer_id}")
                result_target = source_node
                logger.info(f"📤 Sending result {result.shape} to {result_target} (fallback)")

            # Send result back to client using the result transport
            success = await self.result_transport.send(
                result,
                target=result_target,  # ✅ Use correct target with client port
                transfer_id=result_id,
                metadata=result_metadata
            )

            if success:
                logger.info(f"✅ Result sent for {transfer_id}")
            else:
                logger.error(f"Failed to send result for {transfer_id}")

        except Exception as e:
            logger.error(f"❌ Operation execution failed: {e}")
            logger.error(traceback.format_exc())

            # ✅ Send error response to client
            error_metadata = create_error_metadata(
                result_id=result_id,
                original_transfer=transfer_id,
                error=e
            ).to_dict()

            # Send empty tensor with error metadata
            error_tensor = torch.zeros(0)

            try:
                # ✅ FIX: Use same client port routing for error responses
                client_port = metadata.get('client_port')
                if client_port:
                    if ':' in source_node:
                        client_ip = source_node.split(':')[0]
                    else:
                        client_ip = '127.0.0.1'
                    error_target = f"{client_ip}:{client_port}"
                else:
                    error_target = source_node

                await self.result_transport.send(
                    error_tensor,
                    target=error_target,  # ✅ Use correct target for errors too
                    transfer_id=result_id,
                    metadata=error_metadata
                )
                logger.info(f"📤 Error response sent for {transfer_id}")
            except Exception as send_error:
                logger.error(f"Failed to send error response: {send_error}")


def main():
    """CLI entry point for Djinn server."""
    import argparse

    parser = argparse.ArgumentParser(description="Djinn disaggregated GPU server")
    parser.add_argument("--node-id", required=True, help="Unique server identifier")
    parser.add_argument("--control-port", type=int, default=5555, help="Control plane port")
    parser.add_argument("--data-port", type=int, default=5556, help="Data plane port")
    parser.add_argument("--gpus", nargs="*", type=int, help="GPU indices to use (default: all)")
    parser.add_argument("--no-dpdk", action="store_true", help="Disable DPDK (use TCP only)")

    args = parser.parse_args()

    # Create config (can be None to use centralized defaults)
    config = ServerConfig(
        node_id=args.node_id if args.node_id else None,
        control_port=args.control_port if args.control_port != 5555 else None,
        data_port=args.data_port if args.data_port != 5556 else None,
        gpu_indices=args.gpus,
        prefer_dpdk=not args.no_dpdk if args.no_dpdk else None,
        tcp_fallback=True
    )

    # Start server
    async def run_server():
        server = DjinnServer(config)
        success = await server.start()
        if not success:
            exit(1)

        try:
            # Keep server running
            while True:
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            await server.stop()

    # Run server
    asyncio.run(run_server())


if __name__ == "__main__":
    main()
