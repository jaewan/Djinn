"""CUDA-graph replay for repeated activation-patch forwards (study prototype).

Opt-in with DJINN_GRAPH_REPLAY=1; the server additionally passes
the current placement lease only for requests whose output KV is never used
(no prefill/decode phase, no session KV, no probe, no borrowed or placement-
preserving patch, no continuation).

A placement keys its graphs by device, input shape and dtype, and patch signature.
The first request for a key runs eagerly with the ordinary ActivationSession hooks. An observer
records each patched module's live activation shape.  The second request captures
one CUDA graph of the whole forward with plain static patch hooks that perform
the same out-of-place clone + index_put as the eager hook.  Later requests:

  * enter the ActivationSession as usual (module claims, version checks),
  * detach its Python hooks (they would never run during replay anyway),
  * borrow every patch source through the session's own ``_patch_source`` and
    apply the eager hook's checks against the recorded activation shape,
  * copy sources and inputs into the graph's static buffers on the exec stream,
  * replay.

The returned output aliases the graph's static logits.  The caller restricts
the path to compact last-row responses, whose only consumer is the D2H copy
issued on the same stream before the next replay can be enqueued.

The prototype uses resident FP32 GPT-2 with SDPA. A placement owns its graph
pool until retirement. Cold capture is skipped while other turns have resident
or pending KV. The private allocator has no hard byte cap.
"""
from __future__ import annotations

import contextlib
import logging
import os
import threading
import weakref

import torch

from .activation_hooks import (ActivationDirectiveError, _normalize_positions, _position_index, _replace,
                               _resolve_module, _select)

logger = logging.getLogger(__name__)
_LOCK = threading.Lock()
_LIVE_ENTRIES = weakref.WeakSet()
_MAX_ENTRIES = int(os.environ.get("DJINN_GRAPH_REPLAY_MAX", "64"))


def _shared_pool(pools, device):
    """One private pool per placement and device for all its graphs.

    Safe for this use: each graph's outputs stay referenced by its entry, so
    the allocator never hands them to another graph, and intermediates are
    dead once a replay completes. Replays are serialized on one stream.
    """
    with _LOCK:
        pool = pools.get(device)
        if pool is None:
            pool = pools[device] = torch.cuda.graph_pool_handle()
        return pool


_SIDE = {}


def _capture_stream(model, static_ids, stream):
    """A per-device capture stream, warmed once so cuBLAS has a workspace for it."""
    device = static_ids.device
    with _LOCK:
        side = _SIDE.get(device)
        if side is not None:
            return side
        side = torch.cuda.Stream(device=device)
    side.wait_stream(stream)
    with torch.cuda.stream(side):
        model(input_ids=static_ids, use_cache=False)   # warm-up, outside any capture
    stream.wait_stream(side)
    with _LOCK:
        _SIDE[device] = side
    return side


def enabled() -> bool:
    return os.environ.get("DJINN_GRAPH_REPLAY") == "1"


class _Entry:
    __slots__ = ("__weakref__", "pools", "seen", "shapes", "output_type", "graph", "static_ids",
                 "static_sources", "index_tensors", "static_logits", "pool", "failed")

    def __init__(self, pools):
        self.pools = pools
        self.seen = 0
        self.shapes = None          # module path -> (shape, dtype, device) observed eagerly
        self.output_type = None
        self.graph = None
        self.static_ids = None
        self.static_sources = None  # list aligned with patch directives
        self.index_tensors = None
        self.static_logits = None
        self.pool = None
        self.failed = False


def _patch_signature(directives):
    if not directives or directives.get("capture"):
        return None
    patches = directives.get("patch") or []
    if not isinstance(patches, list) or not patches:
        return None
    signature = []
    for directive in patches:
        positions = directive.get("positions")
        if (not isinstance(positions, (list, tuple)) or not positions
                or not all(type(p) is int for p in positions)):
            return None
        signature.append((str(directive.get("module")), int(directive.get("output_index", 0)),
                          tuple(positions)))
    return tuple(signature)


def _placement_entry(record, key, allow_capture):
    # Unregister and clear refuse while this placement's completion-safe borrow is live.
    with _LOCK:
        entries = record.get('activation_graphs')
        entry = entries.get(key) if entries else None
        if entry is None:
            if not allow_capture or len(_LIVE_ENTRIES) >= _MAX_ENTRIES:
                return None
            entry = _Entry(record.setdefault('activation_graph_pools', {}))
            record.setdefault('activation_graphs', {})[key] = entry
            _LIVE_ENTRIES.add(entry)
        if entry.failed or (entry.graph is None and not allow_capture):
            return None
        return key, entry


def plan(placement, model, prepared_inputs, gpu_inputs, directives, *, compact_last_logits, compact_choice_ids):
    """Return the cache entry and key to use for this request, or None for the eager path."""
    if not compact_last_logits or compact_choice_ids is not None:
        return None
    signature = _patch_signature(directives)
    if signature is None:
        return None
    if set(gpu_inputs) - {"input_ids", "attention_mask"} or "input_ids" not in gpu_inputs:
        return None
    ids = gpu_inputs["input_ids"]
    if not torch.is_tensor(ids) or ids.device.type != "cuda" or ids.dim() != 2:
        return None
    from transformers import GPT2LMHeadModel
    from .gpu_reservation import get_gpu_reservation_controller
    from .gpu_serialization import gpu_serialization_enabled

    if (type(model) is not GPT2LMHeadModel or model.training or not gpu_serialization_enabled()
            or model.dtype != torch.float32 or model.device != ids.device
            or model.config._attn_implementation != 'sdpa'):
        return None
    placement.validate()
    record = placement.record
    if record['model'] is not model or record['registration'] is not None:
        return None
    mask = prepared_inputs.get("attention_mask")
    if mask is not None:
        # Host-side check: the CPU copy is what arrived on the wire.
        if not torch.is_tensor(mask) or mask.device.type != "cpu" or mask.shape != ids.shape \
                or not bool((mask == 1).all()):
            return None
    key = (ids.device, tuple(ids.shape), ids.dtype, signature)
    return _placement_entry(record, key, not get_gpu_reservation_controller().has_stateful_commitments())


@contextlib.contextmanager
def observe(model, key_entry):
    """Eager first sight: record each patched module's live (patched) activation shape."""
    key, entry = key_entry
    shapes = {}
    handles = []
    try:
        for module_path, index, _ in key[3]:
            module = _resolve_module(model, module_path)

            def hook(_m, _a, output, module_path=module_path, index=index):
                activation = _select(output, index)
                shapes[module_path] = (tuple(activation.shape), activation.dtype, activation.device)
            handles.append(module.register_forward_hook(hook))
        yield
        if len(shapes) == len(key[3]):
            entry.shapes = shapes
        entry.seen += 1
    finally:
        for handle in handles:
            handle.remove()


def captured(key_entry) -> bool:
    _, entry = key_entry
    return entry.graph is not None and not entry.failed


def ready_for_graph(key_entry) -> bool:
    _, entry = key_entry
    return entry.shapes is not None and not entry.failed


def _stage_sources(session, key, entry):
    """Borrow and validate every patch source exactly as the eager hook would, copy to static buffers."""
    store = session._resolved_store()
    patches = session._directives.get("patch") or []
    with contextlib.ExitStack() as borrows:
        for i, directive in enumerate(patches):
            module_path, index, positions_spec = key[3][i]
            if "expected_version" in directive:
                session._mark_conditional_module(module_path)
            shape, dtype, device = entry.shapes[module_path]
            positions = _normalize_positions(list(positions_spec), shape[-2], f"patch {module_path}")
            state_id = directive.get("state_id")
            value_name = directive.get("value")
            if value_name is not None:
                state_id = f"<inline:{value_name}>"
            source = borrows.enter_context(session._patch_source(
                store, state_id, directive.get("session_id"), value_name, directive.get("expected_version")))
            if source.dtype != dtype:
                raise ActivationDirectiveError(
                    f"patch source for {module_path} is {source.dtype} but the live activation is {dtype}")
            if source.device != device:
                raise ActivationDirectiveError(
                    f"patch source for {module_path} is on {source.device} but the activation is on {device}")
            if source.dim() != 3 or source.shape[0] != shape[0] or source.shape[-1] != shape[-1]:
                raise ActivationDirectiveError(
                    f"patch source for {module_path} has shape {tuple(source.shape)}, "
                    f"incompatible with activation {shape}")
            if source.shape[-2] != len(positions) and source.shape[-2] <= max(positions):
                raise ActivationDirectiveError(
                    f"patch source at {module_path} has sequence length {source.shape[-2]}")
            indexed = source.shape[-2] != len(positions)
            value = source[:, _position_index(positions, source.device), :] if indexed else source
            entry.static_sources[i].copy_(value)
            if "expected_version" in directive:
                session._reads.append({"state_id": state_id, "version": directive["expected_version"]})


def run(model, gpu_inputs, session, key_entry, stream):
    """Run this request's forward from the graph; capture it first if needed."""
    key, entry = key_entry
    # The session's own hooks must not fire during capture; replay never runs them.
    for handle in session._handles:
        handle.remove()
    ids = gpu_inputs["input_ids"]
    debug = os.environ.get("DJINN_GRAPH_REPLAY_DEBUG") == "1"
    step = "stage"
    try:
        if debug:
            _check(stream, "before")
        if entry.graph is None:
            step = "capture"
            _capture(model, ids, session, key, entry, stream)
            if debug:
                _check(stream, "capture")
        else:
            _stage_sources(session, key, entry)
            entry.static_ids.copy_(ids)
            if debug:
                _check(stream, "stage")
        step = "replay"
        entry.graph.replay()
        if debug:
            _check(stream, "replay")
    except Exception:
        logger.exception("graph replay failed at %s (key layer=%s, thread=%s)",
                         step, key[3], threading.current_thread().name)
        raise
    return entry.output_type(logits=entry.static_logits)


_CUDART = None


def _check(stream, where):
    global _CUDART
    if _CUDART is None:
        import ctypes
        import glob
        lib = glob.glob(os.path.join(os.path.dirname(torch.__file__), "..", "nvidia",
                                     "cuda_runtime", "lib", "libcudart.so.*"))
        _CUDART = ctypes.CDLL(lib[0]) if lib else ctypes.CDLL("libcudart.so")
    torch.cuda.synchronize()
    error = _CUDART.cudaGetLastError()
    if int(error) != 0:
        raise RuntimeError(f"graph replay: pending CUDA error {error} detected at {where}")


def _capture(model, ids, session, key, entry, stream):
    patches = key[3]
    statics, indices = [], []
    # Allocate static sources from the first staged borrow so shapes match the request.
    store = session._resolved_store()
    directives = session._directives.get("patch") or []
    with contextlib.ExitStack() as borrows:
        for i, (module_path, index, positions_spec) in enumerate(patches):
            directive = directives[i]
            shape, dtype, device = entry.shapes[module_path]
            positions = _normalize_positions(list(positions_spec), shape[-2], f"patch {module_path}")
            if "expected_version" in directive:
                session._mark_conditional_module(module_path)
            value_name = directive.get("value")
            state_id = f"<inline:{value_name}>" if value_name is not None else directive.get("state_id")
            source = borrows.enter_context(session._patch_source(
                store, state_id, directive.get("session_id"), value_name, directive.get("expected_version")))
            if (source.dtype != dtype or source.device != device or source.dim() != 3
                    or source.shape[0] != shape[0] or source.shape[-1] != shape[-1]
                    or (source.shape[-2] != len(positions) and source.shape[-2] <= max(positions))):
                raise ActivationDirectiveError(f"patch source for {module_path} does not fit {shape}")
            value = (source[:, _position_index(positions, source.device), :]
                     if source.shape[-2] != len(positions) else source)
            statics.append(value.clone(memory_format=torch.contiguous_format))
            indices.append(torch.tensor(positions, device=device, dtype=torch.long))
            if "expected_version" in directive:
                session._reads.append({"state_id": state_id, "version": directive["expected_version"]})
    static_ids = ids.clone()
    handles = []
    try:
        for (module_path, index, _), static, idx in zip(patches, statics, indices):
            module = _resolve_module(model, module_path)

            def hook(_m, _a, output, index=index, static=static, idx=idx):
                activation = _select(output, index)
                patched = activation.clone(memory_format=torch.contiguous_format)
                patched[:, idx, :] = static
                return _replace(output, index, patched)
            handles.append(module.register_forward_hook(hook))
        graph = torch.cuda.CUDAGraph()
        pool = _shared_pool(entry.pools, static_ids.device)
        # Capture on a private side stream, never on the exec stream. Other
        # threads keep using the exec stream during a capture: the event loop
        # frees the previous response's pinned buffer after the GPU guard is
        # released, and the host allocator then records an event on the stream
        # the D2H used. Recorded on a capturing stream, that event joins the
        # capture instead of being recorded, and the allocator's next query of
        # it fails ("invalid argument") on a later D2H.
        # The raw capture API: torch.cuda.graph() would also run gc.collect(),
        # a device synchronize and empty_cache() on every capture (~90 ms here).
        side = _capture_stream(model, static_ids, stream)
        try:
            side.wait_stream(stream)
            with torch.cuda.stream(side):
                graph.capture_begin(pool=pool, capture_error_mode="thread_local")
                try:
                    output = model(input_ids=static_ids, use_cache=False)
                finally:
                    graph.capture_end()
            stream.wait_stream(side)
        except Exception:
            entry.failed = True
            raise
    finally:
        for handle in handles:
            handle.remove()
    entry.graph, entry.pool, entry.static_ids = graph, pool, static_ids
    entry.static_sources, entry.index_tensors = statics, indices
    entry.static_logits = output.logits
    entry.output_type = type(output)
