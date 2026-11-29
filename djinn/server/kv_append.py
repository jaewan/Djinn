"""Append session KV into reserved capacity instead of torch.cat copies.

transformers 4.44.2's DynamicCache.update replaces every layer's key/value with a
``torch.cat`` result. Djinn lends each request a private wrapper whose layer
tensors are shared with the authoritative cache (so a failed or refused step
leaves the session unchanged), which means the old tensors stay alive until the
step is published: every decode step transiently holds a second full copy of
the session's KV.

Here a layer tensor may be a *sequence-prefix view*: a dense ``[B, H, C, D]``
buffer, of which the logical tensor is ``[:, :, :L, :]`` (``C >= L``). A request's
append writes its new tokens into ``[L:L+n]``, beyond the authoritative view, and
returns the longer view ``[:L+n]``; nothing is copied, and the authoritative
cache still sees exactly ``L`` tokens until the step is published. Only when the
reserved capacity runs out is a larger buffer allocated (``L+n+chunk``), and that
growth is the step's only transient; ``growth_bytes`` predicts it exactly so
admission can reserve it.

Safety relies on properties the runtime already enforces: one outstanding
request per session (V1), the session operation gate serializing execution,
park and restore, and buffers that belong to exactly one session. Only buffers
this module allocated ever receive in-place writes beyond a tensor's length.
"""
import os
from typing import Optional

import torch

ENV = "DJINN_KV_APPEND_CHUNK_TOKENS"
DEFAULT_CHUNK = 128


def chunk_tokens() -> int:
    try:
        value = int(os.environ.get(ENV, DEFAULT_CHUNK))
    except (TypeError, ValueError):
        value = DEFAULT_CHUNK
    return max(0, value)


def enabled() -> bool:
    return chunk_tokens() > 0


def prefix_capacity(tensor: torch.Tensor) -> Optional[int]:
    """Sequence capacity C if ``tensor`` is a prefix view of a dense [B,H,C,D] buffer.

    A dense contiguous tensor is its own prefix view (C == L). None for any other
    layout (e.g. a transposed projection output); such tensors are never written
    in place.
    """
    if not torch.is_tensor(tensor) or tensor.ndim != 4 or tensor.storage_offset() != 0:
        return None
    b, h, length, d = tensor.shape
    s0, s1, s2, s3 = tensor.stride()
    if d == 0 or s3 != 1 or s2 != d or s1 % d:
        return None
    capacity = s1 // d
    if capacity < length:
        return None
    if b > 1 and s0 != h * capacity * d:
        return None
    # The storage must be exactly this one buffer: no sharing, no extra bytes.
    if tensor.untyped_storage().nbytes() != b * h * capacity * d * tensor.element_size():
        return None
    return capacity


def is_prefix_view(tensor: torch.Tensor) -> bool:
    capacity = prefix_capacity(tensor)
    return capacity is not None and capacity > tensor.shape[-2]


def allocate_prefix(shape, dtype, device, slack: Optional[int] = None) -> torch.Tensor:
    """A [B,H,L,D] prefix view of a new dense buffer with ``slack`` spare tokens."""
    b, h, length, d = shape
    spare = chunk_tokens() if slack is None else max(0, slack)
    buffer = torch.empty((b, h, length + spare, d), dtype=dtype, device=device)
    return buffer[:, :, :length, :]


def _append(current: Optional[torch.Tensor], new: torch.Tensor) -> torch.Tensor:
    n = new.shape[-2]
    if current is None:
        out = allocate_prefix(new.shape, new.dtype, new.device)
        out.copy_(new)
        return out
    length = current.shape[-2]
    capacity = prefix_capacity(current)
    if capacity is not None and length + n <= capacity:
        tail = current.as_strided((current.shape[0], current.shape[1], n, current.shape[3]),
                                  current.stride(), length * current.stride(2))
        tail.copy_(new)
        return current.as_strided((current.shape[0], current.shape[1], length + n, current.shape[3]),
                                  current.stride(), 0)
    grown = allocate_prefix((current.shape[0], current.shape[1], length + n, current.shape[3]),
                            current.dtype, current.device)
    grown[:, :, :length].copy_(current)
    grown[:, :, length:].copy_(new)
    return grown


def append_update(self, key_states, value_states, layer_idx, cache_kwargs=None):
    """Drop-in for DynamicCache.update on a request-private wrapper."""
    if layer_idx == 0:
        self._seen_tokens += key_states.shape[-2]
    if len(self.key_cache) <= layer_idx:
        self.key_cache.append(_append(None, key_states))
        self.value_cache.append(_append(None, value_states))
    else:
        self.key_cache[layer_idx] = _append(self.key_cache[layer_idx], key_states)
        self.value_cache[layer_idx] = _append(self.value_cache[layer_idx], value_states)
    return self.key_cache[layer_idx], self.value_cache[layer_idx]


append_update.__djinn_kv_append__ = True


def is_append_update(function) -> bool:
    return getattr(function, "__djinn_kv_append__", False) is True


def growth_bytes(cache, new_tokens: int) -> int:
    """Exact bytes a step appending ``new_tokens`` will newly allocate for KV.

    Zero when every layer has reserved capacity. For a cache without layers
    (first prefill) the new buffers are allocated by the forward and counted by
    the caller's workspace observation instead; return 0 here.
    """
    if not enabled() or cache is None or new_tokens <= 0:
        return 0
    keys = getattr(cache, "key_cache", None)
    values = getattr(cache, "value_cache", None)
    if keys is None:
        pairs = cache if isinstance(cache, (tuple, list)) else ()
        tensors = [t for pair in pairs for t in pair]
    else:
        tensors = list(keys) + list(values)
    total = 0
    for tensor in tensors:
        if not torch.is_tensor(tensor) or tensor.ndim != 4:
            continue
        length = tensor.shape[-2]
        capacity = prefix_capacity(tensor)
        if capacity is not None and length + new_tokens <= capacity:
            continue
        b, h, _, d = tensor.shape
        total += b * h * (length + new_tokens + chunk_tokens()) * d * tensor.element_size()
    return total


def resident_bytes(cache) -> int:
    """Physical bytes held by a cache, counting reserved capacity."""
    keys = getattr(cache, "key_cache", None)
    tensors = (list(keys) + list(cache.value_cache)) if keys is not None else \
        [t for pair in (cache or ()) for t in pair]
    seen, total = set(), 0
    for tensor in tensors:
        if torch.is_tensor(tensor):
            storage = tensor.untyped_storage()
            if storage._cdata not in seen:
                seen.add(storage._cdata)
                total += storage.nbytes()
    return total


def _cache_tensors(cache):
    if cache is None:
        return []
    keys = getattr(cache, "key_cache", None)
    if keys is not None:
        return list(keys) + list(getattr(cache, "value_cache", []))
    if isinstance(cache, (tuple, list)):
        return [t for pair in cache if isinstance(pair, (tuple, list)) for t in pair]
    return []


def kv_tokens(cache) -> int:
    """Sequence length of a cache (0 when absent)."""
    tensors = [t for t in _cache_tensors(cache) if torch.is_tensor(t) and t.ndim == 4]
    return int(tensors[0].shape[-2]) if tensors else 0


def storage_set(cache) -> set:
    return {t.untyped_storage()._cdata for t in _cache_tensors(cache) if torch.is_tensor(t)}


def resident_bytes_of(cache, exclude=frozenset()) -> int:
    seen, total = set(exclude), 0
    for tensor in _cache_tensors(cache):
        if torch.is_tensor(tensor):
            storage = tensor.untyped_storage()
            if storage._cdata not in seen:
                seen.add(storage._cdata)
                total += storage.nbytes()
    return total
