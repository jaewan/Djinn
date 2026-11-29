"""KV layout helpers and conservative preflight estimates.

The experimental append helpers below do not establish exclusive ownership and
must not be installed on live request caches. Live requests use the stock
copy-on-write DynamicCache update. Estimates cover known KV allocation geometry,
not arbitrary forward workspace, allocator fragmentation or future requests.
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
    # This checks extent only; it cannot prove that no other tensor aliases it.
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
    """Experimental in-place update; callers must separately prove ownership."""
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


def growth_bytes(cache, new_tokens: int, *, model=None, batch_size: int = 1,
                 generation_steps: int = 1) -> Optional[int]:
    """Estimate additional KV allocations for the stock copy-on-write path.

    Sum the full new KV image for each possible forward; this deliberately
    overestimates a generation loop that releases intermediate images. Return
    None for unknown geometry instead of presenting an unknown as zero. The
    first-prefill estimate is configuration-based and does not certify an
    arbitrary model's forward memory or the entire request will fit.
    """
    if (type(new_tokens) is not int or new_tokens <= 0
            or type(generation_steps) is not int or generation_steps <= 0
            or type(batch_size) is not int or batch_size <= 0):
        return None
    tensors = _cache_tensors(cache)
    if tensors:
        if any(not torch.is_tensor(t) or t.ndim != 4 or t.shape[-2] <= 0
               for t in tensors):
            return None
        lengths = {int(t.shape[-2]) for t in tensors}
        if len(lengths) != 1:
            return None
        old_length = lengths.pop()
        bytes_per_token = sum(int(t.shape[0]) * int(t.shape[1]) * int(t.shape[3])
                              * t.element_size() for t in tensors)
    else:
        if (cache is not None and not isinstance(cache, (tuple, list))
                and not (getattr(cache, 'key_cache', None) == []
                         and getattr(cache, 'value_cache', None) == [])):
            return None
        config = getattr(model, 'config', None)
        layers = getattr(config, 'num_hidden_layers', getattr(config, 'n_layer', None))
        heads = getattr(config, 'num_attention_heads', None)
        kv_heads = getattr(config, 'num_key_value_heads', heads)
        width = getattr(config, 'head_dim', None)
        hidden = getattr(config, 'hidden_size', None)
        if width is None and type(hidden) is int and type(heads) is int and heads > 0:
            width = hidden // heads if hidden % heads == 0 else None
        if any(type(x) is not int or x <= 0 for x in (layers, heads, kv_heads, width)):
            return None
        try:
            dtype = next(model.parameters()).dtype
            element_size = torch.empty((), dtype=dtype).element_size()
        except (AttributeError, StopIteration, TypeError, RuntimeError):
            return None
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            return None
        old_length = 0
        bytes_per_token = 2 * layers * batch_size * kv_heads * width * element_size
    # First forward consumes new_tokens; subsequent generation forwards consume
    # one each. Count every output image even when intermediates may be freed.
    total_lengths = (generation_steps * (old_length + new_tokens)
                     + generation_steps * (generation_steps - 1) // 2)
    return bytes_per_token * total_lengths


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
