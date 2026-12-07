"""KV append into reserved capacity, with an ownership tag and a write extent.

transformers 4.44.2's DynamicCache.update replaces each layer with a torch.cat
result. A request-private wrapper sharing the authoritative tensors therefore
holds a second full copy of the session's KV on every decode step until the step
is published. Appending into reserved capacity beyond the authoritative length
avoids that copy, but geometry alone proves nothing. An append writes in place
only when, atomically at write time,

* the tensor is a view this module returned (an ownership tag shared by every
  view of one buffer; an external slice, a copy or a foreign tensor has none),
* the tokens fit the buffer's reserved capacity, and
* the view's length equals the buffer's extent: the furthest position any view
  has ever written. Positions beyond a view's length may then hold no one's
  data, so no live cache (a published candidate, a second candidate, or an
  aliased key/value view) can observe the write. The extent never shrinks, so
  a buffer whose extension was abandoned is never written again in place.

Otherwise the append copies into a fresh owned buffer (the stock torch.cat
cost), whose extent is its own length, so the candidate's later appends qualify.
The update is bound through a weak reference (no wrapper/tensor reference
cycle). Writes go only to positions at or beyond the authoritative length, so a
failed or refused step leaves the session unchanged. Estimates cover known KV
allocation geometry, not arbitrary forward workspace, allocator fragmentation
or future requests.
"""
import os
import threading
import weakref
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
    if not torch.is_tensor(tensor) or tensor.ndim != 4:
        return None
    return _prefix_capacity(tensor, tensor.shape, tensor.element_size())


def _prefix_capacity(tensor, shape, element_size, storage_bytes=None):
    if tensor.storage_offset() != 0:
        return None
    b, h, length, d = shape
    s0, s1, s2, s3 = tensor.stride()
    if d == 0 or s3 != 1 or s2 != d or s1 % d:
        return None
    capacity = s1 // d
    if capacity < length:
        return None
    if b > 1 and s0 != h * capacity * d:
        return None
    # This checks extent only; it cannot prove that no other tensor aliases it.
    if storage_bytes is None:
        storage_bytes = tensor.untyped_storage().nbytes()
    if storage_bytes != b * h * capacity * d * element_size:
        return None
    return capacity


def is_prefix_view(tensor: torch.Tensor) -> bool:
    capacity = prefix_capacity(tensor)
    return capacity is not None and capacity > tensor.shape[-2]


_OWNED = "_djinn_kv_append_buffer"


class _BufferRecord:
    """Shared by every view of one buffer this module allocated."""
    __slots__ = ("extent", "__weakref__")

    def __init__(self, extent: int):
        self.extent = int(extent)  # furthest token position ever written


_CLAIM = threading.Lock()


def _tag(view: torch.Tensor, record: "_BufferRecord") -> torch.Tensor:
    setattr(view, _OWNED, record)
    return view


def buffer_record(tensor) -> Optional[_BufferRecord]:
    record = getattr(tensor, _OWNED, None)
    return record if isinstance(record, _BufferRecord) else None


def is_owned(tensor) -> bool:
    """Allocated by this module (tag present) and still a valid prefix layout."""
    return buffer_record(tensor) is not None and prefix_capacity(tensor) is not None


def allocate_prefix(shape, dtype, device, slack: Optional[int] = None) -> torch.Tensor:
    """A [B,H,L,D] prefix view of a new dense buffer with ``slack`` spare tokens."""
    b, h, length, d = shape
    spare = chunk_tokens() if slack is None else max(0, slack)
    buffer = torch.empty((b, h, length + spare, d), dtype=dtype, device=device)
    return _tag(buffer[:, :, :length, :], _BufferRecord(length))


def _claim(current: torch.Tensor, n: int) -> Optional[_BufferRecord]:
    """Atomically extend ``current``'s buffer by ``n`` tokens if that is safe."""
    record = buffer_record(current)
    capacity = prefix_capacity(current)
    if record is None or capacity is None:
        return None
    length = current.shape[-2]
    with _CLAIM:
        if record.extent != length or length + n > capacity:
            return None
        record.extent = length + n
    return record


class InPlaceAppendUnavailable(RuntimeError):
    """A caller that reserved no replacement storage must re-enter admission."""


def append_in_place(current: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    if current is None:
        raise InPlaceAppendUnavailable("no owned prefix")
    return _append(current, new, in_place_only=True)


def _append(current: Optional[torch.Tensor], new: torch.Tensor, *, in_place_only=False) -> torch.Tensor:
    n = new.shape[-2]
    if current is None:
        out = allocate_prefix(new.shape, new.dtype, new.device)
        out.copy_(new)
        return out
    length = current.shape[-2]
    record = _claim(current, n)
    if record is not None:
        tail = current.as_strided((current.shape[0], current.shape[1], n, current.shape[3]),
                                  current.stride(), length * current.stride(2))
        tail.copy_(new)
        return _tag(current.as_strided((current.shape[0], current.shape[1], length + n, current.shape[3]),
                                       current.stride(), 0), record)
    if in_place_only:
        raise InPlaceAppendUnavailable("prefix capacity or write extent changed")
    grown = allocate_prefix((current.shape[0], current.shape[1], length + n, current.shape[3]),
                            current.dtype, current.device)
    grown[:, :, :length].copy_(current)
    grown[:, :, length:].copy_(new)
    return grown


def append_update(self, key_states, value_states, layer_idx, cache_kwargs=None):
    """DynamicCache.update into Djinn-owned buffers (see module docstring)."""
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


class AppendUpdate:
    """Instance-level DynamicCache.update bound by weak reference (no cycle)."""
    __djinn_kv_append__ = True
    __slots__ = ("_target", "__weakref__")

    def __init__(self, cache):
        self._target = weakref.ref(cache)

    def target(self):
        return self._target()

    def __call__(self, key_states, value_states, layer_idx, cache_kwargs=None):
        cache = self._target()
        if cache is None:
            raise RuntimeError("KV append update outlived its cache")
        return append_update(cache, key_states, value_states, layer_idx, cache_kwargs)


def is_append_update(function) -> bool:
    return getattr(function, "__djinn_kv_append__", False) is True


def bound_append(cache) -> bool:
    """True if ``cache`` carries an AppendUpdate bound to itself."""
    update = getattr(cache, "__dict__", {}).get("update")
    return isinstance(update, AppendUpdate) and update.target() is cache


def writable_in_place(tensor) -> bool:
    """True if an append to ``tensor`` would currently go in place (no claim)."""
    record = buffer_record(tensor)
    return (record is not None and prefix_capacity(tensor) is not None
            and record.extent == tensor.shape[-2])


def lend(private) -> bool:
    """Install the append update on the request-private wrapper ``private``.

    Safety does not depend on anything checked here: every append re-checks
    ownership, capacity and extent atomically. Returns False when disabled.
    """
    if not enabled():
        return False
    private.update = AppendUpdate(private)
    return True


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
    if bound_append(cache):
        return _append_growth_bytes(cache, new_tokens, generation_steps,
                                    model=model, batch_size=batch_size)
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


def _model_bytes_per_token(model, batch_size):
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
    return 2 * layers * batch_size * kv_heads * width * element_size


def _append_growth_bytes(cache, first_tokens: int, steps: int, *, model=None,
                         batch_size: int = 1) -> Optional[int]:
    """Exact bytes the append path allocates: simulate ``_append`` per tensor.

    The first forward appends ``first_tokens``; each further generation step
    appends one token. An append that does not fit allocates (length + n + chunk).
    A fresh cache allocates (first_tokens + chunk) per tensor on its first append.
    """
    chunk = chunk_tokens()
    appends = [first_tokens] + [1] * (steps - 1)
    tensors = _cache_tensors(cache)
    if not tensors:
        per_token = _model_bytes_per_token(model, batch_size)
        if per_token is None:
            return None
        length, capacity = first_tokens, first_tokens + chunk
        total = per_token * capacity
        for n in appends[1:]:
            if length + n > capacity:
                capacity = length + n + chunk
                total += per_token * capacity
            length += n
        return total
    # Replay the update order (each step: layer 0 key, value, layer 1 ...)
    # against simulated extents, so aliased or stale views copy as they will.
    keys, values = list(cache.key_cache), list(cache.value_cache)
    order = [t for pair in zip(keys, values) for t in pair]
    if any(not torch.is_tensor(t) or t.ndim != 4 for t in order):
        return None
    state, extents = [], {}
    for tensor in order:
        record = buffer_record(tensor)
        capacity = prefix_capacity(tensor)
        owned_view = record is not None and capacity is not None
        if owned_view:
            extents.setdefault(id(record), record.extent)
        b, h, length, d = tensor.shape
        state.append([length, capacity if owned_view else None,
                      id(record) if owned_view else None, b * h * d * tensor.element_size()])
    total = 0
    for n in appends:
        for item in state:
            length, capacity, key, per_token = item
            if (key is not None and extents[key] == length and length + n <= capacity):
                extents[key] = length + n
            else:
                capacity = length + n + chunk
                key = object()
                extents[key] = length + n
                total += per_token * capacity
            item[:] = [length + n, capacity, key, per_token]
    return total


class KVGrowth:
    """KV allocation profile of one request (bytes), from an exact replay.

    * ``peak``: the most request-allocated KV bytes live at any moment while
      the request runs (the authoritative buffers it started from are already
      resident and are not counted). This is the transient-plus-persistent
      amount admission must find free during the step.
    * ``persistent``: the net change in resident KV after publication, when
      the replaced authoritative buffers are released (new buffers minus the
      originals they replace). Zero for an in-place append.
    * ``first``: request-allocated KV bytes live after the first forward
      (used to separate KV from workspace when learning from a peak taken
      during that forward).
    """
    __slots__ = ("peak", "persistent", "first")

    def __init__(self, peak: int, persistent: int, first: int):
        self.peak, self.persistent, self.first = int(peak), int(persistent), int(first)

    @property
    def transient(self) -> int:
        """Bytes needed only during the step (e.g. an old image kept beside its copy)."""
        return max(0, self.peak - max(0, self.persistent))

    def __repr__(self):
        return f"KVGrowth(peak={self.peak}, persistent={self.persistent}, first={self.first})"


def _replay_state(cache, model=None, batch_size: int = 1):
    """Per-tensor replay state of ``cache``, or None for unknown geometry.

    Each item: [length, capacity (None: no in-place), record key, per-token
    bytes, original (storage identity, bytes), allocated-by-this-replay]. ``extents`` maps
    record keys to write extents. An empty cache is one aggregate tensor.
    """
    append_path = bound_append(cache)
    tensors = _cache_tensors(cache)
    extents = {}
    if not tensors:
        if cache is not None and not isinstance(cache, (tuple, list)) and not (
                getattr(cache, 'key_cache', None) == [] and getattr(cache, 'value_cache', None) == []):
            return None
        per_token = _model_bytes_per_token(model, batch_size)
        if per_token is None:
            return None
        return [[0, None, None, per_token, None, False]], extents, append_path
    if isinstance(cache, (tuple, list)):
        order = [t for pair in cache for t in pair]
    else:
        order = [t for pair in zip(cache.key_cache, cache.value_cache) for t in pair]
    state = []
    for tensor in order:
        if not torch.is_tensor(tensor) or tensor.ndim != 4:
            return None
        shape = tensor.shape
        b, h, length, d = shape
        element_size = tensor.element_size()
        per_token = b * h * d * element_size
        storage = tensor.untyped_storage()
        storage_bytes = storage.nbytes()
        record = buffer_record(tensor) if append_path else None
        capacity = _prefix_capacity(tensor, shape, element_size, storage_bytes) if record is not None else None
        key = None
        if record is not None and capacity is not None:
            key = id(record)
            extents.setdefault(key, record.extent)
        state.append([int(length), capacity, key, per_token, (storage._cdata, storage_bytes), False])
    return state, extents, append_path


def _replay(state, extents, appends, append_path):
    """Advance ``state`` through ``appends``; return (peak, live, first) bytes.

    A forward in which every item appends in place changes no byte count, so
    a run of such one-token forwards is advanced in one jump (lengths and
    extents move together); per-forward work then scales with regrowths, not
    with generation steps. Items sharing a buffer record are stepped one
    forward at a time, exactly as before.
    """
    chunk = chunk_tokens() if append_path else 0
    live = peak = first = 0
    forward, total = 0, len(appends)
    while forward < total:
        n = appends[forward]
        if forward > 0 and n == 1:
            jump = _inplace_run(state, extents, appends, forward)
            if jump > 0:
                for item in state:
                    item[0] += jump
                    extents[item[2]] = item[0]
                forward += jump
                continue
        for item in state:
            length, capacity, key, per_token, orig, intermediate = item
            if (key is not None and capacity is not None and extents.get(key) == length
                    and length + n <= capacity):
                extents[key] = length + n
                item[0] = length + n
                continue
            new_capacity = length + n + chunk
            new_bytes = new_capacity * per_token
            peak = max(peak, live + new_bytes)          # old and new coexist
            if intermediate:
                live -= capacity * per_token if capacity is not None else length * per_token
            live += new_bytes
            if append_path:
                key = object()
                extents[key] = length + n
                item[:] = [length + n, new_capacity, key, per_token, orig, True]
            else:
                item[:] = [length + n, new_capacity, None, per_token, orig, True]
        peak = max(peak, live)
        if forward == 0:
            first = live
        forward += 1
    return peak, live, first


def _released_bytes(state):
    """Credit each original backing once, when its last cache view was replaced."""
    replaced = {item[4] for item in state if item[5] and item[4] is not None}
    if not replaced:
        return 0
    replaced.difference_update(item[4] for item in state if not item[5])
    return sum(size for _, size in replaced)


def _inplace_run(state, extents, appends, forward):
    """How many one-token forwards from ``forward`` on append in place for
    every item (0 when any item must regrow next, or items share a record)."""
    room, keys = None, set()
    for length, capacity, key, _per_token, _orig, _intermediate in state:
        if key is None or capacity is None or extents.get(key) != length or key in keys:
            return 0
        keys.add(key)
        free = capacity - length
        room = free if room is None else min(room, free)
    if not room:
        return 0
    run = 0
    limit = min(room, len(appends) - forward)
    while run < limit and appends[forward + run] == 1:
        run += 1
    return run


def _appends(new_tokens, generation_steps):
    return [new_tokens] + [1] * (generation_steps - 1)


def _valid(new_tokens, generation_steps, batch_size):
    return not (type(new_tokens) is not int or new_tokens <= 0
                or type(generation_steps) is not int or generation_steps <= 0
                or type(batch_size) is not int or batch_size <= 0)


def growth_split(cache, new_tokens: int, *, model=None, batch_size: int = 1,
                 generation_steps: int = 1) -> Optional[KVGrowth]:
    """Replay a request's KV updates exactly: in-place appends, regrowth, stock cat.

    The first forward appends ``new_tokens``; each further generation forward
    appends one. A cache carrying the bound append update follows ``_append``
    (in place iff owned, at its write extent and within capacity; otherwise a
    new owned buffer of length + n + chunk). Any other cache follows the stock
    torch.cat path (a new image per forward). A buffer allocated by the request
    and later superseded is freed at once; the authoritative originals are
    released only at publication. Returns None for unknown geometry.
    """
    if not _valid(new_tokens, generation_steps, batch_size):
        return None
    initial = _replay_state(cache, model, batch_size)
    if initial is None:
        return None
    state, extents, append_path = initial
    peak, live, first = _replay(state, extents, _appends(new_tokens, generation_steps),
                                append_path)
    return KVGrowth(peak, live - _released_bytes(state), first)


def turn_after(cache, new_tokens: int, next_tokens: int, *, model=None, batch_size: int = 1,
               generation_steps: int = 1) -> Optional[KVGrowth]:
    both = step_and_turn_after(cache, new_tokens, next_tokens, model=model,
                               batch_size=batch_size, generation_steps=generation_steps)
    return None if both is None else both[1]


def step_and_turn_after(cache, new_tokens: int, next_tokens: int, *, model=None,
                        batch_size: int = 1, generation_steps: int = 1,
                        next_steps: Optional[int] = None):
    """(this request's KVGrowth, the next turn's KVGrowth) from one replay.

    The next turn is replayed with ``next_steps`` generation forwards
    (default: this request's), as the next request will run it.
    """
    """KV profile of the turn after this request, from the pre-request ``cache``.

    Replays this request, publishes it (its buffers become the authoritative
    originals; buffers produced by the stock path carry no ownership), then
    replays a ``next_tokens`` turn as the next request will run it: through a
    private wrapper with the append update when appends are enabled.
    """
    if not _valid(new_tokens, generation_steps, batch_size) or not _valid(next_tokens, 1, batch_size):
        return None
    initial = _replay_state(cache, model, batch_size)
    if initial is None:
        return None
    state, extents, append_path = initial
    peak, live, first = _replay(state, extents, _appends(new_tokens, generation_steps),
                                append_path)
    step = KVGrowth(peak, live - _released_bytes(state), first)
    for item in state:                       # publication
        length, capacity, key, per_token, orig, intermediate = item
        if intermediate:
            stored = (capacity if capacity is not None else length) * per_token
            item[:] = [length, capacity if append_path else None,
                       key if append_path else None, per_token, (object(), stored), False]
    steps = generation_steps if next_steps is None else max(1, int(next_steps))
    peak, live, first = _replay(state, extents, _appends(next_tokens, steps), enabled())
    return step, KVGrowth(peak, live - _released_bytes(state), first)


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
    from .split_kv_state import SplitKV
    if type(cache) is SplitKV:
        return [t for group in (cache.base, cache.tail) for pair in group for t in pair]
    keys = getattr(cache, "key_cache", None)
    if keys is not None:
        return list(keys) + list(getattr(cache, "value_cache", []))
    if isinstance(cache, (tuple, list)):
        return [t for pair in cache if isinstance(pair, (tuple, list)) for t in pair]
    return []


def kv_tokens(cache) -> int:
    """Sequence length of a cache (0 when absent)."""
    from .split_kv_state import SplitKV
    if type(cache) is SplitKV:
        return cache.get_seq_length()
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
