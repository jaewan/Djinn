"""Private one-token KV placement for the frozen 512→513 mixed study."""

from dataclasses import dataclass, replace
from weakref import ref

import torch
from transformers import DynamicCache
from transformers.cache_utils import StaticCache

from djinn.server import kv_append
from djinn.server.completion_safe_launch import completion_cleanup_allowed, release_completed_error_frames
from experiments.llama_phase_placement.qualify import MIB, TOKENS, logits_digest, step


TOKEN_BYTES = 128 * 1024  # Across all keys and values of the frozen 8B model.


def prefix_bytes(layout):
    if layout not in ("dense", "spare"):
        raise ValueError(f"unknown Llama KV layout {layout!r}")
    return (TOKENS + int(layout == "spare")) * TOKEN_BYTES


def prefill_workspace(layout):
    # The stock prefill and the prepared backing coexist during the setup copy.
    return 384 * MIB + (TOKENS * TOKEN_BYTES if layout == "spare" else 0)


def dense_bytes():
    return (TOKENS + 1) * TOKEN_BYTES


@dataclass
class _Slot:
    prefix: ref
    tensors: tuple
    static: StaticCache | None


def prefill(model, tokens, layout, *, native):
    source = model.model(input_ids=tokens, past_key_values=DynamicCache(),
                         use_cache=True, return_dict=True).past_key_values
    if layout == "dense":
        return source
    if layout != "spare":
        raise ValueError(f"unknown Llama KV layout {layout!r}")
    static = None
    if native:
        static = StaticCache(model.config, 1, TOKENS + 1, tokens.device, dtype=source.key_cache[0].dtype)
        positions = {"cache_position": torch.arange(TOKENS, device=tokens.device)}
        for layer, (key, value) in enumerate(source.to_legacy_cache()):
            static.update(key, value, layer, positions)
        # Only the committed prefix is published. StaticCache itself can see a
        # tentative write in its last slot even if a forward subsequently fails.
        pairs = [(k[:, :, :TOKENS], v[:, :, :TOKENS]) for k, v in zip(static.key_cache, static.value_cache)]
    else:
        def owned(tensor):
            return kv_append.allocate_prefix(tensor.shape, tensor.dtype, tensor.device, slack=1).copy_(tensor)
        pairs = [(owned(k), owned(v)) for k, v in source.to_legacy_cache()]
    cache = DynamicCache.from_legacy_cache(pairs)
    tensors = tuple((ref(t), t.untyped_storage()._cdata) for t in cache.key_cache + cache.value_cache)
    cache._study_decode_slot = _Slot(ref(cache), tensors, static)
    return cache


def _available(session):
    cache = getattr(session, "kv_cache", None)
    slot = getattr(cache, "_study_decode_slot", None)
    if (slot is None or slot.prefix() is not cache or session.content_version != 1
            or getattr(session, "public_opening", None) is not None
            or getattr(session, "parked_opening", None) is not None
            or getattr(getattr(session, "_publication_lease", None), "resource_borrows", 0)):
        return None
    tensors = cache.key_cache + cache.value_cache
    if len(tensors) != len(slot.tensors):
        return None
    static = slot.static
    buffers = static.key_cache + static.value_cache if static is not None else ()
    for i, tensor in enumerate(tensors):
        original, backing = slot.tensors[i]
        if (tensor is not original() or tensor.untyped_storage()._cdata != backing or tensor.shape[-2] != TOKENS
                or kv_append.prefix_capacity(tensor) != TOKENS + 1):
            return None
        if static is None:
            record = kv_append.buffer_record(tensor)
            if record is None or record.extent != TOKENS:
                return None
        elif tensor.untyped_storage()._cdata != buffers[i].untyped_storage()._cdata:
            return None
    return slot


def destination_bytes(session):
    return 0 if _available(session) is not None else dense_bytes()


class DecodeReservation:
    """Bind a dispatch-time byte quote to the slot the admitted launch consumes."""

    def __init__(self, session):
        self.session = session
        self.slot = None

    def __call__(self):
        self.slot = _available(self.session)
        return 0 if self.slot is not None else dense_bytes()

    def take(self):
        slot, self.slot = self.slot, None
        if slot is not None:
            if _available(self.session) is not slot:
                raise kv_append.InPlaceAppendUnavailable("reserved KV slot changed before launch")
            del self.session.kv_cache._study_decode_slot
        return slot


async def run_decode(owner, action):
    try:
        return await owner.run(action)
    except kv_append.InPlaceAppendUnavailable as error:
        if not completion_cleanup_allowed(error):
            raise
        release_completed_error_frames(error)
    # A lost write claim may have consumed part of the spare. The old
    # logical prefix is intact. Retry the same authority at the dense price.
    return await owner.run(replace(action, growth=dense_bytes()))


def decode(model, tokens, previous, slot):
    if slot is None:
        output = step(model, tokens, previous, device=tokens.device)
        return output.past_key_values, logits_digest(output.logits[:, -1])
    if slot.static is not None:
        # Expose the committed prefix length to Llama. Passing StaticCache
        # itself changes its SDPA mask and the A40's exact logits.
        cache = DynamicCache.from_legacy_cache(previous.to_legacy_cache())
    else:
        from djinn.server.server import _request_private_session_kv

        cache = _request_private_session_kv(previous, lend_append=False)

    def update(keys, values, layer_idx, cache_kwargs=None):
        if slot.static is not None:
            k, v = slot.static.update(keys, values, layer_idx, cache_kwargs)
        else:
            k = kv_append.append_in_place(cache.key_cache[layer_idx], keys)
            v = kv_append.append_in_place(cache.value_cache[layer_idx], values)
        cache.key_cache[layer_idx], cache.value_cache[layer_idx] = k, v
        if layer_idx == 0:
            cache._seen_tokens += keys.shape[-2]
        return k, v

    cache.update = update
    try:
        output = model(input_ids=tokens, past_key_values=cache, use_cache=True, return_dict=True)
    finally:
        del cache.update
    return cache, logits_digest(output.logits[:, -1])
