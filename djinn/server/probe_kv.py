"""Single-forward KV scratch for read-only probes on the pinned Llama backend."""
import os

import torch
from transformers import __version__ as transformers_version
from transformers.cache_utils import Cache, DynamicCache


class ProbeKV(Cache):
    """Borrow the prefix and return stock concatenations to one attention layer at a time.

    The inference-only attention call owns its temporary pair. The cache never
    retains those tensors or writes into the session, even if a hook aborts.
    This object is only passed to a probe whose returned KV is discarded.
    """

    def __init__(self, pairs, suffix_tokens):
        super().__init__()
        self.key_cache, self.value_cache = zip(*pairs)
        self.prefix_length = self.key_cache[0].shape[-2]
        self.suffix_tokens = suffix_tokens
        self.next_layer = 0

    def get_seq_length(self, layer_idx=0):
        return self.prefix_length + (self.suffix_tokens if layer_idx < self.next_layer else 0)

    def get_max_length(self):
        return None

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx != self.next_layer or layer_idx >= len(self.key_cache):
            raise ValueError("a read-only probe must visit each Llama layer once in order")
        key, value = self.key_cache[layer_idx], self.value_cache[layer_idx]
        expected = (*key.shape[:2], self.suffix_tokens, key.shape[-1])
        for prefix, suffix in ((key, key_states), (value, value_states)):
            if suffix.shape != expected or suffix.dtype != prefix.dtype or suffix.device != prefix.device:
                raise ValueError("probe KV update differs from its admitted shape, dtype or device")
        combined = torch.cat((key, key_states), dim=-2), torch.cat((value, value_states), dim=-2)
        self.next_layer += 1
        return combined

    def scratch_bytes(self):
        key = self.key_cache[0]
        return (2 * key.shape[0] * key.shape[1] * (self.prefix_length + self.suffix_tokens)
                * key.shape[-1] * key.element_size())


class HostProbeKV(ProbeKV):
    """Read a pinned prefix a layer at a time on the current compute stream."""

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx != self.next_layer or layer_idx >= len(self.key_cache):
            raise ValueError("parked read visited a layer out of order")
        def combine(prefix, suffix):
            shape = (*prefix.shape[:2], self.suffix_tokens, prefix.shape[-1])
            if suffix.shape != shape or suffix.dtype != prefix.dtype:
                raise ValueError("parked read differs from its admitted geometry")
            # Copy to a contiguous destination first. PyTorch may allocate a
            # larger staging tensor for a strided H2D destination.
            return torch.cat((prefix.to(suffix.device, non_blocking=True), suffix), dim=-2)
        pair = (combine(self.key_cache[layer_idx], key_states),
                combine(self.value_cache[layer_idx], value_states))
        self.next_layer += 1
        return pair

    def scratch_bytes(self):
        # Both combined tensors plus a conservative full pair of transfer scratch.
        return super().scratch_bytes() + 2 * self.key_cache[0].nbytes


class PrefetchHostProbeKV(HostProbeKV):
    """Parked read with the next layer's prefix copy overlapped with this layer.

    Two device buffers of the combined shape [B, H, prefix + suffix, D] per K
    and V alternate between layers. At layer i the prefix of layer i + 1 is
    copied host-to-device on a side stream into the other buffer, which the
    compute stream finished reading at layer i - 1; layer i waits only for its
    own copy (issued one layer earlier). The suffix is written into the tail
    of the buffer, so the attention input is the same contiguous tensor the
    concatenation would build, without the concatenation or a prefix
    temporary. Default on; DJINN_PARKED_READ_PREFETCH=0 selects the stock read.
    """

    def __init__(self, pairs, suffix_tokens, device):
        super().__init__(pairs, suffix_tokens)
        self.device = torch.device(device)
        self.stream = None
        self.buffers = None
        self.staging = {}   # (parity, 0 for K / 1 for V) -> device tensor with the host layout
        self.ready = {}

    def _issue(self, layer):
        compute = torch.cuda.current_stream(self.device)
        # Everything queued so far on the compute stream, including the last
        # reader of this buffer (layer - 2), precedes the overwrite.
        self.stream.wait_stream(compute)
        from .copy2d import copy_2d
        with torch.cuda.stream(self.stream):
            for index, (buffer, prefix) in enumerate(zip(self.buffers[layer % 2],
                                                         (self.key_cache[layer], self.value_cache[layer]))):
                target = buffer.narrow(-2, 0, self.prefix_length)
                if copy_2d(target, prefix):
                    continue
                # A parked image keeps the device layout, e.g. HF's [B, L, H, D]
                # memory order behind a [B, H, L, D] view, which is not row-
                # pitched. Copy it unchanged (one dense memcpy over the link),
                # then reorder on the device; a strided H2D copy_ would stage
                # synchronously.
                stage = self.staging.get((layer % 2, index))
                if stage is None or stage.stride() != prefix.stride():
                    stage = torch.empty_strided(prefix.shape, prefix.stride(), dtype=prefix.dtype,
                                                device=self.device)
                    stage.record_stream(self.stream)
                    self.staging[(layer % 2, index)] = stage
                stage.copy_(prefix, non_blocking=True)
                target.copy_(stage)
            event = torch.cuda.Event()
            event.record(self.stream)
        self.ready[layer] = event

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx != self.next_layer or layer_idx >= len(self.key_cache):
            raise ValueError("parked read visited a layer out of order")
        prefix = self.key_cache[layer_idx]
        shape = (*prefix.shape[:2], self.suffix_tokens, prefix.shape[-1])
        for suffix in (key_states, value_states):
            if (suffix.shape != shape or suffix.dtype != prefix.dtype
                    or suffix.device != self.device):
                raise ValueError("parked read differs from its admitted geometry")
        if self.buffers is None:
            combined = (*shape[:2], self.prefix_length + self.suffix_tokens, shape[-1])
            self.buffers = tuple(tuple(torch.empty(combined, dtype=prefix.dtype, device=self.device)
                                       for _ in range(2)) for _ in range(2))
            self.stream = torch.cuda.Stream(device=self.device)
            # Written on the side stream: a free (even after an aborted
            # forward) must not hand these blocks out before those copies end.
            for pair in self.buffers:
                for buffer in pair:
                    buffer.record_stream(self.stream)
            self._issue(0)
        if layer_idx + 1 < len(self.key_cache):
            self._issue(layer_idx + 1)
        compute = torch.cuda.current_stream(self.device)
        compute.wait_event(self.ready.pop(layer_idx))
        key, value = self.buffers[layer_idx % 2]
        key.narrow(-2, self.prefix_length, self.suffix_tokens).copy_(key_states)
        value.narrow(-2, self.prefix_length, self.suffix_tokens).copy_(value_states)
        self.next_layer += 1
        return key, value

    def scratch_bytes(self):
        # Two combined K/V pairs, plus two prefix-sized staging pairs for a
        # host layout without a pitched copy; no concatenation.
        return 2 * ProbeKV.scratch_bytes(self) + 4 * self.key_cache[0].nbytes


def _custom_forward(module):
    # An external hook can inspect the cache returned by a layer. In that case
    # its observations include the appended KV, so use stock cache semantics.
    return "forward" in vars(module) or bool(module._forward_hooks or module._forward_pre_hooks)


def prepare_probe_kv(model, past, suffix_tokens, device=None, *, host_backed=False):
    """Fall back to the original request-private cache for unqualified backends."""
    if transformers_version != "4.44.2" or past is None or suffix_tokens <= 0:
        return past
    from transformers.models.llama.modeling_llama import (
        LlamaAttention, LlamaDecoderLayer, LlamaForCausalLM, LlamaModel, LlamaSdpaAttention,
    )
    if (type(model) is not LlamaForCausalLM or type(model.model) is not LlamaModel or model.training
            or getattr(model, "_djinn_ring_streaming", None) is not None
            or model.config.output_attentions or model.config.output_hidden_states
            or _custom_forward(model) or _custom_forward(model.model)
            or torch.nn.modules.module._global_forward_hooks
            or torch.nn.modules.module._global_forward_pre_hooks):
        return past
    if type(past) is DynamicCache:
        if (len(past.key_cache) != len(past.value_cache)
                or getattr(past.update, "__func__", None) is not DynamicCache.update):
            return past
        pairs = tuple(zip(past.key_cache, past.value_cache))
    elif type(past) is tuple:
        pairs = past
    else:
        return past
    if (not pairs or len(pairs) != len(model.model.layers)
            or any(type(pair) is not tuple or len(pair) != 2 for pair in pairs)):
        return past
    example = pairs[0][0]
    if (not torch.is_tensor(example) or example.ndim != 4 or example.shape[0] != 1
            or example.shape[-2] == 0 or not example.is_floating_point()):
        return past
    model_device = model.model.embed_tokens.weight.device
    execution_device = torch.device(device) if device is not None else model_device
    if host_backed:
        if example.device.type != "cpu" or execution_device.type != model_device.type:
            return past
    elif example.device != model_device or example.device.type != execution_device.type:
        return past
    if execution_device.type == "cuda" and execution_device.index is None:
        execution_device = torch.device("cuda", torch.cuda.current_device())
    if execution_device.index is not None and model_device.index != execution_device.index:
        return past
    for index, (layer, pair) in enumerate(zip(model.model.layers, pairs)):
        if (type(layer) is not LlamaDecoderLayer
                or type(layer.self_attn) not in (LlamaAttention, LlamaSdpaAttention)
                or layer.self_attn.layer_idx != index
                or layer.training or layer.self_attn.training
                or example.shape[1] != layer.self_attn.num_key_value_heads
                or example.shape[-1] != layer.self_attn.head_dim
                or _custom_forward(layer) or _custom_forward(layer.self_attn)):
            return past
        if any(not torch.is_tensor(t) or t.layout != torch.strided or t.shape != example.shape
               or t.dtype != example.dtype or t.device != example.device for t in pair):
            return past
    if host_backed:
        if model_device.type == "cuda" and not all(t.is_pinned() for pair in pairs for t in pair):
            return past
        if execution_device.type == "cuda" and os.environ.get("DJINN_PARKED_READ_PREFETCH", "1") == "1":
            return PrefetchHostProbeKV(pairs, suffix_tokens, execution_device)
        return HostProbeKV(pairs, suffix_tokens)
    return ProbeKV(pairs, suffix_tokens)
