"""Resident public Llama KV with independently committed private suffixes."""
from contextlib import contextmanager
from dataclasses import dataclass
import os

import torch
from transformers.cache_utils import Cache

from .kv_append import KVGrowth


def enabled():
    return os.environ.get("DJINN_KV_SPLIT_APPEND", "0") == "1"


def compatible(model):
    from transformers import __version__
    from transformers.models.llama.modeling_llama import (
        LlamaDecoderLayer, LlamaForCausalLM, LlamaModel, LlamaSdpaAttention,
    )
    return (
        __version__ == "4.44.2" and type(model) is LlamaForCausalLM
        and type(model.model) is LlamaModel and not model.training
        and model.dtype == torch.float16 and model.config._attn_implementation == "sdpa"
        and model.config.use_cache and not model.config.output_attentions
        and not model.config.output_hidden_states
        and getattr(model, "_djinn_ring_streaming", None) is None
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and all(type(layer) is LlamaDecoderLayer
                and type(layer.self_attn) is LlamaSdpaAttention
                and layer.self_attn.layer_idx == index
                for index, layer in enumerate(model.model.layers))
        and all("forward" not in vars(module) and not module.training
                and not module._forward_hooks and not module._forward_pre_hooks
                for module in model.modules())
    )


def growth(base, tail, added, per_token, layers, *, readonly=False):
    scratch = (base + tail + added) * (per_token // layers)
    durable = 0 if readonly else (tail + added) * per_token
    return KVGrowth(scratch + durable, durable, durable)


def profile(model, base, tail, added):
    c = model.config
    layers = c.num_hidden_layers
    per_token = 2 * layers * c.num_key_value_heads * (
        c.hidden_size // c.num_attention_heads) * next(model.parameters()).element_size()
    return growth(base, tail, added, per_token, layers)


def pairs(cache):
    from transformers.cache_utils import DynamicCache
    if type(cache) is tuple:
        return cache
    if type(cache) is DynamicCache:
        return tuple(zip(cache.key_cache, cache.value_cache, strict=True))
    raise TypeError("invalid public split KV base")


def dense_span(tensor):
    """Get the dense physical span of a logical tensor, including permutations."""
    size = 1
    for stride, length in sorted(zip(tensor.stride(), tensor.shape)):
        if length > 1 and stride != size:
            raise ValueError("split KV source has a non-dense physical span")
        size *= length
    return tensor.as_strided((size,), (1,))


@dataclass(frozen=True, eq=False)
class SplitKV:
    opening: object
    tail: tuple

    @property
    def base(self):
        return pairs(self.opening.cache)

    def get_seq_length(self):
        return self.opening.length + (self.tail[0][0].shape[-2] if self.tail else 0)

    @property
    def tail_bytes(self):
        return sum(t.untyped_storage().nbytes() for pair in self.tail for t in pair)


class SplitForward(Cache):
    """Request-only adapter. Only its sealed suffix may leave the forward."""

    def __init__(self, state, added, readonly):
        super().__init__()
        self.state = state
        self.added = added
        self.readonly = readonly
        self.base = state.base
        self.old_length = state.get_seq_length()
        self.layer = 0
        self.scratch = None
        self.tail = []

    def get_seq_length(self, layer_idx=0):
        return self.old_length + (self.added if layer_idx < self.layer else 0)

    def get_max_length(self):
        return None

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx != self.layer or layer_idx >= len(self.base):
            raise ValueError("split KV requires one ordered visit per layer")
        prefix_length = self.state.opening.length
        old_tail = self.state.tail[layer_idx] if self.state.tail else (None, None)
        if self.scratch is None:
            self.scratch = tuple(t.new_empty((*t.shape[:2], self.old_length + self.added, t.shape[-1]))
                                 for t in (key_states, value_states))
        next_layer = []
        for target, prefix, old, new in zip(
                self.scratch, self.base[layer_idx], old_tail, (key_states, value_states), strict=True):
            if (new.shape != (*prefix.shape[:2], self.added, prefix.shape[-1])
                    or new.dtype != prefix.dtype or new.device != prefix.device):
                raise ValueError("split KV projection disagrees with its reservation")
            target[..., :prefix_length, :].copy_(prefix)
            if old is not None:
                target[..., prefix_length:self.old_length, :].copy_(old)
            target[..., self.old_length:, :].copy_(new)
            if not self.readonly:
                next_layer.append(target[..., prefix_length:, :].clone(
                    memory_format=torch.contiguous_format))
        if not self.readonly:
            self.tail.append(tuple(next_layer))
        self.layer += 1
        return self.scratch

    @contextmanager
    def retain_until_complete(self):
        from .completion_safe_launch import quarantine_if_completion_unknown
        try:
            yield
        finally:
            if not quarantine_if_completion_unknown(self):
                self.scratch = None
                self.tail.clear()

    def seal(self):
        if self.readonly or self.layer != len(self.base):
            raise ValueError("only a complete write can publish a split suffix")
        return SplitKV(self.state.opening, tuple(self.tail))
