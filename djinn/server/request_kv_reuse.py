"""Private, bounded append storage for a resumed generation request.

Uses the existing initialized-prefix cache; it never mutates caller-owned KV.
This is an opt-in request workspace, not a persistent shared cache or new lease.
"""
import os
from types import SimpleNamespace
import torch


def prepare_request_kv(model, past, input_tokens, steps, *, stop_on_eos=False):
    if (os.environ.get('DJINN_REQUEST_KV_REUSE', '0') != '1'
            or stop_on_eos or steps < 2
            or model.training or torch.is_grad_enabled()):
        return past
    import transformers
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
    if (transformers.__version__ != '4.44.2' or type(model) is not Qwen2ForCausalLM
            or getattr(model.config, '_attn_implementation', None) != 'sdpa'
            or getattr(model, '_djinn_ring_streaming', None) is not None):
        return past
    original = past
    from transformers.cache_utils import DynamicCache
    if type(past) is DynamicCache:
        # Restore reconstructs this exact pinned cache type. Borrow its tensor
        # references only; allocation below copies them into private storage.
        past = past.to_legacy_cache()
    if not isinstance(past, (tuple, list)) or not past:
        return original
    config = model.config
    if len(past) != config.num_hidden_layers:
        return original
    width = config.hidden_size // config.num_attention_heads
    example = past[0][0] if isinstance(past[0], (tuple, list)) and len(past[0]) == 2 else None
    if not torch.is_tensor(example) or example.ndim != 4:
        return original
    shape = (1, config.num_key_value_heads, example.shape[-2], width)
    for pair in past:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            return original
        for tensor in pair:
            if (not torch.is_tensor(tensor) or tensor.shape != shape
                    or tensor.device != example.device or tensor.dtype != example.dtype):
                return original
    from .cohort_kv_cache import CohortKVCache
    return CohortKVCache((SimpleNamespace(past_key_values=past),),
                         shape[-2] + input_tokens + steps - 1)


def finish_request_kv(cache):
    """Publish compact legacy storage, including after an early revocation.

    A full run fills its exact reserved capacity and needs no final copy. A
    partial run owns a larger backing: compact it so legacy logical-byte quota
    accounting cannot hide unused capacity. The caller still owns the terminal
    fence and all buffers, including when this final copy fails.
    """
    pairs = cache.to_legacy_cache()
    if cache.get_seq_length() == cache.capacity:
        return pairs
    return tuple(tuple(t.clone(memory_format=torch.contiguous_format) for t in pair)
                 for pair in pairs)
