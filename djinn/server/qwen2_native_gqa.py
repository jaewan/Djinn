"""Opt-in compact-KV adapters for the pinned Qwen2 SDPA implementation.

Adapted from Transformers 4.44.2 Qwen2SdpaAttention.forward (Apache-2.0,
Hugging Face / Qwen authors). Only the single-position, unmasked eval/no-grad SDPA path changes:
keep K/V at their original head count and set enable_gqa=True. Custom masks and
attention-output requests retain the original implementation. No cache geometry,
weights, RoPE, or return contract changes. Rounding may differ near token ties.

The caller must hold Djinn's GPU guard throughout the scope. The scope performs
no awaits, owns no extra KV, and restores instance methods even on exceptions.
The experimental adapter is restricted to torch 2.8.0 / transformers 4.44.2.
DJINN_QWEN2_GROUPED_KV selects the separately qualified grouped-batch view
helper; unsupported shapes retain expanded attention. It does not enable native
GQA. The original DJINN_QWEN2_NATIVE_GQA path is unchanged:
large-model FP16 testing matches greedy IDs but fails the declared full-logit
tolerance; this remains opt-in and is not numerically qualified for rollout.
"""
from contextlib import contextmanager, nullcontext
import os
from types import MethodType
import torch


def enabled():
    return (os.environ.get('DJINN_QWEN2_NATIVE_GQA', '0') == '1'
            or os.environ.get('DJINN_QWEN2_GROUPED_KV', '0') == '1')


def _forward(self, hidden_states, attention_mask=None, position_ids=None,
             past_key_value=None, output_attentions=False, use_cache=False,
             cache_position=None, *, _grouped=False):
    from transformers.models.qwen2.modeling_qwen2 import Qwen2SdpaAttention, apply_rotary_pos_emb
    if (hidden_states.shape[1] != 1 or attention_mask is not None or output_attentions or self.training
            or torch.is_grad_enabled()
            or (hidden_states.is_cuda and hidden_states.dtype not in (torch.float16, torch.bfloat16))):
        return Qwen2SdpaAttention.forward(self, hidden_states,
            attention_mask=attention_mask, position_ids=position_ids,
            past_key_value=past_key_value, output_attentions=output_attentions,
            use_cache=use_cache, cache_position=cache_position)
    batch, length, _ = hidden_states.size()
    query = self.q_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
    key = self.k_proj(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value = self.v_proj(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    kv_length = key.shape[-2]
    if past_key_value is not None:
        kv_length += past_key_value.get_usable_length(kv_length, self.layer_idx)
    cos, sin = self.rotary_emb(value, seq_len=kv_length)
    query, key = apply_rotary_pos_emb(query, key, cos, sin, position_ids)
    if past_key_value is not None:
        key, value = past_key_value.update(key, value, self.layer_idx,
            {'sin': sin, 'cos': cos, 'cache_position': cache_position})
    if _grouped:
        from .grouped_kv_attention import grouped_kv_attention
        output = grouped_kv_attention(query, key, value)
        if output is None:
            # The cache was updated above: fall back at attention, never replay
            # the whole forward and append this token a second time.
            from transformers.models.qwen2.modeling_qwen2 import repeat_kv
            output = torch.nn.functional.scaled_dot_product_attention(
                query, repeat_kv(key, self.num_key_value_groups),
                repeat_kv(value, self.num_key_value_groups), dropout_p=0.0, is_causal=False)
        output = output.transpose(1, 2).contiguous().view(batch, length, self.hidden_size)
        return self.o_proj(output), None, past_key_value
    from torch.nn.attention import sdpa_kernel, SDPBackend
    # Refuse unsupported CUDA kernels rather than silently allocating a
    # quadratic math-attention fallback outside the declared workspace.
    backend = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if query.is_cuda else nullcontext()
    with backend:
        output = torch.nn.functional.scaled_dot_product_attention(query, key, value,
            attn_mask=None, dropout_p=0.0, is_causal=length > 1, enable_gqa=True)
    output = output.transpose(1, 2).contiguous().view(batch, length, self.hidden_size)
    return self.o_proj(output), None, past_key_value


def _grouped_forward(self, *args, **kwargs):
    return _forward(self, *args, **kwargs, _grouped=True)


@contextmanager
def native_gqa_scope(model):
    if not enabled():
        yield
        return
    grouped = os.environ.get('DJINN_QWEN2_GROUPED_KV', '0') == '1'
    if grouped and os.environ.get('DJINN_QWEN2_NATIVE_GQA', '0') == '1':
        raise ValueError('ATTENTION_PROFILE_CONFLICT: select grouped KV or native GQA, not both')
    import transformers
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM, Qwen2SdpaAttention
    if (transformers.__version__ != '4.44.2' or torch.__version__.split('+')[0] != '2.8.0'
            or type(model) is not Qwen2ForCausalLM or model.training
            or getattr(model, '_djinn_ring_streaming', None) is not None):
        raise ValueError('NATIVE_GQA_UNSUPPORTED: requires eval Qwen2 / transformers 4.44.2 / torch 2.8.0')
    attentions = [layer.self_attn for layer in model.model.layers]
    # Validate the entire roster before mutating the first module.
    if any(type(a) is not Qwen2SdpaAttention
           or getattr(a.forward, '__func__', None) is not Qwen2SdpaAttention.forward
           for a in attentions):
        raise ValueError('NATIVE_GQA_UNSUPPORTED: requires unmodified Qwen2 SDPA layers')
    missing = object()
    saved = []
    try:
        for attention in attentions:
            saved.append((attention, attention.__dict__.get('forward', missing)))
            attention.forward = MethodType(_grouped_forward if grouped else _forward, attention)
        yield
    finally:
        for attention, original in reversed(saved):
            if original is missing:
                attention.__dict__.pop('forward', None)
            else:
                attention.forward = original
