"""Opt-in grouped-batch Flash attention without materialized KV expansion.

A narrow qualification profile, not a universal SDPA replacement. Folding KV
heads into batch preserves ordinary (non-native-GQA) attention geometry while
zero-stride query-head views share compact K/V. All views are read-only inputs;
no persistent cache, stream, or lifetime ownership is acquired here.
"""
import torch


def grouped_kv_attention(query, key, value):
    """Return an output for the qualified profile, or None before any GPU work.

    Qualified initially for A40 FP16 single-position Qwen geometry. Unsupported
    shapes/layouts use the caller's original attention path. ``view`` rather
    than ``reshape`` ensures a supposedly compact path never hides a KV copy.
    """
    if (query.ndim != 4 or key.ndim != 4 or value.shape != key.shape
            or not query.is_cuda or key.device != query.device or value.device != query.device
            or query.dtype != torch.float16 or key.dtype != query.dtype or value.dtype != query.dtype
            or query.shape[1:] != (28, 1, 128) or key.shape[1] != 4
            or key.shape[0] != query.shape[0] or key.shape[-1] != 128
            or key.shape[-2] == 0 or query.shape[0] not in (1, 2, 4)
            or any(t.stride(-1) != 1 for t in (query, key, value))
            or torch.is_grad_enabled() or torch.__version__.split('+')[0] != '2.8.0'
            or torch.cuda.get_device_capability(query.device) != (8, 6)):
        return None
    batch, _, length, width = query.shape
    sequence = key.shape[-2]
    try:
        grouped_query = query.view(batch * 4, 7, length, width)
        grouped_key = key.view(batch * 4, 1, sequence, width).expand(-1, 7, -1, -1)
        grouped_value = value.view(batch * 4, 1, sequence, width).expand(-1, 7, -1, -1)
    except RuntimeError:
        return None
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        output = torch.nn.functional.scaled_dot_product_attention(
            grouped_query, grouped_key, grouped_value, dropout_p=0.0, is_causal=False)
    return output.reshape(batch, 28, length, width)
