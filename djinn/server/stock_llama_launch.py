"""Narrow launch-thread qualification for a resident stock Llama forward."""
import torch
from transformers import __version__ as transformers_version

from .kv_append import AppendUpdate

_SUPPORTED_VERSION = "4.44.2"
if transformers_version == _SUPPORTED_VERSION:
    # Other releases can rename the model or cache classes. Only resolve the
    # private implementation on the exact release audited for this path.
    from transformers.cache_utils import DynamicCache
    from transformers.models.llama import modeling_llama as llama

    _STOCK_MODULES = frozenset((
        llama.LlamaForCausalLM, llama.LlamaModel, llama.LlamaDecoderLayer, llama.LlamaMLP,
        llama.LlamaSdpaAttention, llama.LlamaRotaryEmbedding, llama.LlamaRMSNorm,
        torch.nn.ModuleList, torch.nn.Linear, torch.nn.Embedding, torch.nn.SiLU,
    ))


def _plain_cache(cache):
    if cache is None:
        return True
    if type(cache) is DynamicCache:
        update = vars(cache).get("update")
        if update is not None and not (type(update) is AppendUpdate and update.target() is cache):
            return False
        if any(callable(value) for key, value in vars(cache).items() if key != "update"):
            return False
        return all(type(t) is torch.Tensor for t in (*cache.key_cache, *cache.value_cache))
    return (type(cache) is tuple and all(type(pair) is tuple and len(pair) == 2
            and all(type(t) is torch.Tensor for t in pair) for pair in cache))


def supports_plain_launch(model, inputs):
    """Only these worker-owned forwards can omit the temporary default-device mode.

    Inspect the live graph under its placement lease. Model forwards, hooks and
    cached inputs can change between requests. Torch thread state and the device
    completion fence are still installed by run_completion_safe.
    """
    if (transformers_version != _SUPPORTED_VERSION or type(model) is not llama.LlamaForCausalLM
            or type(model.config) is not llama.LlamaConfig or model.config._attn_implementation != "sdpa"
            or model.config.rope_scaling is not None or model.config.pretraining_tp != 1
            or getattr(model, "_djinn_ring_streaming", None) is not None
            or torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks
            or type(inputs.get("input_ids")) is not torch.Tensor):
        return False
    for key, value in inputs.items():
        if key == "past_key_values" and _plain_cache(value):
            continue
        if key in ("use_cache", "return_dict") and type(value) is bool:
            continue
        if key in ("input_ids", "attention_mask", "position_ids", "cache_position") and type(value) is torch.Tensor:
            continue
        return False
    for module in model.modules():
        if (type(module) not in _STOCK_MODULES or module.training or "forward" in vars(module)
                or module._forward_pre_hooks or module._forward_hooks or module._compiled_call_impl is not None
                or any(t is not None and type(t) not in (torch.Tensor, torch.nn.Parameter)
                       for t in (*module._parameters.values(), *module._buffers.values()))):
            return False
        # A callable instance attribute can override a class helper as well as forward.
        for name, value in vars(module).items():
            if callable(value) and not (type(module) is llama.LlamaRotaryEmbedding
                    and name == "rope_init_fn" and value is llama.ROPE_INIT_FUNCTIONS["default"]):
                return False
    return True
