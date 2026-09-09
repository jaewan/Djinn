"""R9-M evaluation-only GPT-2 singleton map without persisted deep prefixes.

The clean and untouched recipient rows remain at physical rows 0 and 1. At
each block, singleton intervention rows are born from the current recipient
row, then patched from the clean row's current pre-projection head values.
Only the ordered final score tensors leave this function, on CPU. No claim
about latency, service integration, arbitrary masks or adaptive maps follows.

This named eager GPT-2 path deliberately omits an attention mask: every token
is valid, while GPT-2 provides causal masking. A two-row padding mask cannot
broadcast to the growing batch, so padded/unequal geometry is not supported.
"""
from contextlib import ExitStack

import torch
from transformers import GPT2LMHeadModel


def _validate(model, clean_ids, corrupt_ids, patches, score_ids):
    """Reject unsupported requests before installing hooks or executing a block."""
    if type(model) is not GPT2LMHeadModel:
        raise ValueError('R9-M supports named GPT2LMHeadModel only')
    if model.config._attn_implementation != 'eager':
        raise ValueError('R9-M requires eager attention')
    if any(module.training for module in model.modules()):
        raise ValueError('R9-M requires evaluation mode')
    layers, heads = model.config.n_layer, model.config.n_head
    if layers != len(model.transformer.h) or heads <= 0 or model.config.n_embd % heads:
        raise ValueError('invalid GPT-2 geometry')
    width = model.config.n_embd
    if getattr(model.config, 'pruned_heads', None) or any(
            block.attn.num_heads != heads or block.attn.split_size != width or
            tuple(block.attn.c_proj.weight.shape) != (width, width)
            for block in model.transformer.h):
        raise ValueError('unpruned matching attention geometry required')
    device = model.transformer.wte.weight.device
    if any(parameter.device != device for parameter in model.parameters()):
        raise ValueError('R9-M requires one resident model device')
    for ids in (clean_ids, corrupt_ids):
        if (not isinstance(ids, torch.Tensor) or ids.dtype != torch.long or
                ids.ndim != 2 or ids.shape[0] != 1 or
                not 0 < ids.shape[1] <= model.config.n_positions or ids.device != device):
            raise ValueError('single-row nonempty long ids on model device required')
        if bool(((ids < 0) | (ids >= model.config.vocab_size)).any()):
            raise ValueError('token id outside vocabulary')
    if clean_ids.shape != corrupt_ids.shape:
        raise ValueError('identical unpadded clean/recipient geometry required')
    if not isinstance(patches, (list, tuple)) or len(patches) != layers * heads:
        raise ValueError('complete singleton head map required')
    sites = []
    for patch in patches:
        if (not isinstance(patch, (list, tuple)) or len(patch) != 1 or
                not isinstance(patch[0], (list, tuple)) or len(patch[0]) != 2 or
                any(type(value) is not int for value in patch[0])):
            raise ValueError('singleton integer layer/head pairs required')
        layer, head = patch[0]
        if not 0 <= layer < layers or not 0 <= head < heads:
            raise ValueError('head site outside model')
        sites.append((layer, head))
    if len(set(sites)) != layers * heads:
        raise ValueError('unique complete singleton head map required')
    if (not isinstance(score_ids, (list, tuple)) or not score_ids or
            any(type(index) is not int or not 0 <= index < model.config.vocab_size
                for index in score_ids) or len(set(score_ids)) != len(score_ids)):
        raise ValueError('unique nonempty score vocabulary ids required')
    return layers, heads, sites


def _install(hooks, module, function):
    handle = module.register_forward_pre_hook(function)
    hooks.callback(handle.remove)


@torch.no_grad()
def fused(model, clean_ids, corrupt_ids, patches, score_ids):
    """Return CPU ``clean[1,S]``, ``corrupt[1,S]`` and map ``scores[L*H,S]``.

    ``patches`` is the complete unique ``[[[layer, head]], ...]`` map in any
    requested order. This prototype does not save intermediate base rows after
    the call. Temporary activation copies still exist during the fused forward.
    External c_attn hooks can independently observe actual block-row work.
    """
    layers, heads, sites = _validate(model, clean_ids, corrupt_ids, patches, score_ids)
    width = model.config.n_embd // heads
    births = {layer: [index for index, site in enumerate(sites) if site[0] == layer]
              for layer in range(layers)}
    active = []
    positions = {}
    tokens = torch.cat((clean_ids, corrupt_ids), dim=0)
    with ExitStack() as hooks:
        for layer, block in enumerate(model.transformer.h):
            def introduce(_module, args, layer=layer):
                incoming = args[0]
                if incoming.shape[0] != 2 + len(active):
                    raise ValueError('base/intervention row identity lost')
                recipient = incoming[1:2]
                born = recipient.expand(len(births[layer]), -1, -1)
                value = torch.cat((incoming, born), dim=0)
                for index in births[layer]:
                    positions[index] = 2 + len(active)
                    active.append(index)
                return (value,) + args[1:]

            def patch(_module, args, layer=layer):
                value = args[0].clone()
                for index in births[layer]:
                    head = sites[index][1]
                    selection = slice(head * width, (head + 1) * width)
                    value[positions[index], -1, selection] = args[0][0, -1, selection]
                return (value,) + args[1:]

            _install(hooks, block, introduce)
            _install(hooks, block.attn.c_proj, patch)
        _install(hooks, model.lm_head, lambda _module, args: (args[0][:, -1:, :],) + args[1:])
        output = model(input_ids=tokens, use_cache=False, return_dict=True).logits
        scores = output[:, -1, list(score_ids)]
    if len(active) != len(sites) or set(active) != set(range(len(sites))):
        raise ValueError('missing or duplicate intervention rows')
    ordered = [positions[index] for index in range(len(sites))]
    return {'clean': scores[0:1].detach().cpu(),
            'corrupt': scores[1:2].detach().cpu(),
            'scores': scores[ordered].detach().cpu()}
