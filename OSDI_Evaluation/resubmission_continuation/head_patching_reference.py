"""Cold full-model reference for batched head patches at a frozen prefix.

No runtime continuation/store/suffix imports. Recompute the prefix, then replace
it with an independently captured original to isolate suffix batching numerics.
"""
from contextlib import ExitStack

import torch


@torch.no_grad()
def capture(model, ids, *, score_ids=None):
    prefixes, donors = {}, {}
    with ExitStack() as hooks:
        for layer, block in enumerate(model.transformer.h):
            def prefix(_module, args, layer=layer):
                prefixes[layer] = args[0].detach().to('cpu', copy=True)
            def donor(_module, args, layer=layer):
                donors[layer] = args[0][:, -1, :].detach().to('cpu', copy=True)
            hooks.callback(block.register_forward_pre_hook(prefix).remove)
            hooks.callback(block.attn.c_proj.register_forward_pre_hook(donor).remove)
        if score_ids is not None:
            hooks.callback(model.lm_head.register_forward_pre_hook(
                lambda _m, args: (args[0][:, -1:, :],) + args[1:]).remove)
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True).logits.cpu()
    return (output[:, -1, score_ids] if score_ids is not None else output), prefixes, donors


@torch.no_grad()
def full_replay(model, ids, prefixes, donors, patches, *, score_ids=None):
    start = min((layer for patch in patches for layer, _ in patch), default=min(prefixes))
    batch = len(patches)
    tokens = ids.repeat(batch, 1)
    saved = prefixes[start].to(ids.device).expand(batch, -1, -1).clone()
    edits = {}
    for row, patch in enumerate(patches):
        for layer, head in patch:
            edits.setdefault(layer, []).append((row, head))
    with ExitStack() as hooks:
        # All early blocks still run in this independent full-forward oracle.
        hooks.callback(model.transformer.h[start].register_forward_pre_hook(
            lambda _module, args: (saved.clone(),) + args[1:]).remove)
        for layer, selections in edits.items():
            donor = donors[layer].to(ids.device)
            width = model.config.n_embd // model.config.n_head
            def replace(_module, args, donor=donor, selections=selections):
                value = args[0].clone()
                for row, head in selections:
                    value[row, -1, head*width:(head+1)*width] = donor[0, head*width:(head+1)*width]
                return (value,) + args[1:]
            hooks.callback(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(replace).remove)
        if score_ids is not None:
            hooks.callback(model.lm_head.register_forward_pre_hook(
                lambda _m, args: (args[0][:, -1:, :],) + args[1:]).remove)
        output = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False,
                       return_dict=True).logits.cpu()
    return output[:, -1, score_ids] if score_ids is not None else output
