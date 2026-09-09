"""Layer-at-a-time numerical diagnostic, never a performance baseline."""
from contextlib import nullcontext
import torch

GROUPS = {'serial': ((0,), (1,), (2,)), 'batch_two': ((0,), (1, 2)), 'batch_three': ((0, 1, 2),)}


def promote(value, device, dtype, batch):
    if torch.is_tensor(value):
        result = value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
        if result.ndim != 4 or result.shape[:2] != (1, 1):
            raise ValueError('unsupported saved layer context tensor')
        return result.expand(batch, *result.shape[1:]).contiguous()
    if value is None or type(value) in (bool, int, float, str): return value
    if isinstance(value, dict): return {k: promote(v, device, dtype, batch) for k, v in value.items()}
    if isinstance(value, tuple): return tuple(promote(v, device, dtype, batch) for v in value)
    if isinstance(value, list): return [promote(v, device, dtype, batch) for v in value]
    raise ValueError('unsupported saved context value')


def prepare(state, donor, group, device, dtype):
    h = state['hidden']
    if h.ndim != 3 or h.shape[0] != 1 or donor.shape != (1, 1, h.shape[-1]) or donor.dtype != h.dtype:
        raise ValueError('checkpoint/donor mismatch')
    h = h.to(device=device, dtype=dtype).repeat(len(group), 1, 1)
    d = donor.to(device=device, dtype=dtype)
    for row, update in enumerate(group):
        if update not in (0, 1, 2): raise ValueError('unknown update')
        if update:
            width = h.shape[-1] if update == 1 else h.shape[-1] // 2
            h[row, -1, :width] = d[0, 0, :width]
    return h


def parts(model):
    if model.config.model_type == 'gpt2':
        return list(model.transformer.h), [model.transformer.ln_f, model.lm_head]
    if model.config.model_type == 'opt':
        d = model.model.decoder
        return list(d.layers), [p for p in (d.final_layer_norm, d.project_out, model.lm_head) if p is not None]
    raise ValueError('unsupported precision architecture')


@torch.no_grad()
def evaluate(model, checkpoints, donors, cut, *, device, dtype, stage=None, progress=None):
    """Return all algorithms from immutable, independent checkpoint copies.

    stage(module) may move only that module to GPU and restore its original
    fp16 CPU weights afterward. It is not used by the independent full replay.
    """
    layers, tails = parts(model)
    if len(checkpoints) != len(donors) or not checkpoints: raise ValueError('empty/mismatched inputs')
    if not 0 <= cut < len(layers): raise ValueError('cut out of range')
    for state in checkpoints:
        if set(state['context']) != set(range(cut + 1, len(layers))): raise ValueError('incomplete context')
    work = {(i, algorithm, g): prepare(state, donors[i], group, device, dtype)
        for i, state in enumerate(checkpoints) for algorithm, groups in GROUPS.items() for g, group in enumerate(groups)}
    for index in range(cut + 1, len(layers)):
        layer = layers[index]
        with stage(layer) if stage else nullcontext():
            for (i, algorithm, g), hidden in work.items():
                args, kwargs = promote(checkpoints[i]['context'][index], device, dtype, hidden.shape[0])
                work[i, algorithm, g] = layer(hidden, *args, **kwargs)[0]
        if progress: progress('layer', index)
    for index, tail in enumerate(tails):
        with stage(tail) if stage else nullcontext():
            for key, hidden in work.items():
                value = tail(hidden)
                # Final full logits are immediately copied out to avoid holding
                # all case/group vocab matrices on GPU during the diagnostic.
                work[key] = value.cpu() if index == len(tails) - 1 else value
        if progress: progress('tail', index)
    result = [{algorithm: torch.cat([work[i, algorithm, g] for g in range(len(groups))])
               for algorithm, groups in GROUPS.items()} for i in range(len(checkpoints))]
    if any(x.dtype != dtype or not bool(torch.isfinite(x).all()) for r in result for x in r.values()):
        raise ValueError('unexpected/nonfinite actual output dtype')
    return result


@torch.no_grad()
def independent_full_replay(model, ids, extra, cut, state, donor, group, dtype):
    """Native full forward; independent where-mask intervention at saved boundary."""
    blocks, _ = parts(model)
    def replace(_m, _a, output):
        original = state['hidden'].to(output[0].device, dtype=dtype)
        values = torch.stack([original[0].clone() for _ in group])
        channels = torch.arange(values.shape[-1], device=values.device)
        masks = torch.stack([channels < (0 if u == 0 else len(channels) if u == 1 else len(channels)//2) for u in group])
        values[:, -1] = torch.where(masks, donor.to(values.device, dtype=dtype)[0, 0], values[:, -1])
        return (values,) + output[1:]
    handle = blocks[cut].register_forward_hook(replace)
    original_default = torch.get_default_dtype()
    try:
        # Pinned HF OPT creates torch.full(finfo(dtype).min) without dtype
        # before casting its causal mask. Float64 therefore also requires the
        # float64 default during this single-threaded native control; otherwise
        # it overflows in a default-float32 factory, before any suffix executes.
        torch.set_default_dtype(dtype)
        return model(input_ids=ids.repeat(len(group), 1), use_cache=False, return_dict=True,
            **{k: v.repeat(len(group), 1) for k, v in extra.items()}).logits
    finally:
        torch.set_default_dtype(original_default)
        handle.remove()
