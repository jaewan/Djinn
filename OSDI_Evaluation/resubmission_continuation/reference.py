"""Independent full-forward oracle. Never imports baseline or Djinn suffix code."""
import torch


def cut_module(model, cut):
    kind = model.config.model_type
    if kind == 'gpt2':
        return model.transformer.h[cut]
    if kind == 'llama':
        return model.model.layers[cut]
    if kind == 'opt':
        return model.model.decoder.layers[cut]
    raise ValueError('unsupported reference model')


@torch.no_grad()
def full_reference(model, ids, cut, *, donor=None, update='identity', inputs=None):
    """Recompute the WHOLE recipient for every independent intervention."""
    observed = {}

    def hook(_module, _args, output):
        hidden = output[0]
        observed['original'] = hidden.detach().clone()
        if update == 'identity':
            return output
        replacement = hidden.clone()
        if update == 'donor_all_channels':
            replacement[:, -1:, :] = donor.to(hidden.device)
        elif update == 'donor_first_half_channels':
            half = hidden.shape[-1] // 2
            replacement[:, -1:, :half] = donor.to(hidden.device)[:, :, :half]
        else:
            raise ValueError('unsupported oracle update')
        return (replacement,) + output[1:]

    handle = cut_module(model, cut).register_forward_hook(hook)
    try:
        logits = model(input_ids=ids, use_cache=False, return_dict=True, **(inputs or {})).logits
        return logits.detach().clone(), observed['original']
    finally:
        handle.remove()
