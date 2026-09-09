"""R9-D actual intervention batching; no change to the Djinn batch-one contract.

Named GPT-2/OPT eager, unpadded, no-KV baseline. Copies are independent rows,
not sequential mutations of one recipient. Context expansion is closed/fail-closed.
"""
from contextlib import ExitStack
import torch
from baseline import tree_copy
from comparison_backend import UPDATES


def batch_context(value, count):
    if torch.is_tensor(value):
        # Pinned GPT-2/OPT eager layer contexts contain only additive attention
        # masks [1, 1, L, L] or [1, 1, 1, L]. Other tensor roles need a new adapter.
        if value.ndim != 4 or value.shape[:2] != (1, 1):
            raise ValueError('unqualified batched context tensor')
        return value.expand(count, *value.shape[1:]).contiguous()
    if value is None or type(value) in (bool, int, float, str): return value
    if isinstance(value, dict): return {k: batch_context(v, count) for k, v in value.items()}
    if isinstance(value, tuple): return tuple(batch_context(v, count) for v in value)
    if isinstance(value, list): return [batch_context(v, count) for v in value]
    raise ValueError('unqualified batched context value')


@torch.no_grad()
def resume_batch(service, owner, handle, donor):
    worker = service.worker
    if worker.kind not in ('gpt2', 'opt'): raise ValueError('unqualified architecture')
    checkpoint = worker._get(owner, handle)
    working = tree_copy(checkpoint.state, worker.device)
    hidden = working['hidden']
    if hidden.ndim != 3 or hidden.shape[0] != 1: raise ValueError('expected one recipient')
    if donor.shape != (1, 1, hidden.shape[-1]) or donor.dtype != hidden.dtype:
        raise ValueError('donor shape/dtype mismatch')
    value = hidden.repeat(len(UPDATES), 1, 1)
    donor = donor.to(worker.device)
    value[1, -1, :] = donor[0, 0, :]
    half = value.shape[-1] // 2
    value[2, -1, :half] = donor[0, 0, :half]
    with service.region(checkpoint.cut):
        for index in range(checkpoint.cut + 1, len(worker.blocks)):
            args, kwargs = batch_context(working['context'][index], len(UPDATES))
            value = worker.blocks[index](value, *args, **kwargs)[0]
        if worker.kind == 'gpt2': value = worker.model.transformer.ln_f(value)
        else:
            decoder = worker.model.model.decoder
            if decoder.final_layer_norm is not None: value = decoder.final_layer_norm(value)
            if decoder.project_out is not None: value = decoder.project_out(value)
        return worker.model.lm_head(value)


@torch.no_grad()
def full_batch_reference(model, recipient, cut, donor, extra, *, replay_hidden=None):
    """Independent full native batch; no saved recipient or suffix context."""
    blocks = model.transformer.h if model.config.model_type == 'gpt2' else model.model.decoder.layers
    def intervention(_module, _args, output):
        # Optional replay tests the declared operation (consume the SAME saved
        # batch-one checkpoint), while still traversing native full forward.
        # A cold batch-three prefix may differ numerically from batch one.
        hidden = output[0].clone() if replay_hidden is None else torch.stack(
            [replay_hidden[0].to(output[0].device).clone() for _ in range(3)])
        # Each row's original prefix is recomputed by native forward. Construct
        # row masks independently from resume_batch's slice assignments.
        channels = torch.arange(hidden.shape[-1], device=hidden.device)
        patch_masks = torch.stack((channels < 0, channels >= 0, channels < hidden.shape[-1] // 2))
        hidden[:, -1, :] = torch.where(patch_masks, donor.to(hidden.device).expand(3, -1, -1)[:, 0, :], hidden[:, -1, :])
        return (hidden,) + output[1:]
    with ExitStack() as stack:
        stack.callback(blocks[cut].register_forward_hook(intervention).remove)
        return model(input_ids=recipient.repeat(3, 1), use_cache=False, return_dict=True,
            **{k: v.repeat(3, 1) for k, v in extra.items()}).logits
