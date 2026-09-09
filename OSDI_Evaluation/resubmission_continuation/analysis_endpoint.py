"""Known-in-advance local analysis alternative; not a service or Djinn endpoint.

Identity reuses the captured output; synthetic B is absent. Donor/capture and
cleanup are charged. Actual two-copy batching shares one suffix weight pass.
"""
import numpy as np
import torch
from baseline import tree_copy
from comparison_batch import batch_context

UPDATES = ('donor_all_channels', 'donor_first_half_channels')


def unpack(reply):
    if reply['dtype'] != 'float16': raise ValueError('unexpected endpoint precision')
    return torch.from_numpy(np.frombuffer(reply['logits'], dtype=np.float16).copy()).reshape(reply['shape'])


@torch.no_grad()
def resume_two(service, owner, handle, donor):
    worker = service.worker; state = worker._get(owner, handle)
    working = tree_copy(state.state, worker.device); hidden = working['hidden']
    if hidden.shape[0] != 1 or donor.shape != (1, 1, hidden.shape[-1]) or donor.dtype != hidden.dtype:
        raise ValueError('invalid independent-copy inputs')
    value = hidden.repeat(2, 1, 1); donor = donor.to(worker.device)
    value[0, -1] = donor[0, 0]; half = hidden.shape[-1] // 2
    value[1, -1, :half] = donor[0, 0, :half]
    with service.region(state.cut):
        for i in range(state.cut + 1, len(worker.blocks)):
            args, kwargs = batch_context(working['context'][i], 2)
            value = worker.blocks[i](value, *args, **kwargs)[0]
        if worker.kind == 'gpt2': value = worker.model.transformer.ln_f(value)
        elif worker.kind == 'opt':
            d = worker.model.model.decoder
            if d.final_layer_norm is not None: value = d.final_layer_norm(value)
            if d.project_out is not None: value = d.project_out(value)
        else: raise ValueError('unqualified two-copy architecture')
        return worker.model.lm_head(value)


@torch.no_grad()
def run(service, case, cut, algorithm, *, observe=False):
    """One local complete endpoint. No fictitious wait, pressure, or client RPC."""
    if algorithm not in ('serial', 'batch_two'): raise ValueError('unknown analysis algorithm')
    owner = 'analysis'; visits = []; hooks = []
    if observe:
        for i, block in enumerate(service.worker.blocks):
            hooks.append(block.register_forward_pre_hook(lambda _m, a, i=i: visits.append([i, a[0].shape[0]])))
    copied = service.hooks.streamer.stats['total_bytes_prefetched'] if service.hooks else 0
    try:
        donor = unpack(service.execute(dict(kind='donor', owner=owner, cut=cut, ids=case['clean_ids'])))
        capture = service.execute(dict(kind='capture', owner=owner, cut=cut, ids=case['corrupt_ids']))
        identity = unpack(capture); handle = capture['handle']
        # This placement is part of both named local algorithms. It does not
        # imply a real off-device opportunity or that a service would park here.
        service.worker.park(owner, handle)
        if algorithm == 'serial':
            results = []
            for update in UPDATES:
                with service.region(cut):
                    results.append(service.worker.resume(owner, handle, update=update,
                        donor=service.donors[owner, cut]).cpu())
            patches = torch.cat(results)
        else:
            patches = resume_two(service, owner, handle, service.donors[owner, cut]).cpu()
        output = {'donor': donor, 'identity': identity, 'patches': patches}
    finally:
        for hook in hooks: hook.remove()
        closed = service.execute(dict(kind='close', owner=owner))
    return output, {'visits': visits, 'closed': closed,
        'weight_bytes': service.hooks.streamer.stats['total_bytes_prefetched'] - copied if service.hooks else 0}
