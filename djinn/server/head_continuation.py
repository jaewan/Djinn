"""Bounded GPT-2 attention-head analyses using existing continuation ownership.

No new allocator, state store, RPC, or lease manager. One full capture saves the
requested block-input checkpoints or final-position donor head values; independent
patch sets can share a suffix batch. Originals remain reusable until owner close.
"""
from contextlib import ExitStack
import uuid
import weakref

import torch

from .continuation_contract import SCHEMA, ContinuationError
from .continuation_executor import Record, TensorMember
from .gpu_reservation import device_allocation_preflight


def _check_adapter(adapter, request):
    if adapter.kind != 'gpt2' or getattr(adapter.model.config, 'add_cross_attention', False):
        raise ContinuationError('head continuation supports named eager GPT-2 only')
    ids = request.get('score_ids')
    if ids is not None and any(i >= adapter.model.config.vocab_size for i in ids):
        raise ContinuationError('score token outside vocabulary')


def _scores(output, request):
    logits = output['logits'] if isinstance(output, dict) else output.logits
    ids = request.get('score_ids')
    return {'logits': logits[:, -1, ids] if ids is not None else logits}


def capture_heads(executor, adapter, inputs, owner, fingerprint, request):
    _check_adapter(adapter, request)
    layers = request['layers']
    if layers[-1] >= len(adapter.blocks):
        raise ContinuationError('head-capture layer outside model')
    role = request['role']
    key = uuid.uuid4().hex
    versions, memo = {}, {}
    tree = {'checkpoints': {}, 'context': {}, 'donors': {}}
    total_bytes = 0

    def encode(value):
        nonlocal total_bytes
        if torch.is_tensor(value):
            if id(value) not in memo:
                state_id = 'continuation-' + key + '-' + str(len(memo))
                entry = executor.store.persist(state_id=state_id, session_id=owner, tensor=value,
                                               name='head-continuation:' + role)
                versions[state_id] = entry.version
                total_bytes += entry.nbytes
                memo[id(value)] = (value, TensorMember(state_id))
            return memo[id(value)][1]
        if value is None or type(value) in (str, int, bool, float):
            return value
        if type(value) is dict and all(type(k) in (str, int) for k in value):
            return {k: encode(v) for k, v in value.items()}
        if type(value) in (list, tuple):
            return type(value)(encode(v) for v in value)
        raise ContinuationError('unsupported head context ' + type(value).__name__)

    def recipient(layer):
        def observe(_module, args, kwargs):
            if layer in tree['context'] or kwargs.get('use_cache') is not False:
                raise ContinuationError('unexpected head-capture invocation/cache mode')
            if layer in layers:
                hidden = args[0]
                if hidden.ndim != 3 or hidden.shape[0] != 1:
                    raise ContinuationError('invalid head checkpoint geometry')
                tree['checkpoints'][layer] = encode(hidden)
            tree['context'][layer] = encode((args[1:], kwargs))
        return observe

    def donor(layer):
        def observe(_module, args):
            if layer in tree['donors'] or args[0].shape[0] != 1:
                raise ContinuationError('unexpected donor invocation/geometry')
            tree['donors'][layer] = encode(args[0][:, -1, :])
        return observe

    try:
        with ExitStack() as hooks:
            if request.get('score_ids') is not None:
                # The scientific endpoint needs only final-position scores.
                # Still execute lm_head normally so binding/region hooks apply.
                hooks.callback(adapter.model.lm_head.register_forward_pre_hook(
                    lambda _m, args: (args[0][:, -1:, :],) + args[1:]).remove)
            if role == 'recipient':
                for layer in range(layers[0], len(adapter.blocks)):
                    hooks.callback(adapter.blocks[layer].register_forward_pre_hook(
                        recipient(layer), with_kwargs=True).remove)
            else:
                for layer in layers:
                    hooks.callback(adapter.blocks[layer].attn.c_proj.register_forward_pre_hook(donor(layer)).remove)
            output = _scores(adapter.forward(inputs), request)
        expected = tree['checkpoints'] if role == 'recipient' else tree['donors']
        if set(expected) != set(layers):
            raise ContinuationError('incomplete head capture')
        executor._records[key] = Record(owner, fingerprint, weakref.ref(adapter.model), adapter.signature,
            layers[0]-1, 'head_' + role, tree, versions, total_bytes)
    except BaseException:
        for state_id in versions:
            executor.store.release(state_id=state_id, session_id=owner)
        raise
    return output, {'schema': SCHEMA, 'op': 'capture_heads', 'role': role,
        'handle': {'schema': SCHEMA, 'id': key}, 'layers': list(layers), 'tensor_bytes': total_bytes,
        'members': len(versions), 'immutable': True, 'score_ids': request.get('score_ids'),
        'execution_region': adapter.last_region, 'lifecycle': executor.lifecycle('capture')}


def _member_ids(tree):
    if isinstance(tree, TensorMember):
        return {tree.state_id}
    if isinstance(tree, dict):
        return set().union(*(_member_ids(v) for v in tree.values())) if tree else set()
    if isinstance(tree, (tuple, list)):
        return set().union(*(_member_ids(v) for v in tree)) if tree else set()
    return set()


def resume_heads(executor, adapter, inputs, owner, fingerprint, request):
    _check_adapter(adapter, request)
    if inputs:
        raise ContinuationError('head resume consumes owned checkpoints, not replacement inputs')
    recipient = executor._get(owner, request['handle'], fingerprint, adapter, 'head_recipient')
    donor = executor._get(owner, request['donor'], fingerprint, adapter, 'head_donor')
    patches = request['patches']
    sites = {tuple(site) for patch in patches for site in patch}
    heads = adapter.model.config.n_head
    if any(layer not in donor.tree['donors'] or head >= heads for layer, head in sites):
        raise ContinuationError('head site outside captured donor/model')
    if request.get('schedule', 'fixed') == 'growing':
        return _resume_growing(executor, adapter, owner, recipient, donor, request)
    start = min((layer for layer, _ in sites), default=min(recipient.tree['checkpoints']))
    if start not in recipient.tree['checkpoints']:
        raise ContinuationError('required recipient prefix was not captured')
    tree = {'hidden': recipient.tree['checkpoints'][start],
            'context': {i: recipient.tree['context'][i] for i in range(start, len(adapter.blocks))},
            'donors': {i: donor.tree['donors'][i] for i in sorted({layer for layer, _ in sites})}}
    wanted = _member_ids(tree)
    all_versions = recipient.versions | donor.versions
    versions = {key: all_versions[key] for key in wanted}
    hidden_key = tree['hidden'].state_id
    batch = len(patches)
    with executor.store.borrow_many_for_execution(session_id=owner, expected_versions=versions) as members:
        needed = sum(t.numel()*t.element_size()*(batch if key == hidden_key else 1)
                     for key, t in members.items())
        with device_allocation_preflight(adapter.device, needed, phase='continuation_working_copy'):
            copies = {key: (tensor.expand(batch, -1, -1).clone() if key == hidden_key else tensor.clone())
                      for key, tensor in members.items()}
        working = executor._decode(tree, copies)
        width = adapter.model.config.n_embd // heads
        by_layer = {}
        for row, patch in enumerate(patches):
            for layer, head in patch:
                by_layer.setdefault(layer, []).append((row, head))
        with ExitStack() as hooks:
            for layer, edits in by_layer.items():
                values = working['donors'][layer]
                if tuple(values.shape) != (1, adapter.model.config.n_embd) or values.dtype != adapter.dtype:
                    raise ContinuationError('head donor geometry/precision mismatch')
                def replace(_module, args, edits=edits, values=values):
                    size = args[0].numel() * args[0].element_size()
                    with device_allocation_preflight(adapter.device, size, phase='continuation_head_patch'):
                        value = args[0].clone()
                    for row, head in edits:
                        lo = head*width
                        value[row, -1, lo:lo+width].copy_(values[0, lo:lo+width])
                    return (value,) + args[1:]
                hooks.callback(adapter.blocks[layer].attn.c_proj.register_forward_pre_hook(replace).remove)
            with adapter.region(start-1):
                output = adapter.suffix(start-1, working, last_token_only=request.get('score_ids') is not None)
            result = _scores(output, request)
    return result, {'schema': SCHEMA, 'op': 'resume_heads', 'handle': dict(request['handle']),
        'immutable': True, 'start_layer': start, 'batch_size': batch,
        'borrowed_members': len(versions), 'working_copy_bytes': needed,
        'score_ids': request.get('score_ids'), 'execution_region': adapter.last_region,
        'lifecycle': executor.lifecycle('resume')}


def _resume_growing(executor, adapter, owner, recipient, donor, request):
    """Complete singleton map only; each row starts from its original prefix.

    This is an opt-in named inference schedule, not general dynamic batching.
    Checkpoints use the same versioned borrow and completion path as fixed
    resumes. Each known temporary is preflighted while its inputs remain live;
    this is not a bound on opaque model/kernel workspace.
    """
    patches = request['patches']
    layers, heads = len(adapter.blocks), adapter.model.config.n_head
    expected = {(layer, head) for layer in range(layers) for head in range(heads)}
    sites = [tuple(patch[0]) for patch in patches if len(patch) == 1]
    if len(sites) != len(patches) or len(sites) != len(expected) or set(sites) != expected:
        raise ContinuationError('growing requires the complete unique singleton head map')
    if request.get('score_ids') is None:
        raise ContinuationError('growing requires the final-position score endpoint')
    if any(layer not in recipient.tree['checkpoints'] or layer not in recipient.tree['context']
           for layer in range(layers)):
        raise ContinuationError('growing requires every original recipient prefix/context')
    tree = {'checkpoints': recipient.tree['checkpoints'], 'context': recipient.tree['context'],
            'donors': {layer: donor.tree['donors'][layer] for layer in range(layers)}}
    wanted = _member_ids(tree)
    all_versions = recipient.versions | donor.versions
    versions = {key: all_versions[key] for key in wanted}
    # Compute all row mappings once. Final order must be the caller's order,
    # including a non-layer-major complete map.
    births = {layer: [row for row, (site, _) in enumerate(sites) if site == layer]
              for layer in range(layers)}
    active = []
    charged = 0
    with executor.store.borrow_many_for_execution(session_id=owner, expected_versions=versions) as members:
        needed = sum(t.numel()*t.element_size() for t in members.values())
        with device_allocation_preflight(adapter.device, needed, phase='continuation_working_copy'):
            copies = {key: tensor.clone() for key, tensor in members.items()}
        charged += needed
        working = executor._decode(tree, copies)
        shape = tuple(working['checkpoints'][0].shape)
        if len(shape) != 3 or shape[0] != 1 or shape[-1] != adapter.model.config.n_embd:
            raise ContinuationError('invalid growing checkpoint geometry')
        for layer in range(layers):
            prefix, values = working['checkpoints'][layer], working['donors'][layer]
            if (tuple(prefix.shape) != shape or prefix.dtype != adapter.dtype or
                    tuple(values.shape) != (1, shape[-1]) or values.dtype != adapter.dtype):
                raise ContinuationError('growing checkpoint/donor geometry or precision mismatch')
        width = shape[-1] // heads
        with ExitStack() as hooks:
            for layer in range(layers):
                def introduce(_module, args, layer=layer):
                    nonlocal charged
                    incoming = working['checkpoints'][layer].expand(len(births[layer]), -1, -1)
                    size = (len(active)+len(births[layer]))*incoming[0].numel()*incoming.element_size()
                    with device_allocation_preflight(adapter.device, size, phase='continuation_growing_rows'):
                        value = torch.cat((args[0], incoming), dim=0) if active else incoming.clone()
                    charged += size
                    active.extend(births[layer])
                    return (value,) + args[1:]
                def replace(_module, args, layer=layer):
                    nonlocal charged
                    size = args[0].numel()*args[0].element_size()
                    with device_allocation_preflight(adapter.device, size, phase='continuation_head_patch'):
                        value = args[0].clone()
                    charged += size
                    positions = {row: position for position, row in enumerate(active)}
                    for row in births[layer]:
                        head = sites[row][1]
                        lo = head*width
                        value[positions[row], -1, lo:lo+width].copy_(working['donors'][layer][0, lo:lo+width])
                    return (value,) + args[1:]
                hooks.callback(adapter.blocks[layer].register_forward_pre_hook(introduce).remove)
                hooks.callback(adapter.blocks[layer].attn.c_proj.register_forward_pre_hook(replace).remove)
            with adapter.region(-1):
                output = adapter.suffix(-1, {'hidden': working['checkpoints'][0], 'context': working['context']},
                                        last_token_only=True)
            result = _scores(output, request)
            order = [active.index(row) for row in range(len(patches))]
            # Score-sized reorder, not a second full vocabulary allocation.
            size = result['logits'].numel()*result['logits'].element_size()
            with device_allocation_preflight(adapter.device, size, phase='continuation_score_order'):
                result = {'logits': result['logits'][order]}
            charged += size
    return result, {'schema': SCHEMA, 'op': 'resume_heads', 'handle': dict(request['handle']),
        'schedule': 'growing', 'immutable': True, 'start_layer': 0, 'batch_size': len(patches),
        'borrowed_members': len(versions), 'working_copy_bytes': needed,
        'known_temporary_allocation_bytes': charged, 'score_ids': request['score_ids'],
        'execution_region': adapter.last_region, 'lifecycle': executor.lifecycle('resume')}
