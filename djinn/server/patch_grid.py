"""Versioned, request-local GPT-2 residual grids under model-v1 admission."""
import asyncio
from contextlib import ExitStack, contextmanager
import time

import torch

from djinn.core.patch_grid_contract import MAX_RESPONSE_BYTES, SCHEMA, validate_grid
from .gpu_reservation import device_allocation_preflight, get_gpu_reservation_controller, GpuReservationRejected
from .gpu_serialization import gpu_execution_guard
from .persistent_state_store import get_persistent_state_store, StateNotFound, StateOwnershipViolation, StateVersionConflict


# The unit of GPU scheduling is one independent intervention. A test-only
# whole-request control changes this constant without changing the wire API.
_BRANCHES_PER_TURN = 1


def validate_call(request):
    spec = request['_patch_grid']
    validate_grid(spec)
    if (request.get('_execution_phase') != 'generic' or any(request.get(k) is not None for k in
            ('_continuation', '_stage', '_stage_options', '_session_prompt', '_model_step', '_capture_attempt',
             '_generation_params', '_generation_projection', '_logits_reduction', 'breakpoint_layer_index'))
            or any(request.get(k) for k in ('use_generate', '_kv_probe', '_session_finalize', '_generation_response'))):
        raise ValueError('patch grid requires a plain generic session request')
    inputs = request.get('inputs', {})
    ids = inputs.get('input_ids')
    if (set(inputs) != {'input_ids'} or not torch.is_tensor(ids) or ids.device.type != 'cpu'
            or ids.dtype != torch.long or ids.ndim != 2 or ids.shape[0] != 1 or not 1 <= ids.shape[1] <= 1024):
        raise ValueError('expected one unpadded int64 CPU input_ids sequence of at most 1024 positions')
    directives = request.get('_activation_directives')
    if spec['op'] == 'capture':
        if not isinstance(directives, dict) or set(directives) != {'capture'}:
            raise ValueError('capture acknowledgement requires stored captures')
        captures = directives['capture']
        if not isinstance(captures, list) or not 1 <= len(captures) <= 64 or any(
                not isinstance(item, dict) or 'expected_version' not in item or item.get('return')
                for item in captures):
            raise ValueError('capture acknowledgement requires conditional, handle-only captures')
    elif directives is not None:
        raise ValueError('evaluation accepts only the grid donor references')


@contextmanager
def _completed(device):
    try:
        yield
    finally:
        if device.type == 'cuda':
            try:
                torch.cuda.current_stream(device).synchronize()
            except BaseException as exc:
                from .completion_safe_launch import mark_gpu_completion_unknown
                mark_gpu_completion_unknown(exc)


def _layout(model, ids, branches, output):
    import transformers
    from transformers.models.gpt2.modeling_gpt2 import GPT2LMHeadModel, GPT2SdpaAttention
    from torch.nn.modules import module as nn_module

    if (transformers.__version__ != '4.44.2' or type(model) is not GPT2LMHeadModel
            or model.config._attn_implementation != 'sdpa' or model.config.add_cross_attention
            or getattr(model, '_djinn_ring_streaming', None) is not None or model.model_parallel
            or any(type(block.attn) is not GPT2SdpaAttention for block in model.transformer.h)):
        raise ValueError('grid requires a resident Transformers 4.44.2 GPT-2 SDPA model')
    device = next(model.parameters()).device
    if (any(p.device != device or p.dtype != torch.float32 for p in model.parameters())
            or any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules())
            or nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks):
        raise ValueError('grid requires uniform FP32 evaluation without additional forward hooks')
    targets = {t for _, _, t in branches}
    if (max(targets) >= len(model.transformer.h) or ids.shape[1] > model.config.n_positions
            or ids.min().item() < 0 or ids.max().item() >= model.config.vocab_size):
        raise ValueError('input token, sequence or target layer outside the registered model')
    row_bytes = model.config.vocab_size * 4
    result_bytes = {'display': len(branches)*8, 'rows': len(branches)*row_bytes,
                    'full': ids.shape[1]*row_bytes}[output]
    if result_bytes > MAX_RESPONSE_BYTES:
        raise ValueError('grid exceeds the response byte limit')
    return device, targets


@torch.inference_mode()
def _capture_recipient(model, ids, targets):
    cuts, context = {}, {}
    with ExitStack() as hooks:
        for i, block in enumerate(model.transformer.h):
            if i > min(targets):
                def save_context(module, args, kwargs, index=i):
                    context[index] = (args[1:], dict(kwargs))
                hooks.callback(block.register_forward_pre_hook(save_context, with_kwargs=True).remove)
            if i in targets:
                def save_cut(module, args, result, index=i):
                    cuts[index] = result[0].clone()
                hooks.callback(block.register_forward_hook(save_cut).remove)
        model.transformer(input_ids=ids, use_cache=False)
    return cuts, context


@torch.inference_mode()
def _branch(model, cuts, context, donor, layer, output):
    hidden = cuts[layer].clone()
    hidden[:, -1:, :].copy_(donor)
    for i in range(layer+1, len(model.transformer.h)):
        args, kwargs = context[i]
        hidden = model.transformer.h[i](hidden, *args, **kwargs)[0]
    logits = model.lm_head(model.transformer.ln_f(hidden))
    if output == 'full':
        return logits.cpu()
    row = logits[0, -1].cpu()
    if output == 'rows':
        return row
    value, index = row.softmax(dim=-1).max(dim=-1)
    return index.item(), value.item()


async def _evaluate(request):
    from .model_cache_v23 import get_model_cache_v23
    spec, hold = request['_patch_grid'], request['_v1_hold']
    ids, fingerprint = request['inputs']['input_ids'], request['fingerprint']
    branches, output = spec['branches'], spec['output']
    cache, store = get_model_cache_v23(), get_persistent_state_store()
    owner = hold.lease.session_id
    guard = dict(phase='patch_grid', deadline=hold.deadline_monotonic)
    start = time.monotonic_ns()
    async with gpu_execution_guard(**guard):
        hold.check()
        model = cache.get_model(fingerprint)
        with cache.placement_lease(fingerprint, expected=spec.get('placement'), expected_model=model) as lease:
            placement = lease.identity
            device, targets = _layout(model, ids, branches, output)
            versions = {name: version for name, version, _ in branches}
            context_bytes = 4 * model.config.n_embd * (len(targets)*ids.shape[1] + len(versions))
            workspace = get_gpu_reservation_controller().workspace_estimate('unknown', ids.shape[1], 0)
            with device_allocation_preflight(device, workspace, phase='grid_prepare', persistent_bytes=context_bytes):
                with store.request_scope(hold), store.borrow_many_for_execution(
                        session_id=owner, expected_versions=versions, preserve_placement=True) as borrowed:
                    with _completed(device), torch.inference_mode():
                        if any(v.shape != (1, 1, model.config.n_embd) or v.dtype != torch.float32
                               for v in borrowed.values()):
                            raise ValueError('grid donor must be one FP32 residual row of the target width')
                        # Independent snapshots allow a concurrent recapture between branches.
                        donors = {k: v.to(device=device, copy=True) for k, v in borrowed.items()}
                        cuts, context = _capture_recipient(model, ids.to(device), targets)
    del borrowed
    if output == 'rows':
        result = torch.empty((len(branches), model.config.vocab_size), dtype=torch.float32, device='cpu')
    elif output == 'display':
        result = {'token_ids': torch.empty(len(branches), dtype=torch.int32, device='cpu'),
                  'probabilities': torch.empty(len(branches), dtype=torch.float32, device='cpu')}
    else:
        result = None
    block_calls = len(model.transformer.h)
    branch_start = time.monotonic_ns()
    for offset in range(0, len(branches), _BRANCHES_PER_TURN):
        async with gpu_execution_guard(**guard):
            hold.check()
            with cache.placement_lease(fingerprint, expected=placement, expected_model=model):
                with device_allocation_preflight(device, workspace, phase='grid_suffix'):
                    for i in range(offset, min(offset + _BRANCHES_PER_TURN, len(branches))):
                        hold.check()
                        name, _, layer = branches[i]
                        with _completed(device):
                            value = _branch(model, cuts, context, donors[name], layer, output)
                        if output == 'display':
                            result['token_ids'][i], result['probabilities'][i] = value
                        elif output == 'rows':
                            result[i].copy_(value)
                        else:
                            result = value
                        block_calls += len(model.transformer.h) - layer - 1
                        # Let independent connections submit even in the whole-grid diagnostic.
                        await asyncio.sleep(0)
    hold.check()
    metrics = dict(schema=SCHEMA, output=output, branches=len(branches), placement=placement,
                   target_block_calls=block_calls, prepare_start_ns=start,
                   branches_start_ns=branch_start, finish_ns=time.monotonic_ns())
    return dict(status='success', result=result, metrics={'patch_grid': metrics})


async def execute_grid(server, request):
    spec = request['_patch_grid']
    if spec['op'] == 'capture':
        # Existing V1 publication, conditional write and admission paths own the capture.
        request['_logits_reduction'] = 'last_token'
        response = await server._execute_model_steps(request)
        if response.get('status') == 'success':
            response['result'] = None
            response['metrics']['patch_grid'] = dict(schema=SCHEMA, output='ack')
        return response
    try:
        return await _evaluate(request)
    except StateVersionConflict as exc:
        return server._v1_error('STATE_VERSION_CONFLICT', str(exc), state_id=exc.state_id,
                                expected_version=exc.expected, actual_version=exc.actual)
    except (StateNotFound, StateOwnershipViolation, ValueError) as exc:
        return server._v1_error('PATCH_GRID_REFUSED', str(exc))
    except GpuReservationRejected as exc:
        return exc.response()
