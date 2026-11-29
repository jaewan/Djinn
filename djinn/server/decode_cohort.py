"""Bounded homogeneous decode batching under Djinn's GPU guard.

This core is not a route. Inputs are owned snapshots: a bounded CPU pending suffix and
equal-length legacy KV on the model device per member.
The cohort is fixed: revocation aborts the whole cohort without publishing any
results. CUDA requires explicit admission and a completion-safe operation runner.
No padding, sampling, EOS stopping or dynamic membership.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import time
from typing import Callable

import torch

from djinn.server.gpu_serialization import gpu_execution_guard, gpu_serialization_enabled


@dataclass(frozen=True)
class DecodeMember:
    session_id: str
    epoch: int
    pending_token: torch.Tensor
    past_key_values: tuple


@dataclass(frozen=True)
class DecodeResult:
    session_id: str
    epoch: int
    generated_ids: torch.Tensor
    past_key_values: tuple
    final_logits: torch.Tensor


@dataclass(frozen=True)
class CohortResult:
    members: tuple[DecodeResult, ...]
    forward_calls: int
    packed_input_bytes: int
    detached_output_bytes: int
    final_packed_kv_bytes: int
    cache_layout: str = 'dynamic'
    pack_copy_bytes: int = 0
    cache_initialization_bytes: int = 0
    phase_seconds: dict = field(default_factory=dict)


def _cpu_tensor(tensor):
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu':
        raise ValueError('decode cohort prototype requires CPU tensors')


def _validate(model, members, steps, max_packed_kv_bytes, *, allow_cuda=False, max_pending_tokens=1):
    from djinn.server.generation_projection import validate_qwen2_projection_model

    validate_qwen2_projection_model(model)
    if getattr(model, '_djinn_ring_streaming', None) is not None:
        raise ValueError('decode cohort requires resident weights, not ring streaming')
    if not gpu_serialization_enabled():
        raise ValueError('decode cohort requires the execution guard')
    if type(steps) is not int or steps <= 0:
        raise ValueError('steps must be a positive integer')
    if type(max_packed_kv_bytes) is not int or max_packed_kv_bytes <= 0:
        raise ValueError('max_packed_kv_bytes must be a positive integer')
    if not members:
        raise ValueError('empty cohort')
    device = next(model.parameters()).device
    if device.type != 'cpu' and not (allow_cuda and device.type == 'cuda'):
        raise ValueError('CUDA cohort requires explicit device ownership')
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.device != device:
            raise ValueError('cohort requires one resident model device')
    if type(max_pending_tokens) is not int or not 1 <= max_pending_tokens <= 32:
        raise ValueError('pending-token cap must be between 1 and 32')
    pending_length = None
    identities = set()
    geometry = None
    input_bytes = 0
    config = model.config
    dtype = next(model.parameters()).dtype
    for member in members:
        if (not isinstance(member.session_id, str) or not member.session_id
                or type(member.epoch) is not int or member.epoch < 0
                or member.session_id in identities):
            raise ValueError('members require distinct session identifiers and valid epochs')
        identities.add(member.session_id)
        token = member.pending_token
        if not isinstance(token, torch.Tensor) or token.device.type != 'cpu':
            raise ValueError('pending token must be CPU-owned input')
        if (token.dtype != torch.long or token.ndim != 2 or token.shape[0] != 1
                or not 1 <= token.shape[1] <= max_pending_tokens):
            raise ValueError('each member requires a bounded int64 pending suffix')
        if pending_length is not None and token.shape[1] != pending_length:
            raise ValueError('pending suffix lengths must match')
        pending_length = token.shape[1]
        if pending_length > 1 and steps == 1:
            raise ValueError('multi-token G1 must preserve full logits via the ordinary route')
        if token.min().item() < 0 or token.max().item() >= config.vocab_size:
            raise ValueError('pending token is outside vocabulary')
        cache = member.past_key_values
        if not isinstance(cache, tuple) or len(cache) != config.num_hidden_layers:
            raise ValueError('legacy KV must cover every model layer')
        shapes = []
        for pair in cache:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError('legacy KV requires key/value pairs')
            for tensor in pair:
                if not isinstance(tensor, torch.Tensor) or tensor.device != device:
                    raise ValueError('KV must reside on the model device')
                if (tensor.ndim != 4 or tensor.shape[0] != 1
                        or tensor.shape[1] != config.num_key_value_heads
                        or tensor.shape[2] <= 0
                        or tensor.shape[3] != config.hidden_size // config.num_attention_heads
                        or tensor.dtype != dtype):
                    raise ValueError('unsupported KV geometry or dtype')
                shapes.append(tuple(tensor.shape))
                input_bytes += tensor.numel() * tensor.element_size()
        if len(set(shapes)) != 1 or (geometry is not None and geometry != shapes):
            raise ValueError('cohort requires equal KV lengths and geometry')
        geometry = shapes
    length = geometry[0][2]
    final_bytes = input_bytes // length * (length + pending_length + steps - 1)
    if final_bytes > max_packed_kv_bytes:
        raise ValueError('packed KV payload budget exceeded')
    return input_bytes, final_bytes


async def decode_cohort(model, members, *, steps: int, max_packed_kv_bytes: int,
                        revoked: Callable[[DecodeMember], bool] | None = None,
                        cache_layout='dynamic', _operation_runner=None, allow_cuda=False, max_pending_tokens=1, projection='full'):
    """Advance a fixed cohort, one guarded model call per token iteration.

    max_packed_kv_bytes bounds the final packed KV payload ONLY, not peak RSS,
    model workspace, original snapshots or independently detached results.
    Caller owns immutable snapshots and the model throughout this await.
    Returned KV includes each input pending suffix and all but the last newly
    generated token, matching run_generation_loop's continuation boundary.
    """
    members = tuple(members)
    if cache_layout not in ('dynamic', 'static', 'reserved'):
        raise ValueError('cache_layout must be dynamic, static or reserved')
    input_bytes, final_bytes = _validate(model, members, steps, max_packed_kv_bytes,
                                         allow_cuda=allow_cuda, max_pending_tokens=max_pending_tokens)
    from .generation_projection import generation_projection_mode
    generation_projection_mode({'generation_projection': projection})
    pending_length = members[0].pending_token.shape[1]
    phase_seconds = {}
    device = next(model.parameters()).device
    if device.type == 'cuda' and _operation_runner is None:
        raise ValueError('CUDA cohort requires a completion-safe operation runner')

    def check():
        if revoked is not None and any(revoked(member) for member in members):
            raise RuntimeError('DECODE_COHORT_REVOKED: no results published')

    async def operation(phase, launch):
        async with gpu_execution_guard(phase='experimental_cohort_' + phase):
            check()  # Recheck after queueing and before every issuing operation.
            began = time.perf_counter()
            try:
                if _operation_runner is None:
                    return launch()
                return await _operation_runner(phase, launch)
            finally:
                phase_seconds[phase] = phase_seconds.get(phase, 0.0) + time.perf_counter() - began

    def pack():
        # Copy once on entry. Never mutate caller caches, including on failure.
        with torch.no_grad():
            positions = None
            if cache_layout == 'reserved':
                from .cohort_kv_cache import CohortKVCache
                length = members[0].past_key_values[0][0].shape[2]
                packed = CohortKVCache(members, length + pending_length + steps - 1)
            elif cache_layout == 'static':
                from transformers.cache_utils import StaticCache
                length = members[0].past_key_values[0][0].shape[2]
                packed = StaticCache(model.config, max_batch_size=len(members),
                    max_cache_len=length + pending_length + steps - 1, device=device,
                    dtype=next(model.parameters()).dtype)
                # Normalize one layer at a time, rather than retaining an
                # additional complete legacy batch alongside the static cache.
                for layer in range(model.config.num_hidden_layers):
                    for kind, buffers in enumerate((packed.key_cache, packed.value_cache)):
                        buffers[layer][:, :, :length, :].copy_(torch.cat(
                            [m.past_key_values[layer][kind] for m in members], 0))
                positions = torch.arange(length, length + pending_length + steps - 1, device=device)
            else:
                packed = tuple(tuple(torch.cat([m.past_key_values[layer][kind] for m in members], 0)
                                     for kind in range(2))
                               for layer in range(model.config.num_hidden_layers))
            pending = torch.cat([member.pending_token for member in members], 0).to(device)
        return packed, pending, positions

    cache, tokens, positions = await operation('pack', pack)
    generated = []
    for _step in range(steps):
        def launch():
            with torch.no_grad():
                offset = 0 if _step == 0 else pending_length + _step - 1
                width = pending_length if _step == 0 else 1
                extra = {} if positions is None else {'cache_position': positions[offset:offset + width]}
                hook = None
                try:
                    if projection == 'qwen2_last_position_v1' and width > 1:
                        hook = model.lm_head.register_forward_pre_hook(
                            lambda head, args: (args[0][:, -1:, :],))
                    from .qwen2_native_gqa import native_gqa_scope
                    with native_gqa_scope(model):
                        output = model(input_ids=tokens, past_key_values=cache,
                                       use_cache=True, return_dict=True, **extra)
                finally:
                    if hook is not None:
                        hook.remove()
                updated = output.past_key_values
                if cache_layout != 'reserved' and hasattr(updated, 'to_legacy_cache'):
                    updated = updated.to_legacy_cache()
                last_logits = output.logits[:, -1:, :]
                return updated, last_logits, last_logits.argmax(-1)
        cache, logits, tokens = await operation('decode', launch)
        generated.append(tokens)
        # The issuing operation is complete. Give cancellation/control work a boundary.
        await asyncio.sleep(0)
    check()
    def detach():
        results, detached_bytes = [], 0
        with torch.no_grad():
            all_tokens = torch.cat(generated, -1)
            pairs = (tuple(zip(cache.key_cache, cache.value_cache))
                     if cache_layout == 'static' else cache.to_legacy_cache() if cache_layout == 'reserved' else cache)
            for index, member in enumerate(members):
                private_cache = tuple(tuple(t[index:index + 1].clone() for t in pair)
                                      for pair in pairs)
                ids = all_tokens[index:index + 1].clone()
                last_logits = logits[index:index + 1].clone()
                detached_bytes += sum(t.numel() * t.element_size()
                                      for pair in private_cache for t in pair)
                detached_bytes += ids.numel() * ids.element_size()
                detached_bytes += last_logits.numel() * last_logits.element_size()
                results.append(DecodeResult(member.session_id, member.epoch, ids,
                                            private_cache, last_logits))
        return CohortResult(tuple(results), steps, input_bytes, detached_bytes, final_bytes,
                            cache_layout=cache_layout,
                            pack_copy_bytes=input_bytes * (2 if cache_layout in ('static', 'reserved') else 1),
                            cache_initialization_bytes=final_bytes if cache_layout == 'static' else 0)
    result = await operation('detach', detach)
    check()
    result.phase_seconds.update(phase_seconds)
    return result
