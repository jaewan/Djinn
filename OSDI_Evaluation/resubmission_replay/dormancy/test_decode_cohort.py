import asyncio
from dataclasses import replace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from djinn.server import gpu_serialization
from djinn.server.hybrid_executor import run_generation_loop
from OSDI_Evaluation.resubmission_replay.dormancy.decode_cohort import DecodeMember, decode_cohort


@pytest.fixture
def fixture(monkeypatch):
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr(gpu_serialization, '_lock', None)
    monkeypatch.setattr(gpu_serialization, '_owner_task', None)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        config = Qwen2Config(vocab_size=73, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, max_position_embeddings=128,
                            eos_token_id=2, attention_dropout=0.0)
        config._attn_implementation = 'sdpa'
        model = Qwen2ForCausalLM(config).cpu().eval()
    members = []
    for index, prompt in enumerate(([1, 5, 8, 9], [2, 7, 4, 6])):
        result = run_generation_loop(model, {'input_ids': torch.tensor([prompt])},
                                     {'max_new_tokens': 1})
        cache = result['past_key_values']
        if hasattr(cache, 'to_legacy_cache'):
            cache = cache.to_legacy_cache()
        members.append(DecodeMember(str(index), 1, result['pending_suffix'], cache))
    yield model, members
    torch.set_num_threads(previous)


def run(model, members, **kwargs):
    return asyncio.run(decode_cohort(model, members, steps=kwargs.pop('steps', 3),
                                    max_packed_kv_bytes=kwargs.pop('max_packed_kv_bytes', 100000),
                                    **kwargs))


def snapshots(members):
    return [t.clone() for m in members for pair in m.past_key_values for t in pair]


def unchanged(members, before):
    for tensor, original in zip(
            (t for m in members for p in m.past_key_values for t in p), before):
        assert torch.equal(tensor, original)


@pytest.mark.parametrize('layout', ['dynamic', 'static'])
def test_real_qwen_batch_matches_independent_generation_and_owns_outputs(fixture, layout):
    model, members = fixture
    before = snapshots(members)
    references = [run_generation_loop(model, {'input_ids': m.pending_token,
                  'past_key_values': m.past_key_values}, {'max_new_tokens': 3}) for m in members]
    calls = []
    def observed(module, args, kwargs):
        assert gpu_serialization.gpu_guard_owned_by_current_task()
        calls.append(tuple(kwargs['input_ids'].shape))
    hook = model.register_forward_pre_hook(observed, with_kwargs=True)
    try:
        result = run(model, members, cache_layout=layout)
    finally:
        hook.remove()
    assert calls == [(2, 1)] * 3  # Three real forwards, versus six serial ones.
    assert result.forward_calls == 3
    assert result.packed_input_bytes == sum(t.numel() * t.element_size() for t in before)
    assert result.final_packed_kv_bytes == result.packed_input_bytes // 4 * 7
    assert result.detached_output_bytes > result.final_packed_kv_bytes
    pointers = set()
    for member, output, reference in zip(members, result.members, references):
        assert (output.session_id, output.epoch) == (member.session_id, member.epoch)
        assert torch.equal(output.generated_ids, reference['generated_ids'])
        torch.testing.assert_close(output.final_logits, reference['logits'][:, -1:, :],
                                   rtol=1e-5, atol=1e-6)
        reference_cache = reference['past_key_values']
        if hasattr(reference_cache, 'to_legacy_cache'):
            reference_cache = reference_cache.to_legacy_cache()
        for pair, expected in zip(output.past_key_values, reference_cache):
            for tensor, value in zip(pair, expected):
                torch.testing.assert_close(tensor, value, rtol=1e-5, atol=1e-6)
                assert tensor.shape[2] == 7
                pointer = tensor.untyped_storage().data_ptr()
                assert pointer not in pointers
                pointers.add(pointer)
                assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    unchanged(members, before)


def test_static_kv_addresses_do_not_change_between_decode_steps(fixture):
    model, members = fixture
    addresses = []
    def observe(module, args, kwargs):
        cache = kwargs['past_key_values']
        addresses.append(tuple(t.untyped_storage().data_ptr()
                               for t in cache.key_cache + cache.value_cache))
    hook = model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        result = run(model, members, cache_layout='static')
    finally:
        hook.remove()
    assert len(addresses) == 3 and len(set(addresses)) == 1
    assert result.cache_initialization_bytes == result.final_packed_kv_bytes
    assert result.pack_copy_bytes == 2 * result.packed_input_bytes


@pytest.mark.parametrize('bad', ['length', 'duplicate', 'token', 'budget', 'steps', 'device'])
def test_refuses_before_forward(fixture, bad):
    model, members = fixture
    kwargs = {}
    if bad == 'length':
        members[1] = replace(members[1], past_key_values=tuple(
            tuple(t[:, :, :-1, :] for t in pair) for pair in members[1].past_key_values))
    elif bad == 'duplicate':
        members[1] = replace(members[1], session_id=members[0].session_id)
    elif bad == 'token':
        members[1] = replace(members[1], pending_token=torch.tensor([[73]]))
    elif bad == 'budget':
        kwargs['max_packed_kv_bytes'] = 1
    elif bad == 'steps':
        kwargs['steps'] = True
    else:
        members[1] = replace(members[1], pending_token=torch.empty(1, 1, device='meta'))
    hook = model.register_forward_pre_hook(lambda *args: pytest.fail('must refuse before forward'))
    try:
        with pytest.raises(ValueError):
            run(model, members, **kwargs)
    finally:
        hook.remove()


def test_revocation_between_steps_aborts_without_mutating_inputs(fixture):
    model, members = fixture
    before = snapshots(members)
    calls = []
    hook = model.register_forward_hook(lambda *args: calls.append(1))
    try:
        with pytest.raises(RuntimeError, match='REVOKED'):
            run(model, members, revoked=lambda member: bool(calls))
    finally:
        hook.remove()
    assert len(calls) == 1
    unchanged(members, before)
    assert not gpu_serialization.get_gpu_execution_lock().locked()


def test_revocation_while_queued_prevents_forward(fixture):
    model, members = fixture
    async def scenario():
        revoked = False
        async with gpu_serialization.gpu_execution_guard(phase='other'):
            task = asyncio.create_task(decode_cohort(model, members, steps=3,
                max_packed_kv_bytes=100000, revoked=lambda member: revoked))
            await asyncio.sleep(0)
            revoked = True
        with pytest.raises(RuntimeError, match='REVOKED'):
            await task
    hook = model.register_forward_pre_hook(lambda *args: pytest.fail('revoked queued forward'))
    try:
        asyncio.run(scenario())
    finally:
        hook.remove()


def test_cancellation_at_step_boundary_releases_guard_and_preserves_inputs(fixture):
    model, members = fixture
    before = snapshots(members)
    calls = []
    def cancel(*args):
        calls.append(1)
        asyncio.current_task().cancel()
    hook = model.register_forward_hook(cancel)
    try:
        with pytest.raises(asyncio.CancelledError):
            run(model, members)
    finally:
        hook.remove()
    assert len(calls) == 1
    assert not gpu_serialization.get_gpu_execution_lock().locked()
    unchanged(members, before)
    assert run(model, members).forward_calls == 3


def test_forward_failure_keeps_original_state_and_allows_recovery(fixture):
    model, members = fixture
    before = snapshots(members)
    def fail(*args):
        raise RuntimeError('injected forward failure')
    hook = model.register_forward_hook(fail)
    try:
        with pytest.raises(RuntimeError, match='injected forward failure'):
            run(model, members)
    finally:
        hook.remove()
    unchanged(members, before)
    assert not gpu_serialization.get_gpu_execution_lock().locked()
    assert run(model, members).forward_calls == 3


def test_disabled_guard_refuses(fixture, monkeypatch):
    model, members = fixture
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '0')
    with pytest.raises(ValueError, match='execution guard'):
        run(model, members)


def test_queued_cancellation_does_not_release_another_owner(fixture):
    model, members = fixture
    async def scenario():
        async with gpu_serialization.gpu_execution_guard(phase='other'):
            task = asyncio.create_task(decode_cohort(model, members, steps=3,
                                                    max_packed_kv_bytes=100000))
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert gpu_serialization.gpu_guard_owned_by_current_task()
            assert gpu_serialization.get_gpu_execution_lock().locked()
        assert not gpu_serialization.get_gpu_execution_lock().locked()
    hook = model.register_forward_pre_hook(lambda *args: pytest.fail('cancelled queued forward'))
    try:
        asyncio.run(scenario())
    finally:
        hook.remove()
