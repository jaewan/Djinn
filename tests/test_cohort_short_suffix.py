"""Bounded continuation-prefill batching: immutable old KV and exact token history."""
import asyncio
from dataclasses import replace
import pytest
import torch
from OSDI_Evaluation.resubmission_replay.dormancy.test_decode_cohort import fixture, snapshots, unchanged
from djinn.server.decode_cohort import decode_cohort
from djinn.server.hybrid_executor import run_generation_loop


@pytest.mark.parametrize('length', [9,32])
@pytest.mark.parametrize('layout', ['dynamic','static','reserved'])
@pytest.mark.parametrize('projection', ['full','qwen2_last_position_v1'])
def test_equal_short_suffixes_match_serial_and_preserve_original_kv(fixture,length,layout,projection):
    model,members=fixture
    members=[replace(m,pending_token=torch.tensor([[3+i]*length])) for i,m in enumerate(members)]
    before=snapshots(members)
    refs=[run_generation_loop(model,{'input_ids':m.pending_token,'past_key_values':m.past_key_values},
                              {'max_new_tokens':3}) for m in members]
    result=asyncio.run(decode_cohort(model,members,steps=3,max_packed_kv_bytes=100000,
                                    max_pending_tokens=32,cache_layout=layout,projection=projection))
    unchanged(members,before)
    for expected,actual in zip(refs,result.members):
        assert torch.equal(expected['generated_ids'],actual.generated_ids)
        torch.testing.assert_close(expected['logits'][:,-1:,:],actual.final_logits,rtol=1e-5,atol=1e-6)
        cache=expected['past_key_values']
        if hasattr(cache,'to_legacy_cache'):cache=cache.to_legacy_cache()
        for ep,ap in zip(cache,actual.past_key_values):
            for e,a in zip(ep,ap):torch.testing.assert_close(e,a,rtol=1e-5,atol=1e-6)
        assert actual.past_key_values[0][0].shape[2]==4+length+2


def test_unequal_suffixes_and_single_generation_step_refuse_before_forward(fixture):
    model,members=fixture
    members[0]=replace(members[0],pending_token=torch.tensor([[3]*9]))
    calls=[]
    handle=model.register_forward_pre_hook(lambda *args:calls.append(1))
    try:
        with pytest.raises(ValueError):
            asyncio.run(decode_cohort(model,members,steps=3,max_packed_kv_bytes=100000,max_pending_tokens=32))
        with pytest.raises(ValueError):
            asyncio.run(decode_cohort(model,members[:1],steps=1,max_packed_kv_bytes=100000,max_pending_tokens=32))
        assert not calls
    finally:handle.remove()


def test_projection_hook_removed_on_failed_suffix_forward(fixture):
    model,members=fixture
    members=[replace(m,pending_token=torch.tensor([[3]*9])) for m in members]
    before=snapshots(members)
    original=dict(model.lm_head._forward_pre_hooks)
    def fail(*args):raise RuntimeError('injected suffix failure')
    handle=model.register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError,match='injected suffix failure'):
            asyncio.run(decode_cohort(model,members,steps=3,max_packed_kv_bytes=100000,
                        max_pending_tokens=32,projection='qwen2_last_position_v1'))
        assert dict(model.lm_head._forward_pre_hooks)==original
        unchanged(members,before)
    finally:handle.remove()


def test_streaming_model_is_not_resident_even_when_parameters_are_cuda_ready(fixture):
    model,members=fixture
    model._djinn_ring_streaming=object()
    with pytest.raises(ValueError,match='resident weights'):
        asyncio.run(decode_cohort(model,members,steps=3,max_packed_kv_bytes=100000))


def test_reserved_cache_never_exposes_uninitialized_capacity(fixture):
    from djinn.server.cohort_kv_cache import CohortKVCache
    model, members = fixture
    cache = CohortKVCache(members, capacity=16)
    for buffers in (cache.key_cache, cache.value_cache):
        for tensor in buffers:
            tensor[:, :, 4:, :].fill_(float('nan'))
    with torch.no_grad():
        output = model(input_ids=torch.cat([m.pending_token for m in members]),
                       past_key_values=cache, use_cache=True)
    assert torch.isfinite(output.logits).all()
    assert cache.get_seq_length() == 5
    for pair in cache.to_legacy_cache():
        for tensor in pair:
            assert tensor.shape[2] == 5 and torch.isfinite(tensor).all()
    # A partial-layer result cannot masquerade as a complete session snapshot.
    cache.lengths[-1] -= 1
    with pytest.raises(ValueError, match='partially updated'):
        cache.to_legacy_cache()
