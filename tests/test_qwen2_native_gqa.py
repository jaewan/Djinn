import pytest
import torch
from OSDI_Evaluation.resubmission_replay.dormancy.test_decode_cohort import fixture
from djinn.server.qwen2_native_gqa import native_gqa_scope
from djinn.server.hybrid_executor import run_generation_loop
from djinn.server.generation_projection import run_generation_with_projection


@pytest.mark.parametrize('prefix', [False,True])
def test_native_gqa_matches_generation_and_restores_methods(fixture,monkeypatch,prefix):
    model,members=fixture
    monkeypatch.setenv('DJINN_QWEN2_NATIVE_GQA','1')
    inputs={'input_ids':torch.tensor([[3,4,5]])}
    if prefix:inputs['past_key_values']=members[0].past_key_values
    expected=run_generation_loop(model,inputs,{'max_new_tokens':3})
    actual=run_generation_with_projection(model,inputs,{'max_new_tokens':3,'generation_projection':'qwen2_last_position_v1'})
    assert torch.equal(expected['generated_ids'],actual['generated_ids'])
    torch.testing.assert_close(expected['logits'][:,-1:,:],actual['logits'],rtol=1e-5,atol=1e-6)
    assert all('forward' not in layer.self_attn.__dict__ for layer in model.model.layers)


def test_scope_restores_on_error_and_rejects_modified_roster_atomically(fixture,monkeypatch):
    model,_=fixture
    monkeypatch.setenv('DJINN_QWEN2_NATIVE_GQA','1')
    with pytest.raises(RuntimeError,match='injected'):
        with native_gqa_scope(model):raise RuntimeError('injected')
    assert all('forward' not in layer.self_attn.__dict__ for layer in model.model.layers)
    model.model.layers[-1].self_attn.forward=lambda *a,**kw: None
    with pytest.raises(ValueError,match='unmodified'):
        with native_gqa_scope(model):pass
    assert 'forward' not in model.model.layers[0].self_attn.__dict__


def test_custom_mask_uses_original_attention_and_unmasked_decode_uses_native(fixture,monkeypatch):
    model,members=fixture
    monkeypatch.setenv('DJINN_QWEN2_NATIVE_GQA','1')
    original=torch.nn.functional.scaled_dot_product_attention
    observed=[]
    def record(query,key,value,**kwargs):
        observed.append((query.shape[-2],kwargs.get('enable_gqa',False),kwargs.get('attn_mask') is not None))
        return original(query,key,value,**kwargs)
    monkeypatch.setattr(torch.nn.functional,'scaled_dot_product_attention',record)
    run_generation_with_projection(model,
        {'input_ids':torch.tensor([[3,4,5]]),'past_key_values':members[0].past_key_values},
        {'max_new_tokens':3})
    assert any(length>1 and mask and not native for length,native,mask in observed)
    assert any(length==1 and native and not mask for length,native,mask in observed)


def test_unmasked_prefill_retains_original_backend(fixture, monkeypatch):
    model, _ = fixture
    monkeypatch.setenv('DJINN_QWEN2_NATIVE_GQA', '1')
    original = torch.nn.functional.scaled_dot_product_attention
    observed = []
    def record(query, key, value, **kwargs):
        observed.append((query.shape[-2], kwargs.get('enable_gqa', False)))
        return original(query, key, value, **kwargs)
    monkeypatch.setattr(torch.nn.functional, 'scaled_dot_product_attention', record)
    run_generation_with_projection(model, {'input_ids': torch.tensor([[3, 4, 5]])},
                                   {'max_new_tokens': 3})
    assert any(length > 1 for length, _ in observed)
    assert all(not native for length, native in observed if length > 1)
    assert any(native for length, native in observed if length == 1)
