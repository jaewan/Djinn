import pytest
import torch
from djinn.server.grouped_kv_attention import grouped_kv_attention
from OSDI_Evaluation.resubmission_replay.dormancy.test_decode_cohort import fixture


def test_cpu_falls_back_without_cuda_query(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *a: pytest.fail('CPU initialized CUDA'))
    q=torch.ones(1,28,1,128);k=torch.ones(1,4,3,128)
    assert grouped_kv_attention(q,k,k) is None


def test_grouped_scope_fallback_preserves_cache_and_exact_output(fixture,monkeypatch):
    from djinn.server.generation_projection import run_generation_with_projection
    model,members=fixture
    monkeypatch.delenv('DJINN_QWEN2_NATIVE_GQA',raising=False)
    inputs={'input_ids':members[0].pending_token,'past_key_values':members[0].past_key_values}
    baseline=run_generation_with_projection(model,inputs,{'max_new_tokens':3})
    monkeypatch.setenv('DJINN_QWEN2_GROUPED_KV','1')
    result=run_generation_with_projection(model,inputs,{'max_new_tokens':3})
    assert torch.equal(result['logits'],baseline['logits'])
    for pair,ref in zip(result['past_key_values'],baseline['past_key_values']):
        for actual,expected in zip(pair,ref):assert torch.equal(actual,expected)
    assert all('forward' not in l.self_attn.__dict__ for l in model.model.layers)


def test_conflicting_profiles_refuse_before_mutation(fixture,monkeypatch):
    from djinn.server.qwen2_native_gqa import native_gqa_scope
    model,_=fixture
    monkeypatch.setenv('DJINN_QWEN2_NATIVE_GQA','1');monkeypatch.setenv('DJINN_QWEN2_GROUPED_KV','1')
    with pytest.raises(ValueError,match='ATTENTION_PROFILE_CONFLICT'):
        with native_gqa_scope(model):pass
    assert all('forward' not in l.self_attn.__dict__ for l in model.model.layers)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA qualification')
@pytest.mark.parametrize('batch',[1,2,4])
@pytest.mark.parametrize('length',[32,16384])
@torch.no_grad()
def test_real_grouped_kernel_exact_and_reads_shared_views(batch,length,monkeypatch):
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv
    if torch.cuda.get_device_capability()!=(8,6):pytest.skip('qualified architecture')
    torch.manual_seed(731)
    q=torch.randn(batch,28,1,128,device='cuda',dtype=torch.float16)
    k=torch.randn(batch,4,length,128,device='cuda',dtype=torch.float16);v=torch.randn_like(k)
    original=torch.nn.functional.scaled_dot_product_attention
    expected=original(q,repeat_kv(k,7),repeat_kv(v,7))
    before_k=k.clone();before_v=v.clone()
    def observe(qq,kk,vv,**kwargs):
        assert kk.untyped_storage().data_ptr()==k.untyped_storage().data_ptr()
        assert vv.untyped_storage().data_ptr()==v.untyped_storage().data_ptr()
        assert kk.stride(1)==vv.stride(1)==0
        assert not kwargs.get('enable_gqa',False)
        return original(qq,kk,vv,**kwargs)
    monkeypatch.setattr(torch.nn.functional,'scaled_dot_product_attention',observe)
    actual=grouped_kv_attention(q,k,v)
    assert actual is not None and torch.equal(actual,expected)
    assert torch.equal(k,before_k) and torch.equal(v,before_v)
