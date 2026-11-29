import pytest
import torch
from OSDI_Evaluation.resubmission_replay.dormancy.test_decode_cohort import fixture
from djinn.server.hybrid_executor import run_generation_loop


def same_cache(a,b):
    for pair,reference in zip(a,b):
        for tensor,expected in zip(pair,reference):assert torch.equal(tensor,expected)


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('revoke_after',[None,2])
def test_private_append_exact_and_compact_after_early_return(fixture,monkeypatch,revoke_after,device):
    model,members=fixture
    inputs={'input_ids':members[0].pending_token,'past_key_values':members[0].past_key_values}
    if device=='cuda':
        if not torch.cuda.is_available():pytest.skip('CUDA required')
        model.to(device='cuda',dtype=torch.float16)
        inputs={'input_ids':inputs['input_ids'].cuda(),'past_key_values':tuple(tuple(t.to(device='cuda',dtype=torch.float16) for t in pair) for pair in inputs['past_key_values'])}
    before=tuple(tuple(t.clone() for t in pair) for pair in inputs['past_key_values'])
    def params():
        calls=0
        def revoked():
            nonlocal calls
            calls+=1
            return 'revoked' if revoke_after is not None and calls>revoke_after else None
        return {'max_new_tokens':4,'_revocation_check':revoked}
    monkeypatch.delenv('DJINN_REQUEST_KV_REUSE',raising=False)
    expected=run_generation_loop(model,inputs,params())
    monkeypatch.setenv('DJINN_REQUEST_KV_REUSE','1')
    actual=run_generation_loop(model,inputs,params())
    assert torch.equal(actual['logits'],expected['logits'])
    assert torch.equal(actual['generated_ids'],expected['generated_ids'])
    same_cache(actual['past_key_values'],expected['past_key_values'])
    same_cache(inputs['past_key_values'],before)
    for pair in actual['past_key_values']:
        for t in pair:
            assert t.untyped_storage().nbytes()==t.numel()*t.element_size()
            assert all(t.untyped_storage().data_ptr()!=x.untyped_storage().data_ptr() for p in inputs['past_key_values'] for x in p)


def test_failed_forward_cannot_mutate_original_prefix(fixture,monkeypatch):
    model,members=fixture
    inputs={'input_ids':members[0].pending_token,'past_key_values':members[0].past_key_values}
    before=tuple(tuple(t.clone() for t in pair) for pair in inputs['past_key_values'])
    monkeypatch.setenv('DJINN_REQUEST_KV_REUSE','1')
    def fail(*args,**kwargs):raise RuntimeError('second layer failed')
    monkeypatch.setattr(model.model.layers[1],'forward',fail)
    with pytest.raises(RuntimeError,match='second layer'):
        run_generation_loop(model,inputs,{'max_new_tokens':4})
    same_cache(inputs['past_key_values'],before)


def test_revoked_request_does_not_allocate_private_cache(fixture,monkeypatch):
    import djinn.server.request_kv_reuse as reuse
    model,members=fixture
    monkeypatch.setenv('DJINN_REQUEST_KV_REUSE','1')
    monkeypatch.setattr(reuse,'prepare_request_kv',lambda *a,**kw:pytest.fail('revoked request allocated'))
    output=run_generation_loop(model,{'input_ids':members[0].pending_token,'past_key_values':members[0].past_key_values},
        {'max_new_tokens':4,'_revocation_check':lambda:'revoked'})
    assert output['generated_token_count']==0


def test_eos_keeps_original_cache_path(fixture,monkeypatch):
    from djinn.server.request_kv_reuse import prepare_request_kv
    model,members=fixture
    monkeypatch.setenv('DJINN_REQUEST_KV_REUSE','1')
    with torch.no_grad():
        original=members[0].past_key_values
        assert prepare_request_kv(model,original,1,4,stop_on_eos=True) is original


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_restored_dynamic_cache_is_copied_not_mutated(fixture,monkeypatch,device):
    from transformers.cache_utils import DynamicCache
    model,members=fixture
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    dtype=torch.float16 if device=='cuda' else torch.float32
    model.to(device=device,dtype=dtype)
    prefix=tuple(tuple(t.to(device=device,dtype=dtype) for t in pair) for pair in members[0].past_key_values)
    token=members[0].pending_token.to(device)
    monkeypatch.delenv('DJINN_REQUEST_KV_REUSE',raising=False)
    expected=run_generation_loop(model,{'input_ids':token,'past_key_values':prefix},{'max_new_tokens':4})
    restored=DynamicCache.from_legacy_cache(prefix)
    monkeypatch.setenv('DJINN_REQUEST_KV_REUSE','1')
    actual=run_generation_loop(model,{'input_ids':token,'past_key_values':restored},{'max_new_tokens':4})
    assert torch.equal(actual['logits'],expected['logits'])
    assert torch.equal(actual['generated_ids'],expected['generated_ids'])
    same_cache(actual['past_key_values'],expected['past_key_values'])
    same_cache(restored.to_legacy_cache(),prefix)
    assert restored.get_seq_length()==prefix[0][0].shape[-2]


def test_streamed_model_keeps_original_cache(fixture,monkeypatch):
    from djinn.server.request_kv_reuse import prepare_request_kv
    model,members=fixture;monkeypatch.setenv('DJINN_REQUEST_KV_REUSE','1')
    model._djinn_ring_streaming=object()
    with torch.no_grad():
        original=members[0].past_key_values
        assert prepare_request_kv(model,original,1,4) is original
