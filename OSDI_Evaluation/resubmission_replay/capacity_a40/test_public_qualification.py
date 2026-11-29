import pytest
import torch
from OSDI_Evaluation.resubmission_replay.capacity_a40.public_qualification import output_record, adapted_sources, replace_once
from OSDI_Evaluation.resubmission_replay.capacity_a40.public_reduce import numerical_checks


def good():
    return dict(output_record(torch.tensor([[[1.,2.,3.]]])), generated_ids=[2,2],
        generated_token_count=2, requested=2, cached_generated_tokens=1,
        pending_suffix=[2], stop_reason='max_new_tokens', contract_present=True, session_closed=True)


def test_capture_and_valid_oracle():
    assert all(numerical_checks(good(),[2,2],torch.tensor([1.,2.,3.]),2).values())


@pytest.mark.parametrize('field,value', [('generated_ids',[]),('generated_ids',[2,1]),
    ('generated_ids',[True,2]),('logits_last',[1.,2.,3.01]),('logits_last',[]),
    ('logits_last',[1.,2.,float('nan')]),('logits_last',None),('session_closed','error'),
    ('pending_suffix',[]),('cached_generated_tokens',2),('logits_shape',[1,2,3]),
    ('requested',3),('generated_token_count',3),('contract_present',False)])
def test_mutations_fail(field,value):
    result=good();result[field]=value
    assert not all(numerical_checks(result,[2,2],torch.tensor([1.,2.,3.]),2).values())


@pytest.mark.parametrize('result', [None,{},torch.ones(3),torch.ones(2,1,3),torch.empty(1,0,3),torch.tensor([[[float('inf')]]])])
def test_bad_output_refused(result):
    with pytest.raises(ValueError):output_record(result)


def test_source_extension_is_explicit():
    from OSDI_Evaluation.capacity_rebase import djinn_public_arm as arm
    from djinn.server.server import ServerConfig
    assert ServerConfig(registration_dtype='float16',registration_attention_implementation='eager')
    client,server=adapted_sources(arm)
    assert 'final = output_record(_res)' in client and 'physical_blocks' in server
    assert 'obs["fingerprint"] = mgr_.model_id' in server
    assert 'capacity-public-worker-observation/3' in server
    assert 'output_record' not in arm.CLIENT_CODE
    assert 'hints = {"epoch": 1' in client and 'fh = {"epoch": 1' in client
    assert 'close_session_async(hints["session_id"], epoch=1)' in client
    compile(client, '<adapted-capacity-client>', 'exec')
    with pytest.raises(ValueError):replace_once('xx','x','y')


@pytest.mark.parametrize('reply,expected', [
    ({'status':'success','session_id':'owner'}, True),
    ({'status':'error','session_id':'owner'}, False),
    ({'status':'success','session_id':'other'}, False),
    (True, False), (None, False),
])
def test_close_requires_success_for_exact_owner(reply, expected):
    from OSDI_Evaluation.resubmission_replay.capacity_a40.public_qualification import close_succeeded
    assert close_succeeded(reply, 'owner') is expected
