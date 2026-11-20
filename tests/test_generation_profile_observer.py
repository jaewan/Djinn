import json
import pytest
import torch
from OSDI_Evaluation.resubmission_replay.dormancy.generation_profile import GenerationProfile

class Model(torch.nn.Module):
    def forward(self, input_ids): return input_ids+1

def test_observer_preserves_output_and_removes_hooks(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda,'Event',lambda **kw: pytest.fail('CPU observer must not create CUDA events'))
    model=Model();p=GenerationProfile(tmp_path/'p.json')
    fn=p.wrap(lambda m,i,params:m(**i))
    output=fn(model,{'input_ids':torch.ones(1,3)}, {})
    assert torch.equal(output,torch.full((1,3),2.))
    assert not model._forward_hooks and not model._forward_pre_hooks
    p.dump();r=json.loads(p.path.read_text())
    assert r['pending_events']==0 and len(r['rows'][0]['forwards'])==1

def test_failure_does_not_leave_hooks(tmp_path):
    model=Model();p=GenerationProfile(tmp_path/'p.json')
    def fail(m,i,params):
        m(**i);raise RuntimeError('failed')
    with pytest.raises(RuntimeError):p.wrap(fail)(model,{'input_ids':torch.ones(1,2)}, {})
    assert not model._forward_hooks and not model._forward_pre_hooks

def test_dump_queries_without_waiting(tmp_path):
    p=GenerationProfile(tmp_path/'p.json')
    class Event:
        def query(self):return False
        def synchronize(self):pytest.fail('observer added a CUDA wait')
    p.pending=[({},(Event(),Event()))];p.dump()
    assert len(p.pending)==1

def test_timers_mode_uses_no_forward_hooks(tmp_path, monkeypatch):
    model=Model();p=GenerationProfile(tmp_path/'p.json',detail=False)
    monkeypatch.setattr(model,'register_forward_pre_hook',lambda *a,**kw:pytest.fail('timers installed hook'))
    monkeypatch.setattr(torch.cuda,'Event',lambda **kw:pytest.fail('timers created CUDA event'))
    output=p.wrap(lambda m,i,params:m(**i))(model,{'input_ids':torch.ones(1,3)}, {})
    assert torch.equal(output,torch.full((1,3),2.))
    assert not p.rows[0]['forwards']
    assert p.rows[0]['scheduling_end']['run_ns']>=p.rows[0]['scheduling_start']['run_ns']

def test_timeline_is_bounded_and_balances_ranges_on_error(monkeypatch):
    from OSDI_Evaluation.resubmission_replay.dormancy.generation_profile import timeline_wrap
    events=[]
    monkeypatch.setattr(torch.cuda.profiler,'start',lambda:events.append('start'))
    monkeypatch.setattr(torch.cuda.profiler,'stop',lambda:events.append('stop'))
    monkeypatch.setattr(torch.cuda.nvtx,'range_push',lambda name:events.append(name))
    monkeypatch.setattr(torch.cuda.nvtx,'range_pop',lambda:events.append('pop'))
    def execute(model,inputs,params):
        if params.get('fail'):raise RuntimeError('expected')
        return inputs
    run=timeline_wrap(execute)
    for _ in range(9):assert run(None,42,{})==42
    assert not events
    for _ in range(8):assert run(None,42,{})==42
    with pytest.raises(RuntimeError):run(None,42,{'fail':True})
    assert events[0]=='start' and events[-2:]==['pop','stop']
    assert events.count('pop')==9
    before=list(events)
    assert run(None,42,{})==42 and events==before

@pytest.mark.parametrize('fail', [False, True])
def test_timeline_forward_ranges_balance_and_remove_hooks(monkeypatch, fail):
    from OSDI_Evaluation.resubmission_replay.dormancy.generation_profile import timeline_wrap
    events=[]
    monkeypatch.setenv('DJINN_TIMELINE_FIRST','0')
    monkeypatch.setenv('DJINN_TIMELINE_LAST','0')
    monkeypatch.setenv('DJINN_TIMELINE_FORWARD_RANGES','1')
    monkeypatch.setattr(torch.cuda.profiler,'start',lambda:events.append('start'))
    monkeypatch.setattr(torch.cuda.profiler,'stop',lambda:events.append('stop'))
    monkeypatch.setattr(torch.cuda.nvtx,'range_push',lambda name:events.append(name))
    monkeypatch.setattr(torch.cuda.nvtx,'range_pop',lambda:events.append('pop'))
    monkeypatch.setattr(torch.cuda,'Event',lambda **kw:pytest.fail('timeline created event'))
    monkeypatch.setattr(torch.cuda,'synchronize',lambda *a,**kw:pytest.fail('timeline added wait'))
    class SometimesFails(torch.nn.Module):
        def forward(self, x):
            if fail:raise RuntimeError('forward failed')
            return x+1
    model=SometimesFails()
    run=timeline_wrap(lambda m,i,p:m(i))
    if fail:
        with pytest.raises(RuntimeError,match='forward failed'):run(model,torch.ones(1),{})
    else:
        assert torch.equal(run(model,torch.ones(1),{}),torch.full((1,),2.))
    assert events==['start','djinn_generation_0','djinn_forward_0_0','pop','pop','stop']
    assert not model._forward_hooks and not model._forward_pre_hooks

@pytest.mark.parametrize('first,last',[('-1','3'),('4','3'),('0','10000')])
def test_timeline_rejects_invalid_bounds(monkeypatch, first, last):
    from OSDI_Evaluation.resubmission_replay.dormancy.generation_profile import timeline_wrap
    monkeypatch.setenv('DJINN_TIMELINE_FIRST',first)
    monkeypatch.setenv('DJINN_TIMELINE_LAST',last)
    with pytest.raises(ValueError,match='bounds'):timeline_wrap(lambda *a:None)
