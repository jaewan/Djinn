import copy
import json
from pathlib import Path
import pytest
from optimized_lifecycle_audit import policy_checks,timing_checks,placement_from_ready
from comparison_reduce import campaign_checks,protocol_digest


def test_observed_policy_is_nonvacuous_and_discriminates_each_property():
    event={'offload_policy':'pinned_no_clear','offload_observation':{'cache_clear_calls':0,'materializations':1,
        'copies':[{'module':'model.decoder.layers.2.self_attn','name':'q_proj.weight','source_pinned':True,'bytes':16}]}}
    row={'cut':1,'execution':{'identity':event}}
    kw={'mode':'qualify','expected':{'full':16,1:16}}
    assert all(policy_checks(row,**kw).values())
    for mutation,check in [('pin','pinned'),('skip','skip'),('clear','no_clearing'),('volume','volume'),('policy','policy')]:
        r=copy.deepcopy(row);e=r['execution']['identity'];o=e['offload_observation']
        if mutation=='pin':o['copies'][0]['source_pinned']=False
        elif mutation=='skip':o['copies'][0]['module']='model.decoder.layers.0.self_attn'
        elif mutation=='clear':o['cache_clear_calls']=1
        elif mutation=='volume':o['copies'][0]['bytes']=15
        else:e['offload_policy']='default'
        checks=policy_checks(r,**kw)
        assert checks['identity_'+check] is False
        assert sum(not v for v in checks.values())==1


def test_timed_observation_cannot_be_laundered_as_absent():
    row={'execution':{'identity':{'offload_policy':'pinned_no_clear','offload_observation':None}}}
    assert all(policy_checks(row,mode='pilot',expected={}).values())
    row['execution']['identity']['offload_observation']={}
    assert not all(policy_checks(row,mode='pilot',expected={}).values())


def test_setup_clock_is_not_only_episode_arithmetic():
    startup={'worker_started_monotonic_ns':1,'worker_ready_monotonic_ns':2}
    row={'episode_started_monotonic_ns':3,'episode_completed_monotonic_ns':1003,'episode_ms':.001}
    assert all(timing_checks(row,startup).values())
    startup['worker_ready_monotonic_ns']=4
    assert not all(timing_checks(row,startup).values())


def test_djinn_lazy_readiness_is_not_a_missing_incumbent_layout():
    assert placement_from_ready({'pid':1},nn=False)=={}
    assert placement_from_ready({'placement':{'device_map':None}},nn=True)=={'device_map':None}
    with pytest.raises(KeyError):placement_from_ready({'pid':1},nn=True)


def test_full_comparator_matrix_includes_resident_and_bundled_controls():
    p=json.loads(Path(__file__).with_name('optimized_lifecycle_protocol.json').read_text())
    pairs=[]
    for model,configs in p['configurations'].items():
        for b in range(3):
            for name,spec in configs.items():
                pairs.append(({'model':model,'block':b,'configuration':name,'arm':spec['arm'],'mode':'pilot',
                    'path':model+str(b)+name,'inputs':{},'protocol_sha256':protocol_digest(p),'qualified':True},{}))
    assert all(campaign_checks(pairs,p).values())
    for mutant in (pairs[:-1],pairs+[pairs[0]],[v for v in pairs if v[0]['model']=='opt'],
                   [v for v in pairs if v[0]['configuration']!='nn_improved_bundled']):
        assert not all(campaign_checks(mutant,p).values())
