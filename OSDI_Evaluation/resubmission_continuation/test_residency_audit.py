"""Passing controls precede each mutation, including legitimately empty copy sets."""
import copy
import json
from pathlib import Path
import pytest
from residency_audit import check_nn_event,check_djinn_event,expected_copies
from comparison_reduce import campaign_checks,protocol_digest
from freeze_residency import check_current_sources
from evidence import digest

G={'template':[('self_attn.q_proj','weight',16)],
   'blocks':[{'index':i,'name':f'model.decoder.layers.{i}','bytes':16,'resident':i<29} for i in range(48)]}


def test_current_source_gate_rejects_execution_and_dependency_drift(tmp_path):
    execution=tmp_path/'engine.py';dependency=tmp_path/'external.py'
    for p in (execution,dependency):p.write_text('original')
    arm={'sources':{str(execution):digest(execution)},'external_sources':{str(dependency):digest(dependency)}}
    check_current_sources(arm)
    for p in (execution,dependency):
        p.write_text('mutant')
        with pytest.raises(ValueError,match='qualified source drift'):check_current_sources(arm)
        p.write_text('original');check_current_sources(arm)


@pytest.mark.parametrize('direction,count,cut',[('prefix',30,15),('tail',30,27),('tail',33,15)])
def test_nn_nonempty_and_empty_copy_controls(direction,count,cut):
    spec={'resident_layer_count':count,'residency_direction':direction}
    kw=dict(spec=spec,cut=cut,suffix=True,mode='qualify',g=G,kind='opt')
    copies=[{'module':m,'name':n,'bytes':b,'source_pinned':True} for (m,n,b),count in expected_copies(spec,cut,True,G).items() for _ in range(count)]
    event={'offload_policy':'pinned_no_clear','offload_observation':{'copies':copies,'cache_clear_calls':0,'materializations':len(copies)}}
    assert all(check_nn_event(event,**kw).values())
    for mutation in ('extra_copy','policy','clearing'):
        e=copy.deepcopy(event)
        if mutation=='extra_copy':e['offload_observation']['copies'].append({'module':'unexpected','name':'weight','bytes':1,'source_pinned':True})
        elif mutation=='policy':e['offload_policy']='default'
        else:e['offload_observation']['cache_clear_calls']=1
        assert not all(check_nn_event(e,**kw).values())
    assert not all(check_nn_event(event,**(kw|{'mode':'pilot'})).values())
    event['offload_observation']=None
    assert all(check_nn_event(event,**(kw|{'mode':'pilot'})).values())


@pytest.mark.parametrize('direction,cut',[('prefix',15),('tail',15),('tail',39)])
def test_djinn_exact_layout_ledger_and_copy_mutations(direction,cut):
    spec={'resident_layer_count':29,'residency_direction':direction}
    keep=set(range(29) if direction=='prefix' else range(19,48))
    blocks=[b|{'resident':b['index'] in keep} for b in G['blocks']]
    copies=[{'block':b['index'],'bytes':b['bytes']} for b in blocks if not b['resident'] and b['index']>cut]
    capacity=37*1024**3
    e={'ring_blocks':blocks,'ring_slots':2,'ring_capacity_bytes':capacity,
       'ring_layout':{'residency_policy':'registration' if direction=='prefix' else 'tail_layers',
          'resident_weight_bytes':29*16,'resident_footprint_bytes':29*16,'staging_bytes':32,'unused_bytes':capacity-31*16},
       'weight_bytes':sum(x['bytes'] for x in copies),'copies':copies,'copy_completions':[True]*len(copies)}
    kw=dict(spec=spec,cut=cut,suffix=True,mode='qualify',g=G)
    assert all(check_djinn_event(e,**kw).values())
    for mutation in ('layout','slots','bytes','copy','ledger','completion'):
        v=copy.deepcopy(e)
        if mutation=='layout':v['ring_blocks'][0]['resident']=not v['ring_blocks'][0]['resident']
        elif mutation=='slots':v['ring_slots']=3
        elif mutation=='bytes':v['weight_bytes']+=1
        elif mutation=='copy':v['copies'].append({'block':0,'bytes':1})
        elif mutation=='ledger':v['ring_layout']['unused_bytes']+=1
        else:v['copy_completions'].append(False)
        assert not all(check_djinn_event(v,**kw).values())
    v=copy.deepcopy(e);v['copies']=[];v.pop('copy_completions')
    assert all(check_djinn_event(v,**(kw|{'mode':'pilot'})).values())
    v['copy_completions']=[]
    assert not all(check_djinn_event(v,**(kw|{'mode':'pilot'})).values())


def test_matrix_includes_informed_incumbent_and_legal_headroom():
    p=json.loads(Path(__file__).with_name('residency_protocol.json').read_text())
    pairs=[({'model':m,'block':b,'configuration':n,'arm':s['arm'],'mode':'pilot','path':m+n+str(b),
        'inputs':{},'protocol_sha256':protocol_digest(p),'qualified':True},{})
        for m,configs in p['configurations'].items() for n,s in configs.items() for b in range(3)]
    assert len(pairs)==21 and all(campaign_checks(pairs,p).values())
    for bad in (pairs[:-1],pairs+[pairs[0]],[v for v in pairs if v[0]['model']=='opt'],
                [v for v in pairs if v[0]['configuration']!='nn_tail33']):
        assert not all(campaign_checks(bad,p).values())
    for m,orders in p['arm_orders'].items():
        assert len(orders)==3
        assert all(len(o)==len(set(o)) and set(o)==set(p['configurations'][m]) for o in orders)
