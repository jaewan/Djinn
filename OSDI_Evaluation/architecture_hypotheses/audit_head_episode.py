"""Recompute one complete head episode from stored numerical evidence."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import torch


def check(contract, worker, client, outputs):
    layers,heads=(2,2) if contract['tiny'] else (12,12)
    candidates=[[l,h] for l in range(layers) for h in range(heads)]
    e=worker['exploration']
    assert e['candidates']==candidates and e['case']['id']==contract['case_id']==0
    body={k:v for k,v in e.items() if k!='digest'}
    assert hashlib.sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest()==e['digest']
    assert outputs['primary_grid'].shape==outputs['oracle_grid'].shape==(layers*heads,2)
    assert torch.equal(torch.tensor(e['scores']),outputs['primary_grid'])
    tolerance=contract['tolerance']
    torch.testing.assert_close(outputs['primary_grid'],outputs['oracle_grid'],**tolerance)
    assert outputs['primary_full'].shape==outputs['oracle_full'].shape
    assert outputs['primary_full'].shape[:2]==(1,len(e['case']['corrupt_ids']))
    assert outputs['primary_full'].shape[2]==(64 if contract['tiny'] else 50257)
    torch.testing.assert_close(outputs['primary_full'],outputs['oracle_full'],**tolerance)
    assert all(torch.isfinite(t).all() for t in outputs.values())
    margins=(outputs['primary_grid'][:,0].double()-outputs['primary_grid'][:,1].double()).tolist()
    chosen=[candidates[i] for i in sorted(range(len(candidates)),key=lambda i:(-margins[i],candidates[i]))[:3]]
    assert worker['selection']==client['decision']==dict(kind='apply_selected',selection=chosen,exploration_digest=e['digest'])
    answer=outputs['oracle_full'][:,-1,e['case']['answer_ids']]
    torch.testing.assert_close(torch.tensor(client['result']['scores']),answer,**tolerance)
    torch.testing.assert_close(torch.tensor(worker['selected_scores']),answer,**tolerance)
    assert not client['cuda_initialized'] and client['pid']!=client['worker_pid']
    assert worker['retained_originals_unchanged'] and worker['hooks_removed']
    assert set(worker['state'])=={'captured','after_explore','after_selected','closed'}
    sizes=[worker['state'][k]['unique_bytes'] for k in ['captured','after_explore','after_selected']]
    assert min(sizes)>0 and len(set(sizes))==1
    assert worker['state']['closed']['unique_bytes']==worker['state']['closed']['storage_count']==0
    assert set(worker['diagnostic_stage_ms'])=={'load','capture','explore','selected','oracle','close'}
    return dict(passed=True, checked_grid_rows=len(candidates), selected=chosen,
                grid_exact=torch.equal(outputs['primary_grid'],outputs['oracle_grid']),
                full_composite_exact=torch.equal(outputs['primary_full'],outputs['oracle_full']),
                retained_bytes=sizes[0])


def main():
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('--guard',type=Path)
    a=p.parse_args()
    contract=json.loads((a.root/'contract.json').read_text())
    worker=json.loads((a.root/'worker.json').read_text())
    client=json.loads((a.root/'client.json').read_text())
    outputs=torch.load(a.root/'outputs.pt',map_location='cpu',weights_only=True)
    for original,expected in contract['source_hashes'].items():
        assert hashlib.sha256((a.root/'source'/Path(original).name).read_bytes()).hexdigest()==expected
    if contract['device']=='cuda':
        assert a.guard is not None
        guard=json.loads(a.guard.read_text())
        assert guard['returncode']==0 and guard['failure'] is None and not guard['final_gpu_census']
        assert guard['group_cleanup']['cleanup_complete']
        assert str(a.root) in guard['command']
    result=check(contract,worker,client,outputs)
    rejected=[]
    for name in ['wrong_selection','missing_row','changed_output','missing_stage']:
        w,c,o=copy.deepcopy(worker),copy.deepcopy(client),{k:v.clone() for k,v in outputs.items()}
        if name=='wrong_selection': c['decision']['selection'][0]=[-1,-1]
        elif name=='missing_row': o['primary_grid']=o['primary_grid'][:-1]
        elif name=='changed_output': o['oracle_full'][0,0,0]+=1
        else: del w['diagnostic_stage_ms']['capture']
        try: check(contract,w,c,o)
        except (AssertionError,KeyError): rejected.append(name)
        else: raise AssertionError('mutation accepted: '+name)
    result['rejected_controls']=rejected
    result['scope']='numerical/provenance reducer; lifecycle booleans are producer observations, not independently instrumented'
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
