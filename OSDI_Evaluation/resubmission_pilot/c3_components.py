"""Useful patch analysis: real Djinn components vs independent CPU-state actor.

No RPC, model-cache, admission or shared-service performance claim. Both arms
execute the same clean/corrupt forwards and copy the minimum selected state.
"""
from contextlib import contextmanager
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import sys
import time

from native_quality import GPT2, REPO, load, prepare, write
sys.path.insert(0,str(REPO))


class CPUStateActor:
    """Independent selected-state actor; trusted callers, no retries/durability."""
    def __init__(self, model, torch):
        self.model,self.torch=model,torch;self.states={}

    @contextmanager
    def capture(self, owner, layers):
        hooks=[]
        try:
            for layer in layers:
                def hook(_m,_a,o,layer=layer):
                    self.states[(owner,layer)] = o[0][:,-1:,:].detach().clone()
                hooks.append(self.model.transformer.h[layer].register_forward_hook(hook))
            yield
        finally:
            for h in hooks:h.remove()

    def park(self, owner):
        moved=0
        for key,t in list(self.states.items()):
            if key[0]!=owner:continue
            host=self.torch.empty_like(t,device='cpu',pin_memory=True)
            host.copy_(t,non_blocking=True);self.torch.cuda.current_stream().synchronize()
            self.states[key]=host;moved+=t.numel()*t.element_size()
        return moved

    @contextmanager
    def patch(self, owner, layer):
        key=(owner,layer)
        if key not in self.states:raise KeyError('missing or foreign state')
        t=self.states[key]
        if t.device.type=='cpu':
            t=t.to('cuda',non_blocking=True);self.torch.cuda.current_stream().synchronize();self.states[key]=t
        def hook(_m,_a,o):
            z=o[0].clone();z[:,-1:,:]=t;return (z,)+o[1:]
        h=self.model.transformer.h[layer].register_forward_hook(hook)
        try:yield
        finally:h.remove()

    def close(self,owner):
        for key in list(self.states):
            if key[0]==owner:del self.states[key]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reference',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    result=prepare(a.out);ref=json.loads((a.reference/'result.json').read_text())
    if not ref.get('completed') or len(ref['rows'])!=16 or not all(r.get('qualified') for r in ref['rows']):
        raise ValueError('reference qualification incomplete')
    result.update(reference_sha256=hashlib.sha256((a.reference/'result.json').read_bytes()).hexdigest(),rows=[],scope='component, no wire')
    for name in ['activation_hooks.py','persistent_state_store.py','gpu_reservation.py']:
        shutil.copy2(REPO/'djinn/server'/name,a.out/'executed_source'/name)
    torch,tok,model,env=load(GPT2);result['environment']=env
    from djinn.server.activation_hooks import ActivationSession
    from djinn.server.persistent_state_store import PersistentStateStore, StateOwnershipViolation
    store=PersistentStateStore(device='cuda:0',host_capacity_bytes=16*1024**2)
    actor=CPUStateActor(model,torch)
    layers=[3,6,9]
    def forward(ids):
        with torch.no_grad():return model(ids,use_cache=False).logits[0,-1].detach().clone()
    def timed(fn):
        torch.cuda.synchronize();t=time.perf_counter();v=fn();torch.cuda.synchronize();return v,(time.perf_counter()-t)*1000
    def run_case(r,arm,rep):
        owner=f'{arm}-{rep}-{r["id"]}'
        clean=torch.tensor([r['clean_ids']],device='cuda');corrupt=torch.tensor([r['corrupt_ids']],device='cuda')
        expected={layer:torch.load(a.reference/r['vectors'][str(layer)]['file'],map_location='cpu',weights_only=True) for layer in layers}
        entries=[{'module':f'transformer.h.{l}','state_id':f'{owner}-{l}','session_id':owner,'positions':[-1]} for l in layers]
        row={'arm':arm,'rep':rep,'id':r['id'],'exact':{},'cost_ms':{},'deltas':{}}
        all_start=time.perf_counter()
        try:
            def capture():
                with (ActivationSession(model,{'capture':entries},store=store) if arm=='djinn' else actor.capture(owner,layers)):
                    return forward(clean)
            cl,row['cost_ms']['capture']=timed(capture)
            row['exact']['capture']=torch.equal(cl.cpu(),expected[3]['clean'])
            before=torch.cuda.memory_allocated()
            park,row['cost_ms']['park']=timed(lambda:store.park_session(owner) if arm=='djinn' else actor.park(owner))
            row['park_report']=park
            row['cuda_allocated_delta_after_park']=torch.cuda.memory_allocated()-before
            if arm=='djinn':row['parked_stats']=store.stats()
            # One unrelated, useful model probe, same order and work in both arms.
            unrelated,row['cost_ms']['colleague_probe']=timed(lambda:forward(corrupt))
            row['exact']['colleague_probe']=torch.equal(unrelated.cpu(),expected[3]['corrupt'])
            for layer in layers:
                entry=next(e for e in entries if e['module']==f'transformer.h.{layer}')
                def patched():
                    with (ActivationSession(model,{'patch':[entry]},store=store) if arm=='djinn' else actor.patch(owner,layer)):
                        return forward(corrupt)
                v,row['cost_ms'][f'patch_{layer}']=timed(patched)
                row['exact'][f'patch_{layer}']=torch.equal(v.cpu(),expected[layer]['patched'])
                row['deltas'][str(layer)]=float(v[r['a_id']]-v[r['b_id']])
            # A foreign owner must not be able to consume the same identity.
            try:
                if arm=='djinn':
                    with store.borrow_for_execution(state_id=entries[0]['state_id'],session_id='foreign'):pass
                else:
                    with actor.patch('foreign',layers[0]):pass
                row['foreign_refused']=False
            except Exception as exc:
                row.update(foreign_refused=type(exc) is (StateOwnershipViolation if arm=='djinn' else KeyError),
                           foreign_error=type(exc).__name__)
        finally:
            _,row['cost_ms']['close']=timed(lambda:store.release_session(owner) if arm=='djinn' else actor.close(owner))
        row['lifecycle_total_ms']=(time.perf_counter()-all_start)*1000
        row['cost_sum_ms']=sum(row['cost_ms'].values())
        row['exact']['post_close']=torch.equal(forward(corrupt).cpu(),expected[3]['corrupt'])
        row['entries_after_close']=store.stats()['entries'] if arm=='djinn' else len(actor.states)
        row['qualified']=all(row['exact'].values()) and row['foreign_refused'] and row['entries_after_close']==0
        return row
    try:
        # Declared untimed warmup. Preserve its result; do not count as a trial.
        result['warmup']=[run_case(ref['rows'][0],arm,-1) for arm in ['actor','djinn']]
        write(a.out,result)
        for rep,order in enumerate([['actor','djinn'],['djinn','actor']]):
            for r in ref['rows']:
                for arm in order:
                    row=run_case(r,arm,rep);result['rows'].append(row);write(a.out,result)
                    print(json.dumps({k:row[k] for k in ['arm','rep','id','qualified','cost_sum_ms']}),flush=True)
        result.update(completed=True,all_qualified=all(r['qualified'] for r in result['rows']))
        result['median_component_work_ms']={arm:statistics.median(r['cost_sum_ms'] for r in result['rows'] if r['arm']==arm) for arm in ['actor','djinn']}
    except BaseException as exc:result.update(completed=False,error=repr(exc));write(a.out,result);raise
    write(a.out,result)

if __name__=='__main__':main()
