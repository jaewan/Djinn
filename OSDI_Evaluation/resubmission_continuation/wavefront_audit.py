"""Validate native growing-batch prototype; not a Djinn/NN performance claim."""
import argparse
import copy
import json
import math
from pathlib import Path
import statistics

import torch
from evidence import digest,snapshot,seal,verify,write_json


def reduce(p,cohort,raw,load,reference):
    if not raw['completed'] or 'error' in raw: raise ValueError('incomplete prototype')
    ids=[c['id'] for c in cohort]
    if len(ids)!=24 or p['cases']!=ids or len(raw['pairs'])!=5: raise ValueError('case/block count')
    known={c['id']:c for c in cohort}
    maxerror=0.; selections=[]
    def rows(mode,entries,values,observed):
        nonlocal maxerror
        if [r['case_id'] for r in entries]!=ids: raise ValueError('missing/duplicate case')
        maps=[]
        for row in entries:
            c=known[row['case_id']]; new=values(row); old=reference(c['id'])
            for now,then in ((new['scores'],old['head_answer_logits']),
                    (new['clean'],old['clean'][:,-1,c['answer_ids']]),
                    (new['corrupt'],old['corrupt'][:,-1,c['answer_ids']])):
                if now.shape!=then.shape or now.dtype!=torch.float32 or not torch.isfinite(now).all(): raise ValueError('invalid scores')
                x,y=now.double(),then.double()
                error=float(((x[...,0]-x[...,1])-(y[...,0]-y[...,1])).abs().max())
                if error>p['effect_resolution_nat']: raise ValueError('precision unresolved')
                maxerror=max(maxerror,error)
            visits=[[l,144 if mode=='fixed' else (l+1)*12] for l in range(12)] if observed else []
            if row['visits']!=visits: raise ValueError('incorrect observed execution graph')
            size=12*768*4+len(c['corrupt_ids'])*768*4*(12 if mode=='wavefront' else 1)
            if row['state_bytes']!=size: raise ValueError('wrong retained payload')
            times=[row[k] for k in ('total_ms','capture_ms','replay_ms')]
            if any(not math.isfinite(t) or t<0 for t in times) or abs(times[0]-sum(times[1:]))>1e-6:
                raise ValueError('invalid timing decomposition')
            maps.append((new['scores'][:,0].double()-new['scores'][:,1].double()).tolist())
        means=[statistics.mean(row[i] for row in maps) for i in range(144)]
        selected=sorted(range(144),key=lambda i:(-means[i],i))[:3]
        if selected!=[106,102,93]: raise ValueError('changed development selection')
        selections.append({'mode':mode,'selected':[[i//12,i%12] for i in selected]})
    if [(r['mode'],r['case_id']) for r in raw['qualification']]!=[(m,i) for m in ('fixed','wavefront') for i in ids]:
        raise ValueError('incomplete qualification')
    for mode in ('fixed','wavefront'):
        rows(mode,[r for r in raw['qualification'] if r['mode']==mode],lambda r:load(r['file']),True)
    pairs=[]
    for block,pair in enumerate(raw['pairs']):
        if pair['block']!=block or [arm['mode'] for arm in pair['arms']]!=p['orders'][block]: raise ValueError('wrong arm order')
        arms={}
        for arm in pair['arms']:
            values=load(arm['file'])
            if set(values)!=set(map(str,ids)): raise ValueError('wrong output cohort')
            rows(arm['mode'],arm['cases'],lambda r:values[str(r['case_id'])],False)
            elapsed=arm['endpoint_ms']; subtotal=sum(r['total_ms'] for r in arm['cases'])
            if not math.isfinite(elapsed) or elapsed<subtotal-1e-6: raise ValueError('invalid total endpoint')
            arms[arm['mode']]={'endpoint_ms':elapsed,
                'capture_ms':sum(r['capture_ms'] for r in arm['cases']),
                'replay_ms':sum(r['replay_ms'] for r in arm['cases'])}
        pairs.append({'block':block,'arms':arms,'wavefront_over_fixed':arms['wavefront']['endpoint_ms']/arms['fixed']['endpoint_ms']})
    r=raw['resources']
    if (r['cuda_peak_allocated']>p['gpu_live_gib']*1024**3 or r['host_hwm_bytes']>p['host_hwm_gib']*1024**3
            or any(type(v)is not int or v<0 for v in r.values())): raise ValueError('resource gate')
    return {'qualified':True,'pairs':pairs,'geomean_wavefront_over_fixed':math.exp(statistics.mean(math.log(r['wavefront_over_fixed']) for r in pairs)),
        'max_score_margin_error_nat':maxerror,'development_selections':selections,
        'measured_block_rows_per_case':{'fixed':1728,'wavefront':936},
        'resources':r,'scope':p['endpoint'],'service_speedup_established':False,
        'exclusive_capability_established':False,'fresh_process_confirmation':False}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture',type=Path,required=True); ap.add_argument('--guard',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); verify(a.capture)
    p=json.loads((a.capture/'protocol.json').read_text()); scope=Path(p['scope']); ref=Path(p['reference'])
    verify(scope); verify(ref)
    if digest(scope/'manifest.json')!=p['scope_manifest_sha256'] or digest(ref/'manifest.json')!=p['reference_manifest_sha256']: raise ValueError('input identity drift')
    guard=json.loads(a.guard.read_text()); cmd=guard['command']
    if guard['returncode'] or guard['failure'] or guard['final_gpu_census'] or not guard['exclusive_host'] or Path(cmd[cmd.index('--out')+1]).resolve()!=a.capture.resolve(): raise ValueError('GPU guard')
    cohort=[c for c in json.loads((scope/'cases.json').read_text()) if c['split']=='development']
    raw=json.loads((a.capture/'result.json').read_text())
    tensors={f.name:torch.load(f,map_location='cpu',weights_only=True) for f in a.capture.glob('*.pt')}
    previous={c['id']:torch.load(ref/f'case_{c["id"]:03d}.pt',map_location='cpu',weights_only=True,mmap=True) for c in cohort}
    result=reduce(p,cohort,raw,tensors.__getitem__,previous.__getitem__); mutations=[]
    for name in ('missing_case','wrong_order','wrong_graph','wrong_payload','false_latency','over_budget','changed_output'):
        r=copy.deepcopy(raw); ts=dict(tensors)
        if name=='missing_case': r['pairs'][0]['arms'][0]['cases'].pop()
        elif name=='wrong_order': r['pairs'][0]['arms'].reverse()
        elif name=='wrong_graph': r['qualification'][0]['visits'][0][1]=1
        elif name=='wrong_payload': r['pairs'][0]['arms'][0]['cases'][0]['state_bytes']=0
        elif name=='false_latency': r['pairs'][0]['arms'][0]['endpoint_ms']=0
        elif name=='over_budget': r['resources']['cuda_peak_allocated']=3*1024**3
        else:
            key=r['pairs'][0]['arms'][0]['file']; ts[key]=copy.deepcopy(ts[key]); ts[key]['0']['scores'][0,0]+=1
        try: reduce(p,cohort,r,ts.__getitem__,previous.__getitem__); rejected=False
        except (ValueError,KeyError,TypeError): rejected=True
        mutations.append({'name':name,'rejected':rejected})
    if not all(m['rejected'] for m in mutations): raise ValueError('vacuous audit')
    out=snapshot(a.out,[a.guard]); result.update(mutations=mutations,inputs={'capture':str(a.capture.resolve()),
        'manifest_sha256':digest(a.capture/'manifest.json'),'guard':str(a.guard.resolve()),'guard_sha256':digest(a.guard)})
    write_json(out/'summary.json',result); seal(out)
    print(json.dumps({k:result[k] for k in ('qualified','geomean_wavefront_over_fixed','max_score_margin_error_nat','measured_block_rows_per_case')}))


if __name__=='__main__': main()
