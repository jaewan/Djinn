"""Evaluation-only growing-batch head map; no Djinn runtime imports."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics
import time
import traceback

import torch

from evidence import REPO, digest, snapshot, seal, verify, write_json


def starts_for(patches, layers, heads):
    if not patches or any(not patch for patch in patches): raise ValueError('nonempty patches required')
    for patch in patches:
        if len({tuple(s) for s in patch})!=len(patch) or any(
                len(s)!=2 or any(type(x) is not int for x in s) or
                not 0<=s[0]<layers or not 0<=s[1]<heads for s in patch): raise ValueError('invalid patch')
    starts=[min(l for l,h in patch) for patch in patches]
    if min(starts)!=0: raise ValueError('this bounded prototype requires an initial-layer branch')
    return starts


@torch.no_grad()
def capture_role(model, ids, role, layers, score_ids):
    saved={}
    with ExitStack() as hooks:
        for layer in layers:
            def save(_m,args,layer=layer):
                value=args[0][:,-1,:] if role=='donor' else args[0]
                saved[layer]=value.detach().clone()
            module=model.transformer.h[layer].attn.c_proj if role=='donor' else model.transformer.h[layer]
            hooks.callback(module.register_forward_pre_hook(save).remove)
        hooks.callback(model.lm_head.register_forward_pre_hook(lambda _m,args:(args[0][:,-1:,:],)+args[1:]).remove)
        scores=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True).logits[:,-1,score_ids].cpu()
    return scores,saved


@torch.no_grad()
def replay(model, ids, prefixes, donors, patches, score_ids, mode):
    if mode not in ('fixed','wavefront'): raise ValueError('unknown schedule')
    blocks=model.transformer.h
    starts=starts_for(patches,len(blocks),model.config.n_head)
    if mode=='fixed': starts=[0]*len(patches)
    if not set(starts)<=set(prefixes): raise ValueError('missing prefix')
    if not {l for p in patches for l,h in p}<=set(donors): raise ValueError('missing donor')
    active=[]; edits={}; births={l:[i for i,s in enumerate(starts) if s==l] for l in set(starts)}
    for i,patch in enumerate(patches):
        for l,h in patch: edits.setdefault(l,[]).append((i,h))
    width=model.config.n_embd//model.config.n_head
    with ExitStack() as hooks:
        for l,block in enumerate(blocks):
            if l in births:
                def introduce(_m,args,l=l):
                    incoming=prefixes[l].to(ids.device).expand(len(births[l]),-1,-1)
                    value=torch.cat((args[0],incoming),dim=0) if active else incoming.clone()
                    active.extend(births[l])
                    return (value,)+args[1:]
                hooks.callback(block.register_forward_pre_hook(introduce).remove)
            if l in edits:
                def patch(_m,args,l=l):
                    value=args[0].clone(); positions={i:row for row,i in enumerate(active)}
                    source=donors[l].to(ids.device)
                    for i,h in edits[l]: value[positions[i],-1,h*width:(h+1)*width]=source[0,h*width:(h+1)*width]
                    return (value,)+args[1:]
                hooks.callback(block.attn.c_proj.register_forward_pre_hook(patch).remove)
        hooks.callback(model.lm_head.register_forward_pre_hook(lambda _m,args:(args[0][:,-1:,:],)+args[1:]).remove)
        result=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True).logits[:,-1,score_ids]
    if sorted(active)!=list(range(len(patches))): raise ValueError('missing/duplicate branch')
    restore=[active.index(i) for i in range(len(patches))]
    return result[restore].cpu()


def run(a):
    import resource
    import transformers
    scope=REPO/'artifacts/resubmission/20260908_r9j_head_scope_v1'; verify(scope)
    p=json.loads((scope/'protocol.json').read_text())
    for entry in json.loads((scope/'identity.json').read_text())['files'].values():
        if digest(entry['path'])!=entry['sha256']: raise ValueError('checkpoint drift')
    cohort=[c for c in json.loads((scope/'cases.json').read_text()) if c['split']=='development']
    reference=REPO/'artifacts/resubmission/20260908_r9j_head_screen_v1'; verify(reference)
    out=snapshot(a.out); report={'completed':False,'qualification':[],'pairs':[],'service_comparison':False}
    write_json(out/'protocol.json',{'scope':str(scope),'scope_manifest_sha256':digest(scope/'manifest.json'),
        'reference':str(reference),'reference_manifest_sha256':digest(reference/'manifest.json'),
        'cases':[c['id'] for c in cohort],'orders':[['fixed','wavefront'],['wavefront','fixed'],['fixed','wavefront'],['wavefront','fixed'],['fixed','wavefront']],
        'effect_resolution_nat':0.05,'gpu_live_gib':2,'host_hwm_gib':16,
        'endpoint':'All 24 development maps, required donor/recipient captures plus 144 individual patches per case; capture copies and replay charged. One warmed process/shared model, not a fresh-process service comparison.',
        'claim_limit':'Prototype schedule opportunity only, not Djinn speedup, capacity, new task validation or unique capability.'})
    try:
        torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        model=transformers.AutoModelForCausalLM.from_pretrained(p['snapshot'],local_files_only=True,
            torch_dtype=torch.float32,attn_implementation='eager').eval().cuda()
        patches=[[[l,h]] for l in range(p['layers']) for h in range(p['heads'])]
        def one(c,mode,observe=False):
            ids=torch.tensor([c['corrupt_ids']],device='cuda'); clean=torch.tensor([c['clean_ids']],device='cuda')
            torch.cuda.synchronize(); t0=time.perf_counter_ns()
            clean_scores,donors=capture_role(model,clean,'donor',list(range(p['layers'])),c['answer_ids'])
            original,prefixes=capture_role(model,ids,'recipient',list(range(p['layers'])) if mode=='wavefront' else [0],c['answer_ids'])
            torch.cuda.synchronize(); t1=time.perf_counter_ns(); visits=[]
            with ExitStack() as hooks:
                if observe:
                    for l,b in enumerate(model.transformer.h):
                        hooks.callback(b.attn.c_attn.register_forward_pre_hook(
                            lambda _m,args,l=l:visits.append([l,args[0].shape[0]])).remove)
                result=replay(model,ids,prefixes,donors,patches,c['answer_ids'],mode)
            torch.cuda.synchronize(); t2=time.perf_counter_ns()
            return {'case_id':c['id'],'capture_ms':(t1-t0)/1e6,'replay_ms':(t2-t1)/1e6,'total_ms':(t2-t0)/1e6,
                'state_bytes':sum(t.numel()*t.element_size() for t in [*prefixes.values(),*donors.values()]),
                'visits':visits}, {'scores':result,'clean':clean_scores,'corrupt':original}
        previous={c['id']:torch.load(reference/f'case_{c["id"]:03d}.pt',map_location='cpu',weights_only=True,mmap=True) for c in cohort}
        def validate(c,data):
            old=previous[c['id']]; errors=[]
            for new,ref in ((data['scores'],old['head_answer_logits']),
                            (data['clean'],old['clean'][:,-1,c['answer_ids']]),
                            (data['corrupt'],old['corrupt'][:,-1,c['answer_ids']])):
                if new.shape!=ref.shape or not torch.isfinite(new).all(): raise ValueError('score geometry/nonfinite')
                x,y=new.double(),ref.double()
                errors.append(float(((x[...,0]-x[...,1])-(y[...,0]-y[...,1])).abs().max()))
            if max(errors)>0.05: raise ValueError('scientific precision unresolved')
            return max(errors)
        for mode in ('fixed','wavefront'):
            for c in cohort:
                row,data=one(c,mode,True); row['max_error_nat']=validate(c,data); row['mode']=mode
                expected=[[l,144 if mode=='fixed' else (l+1)*12] for l in range(12)]
                if row['visits']!=expected: raise ValueError('wrong execution graph')
                filename=f'qual_{mode}_{c["id"]}.pt'; torch.save(data,out/filename); row['file']=filename
                report['qualification'].append(row)
        orders=json.loads((out/'protocol.json').read_text())['orders']
        for block,order in enumerate(orders):
            rows=[]
            for mode in order:
                measured=[]; outputs={}; start=time.perf_counter_ns()
                for c in cohort:
                    row,data=one(c,mode); measured.append(row); outputs[str(c['id'])]=data
                elapsed=(time.perf_counter_ns()-start)/1e6
                maximum=max(validate(c,outputs[str(c['id'])]) for c in cohort)
                filename=f'block_{block}_{mode}.pt'; torch.save(outputs,out/filename)
                rows.append({'mode':mode,'cases':measured,'endpoint_ms':elapsed,'max_error_nat':maximum,'file':filename})
            report['pairs'].append({'block':block,'arms':rows})
            print(json.dumps({'block':block,'endpoint_ms':{r['mode']:r['endpoint_ms'] for r in rows}}),flush=True)
        report.update(completed=True,resources={'cuda_peak_allocated':torch.cuda.max_memory_allocated(),
            'host_hwm_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
    except BaseException as exc: report.update(error=repr(exc),traceback=traceback.format_exc())
    finally: write_json(out/'result.json',report); seal(out)
    return 0 if report['completed'] else 2


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--out',type=Path,required=True)
    raise SystemExit(run(ap.parse_args()))
