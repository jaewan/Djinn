"""Independent reconstruction of adaptive choices and retained-state geometry."""
import argparse
import copy
import json
import math
from pathlib import Path
import statistics

import torch

from evidence import REPO, digest, snapshot, seal, verify, write_json


def crosscheck(cohort, current, earlier, first_scores, tolerance):
    """Bind the first wave/donors to R9-J's separate serial scientific capture."""
    maximum=0.
    for index,c in enumerate(cohort):
        key=f'case_{c["id"]:03d}.pt'; new=current(key); old=earlier(key)
        if set(new['donors'])!=set(old['donors']) or any(
                not torch.equal(t,old['donors'][k]) for k,t in new['donors'].items()):
            raise ValueError('donor differs from independent earlier capture')
        for kind in ('clean','corrupt'):
            now=new[kind][0].double(); then=old[kind][0,-1,c['answer_ids']].double()
            err=abs(float(now[0]-now[1])-float(then[0]-then[1])); maximum=max(maximum,err)
        now=first_scores[index].double(); then=old['head_answer_logits'].double()
        if now.shape!=then.shape or not torch.isfinite(now).all() or not torch.isfinite(then).all():
            raise ValueError('incomplete independent first-wave map')
        maximum=max(maximum,float(((now[:,0]-now[:,1])-(then[:,0]-then[:,1])).abs().max()))
    if maximum>tolerance: raise ValueError('first-wave independent precision unresolved')
    return {'donors_exact':True, 'score_margin_max_error_nat':maximum,
            'case_count':len(cohort), 'scope':'Independent earlier serial scientific acquisition, not a new holdout'}


def reconstruct(p, original, cohort, raw, load):
    ids = [c['id'] for c in cohort]
    if not raw['completed'] or 'error' in raw or raw['cohort_ids'] != ids or len(ids) != 24:
        raise ValueError('incomplete cohort/acquisition')
    layers, heads = original['layers'], original['heads']
    # This checkpoint's hidden dimension is independently pinned by its config.
    hidden = 768
    bases, cleans, state_bytes = [], [], []
    for c in cohort:
        s = load(f'case_{c["id"]:03d}.pt')
        for name in ('clean','corrupt'):
            t = s[name]
            if t.shape != (1,2) or t.dtype != torch.float32 or not torch.isfinite(t).all():
                raise ValueError('invalid base score pair')
        if set(s['prefixes']) != set(range(layers)) or set(s['donors']) != set(range(layers)):
            raise ValueError('missing captured state')
        for layer in range(layers):
            for tensor, shape in ((s['prefixes'][layer], (1,len(c['corrupt_ids']),hidden)),
                                  (s['donors'][layer],(1,hidden))):
                if tensor.shape != shape or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                    raise ValueError('invalid state geometry/values')
        nbytes = lambda t: t.numel()*t.element_size()
        state_bytes.append({'case_id': c['id'],
            'all_donor_bytes': sum(nbytes(t) for t in s['donors'].values()),
            'initial_prefix_bytes': nbytes(s['prefixes'][0]),
            'all_prefix_bytes': sum(nbytes(t) for t in s['prefixes'].values())})
        bases.append(float(s['corrupt'][0,0])-float(s['corrupt'][0,1]))
        cleans.append(float(s['clean'][0,0])-float(s['clean'][0,1]))
    gap = statistics.mean(a-b for a,b in zip(cleans,bases))
    if not math.isfinite(gap) or gap <= 0: raise ValueError('nonpositive recovery denominator')
    selected, rounds = [], []
    prior = statistics.mean(bases)
    if not 1 <= len(raw['rounds']) <= p['maximum_heads']: raise ValueError('round count')
    for step,row in enumerate(raw['rounds']):
        sites = [[l,h] for l in range(layers) for h in range(heads) if [l,h] not in selected]
        if row['step'] != step or row['prior_selected'] != selected or row['candidates'] != sites:
            raise ValueError('not complete feedback-dependent candidates')
        data = load(row['file']); scores = data['scores']; serial = data['serial_controls']
        if (scores.shape != (24,len(sites),2) or serial.shape != (24,2,2)
                or any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in (scores,serial))):
            raise ValueError('invalid candidate/control scores')
        margins = [[float(a)-float(b) for a,b in r] for r in scores.tolist()]
        means = [statistics.mean(r[j] for r in margins) for j in range(len(sites))]
        order=sorted(range(len(sites)),key=lambda j:(-means[j],sites[j])); best,second=order[:2]
        effects=[r[best]-base for r,base in zip(margins,bases)]
        recovery=statistics.mean(effects)/gap
        fraction=sum(e >= p['minimum_case_effect_nat'] for e in effects)/len(effects)
        increment=means[best]-prior
        topgap=means[best]-means[second]
        errors=[abs(margins[i][j]-(float(serial[i,k,0])-float(serial[i,k,1])))
                for i in range(24) for k,j in enumerate((best,second))]
        maxerror=max(errors)
        stop=('target' if recovery>=p['target_mean_gap_recovery'] and fraction>=p['minimum_case_fraction'] else
              'insufficient_increment' if increment<=p['minimum_mean_increment_nat'] else None)
        if maxerror>p['effect_resolution_nat']: stop='precision_unresolved'
        if stop is None and step+1==p['maximum_heads']: stop='head_cap'
        exact={'selected':sites[best], 'runner_up':sites[second], 'selected_index':best,
            'runner_up_index':second, 'selection_resolved':topgap>2*p['effect_resolution_nat'],
            'serial_controls_resolved':maxerror<=p['effect_resolution_nat'], 'stop_reason':stop}
        if any(row[k] != v for k,v in exact.items()): raise ValueError('choice/stop/control mismatch')
        scalar={'mean_margin':means[best], 'mean_increment':increment, 'mean_effect':statistics.mean(effects),
            'recovery':recovery, 'case_fraction':fraction, 'top_two_gap':topgap, 'serial_effect_max_error':maxerror}
        if any(not math.isclose(row[k],v,rel_tol=0,abs_tol=1e-12) for k,v in scalar.items()):
            raise ValueError('scalar mismatch')
        starts=[min(l for l,h in selected+[site]) for site in sites]
        schedule={'shared_batch_start':min(starts), 'shared_batch_size':len(sites),
            'grouped_starts':{str(l):starts.count(l) for l in sorted(set(starts))},
            'full_candidate_block_rows':len(sites)*layers,
            'shared_batch_suffix_block_rows':len(sites)*(layers-min(starts)),
            'grouped_suffix_block_rows':sum(layers-s for s in starts),
            'grouped_launch_waves':len(set(starts)), 'measured_latency':False}
        if row['schedule'] != schedule: raise ValueError('counterfactual schedule mismatch')
        if (stop is not None) != (step==len(raw['rounds'])-1): raise ValueError('forced or missing adaptive wave')
        rounds.append({**exact,**scalar,'schedule':schedule})
        selected.append(sites[best]); prior=means[best]
    if raw['selected']!=selected: raise ValueError('final selection mismatch')
    resources=raw['resources']
    if (any(type(v) is not int or v<0 for v in resources.values()) or
            resources['cuda_peak_allocated']>p['limits']['gpu_live_gib']*1024**3 or
            resources['host_hwm_bytes']>p['limits']['host_hwm_gib']*1024**3):
        raise ValueError('invalid/over-budget reference resources')
    return {'acquisition_valid':True, 'development_cases':24, 'fresh_holdout_claim':False,
        'selected':selected, 'adaptive_waves':len(rounds), 'rounds':rounds,
        'application_target_met':rounds[-1]['stop_reason']=='target',
        'all_selections_resolved':all(r['selection_resolved'] for r in rounds),
        'all_serial_controls_resolved':all(r['serial_controls_resolved'] for r in rounds),
        'per_case_state_bytes':state_bytes,
        'cohort_initial_prefix_plus_donors_bytes':sum(r['initial_prefix_bytes']+r['all_donor_bytes'] for r in state_bytes),
        'cohort_all_prefixes_plus_donors_bytes':sum(r['all_prefix_bytes']+r['all_donor_bytes'] for r in state_bytes),
        'all_shared_batches_start_at_zero':all(r['schedule']['shared_batch_start']==0 for r in rounds),
        'resource_observations':resources, 'gpu_retention_capacity_measured':False,
        'service_comparison_executed':False,
        'scope':'Native development-cohort feasibility. State sizes are actual captured tensor payload; suffix row counts are structural counterfactuals, not executed savings or latency. No necessary-memory lower bound or system advantage.'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture',type=Path,required=True); ap.add_argument('--guard',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True); a=ap.parse_args()
    verify(a.capture); inputs=json.loads((a.capture/'inputs.json').read_text())
    scope=Path(inputs['scope']); verify(scope)
    if digest(scope/'manifest.json')!=inputs['manifest_sha256']: raise ValueError('scope identity')
    sid=json.loads((scope/'scope_identity.json').read_text()); original_scope=Path(sid['path']); verify(original_scope)
    if digest(original_scope/'manifest.json')!=sid['manifest_sha256']: raise ValueError('old scope identity')
    guard=json.loads(a.guard.read_text()); command=guard['command']
    if (guard['returncode'] or guard['failure'] or guard['final_gpu_census'] or not guard['exclusive_host']
            or Path(command[command.index('--out')+1]).resolve()!=a.capture.resolve()): raise ValueError('invalid guard')
    p=json.loads((scope/'protocol.json').read_text()); op=json.loads((original_scope/'protocol.json').read_text())
    config=json.loads(Path(op['snapshot'],'config.json').read_text())
    if (op['layers'],op['heads'],config['n_embd'])!=(12,12,768): raise ValueError('unqualified model geometry')
    cohort=[c for c in json.loads((original_scope/'cases.json').read_text()) if c['split']=='development']
    raw=json.loads((a.capture/'result.json').read_text())
    tensors={f.name:torch.load(f,map_location='cpu',weights_only=True) for f in a.capture.glob('*.pt')}
    result=reconstruct(p,op,cohort,raw,tensors.__getitem__)
    mutations=[]
    for name in ('missing_case','wrong_choice','false_scalar','missing_wave','fake_deep_reuse','over_budget','altered_output','missing_prefix','false_stop'):
        r=copy.deepcopy(raw); ts=dict(tensors)
        if name=='missing_case': r['cohort_ids'].pop()
        elif name=='wrong_choice': r['rounds'][0]['selected']=[-1,-1]
        elif name=='false_scalar': r['rounds'][0]['recovery']+=1
        elif name=='missing_wave': r['rounds'].pop()
        elif name=='fake_deep_reuse': r['rounds'][0]['schedule']['shared_batch_start']=11
        elif name=='over_budget': r['resources']['cuda_peak_allocated']=3*1024**3
        elif name=='altered_output':
            key=r['rounds'][0]['file']; ts[key]=copy.deepcopy(ts[key]); ts[key]['scores'][0,0,0]+=100
        elif name=='missing_prefix':
            key='case_000.pt'; ts[key]=copy.deepcopy(ts[key]); del ts[key]['prefixes'][0]
        else: r['rounds'][0]['stop_reason']='fabricated'
        try: reconstruct(p,op,cohort,r,ts.__getitem__); rejected=False
        except (ValueError,KeyError,TypeError): rejected=True
        mutations.append({'name':name,'rejected':rejected})
    if not all(m['rejected'] for m in mutations): raise ValueError('vacuous mutation check')
    previous=REPO/'artifacts/resubmission/20260908_r9j_head_screen_v1'; verify(previous)
    old_inputs=json.loads((previous/'inputs.json').read_text())
    if (Path(old_inputs['scope']).resolve()!=original_scope.resolve() or
            old_inputs['manifest_sha256']!=sid['manifest_sha256']): raise ValueError('independent cohort mismatch')
    old={f'case_{c["id"]:03d}.pt':torch.load(previous/f'case_{c["id"]:03d}.pt',
        map_location='cpu',weights_only=True,mmap=True) for c in cohort}
    first=tensors[raw['rounds'][0]['file']]['scores']
    result['independent_first_wave']=crosscheck(cohort,tensors.__getitem__,old.__getitem__,first,p['effect_resolution_nat'])
    poisoned=dict(tensors); poisoned['case_000.pt']=copy.deepcopy(poisoned['case_000.pt'])
    poisoned['case_000.pt']['donors'][0][0,0]+=1
    try: crosscheck(cohort,poisoned.__getitem__,old.__getitem__,first,p['effect_resolution_nat']); rejected=False
    except ValueError: rejected=True
    if not rejected: raise ValueError('non-discriminating donor cross-check')
    mutations.append({'name':'independent_donor_poison','rejected':rejected})
    result['independent_first_wave'].update(capture=str(previous),manifest_sha256=digest(previous/'manifest.json'))
    out=snapshot(a.out,[a.guard])
    result.update(mutations=mutations,inputs={'capture':str(a.capture.resolve()),
        'manifest_sha256':digest(a.capture/'manifest.json'),'guard':str(a.guard.resolve()),'guard_sha256':digest(a.guard)})
    write_json(out/'summary.json',result); seal(out)
    print(json.dumps({k:result[k] for k in ('selected','adaptive_waves','application_target_met','all_selections_resolved',
        'cohort_initial_prefix_plus_donors_bytes','cohort_all_prefixes_plus_donors_bytes','all_shared_batches_start_at_zero')}))


if __name__=='__main__': main()
