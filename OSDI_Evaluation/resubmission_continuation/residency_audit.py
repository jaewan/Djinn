"""Independent R9-H layout/copy/source/whole-lifecycle reduction.

Expected resident sets come from protocol counts, not producer classifications.
Expected tensor sizes come from sealed earlier qualifications, not new counters.
"""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import re
import statistics
import torch
from evidence import REPO,snapshot,seal,verify,digest,write_json
from comparison_reduce import reduce_arm,campaign_checks
from differentiation_compare import reduce_nn
from attribution_audit import campaign_audit
from optimized_lifecycle_audit import timing_checks,execution_sources as old_sources

ROOT=REPO/'artifacts/resubmission'
NEW_SOURCES={'residency_protocol.json','residency_nnsight_backend.py','regions.py',
             'headroom_protocol.json','host_telemetry.py','headroom_observations.py'}


def execution_sources(path):
    old=old_sources(path)
    old.update({e['original']:e['sha256'] for e in json.loads((path/'source_manifest.json').read_text())['files']
                if Path(e['original']).name in NEW_SOURCES})
    return old


def geometry():
    d=ROOT/'20260907_r9g_qualify_opt_djinn_matched_b0_v1'
    n=ROOT/'20260907_r9g_qualify_opt_nn_improved_stepwise_b0_v1'
    for p in (d,n):verify(p)
    blocks=json.loads((d/'result.json').read_text())['rows'][0]['execution']['capture']['ring_blocks']
    copies=json.loads((n/'result.json').read_text())['rows'][0]['execution']['capture']['offload_observation']['copies']
    sample=[x for x in copies if x['module'].startswith('model.decoder.layers.30.')]
    if len(sample)!=16 or len({b['bytes'] for b in blocks if re.fullmatch(r'model.decoder.layers.\d+',b['name'])})!=1:
        raise ValueError('unqualified homogeneous geometry')
    if sum(x['bytes'] for x in sample)!=next(b['bytes'] for b in blocks if b['name']=='model.decoder.layers.30'):
        raise ValueError('independent tensor/block geometry mismatch')
    template=[(x['module'].replace('model.decoder.layers.30.', ''),x['name'],x['bytes']) for x in sample]
    return {'blocks':blocks,'template':template,'inputs':{str(p):digest(p/'manifest.json') for p in (d,n)}}


def resident_layers(spec):
    n=spec['resident_layer_count']
    if type(n) is not int or not 0<=n<=48:raise ValueError('invalid protocol layer count')
    direction=spec['residency_direction']
    if direction not in ('prefix','tail'):raise ValueError('invalid protocol direction')
    return set(range(n) if direction=='prefix' else range(48-n,48))


def expected_copies(spec,cut,suffix,g):
    start=cut+1 if suffix else 0
    return Counter((f'model.decoder.layers.{i}.'+module,name,size)
        for i in range(start,48) if i not in resident_layers(spec)
        for module,name,size in g['template'])


def check_nn_event(e,*,spec,cut,suffix,mode,g,kind):
    checks={'policy':e.get('offload_policy')=='pinned_no_clear'}
    obs=e.get('offload_observation')
    if mode=='pilot':return {**checks,'no_timed_observer':obs is None}
    if not isinstance(obs,dict) or set(obs)!={'copies','cache_clear_calls','materializations'}:
        return {**checks,'observation':False}
    expected=expected_copies(spec,cut,suffix,g) if kind=='opt' else Counter()
    copies=obs['copies']; actual=Counter((x['module'],x['name'],x['bytes']) for x in copies)
    return {**checks,'copy_multiset':actual==expected,'pinned':all(x['source_pinned'] is True for x in copies),
        'no_clearing':obs['cache_clear_calls']==0,
        'materializations':type(obs['materializations']) is int and obs['materializations']>=len(copies)}


def check_djinn_event(e,*,spec,cut,suffix,mode,g):
    keep=resident_layers(spec);expected=[]
    for b in g['blocks']:
        match=re.fullmatch(r'model\.decoder\.layers\.(\d+)',b['name'])
        expected.append({**b,'resident':int(match[1]) in keep if match else b['resident']})
    expected_c=Counter((b['index'],b['bytes']) for b in expected if not b['resident'] and
        (not suffix or int(b['name'].rsplit('.',1)[1])>cut))
    layout=e.get('ring_layout',{})
    slots=spec.get('expected_slots',2)
    capacity=int(spec.get('expected_ring_gib',37)*1024**3)
    checks={'exact_layout':e.get('ring_blocks')==expected,'slots':e.get('ring_slots')==slots,
        'ring_capacity':e.get('ring_capacity_bytes')==capacity,
        'policy':layout.get('residency_policy')==('registration' if spec['residency_direction']=='prefix' else 'tail_layers'),
        'layout_ledger':sum(layout.get(k,-1) for k in ('resident_footprint_bytes','staging_bytes','unused_bytes'))==capacity,
        'resident_payload':layout.get('resident_weight_bytes')==sum(b['bytes'] for b in expected if b['resident']),
        'counter_bytes':e['weight_bytes']==sum(size*count for (_,size),count in expected_c.items())}
    if 'expected_slots' in spec:
        slot_bytes=max(b['bytes'] for b in g['blocks'])
        checks.update(exact_slot_size=layout.get('slot_capacity_bytes')==slot_bytes,
            exact_staging=layout.get('staging_bytes')==slots*slot_bytes,
            nonnegative_slack=layout.get('unused_bytes',-1)>=0)
    if mode=='qualify':
        observed=Counter((x['block'],x['bytes']) for x in e.get('copies',[]))
        completions=e.get('copy_completions',[])
        checks.update(copy_multiset=observed==expected_c,
            copies_completed=len(completions)==sum(observed.values()) and all(x is True for x in completions))
    else:checks['no_timed_copy_observer']=e.get('copies')==[] and 'copy_completions' not in e
    return checks


def nn_placement_checks(placement,spec,g,kind,mode):
    checks={'policy':placement.get('offload_policy')=='pinned_no_clear',
        'observer':placement.get('qualification_observer') is (mode=='qualify'),
        'accelerate':placement.get('versions',{}).get('accelerate')=='1.14.0'}
    expected_bytes=0
    if kind=='opt':
        keep=resident_layers(spec)
        mapping={b['name']:0 for b in g['blocks'] if not re.fullmatch(r'model.decoder.layers.\d+',b['name'])}
        mapping.update({f'model.decoder.layers.{i}':0 if i in keep else 'cpu' for i in range(48)})
        checks.update(exact_device_map=placement.get('device_map')==mapping,
            declared_map=placement.get('declared_device_map')==mapping,
            declared_policy=placement.get('placement_policy')==spec['placement_policy'],
            declared_count=placement.get('resident_layer_count')==spec['resident_layer_count'])
        expected_bytes=sum(size*n for (_,_,size),n in expected_copies(spec,0,False,g).items())
    pinned=placement.get('pinned_host_map',{})
    checks.update(pinned_bytes=pinned.get('unique_bytes')==expected_bytes,
        pinned_flags=all(x['pinned'] is True for x in pinned.get('tensors',[])))
    return checks


def reduce(path,g):
    raw=json.loads((path/'result.json').read_text());nn=raw['configuration'].startswith('nn_')
    audit,raw=reduce_nn(path) if nn else reduce_arm(path,mutations=True)
    kind=audit['model'];spec=json.loads((path/'comparison_protocol.json').read_text())['configurations'][kind][raw['configuration']]
    startup=json.loads((path/'startup.json').read_text());extra={'completed':raw['completed'] and 'error' not in raw};controls=[]
    placement=json.loads((path/'ready.json').read_text()).get('placement',{})
    if nn:extra.update(nn_placement_checks(placement,spec,g,kind,raw['mode']))
    for r in raw['rows']:
        extra['clock_'+str(r['serial'])]=all(timing_checks(r,startup).values())
        for name,e in r['execution'].items():
            args=dict(spec=spec,cut=r['cut'],suffix=name in ('identity','donor_all_channels','donor_first_half_channels'),mode=raw['mode'],g=g)
            checker=(lambda x:check_nn_event(x,kind=kind,**args)) if nn else (lambda x:check_djinn_event(x,**args))
            if not nn and kind!='opt':continue
            extra[f'event_{r["serial"]}_{name}']=all(checker(e).values())
            # Mutation runs must begin at a passing control, including zero-copy suffixes.
            if not all(checker(e).values()):continue
            mutations=['policy']
            if raw['mode']=='qualify':mutations+=['copy']
            if not nn:mutations+=['layout','slots']
            for mutation in mutations:
                v=copy.deepcopy(e)
                if mutation=='policy':
                    if nn:v['offload_policy']='default'
                    else:v['ring_layout']['residency_policy']='unknown'
                elif mutation=='copy':
                    if nn:v['offload_observation']['copies'].append({'module':'model.decoder.layers.0.q_proj','name':'weight','bytes':1,'source_pinned':True})
                    else:v['copies'].append({'block':0,'bytes':1})
                elif mutation=='layout':v['ring_blocks'][3]['resident']=not v['ring_blocks'][3]['resident']
                else:v['ring_slots']=1 if e['ring_slots']!=1 else 2
                controls.append({'serial':r['serial'],'operation':name,'mutation':mutation,'rejected':not all(checker(v).values())})
    if nn and kind=='opt':
        v=copy.deepcopy(placement);v['device_map']['model.decoder.layers.0']='cpu' if v['device_map']['model.decoder.layers.0']==0 else 0
        controls.append({'mutation':'wrong_ready_layout','rejected':not all(nn_placement_checks(v,spec,g,kind,raw['mode']).values())})
    if json.loads((path/'comparison_protocol.json').read_text()).get('host_telemetry'):
        from host_telemetry import coverage_checks
        telemetry=[json.loads(line) for line in (path/'host_telemetry.jsonl').read_text().splitlines()]
        extra.update({'telemetry_'+k:v for k,v in coverage_checks(telemetry,raw['rows']).items()})
    audit.update(extra_checks=extra,extra_mutations=controls,sources=execution_sources(path),placement=placement,
        external_sources={e['original']:e['sha256'] for e in json.loads((path/'source_manifest.json').read_text())['files'] if '/site-packages/' in e['original']})
    audit['qualified']=audit['qualified'] and all(extra.values()) and all(x['rejected'] for x in controls)
    return audit,raw


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--campaign',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    torch.set_num_threads(1);g=geometry();out=snapshot(a.out)
    captures=[Path(x['capture']) for x in json.loads((a.campaign/'planned_commands.json').read_text())]
    pairs=[reduce(p,g) for p in captures];protocol=json.loads((captures[0]/'comparison_protocol.json').read_text())
    checks=campaign_checks(pairs,protocol);guard=campaign_audit(a.campaign,captures)
    checks['guards']=all(guard['checks'].values())
    checks['common_execution_sources']=len({json.dumps(x['sources'],sort_keys=True) for x,_ in pairs})==1
    checks['nn_common_external_sources']=len({json.dumps(x['external_sources'],sort_keys=True) for x,_ in pairs if x['configuration'].startswith('nn_')})==1
    cells=[]
    for arm,raw in pairs:
        if raw['mode']!='pilot':continue
        for cut in sorted({r['cut'] for r in raw['rows']}):
            rs=[r for r in raw['rows'] if r['cut']==cut and not r['warmup']]
            cells.append({'model':arm['model'],'configuration':arm['configuration'],'block':arm['block'],'cut':cut,
                'values_ms':[r['episode_ms'] for r in rs],'mean_ms':statistics.mean(r['episode_ms'] for r in rs)})
    result={'qualified':all(checks.values()),'checks':checks,'arms':[x for x,_ in pairs], 'campaign':guard,'cells':cells,'geometry_inputs':g['inputs'],
        'scope':'Declared placement/staging, same operation, common ceilings not equal allocation or online adaptation.'}
    write_json(out/'summary.json',result);seal(out)
    print(json.dumps({'qualified':result['qualified'],'checks':checks,'arms':len(pairs),'bad_rows':[{k:a[k] for k in ('configuration','extra_checks')} for a,_ in pairs if not a['qualified']]}))
    return 0 if result['qualified'] else 2


if __name__=='__main__':raise SystemExit(main())
