"""Independent R9-G complete lifecycle, improved-policy and frozen-matrix audit."""
import argparse
import copy
import json
import math
from pathlib import Path
import re
import statistics
import torch
from evidence import REPO, snapshot, seal, verify, digest, write_json
from attribution_audit import campaign_audit
from comparison_reduce import reduce_arm, campaign_checks
from differentiation_compare import reduce_nn

ROOT=REPO/'artifacts/resubmission'
CRITICAL={'comparison_run.py','comparison_reduce.py','public.py','nnsight_backend.py',
    'improved_nnsight_backend.py','nnsight_qualification.py','attribution_policy.py',
    'evidence.py','optimized_lifecycle_protocol.json','run_guarded.py'}


def execution_sources(path):
    entries=json.loads((path/'source_manifest.json').read_text())['files']
    return {e['original']:e['sha256'] for e in entries if Path(e['original']).name in CRITICAL or '/djinn/' in e['original']}


def prior_bytes(kind):
    if kind=='gpt2': return {'full':0,3:0,6:0,9:0}
    p=ROOT/'20260907_r9d_nn_opt_v1'; verify(p)
    a=ROOT/'20260907_r9d_nn_opt_audit_v1'; verify(a)
    authority=json.loads((a/'summary.json').read_text())
    if not authority['original_exact_contract_qualified'] or authority['capture_sha256']!=digest(p/'manifest.json'):
        raise ValueError('prior copy qualification not valid')
    raw=json.loads((p/'result.json').read_text()); groups={}
    for r in raw['rows']:
        groups.setdefault('full',set()).add(sum(x['bytes'] for x in r['native_full_observation']['weight_h2d_to_calls']))
        for o in r['observations']:
            groups.setdefault(r['cut'],set()).add(sum(x['bytes'] for x in o['weight_h2d_to_calls']))
    if any(len(x)!=1 for x in groups.values()): raise ValueError('nonconstant prior copy volume')
    return {k:next(iter(v)) for k,v in groups.items()}


def policy_checks(row, *, mode, expected):
    checks={}
    for name,e in row['execution'].items():
        checks[name+'_policy']=e.get('offload_policy')=='pinned_no_clear'
        o=e.get('offload_observation')
        if mode=='pilot':
            checks[name+'_no_timed_observer']=o is None
            continue
        valid=isinstance(o,dict) and set(o)=={'copies','cache_clear_calls','materializations'}
        checks[name+'_observation']=valid
        if not valid: continue
        copies=o['copies']; suffix=name in ('identity','donor_all_channels','donor_first_half_channels')
        expected_bytes=expected[row['cut'] if suffix else 'full']
        checks[name+'_no_clearing']=o['cache_clear_calls']==0
        checks[name+'_pinned']=all(x['source_pinned'] is True for x in copies)
        checks[name+'_volume']=sum(x['bytes'] for x in copies)==expected_bytes
        checks[name+'_named_sources']=all(x['module']!='<unknown>' and x['bytes']>0 for x in copies)
        checks[name+'_materializations']=type(o['materializations']) is int and o['materializations'] >= len(copies)
        checks[name+'_skip']=not suffix or all(not (m and int(m[1])<=row['cut']) for x in copies
            for m in [re.search(r'model\.decoder\.layers\.(\d+)',x['module'])])
    return checks


def timing_checks(row, startup):
    start=row.get('episode_started_monotonic_ns'); end=row.get('episode_completed_monotonic_ns')
    return {'clock_order':type(start) is int and type(end) is int and
        startup['worker_started_monotonic_ns'] < startup['worker_ready_monotonic_ns'] <= start < end,
        'clock_duration':type(start) is int and type(end) is int and math.isclose((end-start)/1e6,row['episode_ms'],rel_tol=1e-14)}


def placement_from_ready(ready, *, nn):
    # Djinn's measured placement lives in each execution event. Its readiness
    # record precedes lazy model registration and deliberately has no layout.
    return ready['placement'] if nn else ready.get('placement',{})


def reduce(path):
    raw=json.loads((path/'result.json').read_text()); nn=raw['configuration'].startswith('nn_improved_')
    audit,raw=reduce_nn(path) if nn else reduce_arm(path,mutations=True)
    extra={'completed_without_error':raw['completed'] and 'error' not in raw}
    startup=json.loads((path/'startup.json').read_text()); controls=[]
    for r in raw['rows']:
        extra['clock_'+str(r['serial'])]=all(timing_checks(r,startup).values())
    bad=copy.deepcopy(raw['rows'][0]);bad['episode_completed_monotonic_ns']=bad['episode_started_monotonic_ns']
    controls.append({'mutation':'bad_clock','rejected':not all(timing_checks(bad,startup).values())})
    placement=placement_from_ready(json.loads((path/'ready.json').read_text()),nn=nn)
    if nn:
        expected=prior_bytes(audit['model'])
        prior=ROOT/f"20260907_r9f1_qual_{audit['model']}_nnsight_pinned_no_clear_v1";verify(prior)
        old=json.loads((prior/'placement.json').read_text())
        policy_sources=[e for e in json.loads((prior/'source_manifest.json').read_text())['files']
                        if Path(e['original']).name=='attribution_policy.py']
        extra.update(pinned_policy=placement.get('offload_policy')=='pinned_no_clear',
            observer_binding=placement.get('qualification_observer') is (raw['mode']=='qualify'),
            placement_matches_qualified_policy=placement['device_map']==old['device_map'],
            policy_source_matches_r9f1=len(policy_sources)==1 and execution_sources(path).get(policy_sources[0]['original'])==policy_sources[0]['sha256'],
            accelerate_version=placement['versions'].get('accelerate')=='1.14.0')
        pinned=placement.get('pinned_host_map',{})
        extra['host_map_pin_flags']=all(x['pinned'] is True for x in pinned.get('tensors',[]))
        extra['host_map_nonvacuity']=pinned.get('unique_bytes',-1)==expected['full']
        for r in raw['rows']:
            extra['policy_'+str(r['serial'])]=all(policy_checks(r,mode=raw['mode'],expected=expected).values())
            names=['policy','observer'] if raw['mode']=='pilot' else ['policy','clear','volume']
            if raw['mode']=='qualify' and audit['model']=='opt': names+=['pin','skip']
            for mutation in names:
                v=copy.deepcopy(r); e=v['execution']['identity']
                if mutation=='policy': e['offload_policy']='default'
                elif mutation=='observer': e['offload_observation']={}
                elif mutation=='clear': e['offload_observation']['cache_clear_calls']=1
                elif mutation=='volume': e['offload_observation']['copies'].append({'module':'lm_head','name':'weight','bytes':1,'source_pinned':True})
                elif mutation=='pin': e['offload_observation']['copies'][0]['source_pinned']=False
                else: e['offload_observation']['copies'][0]['module']='model.decoder.layers.0'
                controls.append({'serial':r['serial'],'mutation':mutation,'rejected':not all(policy_checks(v,mode=raw['mode'],expected=expected).values())})
    audit.update(extra_checks=extra,extra_mutations=controls,sources=execution_sources(path),
        placement=placement,startup=startup,
        external_sources={e['original']:e['sha256'] for e in json.loads((path/'source_manifest.json').read_text())['files'] if '/site-packages/' in e['original']})
    audit['qualified']=audit['qualified'] and all(extra.values()) and all(c['rejected'] for c in controls)
    return audit,raw


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--campaign',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();torch.set_num_threads(1)
    captures=[Path(j['capture']) for j in json.loads((a.campaign/'planned_commands.json').read_text())]
    out=snapshot(a.out);pairs=[reduce(p) for p in captures]
    protocol=json.loads((captures[0]/'comparison_protocol.json').read_text())
    checks=campaign_checks(pairs,protocol);campaign=campaign_audit(a.campaign,captures)
    checks['guards']=all(campaign['checks'].values())
    checks['common_execution_sources']=len({json.dumps(x['sources'],sort_keys=True) for x,_ in pairs})==1
    checks['nn_common_external_sources']=len({json.dumps(x['external_sources'],sort_keys=True) for x,_ in pairs if x['configuration'].startswith('nn_')})==1
    for model in ('gpt2','opt'):
        ps=[x['placement']['device_map'] for x,_ in pairs if x['model']==model and x['configuration'].startswith('nn_')]
        checks[model+'_nn_common_placement']=len({json.dumps(p,sort_keys=True) for p in ps})==1
    cells=[]
    for arm,raw in pairs:
        if raw['mode']!='pilot':continue
        for cut in sorted({r['cut'] for r in raw['rows']}):
            rs=[r for r in raw['rows'] if r['cut']==cut and not r['warmup']]
            cells.append({'model':arm['model'],'configuration':arm['configuration'],'block':arm['block'],'cut':cut,
                'values_ms':[r['episode_ms'] for r in rs],'mean_ms':statistics.mean(r['episode_ms'] for r in rs)})
    summary={'qualified':all(checks.values()),'checks':checks,'arms':[x for x,_ in pairs],
        'campaign':campaign,'cells':cells,'scope':'Fixed lifecycle, improved named composition at fixed placement target. Descriptive; no SOTA, useful pressure or minimum-cost analysis claim.'}
    write_json(out/'summary.json',summary);seal(out)
    print(json.dumps({'qualified':summary['qualified'],'checks':checks,'rows':sum(len(x['rows']) for x,_ in pairs)}))
    return 0 if summary['qualified'] else 2


if __name__=='__main__':raise SystemExit(main())
