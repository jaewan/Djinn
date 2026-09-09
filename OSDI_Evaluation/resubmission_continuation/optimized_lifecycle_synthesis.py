"""Recompute R9-G timing/resource/traffic arithmetic from independently audited raw data."""
import argparse
import json
import math
from pathlib import Path
import statistics
from evidence import snapshot,seal,verify,digest,write_json


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pilot-audit',type=Path,required=True);ap.add_argument('--qualification-audit',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    for p in (a.pilot_audit,a.qualification_audit):verify(p)
    pilot,qual=[json.loads((p/'summary.json').read_text()) for p in (a.pilot_audit,a.qualification_audit)]
    if not pilot['qualified'] or not qual['qualified'] or not pilot['cells'] or qual['cells']:raise ValueError('wrong/incomplete audit gates')
    out=snapshot(a.out);cells=[];indexed={};resources=[];setups=[];traffic=[]
    for arm in pilot['arms']:
        path=Path(arm['path']);verify(path);raw=json.loads((path/'result.json').read_text())
        startup=json.loads((path/'startup.json').read_text())
        model,config,block=arm['model'],arm['configuration'],arm['block']
        setups.append({'model':model,'configuration':config,'block':block,
            'worker_start_to_first_complete_episode_s':(raw['rows'][0]['episode_completed_monotonic_ns']-startup['worker_started_monotonic_ns'])/1e9,
            'worker_ready_s_not_equivalent_setup':(startup['worker_ready_monotonic_ns']-startup['worker_started_monotonic_ns'])/1e9,
            'first_client_episode_ms':raw['rows'][0]['episode_ms'],
            'first_cut':raw['rows'][0]['cut']})
        rs=[r for r in raw['rows'] if not r['warmup']]
        resources.append({'model':model,'configuration':config,'block':block,
            'peak_live_gpu_gib':max(r['resources']['cuda_peak_allocated'] for r in raw['rows'])/1024**3,
            'peak_host_hwm_sum_gib':max(r['resources']['VmHWM']+r['client_resources']['VmHWM'] for r in raw['rows'])/1024**3,
            'warm_worker_rss_gib':[r['resources']['VmRSS']/1024**3 for r in rs],
            'warm_client_rss_gib':[r['client_resources']['VmRSS']/1024**3 for r in rs],
            'warm_live_gpu_gib':[r['resources']['cuda_allocated']/1024**3 for r in rs],
            'warm_reserved_gpu_gib':[r['resources']['cuda_reserved']/1024**3 for r in rs]})
        for cut in sorted({r['cut'] for r in rs}):
            cs=[r for r in rs if r['cut']==cut]
            cell={'model':model,'configuration':config,'block':block,'cut':cut,
                'values_ms':[r['episode_ms'] for r in cs],'mean_ms':sum(r['episode_ms'] for r in cs)/len(cs),
                'step_means_ms':{k:statistics.mean(r['client_ms'][k] for r in cs) for k in cs[0]['client_ms']}}
            indexed[model,config,block,cut]=cell;cells.append(cell)
    if sum(len(c['values_ms']) for c in cells)!=270:raise ValueError('incomplete measured matrix')
    for old in pilot['cells']:
        new=indexed[old['model'],old['configuration'],old['block'],old['cut']]
        if not math.isclose(new['mean_ms'],old['mean_ms'],rel_tol=1e-14):raise ValueError('arithmetic mismatch')
    contrasts=[]
    for model,cut in sorted({(c['model'],c['cut']) for c in cells}):
        djinn='djinn_sized' if model=='gpt2' else 'djinn_matched'
        for left,right in ((djinn,'nn_improved_stepwise'),(djinn,'nn_improved_bundled'),('nn_improved_stepwise','nn_improved_bundled')):
            lm=[indexed[model,left,b,cut]['mean_ms'] for b in range(3)]
            rm=[indexed[model,right,b,cut]['mean_ms'] for b in range(3)]
            ratios=[x/y for x,y in zip(lm,rm)]
            contrasts.append({'model':model,'cut':cut,'left':left,'right':right,'left_block_ms':lm,'right_block_ms':rm,
                'left_mean_ms':statistics.mean(lm),'right_mean_ms':statistics.mean(rm),
                'block_ratios':ratios,'geomean':math.prod(ratios)**(1/3),'range':[min(ratios),max(ratios)]})
    for arm in qual['arms']:
        path=Path(arm['path']);verify(path);raw=json.loads((path/'result.json').read_text())
        for cut in sorted({r['cut'] for r in raw['rows']}):
            rs=[r for r in raw['rows'] if r['cut']==cut]
            counts={name:sorted({sum(c['bytes'] for c in r['execution'][name]['offload_observation']['copies'])
                if arm['configuration'].startswith('nn_') else r['execution'][name]['weight_bytes'] for r in rs}) for name in rs[0]['execution']}
            if any(len(v)!=1 for v in counts.values()):raise ValueError('variable qualification traffic')
            traffic.append({'model':arm['model'],'configuration':arm['configuration'],'cut':cut,'bytes_per_operation':counts,
                'gib_per_episode':sum(v[0] for v in counts.values())/1024**3,
                'scope':'Observed qualification tensor-copy calls/counters, not PCIe hardware counters or a timed observer.'})
    result={'inputs':{k:{'path':str(p),'manifest_sha256':digest(p/'manifest.json')} for k,p in
        [('pilot_audit',a.pilot_audit),('qualification_audit',a.qualification_audit)]},
        'cells':cells,'contrasts':contrasts,'resources':resources,'setups':setups,'qualification_traffic':traffic,
        'measured_episodes':270,'warmup_episodes':54,
        'scope':'Three descriptive fresh-process blocks; no inferential confidence, SOTA/optimal-placement, useful pressure, or minimum-cost analysis claim. HWM sum is not unique simultaneous RAM; readiness boundaries differ.'}
    write_json(out/'summary.json',result);seal(out)
    print(json.dumps({'measured':270,'contrasts':contrasts}))


if __name__=='__main__':main()
