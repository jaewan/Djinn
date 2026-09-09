"""R9-H arithmetic from sealed independently qualified complete campaigns."""
import argparse
import json
import math
from pathlib import Path
import statistics
from evidence import snapshot,seal,verify,digest,write_json
from headroom_observations import observed_gpu_memory


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pilot-audit',type=Path,required=True);ap.add_argument('--qualification-audit',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    for p in (a.pilot_audit,a.qualification_audit):verify(p)
    pilot,qual=[json.loads((p/'summary.json').read_text()) for p in (a.pilot_audit,a.qualification_audit)]
    if not pilot['qualified'] or not qual['qualified'] or not pilot['cells'] or qual['cells']:raise ValueError('incomplete audit')
    protocol=json.loads((Path(pilot['arms'][0]['path'])/'comparison_protocol.json').read_text())
    sources={json.dumps(arm['sources'],sort_keys=True) for audit in (pilot,qual) for arm in audit['arms']}
    if len(sources)!=1:raise ValueError('cross-campaign execution source drift')
    out=snapshot(a.out);cells=[];indexed={};resources=[];setups=[];traffic=[];measured=warmups=0
    for arm in pilot['arms']:
        path=Path(arm['path']);verify(path);raw=json.loads((path/'result.json').read_text());startup=json.loads((path/'startup.json').read_text())
        if digest(path/'manifest.json')!=arm['sha256']:raise ValueError('audited acquisition changed')
        model,config,block=arm['model'],arm['configuration'],arm['block'];rows=raw['rows'];rs=[r for r in rows if not r['warmup']]
        memory=observed_gpu_memory(rows,nn=config.startswith('nn_'),ceiling_bytes=int(protocol['gpu_ceiling_gib']*1024**3))
        if not memory['observed_ceiling_pass']:raise ValueError('observed operation memory ceiling exceeded')
        measured+=len(rs);warmups+=len(rows)-len(rs)
        setups.append({'model':model,'configuration':config,'block':block,
            'worker_start_to_first_complete_episode_s':(rows[0]['episode_completed_monotonic_ns']-startup['worker_started_monotonic_ns'])/1e9,
            'worker_ready_s_not_equivalent_setup':(startup['worker_ready_monotonic_ns']-startup['worker_started_monotonic_ns'])/1e9,
            'first_client_episode_ms':rows[0]['episode_ms'],'first_cut':rows[0]['cut']})
        resources.append({'model':model,'configuration':config,'block':block,
            'legacy_final_request_or_cumulative_peak_live_gpu_gib':memory['last_request_or_cumulative_peak_bytes']/1024**3,
            'max_observed_execution_peak_live_gpu_gib':memory['maximum_observed_bytes']/1024**3,
            'gpu_peak_coverage':memory['scope'],
            'peak_host_hwm_sum_gib':max(r['resources']['VmHWM']+r['client_resources']['VmHWM'] for r in rows)/1024**3,
            'warm_worker_rss_gib':[r['resources']['VmRSS']/1024**3 for r in rs],
            'warm_client_rss_gib':[r['client_resources']['VmRSS']/1024**3 for r in rs],
            'warm_live_gpu_gib':[r['resources']['cuda_allocated']/1024**3 for r in rs],
            'warm_reserved_gpu_gib':[r['resources']['cuda_reserved']/1024**3 for r in rs]})
        for cut in sorted({r['cut'] for r in rs}):
            cs=[r for r in rs if r['cut']==cut]
            cell={'model':model,'configuration':config,'block':block,'cut':cut,
                'values_ms':[r['episode_ms'] for r in cs],'mean_ms':statistics.mean(r['episode_ms'] for r in cs),
                'step_means_ms':{k:statistics.mean(r['client_ms'][k] for r in cs) for k in cs[0]['client_ms']}}
            indexed[model,config,block,cut]=cell;cells.append(cell)
    expected_measured=expected_warmups=0
    for model,configs in protocol['configurations'].items():
        cuts={c['cut'] for c in cells if c['model']==model}
        expected_warmups+=len(configs)*protocol['initial_blocks']*len(cuts)
        expected_measured+=len(configs)*protocol['initial_blocks']*len(cuts)*len(protocol['measured_case_ids'])
    if (measured,warmups)!=(expected_measured,expected_warmups):raise ValueError('incomplete measured matrix')
    for old in pilot['cells']:
        new=indexed[old['model'],old['configuration'],old['block'],old['cut']]
        if new['values_ms']!=old['values_ms'] or not math.isclose(new['mean_ms'],old['mean_ms'],rel_tol=1e-14):raise ValueError('arithmetic mismatch')
    contrasts=[]
    for model,cut in sorted({(c['model'],c['cut']) for c in cells}):
        for left,right,label in protocol['contrasts'][model]:
            lm=[indexed[model,left,b,cut]['mean_ms'] for b in range(protocol['initial_blocks'])]
            rm=[indexed[model,right,b,cut]['mean_ms'] for b in range(protocol['initial_blocks'])]
            ratios=[x/y for x,y in zip(lm,rm)]
            contrasts.append({'model':model,'cut':cut,'left':left,'right':right,'meaning':label,
                'left_block_ms':lm,'right_block_ms':rm,'left_mean_ms':statistics.mean(lm),'right_mean_ms':statistics.mean(rm),
                'block_ratios':ratios,'geomean':math.prod(ratios)**(1/len(ratios)),'range':[min(ratios),max(ratios)]})
    for arm in qual['arms']:
        path=Path(arm['path']);verify(path);raw=json.loads((path/'result.json').read_text())
        if digest(path/'manifest.json')!=arm['sha256']:raise ValueError('qualified acquisition changed')
        for cut in sorted({r['cut'] for r in raw['rows']}):
            rs=[r for r in raw['rows'] if r['cut']==cut]
            counts={name:sorted({sum(c['bytes'] for c in r['execution'][name]['offload_observation']['copies'])
                if arm['configuration'].startswith('nn_') else r['execution'][name]['weight_bytes'] for r in rs}) for name in rs[0]['execution']}
            if any(len(v)!=1 for v in counts.values()):raise ValueError('variable qualification traffic')
            traffic.append({'model':arm['model'],'configuration':arm['configuration'],'cut':cut,'bytes_per_operation':counts,
                'gib_per_episode':sum(v[0] for v in counts.values())/1024**3,
                'scope':'Qualified copy calls/counters, not PCIe hardware counters or a timed observer.'})
    result={'inputs':{k:{'path':str(p),'manifest_sha256':digest(p/'manifest.json')} for k,p in
        [('pilot_audit',a.pilot_audit),('qualification_audit',a.qualification_audit)]},
        'cells':cells,'contrasts':contrasts,'resources':resources,'setups':setups,'qualification_traffic':traffic,
        'measured_episodes':measured,'warmup_episodes':warmups,'qualification_episodes':sum(len(x['rows']) for x in qual['arms']),
        'scope':'Three descriptive fresh-process blocks, fixed six-output episode. Static startup policy, common ceilings not equal allocation; no online migration, SOTA optimality, useful pressure, task quality or novelty claim.'}
    write_json(out/'summary.json',result);seal(out);print(json.dumps({'measured':measured,'contrasts':contrasts}))


if __name__=='__main__':main()
