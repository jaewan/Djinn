"""Direct raw-row factorial arithmetic, descriptive three-process blocks only."""
import argparse
import json
import math
from pathlib import Path
import statistics
from evidence import snapshot, seal, verify, digest, write_json


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--audit',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); verify(a.audit); audit=json.loads((a.audit/'summary.json').read_text())
    if not audit['qualified'] or not audit['cells']: raise ValueError('qualified pilot required')
    out=snapshot(a.out); cells=[]; indexed={}
    for arm in audit['arms']:
        path=Path(arm['path']); verify(path); raw=json.loads((path/'result.json').read_text())
        e=arm['environment']; rs=[r for r in raw['rows'] if not r['warmup']]
        c={k:e[k] for k in ('model','frontend','policy','block')}
        c.update(mean_ms=statistics.mean(r['elapsed_ms'] for r in rs), values_ms=[r['elapsed_ms'] for r in rs],
            gpu_peak_gib=max(r['resources']['cuda_peak_allocated'] for r in rs)/1024**3,
            host_hwm_gib=max(r['resources']['VmHWM'] for r in rs)/1024**3,
            postcall_rss_gib=[r['resources']['VmRSS']/1024**3 for r in rs])
        indexed[e['model'],e['frontend'],e['policy'],e['block']]=c; cells.append(c)
    for c in audit['cells']:
        computed=indexed[c['model'],c['frontend'],c['policy'],c['block']]['mean_ms']
        if not math.isclose(c['mean_ms'],computed,rel_tol=1e-14): raise ValueError('cell arithmetic mismatch')
    configs=[]; contrasts=[]
    for model in ('gpt2','opt'):
        for frontend in ('native','nnsight'):
            for policy in ('default','no_clear','pinned','pinned_no_clear'):
                cs=[indexed[model,frontend,policy,b] for b in range(3)]
                configs.append({'model':model,'frontend':frontend,'policy':policy,
                    'block_means_ms':[c['mean_ms'] for c in cs], 'mean_ms':statistics.mean(c['mean_ms'] for c in cs),
                    'gpu_peak_gib':max(c['gpu_peak_gib'] for c in cs),'host_hwm_gib':max(c['host_hwm_gib'] for c in cs),
                    'postcall_rss_gib_range':[min(v for c in cs for v in c['postcall_rss_gib']),max(v for c in cs for v in c['postcall_rss_gib'])]})
        pairs=[(f+'/'+l,f+'/'+r) for f in ('native','nnsight') for l,r in
               [('no_clear','default'),('pinned','default'),('pinned_no_clear','pinned'),('pinned_no_clear','no_clear'),('pinned_no_clear','default')]]
        pairs += [('nnsight/'+p,'native/'+p) for p in ('default','no_clear','pinned','pinned_no_clear')]
        for left,right in pairs:
            lf,lp=left.split('/'); rf,rp=right.split('/')
            ratios=[indexed[model,lf,lp,b]['mean_ms']/indexed[model,rf,rp,b]['mean_ms'] for b in range(3)]
            contrasts.append({'model':model,'left':left,'right':right,'block_ratios':ratios,'geomean':math.prod(ratios)**(1/3)})
    write_json(out/'summary.json',{'audit':str(a.audit),'audit_manifest_sha256':digest(a.audit/'manifest.json'),
        'configurations':configs,'contrasts':contrasts,'raw_cells':cells,'measured_forwards':sum(len(c['values_ms']) for c in cells),
        'scope':'Independent raw arithmetic. Factorial contrasts are conditional effects, not additive latency components. Local ordinary forwards, not an improved continuation/wire campaign or evidence of novelty.'})
    seal(out); print(json.dumps({'configurations':configs,'contrasts':contrasts}))


if __name__=='__main__': main()
