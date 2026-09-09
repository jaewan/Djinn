"""Independent raw arithmetic for qualified local cost/numerical operating points."""
import argparse
import json
import math
from pathlib import Path
import statistics
from evidence import snapshot, seal, verify, digest, write_json


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--audit',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True); a=ap.parse_args(); verify(a.audit)
    audit=json.loads((a.audit/'summary.json').read_text())
    if not audit['qualified'] or not audit['cells']: raise ValueError('qualified pilot required')
    out=snapshot(a.out); cells=[]; indexed={}; resources=[]
    for arm in audit['arms']:
        p=Path(arm['path']); verify(p); raw=json.loads((p/'result.json').read_text())
        for cut in sorted({r['cut'] for r in raw['rows']}):
            rs=[r for r in raw['rows'] if r['cut']==cut and not r['warmup']]
            c={'model':raw['model'],'algorithm':raw['algorithm'],'block':raw['block'],'cut':cut,
               'values_ms':[r['elapsed_ms'] for r in rs], 'mean_ms':statistics.mean(r['elapsed_ms'] for r in rs),
               'weight_bytes':sorted({r['observation']['weight_bytes'] for r in rs})}
            indexed[c['model'],c['algorithm'],c['block'],cut]=c; cells.append(c)
        resources.append({'model':raw['model'],'algorithm':raw['algorithm'],'block':raw['block'],
            'peak_gpu_gib':max(r['resources']['cuda_peak_allocated'] for r in raw['rows'])/1024**3,
            'host_hwm_gib':max(r['resources']['VmHWM'] for r in raw['rows'])/1024**3,
            'postcall_rss_gib':[r['resources']['VmRSS']/1024**3 for r in raw['rows']]})
    for c in audit['cells']:
        v=indexed[c['model'],c['algorithm'],c['block'],c['cut']]
        if not math.isclose(v['mean_ms'],c['mean_ms'],rel_tol=1e-14) or v['weight_bytes']!=c['weight_bytes']:
            raise ValueError('independent arithmetic differs')
    comparisons=[]
    for model,cut in sorted({(c['model'],c['cut']) for c in cells}):
        serial=[indexed[model,'serial',b,cut]['mean_ms'] for b in range(3)]
        batch=[indexed[model,'batch_two',b,cut]['mean_ms'] for b in range(3)]
        ratios=[y/x for x,y in zip(serial,batch)]
        comparisons.append({'model':model,'cut':cut,'serial_block_ms':serial,'batch_two_block_ms':batch,
            'serial_mean_ms':statistics.mean(serial),'batch_two_mean_ms':statistics.mean(batch),
            'block_cost_ratios':ratios,'geomean_cost_ratio':math.prod(ratios)**(1/3),
            'serial_weight_gib':[v/1024**3 for v in indexed[model,'serial',0,cut]['weight_bytes']],
            'batch_two_weight_gib':[v/1024**3 for v in indexed[model,'batch_two',0,cut]['weight_bytes']]})
    write_json(out/'summary.json',{'audit':str(a.audit),'audit_manifest_sha256':digest(a.audit/'manifest.json'),
        'cells':cells,'comparisons':comparisons,'resources':resources,
        'measured_episodes':sum(len(c['values_ms']) for c in cells),
        'scope':'Distinct FP16 algorithm/numerical operating points. Not an equal-quality speedup, a public service result, or a Djinn-versus-optimized-NNsight comparison.'})
    seal(out); print(json.dumps({'comparisons':comparisons,'measured_episodes':sum(len(c['values_ms']) for c in cells)}))


if __name__=='__main__': main()
