"""Fail-closed matched-work reducer for the resident burst wire probe."""
import argparse
import hashlib
import math
import json
from pathlib import Path
import numpy as np
from .workload import percentile


def index(report):
    if not report.get('teardown',{}).get('reaped_clean'):
        raise ValueError('worker teardown not confirmed')
    if report.get('error'):
        raise ValueError('incomplete experiment: '+str(report['error']))
    args=report['arguments']
    expected={(n,t,i) for n in map(int,args['sizes'].split(',')) for t in range(args['turns']) for i in range(n)}
    rows={}
    for cell in report['cells']:
        n=cell['sessions']
        for turn in cell['turns']:
            if len(turn['responses'])!=n:raise ValueError('incomplete response set')
            for i,r in enumerate(turn['responses']):
                key=(n,turn['turn'],i)
                if key in rows or r['status']!='success':raise ValueError('duplicate or failed request')
                if not math.isfinite(r['seconds']) or r['seconds'] < 0:raise ValueError('bad latency')
                ids=r['metrics']['generation']['generated_ids']
                if len(ids)!=args['steps'] or any(type(t) is not int for t in ids):raise ValueError('bad generated IDs')
                rows[key]=r
    if set(rows)!=expected:raise ValueError('missing or extra requests')
    return rows


def compare(reference,candidate):
    fields=['sizes','turns','steps','projection','suffix_tokens']
    if (reference['fixture_sha256']!=candidate['fixture_sha256']
        or any(reference['arguments'][k]!=candidate['arguments'][k] for k in fields)
        or reference['slo_seconds']!=candidate['slo_seconds']):raise ValueError('workload mismatch')
    allowed={'DJINN_CUDA_DECODE_COHORT','DJINN_QWEN2_NATIVE_GQA'}
    env=lambda r:{k:v for k,v in r['environment'].items() if k not in allowed}
    if env(reference)!=env(candidate):raise ValueError('undeclared environment difference')
    old,new=index(reference),index(candidate)
    mismatches=[]
    logits=[]
    for key,a in old.items():
        b=new[key]
        if a['metrics']['generation']['generated_ids']!=b['metrics']['generation']['generated_ids']:
            mismatches.append(key)
        x=np.load(a['logits_path'],allow_pickle=False)
        y=np.load(b['logits_path'],allow_pickle=False)
        for row,array in ((a,x),(b,y)):
            if hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()!=row['logits_sha256']:
                raise ValueError('logit artifact digest mismatch')
        if x.shape!=y.shape:raise ValueError('logit shape mismatch')
        if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('non-finite logits')
        delta=x.astype(np.float64)-y
        logits.append(dict(key=key,close=bool(np.allclose(x,y,rtol=.005,atol=.02)),
                           max_abs=float(np.abs(delta).max()),rms=float(np.sqrt(np.mean(delta**2)))))
    cells=[]
    for n in sorted({k[0] for k in new}):
        selected={k:r for k,r in new.items() if k[0]==n}
        all_p99=percentile([r['seconds'] for r in selected.values()],99)
        cells.append(dict(N=n,completed=len(selected),p99_seconds=all_p99,meets_slo=all_p99<=5,
            initial_p99_seconds=percentile([r['seconds'] for k,r in selected.items() if k[1]==0],99),
            resumed_p99_seconds=percentile([r['seconds'] for k,r in selected.items() if k[1]>0],99),
            batch_sizes=sorted({r['metrics'].get('plan_summary',{}).get('cohort_members',1) for r in selected.values()})))
    return dict(exact_tokens=not mismatches,token_mismatches=mismatches,
                logits_close=all(r['close'] for r in logits),logit_comparisons=logits,
                numerical_gate=not mismatches and all(r['close'] for r in logits),cells=cells)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',required=True)
    parser.add_argument('--candidates',nargs='+',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args();ref=json.loads(Path(args.reference).read_text())
    results={}
    for name in args.candidates:
        try:results[name]=compare(ref,json.loads(Path(name).read_text()))
        except Exception as exc:results[name]={'refused':repr(exc)}
    Path(args.output).write_text(json.dumps(results,indent=2))


if __name__=='__main__':main()
