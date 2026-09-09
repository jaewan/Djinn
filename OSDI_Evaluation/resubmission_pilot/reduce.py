"""Fail-closed R7 reduction. Raw output vectors, not producer PASS flags, rule.

This reducer checks the captured fixture and named observation obligations. It
does not certify arbitrary concurrency, every source claim, or a paper's value.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from native_quality import DATA, calculate


def require(ok, message):
    if not ok:raise ValueError(message)


def quality_summary(result, data):
    require(result.get('completed') is True,'incomplete quality run')
    selected=data[:12]
    expected=[(d,i,q,g) for d in selected for i,(q,g) in enumerate(zip(
        d['annotation']['dialogue_break'],d['annotation']['exe_ans_list']))]
    rows=result['rows'];require(len(rows)==len(expected),'missing or extra quality turns')
    require(result['selected_ids']==[d['id'] for d in selected],'wrong selected conversations')
    scores=[];schema_pass=0;details=[]
    for r,(d,i,q,g) in zip(rows,expected):
        require((r['id'],r['turn'],r['question'],r['gold'])==(d['id'],i,q,g),'quality source/ordering mismatch')
        try:value=calculate(r.get('text',''));valid=True
        except Exception:value=None;valid=False
        passed=valid and abs(value-float(g))<=.0001
        require(r['correct'] is passed,'producer correctness flag disagrees with recomputation')
        if valid:require(r.get('value')==value,'producer calculator value disagrees')
        scores.append(passed);schema_pass+=int(valid)
        details.append(dict(id=d['id'],turn=i,valid_expression=valid,correct=passed,value=value,gold=g))
    full=sum(all(x['correct'] for x in details if x['id']==d['id']) for d in selected)
    require(result['correct_turns']==sum(scores),'producer score total disagrees')
    require(result['all_correct_conversations']==full,'producer conversation total disagrees')
    return dict(turns=len(rows),correct_turns=sum(scores),valid_expressions=schema_pass,
                conversations=len(selected),all_correct_conversations=full,details=details,
                interpretation='fixed-prompt calibration, not selected C2 or useful-goodput evidence')


def c3_structure(result, expected_ids, require_intervals=False):
    require(result.get('completed') is True,'incomplete wire run')
    require(result.get('client_cuda_devices')==0,'GPU-free client not observed')
    require([r['id'] for r in result['rows']]==expected_ids,'missing, extra or reordered C3 cases')
    for r in result['rows']:
        require(r['close'].get('status')=='success','close refused')
        captured,parked,closed=(r[k] for k in ['worker_captured','worker_parked','worker_closed'])
        require(captured.get('entries')==3 and captured.get('physical_device_bytes')==4608,'capture backing missing')
        require(parked.get('entries')==3 and parked.get('parked_bytes')==4608,'parked accounting missing')
        require(parked.get('physical_host_bytes')==4608 and parked.get('physical_device_bytes')==0,'physical park missing')
        require(closed.get('entries')==0 and closed.get('physical_host_bytes')==0 and closed.get('physical_device_bytes')==0,'state survived close')
        error=r.get('stale_patch_error','')
        require(r.get('stale_patch_refused') is True and
                (('session r7-' in error and 'lease expired' in error) or 'missing or foreign state' in error),
                'stale patch did not produce the expected state refusal')
        required_costs={'analysis'} if result['arm']=='actor_bundled' else {'capture','park','colleague','patch_3','patch_6','patch_9','close'}
        require(set(r['cost_ms'])==required_costs,'incomplete endpoint accounting')
        require(all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in r['cost_ms'].values()),'invalid timing')
        if require_intervals:
            require(set(r.get('cost_intervals_ns',{}))==required_costs,'missing measured intervals')
            previous=r['row_start_monotonic_ns']
            for k in r['cost_ms']:
                start,end=r['cost_intervals_ns'][k]
                require(type(start) is int and type(end) is int and start>=previous and end>start,'invalid interval ordering')
                require(abs((end-start)/1e6-r['cost_ms'][k])<1e-9,'interval/time disagreement')
                previous=end


def hash_load(path, digest, torch):
    require(hashlib.sha256(path.read_bytes()).hexdigest()==digest,f'file identity mismatch: {path}')
    return torch.load(path,map_location='cpu',weights_only=True)


def compare_vectors(actual, expected, torch):
    names={'capture','colleague','post_close','patch_3','patch_6','patch_9'}
    require(set(actual)==names,'missing or extra output vectors')
    target={'capture':expected[3]['clean'],'colleague':expected[3]['corrupt'],'post_close':expected[3]['corrupt']}
    target.update({f'patch_{l}':expected[l]['patched'] for l in [3,6,9]})
    for k in names:
        require(actual[k].shape==target[k].shape and actual[k].dtype==target[k].dtype
                and torch.equal(actual[k],target[k]),f'output mismatch: {k}')
    for l in [3,6,9]:require(not torch.equal(expected[l]['patched'],expected[l]['corrupt']),f'degenerate patch oracle: {l}')


def incumbent_structure(result, native):
    require(result.get('completed') is True and result.get('connector')=='mp','MP qualification incomplete')
    phases=['cold_store','gpu_hit','external_restore','fresh_engine_external_restore']
    require([r['phase'] for r in result['rows']]==phases,'missing incumbent cache mode')
    require(result.get('gpu_prefix_reset') is True,'GPU prefix cache was not reset')
    require(result['prompt_ids']==native['rows'][0]['prompt_ids'],'different incumbent input')
    expected=native['rows'][0]['generated_ids']
    require(bool(expected),'empty native output')
    for row in result['rows']:
        require(row['generated_ids']==expected,'incumbent output mismatch')
        if row['phase'].endswith('external_restore'):
            def counter(key):
                return sum(m['value'] for m in row[key] if m['name']=='vllm:external_prefix_cache_hits')
            require(row['num_cached_tokens']>0 and counter('metrics_after')-counter('metrics_before')>0,'external hit not observed')
    return dict(qualified=True,modes=phases,external_cached_tokens=[r['num_cached_tokens'] for r in result['rows'][2:]],
                scope='one pinned prompt, native-matching output, including fresh engine; no HTTP or load claim')


def wire_summary(path, refpath):
    import torch
    result=json.loads((path/'result.json').read_text());ref=json.loads((refpath/'result.json').read_text())
    require(hashlib.sha256((refpath/'result.json').read_bytes()).hexdigest()==result['reference_sha256'],'reference changed')
    require(ref.get('completed') is True and len(ref['rows'])==16,'reference incomplete')
    status=json.loads(path.with_suffix('.status.json').read_text())
    c3_structure(result,[r['id'] for r in ref['rows']],require_intervals=status.get('exclusive_host',False))
    require(status['returncode']==0 and status['failure'] is None and status['final_gpu_census']==[],'unclean/failed GPU run')
    for line in path.with_suffix('.census.jsonl').read_text().splitlines():
        require(not json.loads(line)['foreign'],'contaminated run')
    for row,r in zip(result['rows'],ref['rows']):
        actual=hash_load(path/row['actual_file'],row['actual_sha256'],torch)
        expected={l:hash_load(refpath/r['vectors'][str(l)]['file'],r['vectors'][str(l)]['sha256'],torch) for l in [3,6,9]}
        compare_vectors(actual,expected,torch)
    costs=[sum(r['cost_ms'].values()) for r in result['rows']]
    return dict(arm=result['arm'],qualified_cases=len(costs),median_endpoint_sum_ms=statistics.median(costs),
                min_endpoint_sum_ms=min(costs),max_endpoint_sum_ms=max(costs),
                median_cost_by_operation_ms={k:statistics.median(r['cost_ms'][k] for r in result['rows']) for k in result['rows'][0]['cost_ms']},
                retained_bytes=4608,worker_initial=result['worker_initial'],
                exclusive_host=status.get('exclusive_host',False),
                interpretation='one serial fixture per run; task reuse and descriptive cost, not sustained service or novelty')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('kind',choices=['c2','c3']);ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--reference',type=Path);a=ap.parse_args()
    if a.kind=='c2':
        r=json.loads((a.run/'result.json').read_text())
        require(hashlib.sha256(DATA.read_bytes()).hexdigest()==r['dataset_sha256'],'dataset changed')
        out=quality_summary(r,json.loads(DATA.read_text()))
    else:out=wire_summary(a.run,a.reference)
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
