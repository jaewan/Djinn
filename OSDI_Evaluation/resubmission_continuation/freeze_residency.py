"""Freeze prospective R9-H commands, requiring CPU and independent wire gates."""
import argparse
import json
from pathlib import Path
import shlex
from evidence import REPO,snapshot,verify,digest,write_json
from freeze_optimized_lifecycle import INPUTS

ROOT=REPO/'artifacts/resubmission'
HERE=Path(__file__).resolve().parent


def check_current_sources(arm):
    for source,h in (arm['sources']|arm['external_sources']).items():
        if digest(source)!=h:raise ValueError('qualified source drift: '+source)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',choices=['qualify','pilot'],required=True)
    ap.add_argument('--gates',type=Path,nargs='+',required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--protocol',type=Path,default=HERE/'residency_protocol.json')
    ap.add_argument('--tag',default='v1');a=ap.parse_args()
    if not a.tag.isalnum():raise ValueError('simple tag required')
    protocol_path=a.protocol.resolve();p=json.loads(protocol_path.read_text())
    if p['packet'] not in ('R9-H','R9-I'):raise ValueError('unapproved packet')
    prefix='20260908_'+p['packet'].lower().replace('-','')
    gates=[];commands=[]
    for gate in a.gates:
        verify(gate)
        value=json.loads((gate/('command.json' if a.stage=='qualify' else 'summary.json')).read_text())
        if a.stage=='qualify':
            if value['returncode']!=0:raise ValueError('CPU gate failed')
            commands.extend(value['command'])
        else:
            if not value['qualified'] or len(value['arms'])!=sum(len(v) for v in p['configurations'].values()) or any(x['mode']!='qualify' for x in value['arms']):
                raise ValueError('complete independent wire qualification required')
            from comparison_reduce import campaign_checks
            if not all(campaign_checks([(arm,{}) for arm in value['arms']],p).values()):
                raise ValueError('qualification protocol/matrix differs')
            for arm in value['arms']:
                check_current_sources(arm)
        gates.append({'path':str(gate),'manifest_sha256':digest(gate/'manifest.json')})
    if a.stage=='qualify':
        for required in ('test_residency_policy.py','test_residency_audit.py','test_*nnsight.py'):
            if not any(v.endswith(required) for v in commands):raise ValueError('missing CPU gate '+required)
        if p['packet']=='R9-I':
            for required in ('test_headroom.py', 'test_gpu_guard_cancellation.py'):
                if not any(v.endswith(required) for v in commands):raise ValueError('missing R9-I CPU gate '+required)
    out=snapshot(a.out);jobs=[]
    for block in (range(p['initial_blocks']) if a.stage=='pilot' else (0,)):
        for model in p['configurations']:
            scope,reference=INPUTS[model]
            order=p['arm_orders'][model][block] if a.stage=='pilot' else list(p['configurations'][model])
            if set(order)!=set(p['configurations'][model]) or len(order)!=len(set(order)):raise ValueError('incomplete order')
            for config in order:
                name=f'{prefix}_{a.stage}_{model}_{config}_b{block}_{a.tag}';capture=ROOT/name;spec=p['configurations'][model][config]
                cmd=['../.venv-a40-py311/bin/python','OSDI_Evaluation/resubmission_pilot/run_guarded.py','--exclusive-host',
                    '--timeout','3000','--log',str(ROOT/f'{prefix}_gpu_logs_{a.tag}'/(name+'.log')),'--',
                    '../.venv-a40-py311/bin/python',str(HERE/'comparison_run.py'),'run','--protocol',str(protocol_path),
                    '--arm',spec['arm'],'--configuration',config,'--mode',a.stage,'--block',str(block),
                    '--scope',str(ROOT/scope),'--reference',str(ROOT/reference),'--out',str(capture)]
                jobs.append({'name':name,'capture':str(capture),'model':model,'configuration':config,'block':block,
                    'cmd':'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '+shlex.join(cmd)})
    write_json(out/'gate.json',gates);write_json(out/'planned_commands.json',jobs)
    print(json.dumps({'stage':a.stage,'jobs':len(jobs),'out':str(out)}))


if __name__=='__main__':main()
