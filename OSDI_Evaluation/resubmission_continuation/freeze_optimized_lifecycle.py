"""Prospective R9-G commands, qualified CPU/source gates before GPU acquisition."""
import argparse
import json
from pathlib import Path
import shlex
from evidence import REPO,snapshot,verify,digest,write_json

ROOT=REPO/'artifacts/resubmission'
HERE=Path(__file__).resolve().parent
INPUTS={'gpt2':('20260907_r9_scope_v1','20260907_r9_gpt2_reference_v1'),
        'opt':('20260907_r9_4_scope_v1','20260907_r9_4_reference_v2')}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',choices=['qualify','pilot'],required=True)
    ap.add_argument('--gates',type=Path,nargs='+',required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--tag',default='v1');a=ap.parse_args()
    if not a.tag.isalnum():raise ValueError('simple tag required')
    gates=[]
    for gate in a.gates:
        verify(gate)
        value=json.loads((gate/('command.json' if a.stage=='qualify' else 'summary.json')).read_text())
        if a.stage=='qualify':
            if value['returncode']!=0:raise ValueError('CPU gate failed')
        else:
            if not value['qualified'] or len(value['arms'])!=6 or any(x['mode']!='qualify' for x in value['arms']):
                raise ValueError('complete independent wire qualification required')
            for arm in value['arms']:
                for source,h in (arm['sources']|arm['external_sources']).items():
                    if digest(source)!=h:raise ValueError('qualified source drift: '+source)
        gates.append({'path':str(gate),'manifest_sha256':digest(gate/'manifest.json')})
    if a.stage=='qualify':
        commands=[json.loads((g/'command.json').read_text())['command'] for g in a.gates]
        if not any(any(v.endswith('test_improved_nnsight.py') for v in c) for c in commands) or not any(any(v.endswith('test_optimized_lifecycle.py') for v in c) for c in commands):
            raise ValueError('both real-NNsight and main-environment CPU gates required')
    protocol_path=HERE/'optimized_lifecycle_protocol.json';p=json.loads(protocol_path.read_text())
    out=snapshot(a.out);jobs=[]
    for block in (range(p['initial_blocks']) if a.stage=='pilot' else (0,)):
        for model,(scope,reference) in INPUTS.items():
            order=p['arm_orders'][model][block] if a.stage=='pilot' else list(p['configurations'][model])
            if set(order)!=set(p['configurations'][model]) or len(order)!=3:raise ValueError('incomplete order')
            for config in order:
                name=f'20260907_r9g_{a.stage}_{model}_{config}_b{block}_{a.tag}'
                capture=ROOT/name;spec=p['configurations'][model][config]
                cmd=['../.venv-a40-py311/bin/python','OSDI_Evaluation/resubmission_pilot/run_guarded.py','--exclusive-host',
                    '--timeout','3000','--log',str(ROOT/f'20260907_r9g_gpu_logs_{a.tag}'/(name+'.log')),'--',
                    '../.venv-a40-py311/bin/python',str(HERE/'comparison_run.py'),'run','--protocol',str(protocol_path),
                    '--arm',spec['arm'],'--configuration',config,'--mode',a.stage,'--block',str(block),
                    '--scope',str(ROOT/scope),'--reference',str(ROOT/reference),'--out',str(capture)]
                jobs.append({'name':name,'capture':str(capture),'model':model,'configuration':config,'block':block,
                    'cmd':'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '+shlex.join(cmd)})
    write_json(out/'gate.json',gates);write_json(out/'planned_commands.json',jobs)
    print(json.dumps({'stage':a.stage,'jobs':len(jobs),'out':str(out)}))


if __name__=='__main__':main()
