"""Prospective dependent R9-F2 command lists; no automatic gate weakening."""
import argparse
import json
from pathlib import Path
import shlex
from evidence import REPO, snapshot, verify, digest, write_json

ROOT = REPO / 'artifacts/resubmission'
INPUTS = {
    'gpt2': ('20260907_r9_scope_v1', '20260907_r9_gpt2_reference_v1', '20260907_r9d_batch_gpt2_v2'),
    'opt': ('20260907_r9_4_scope_v1', '20260907_r9_4_reference_v2', '20260907_r9d_batch_opt_v1')}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['precision','analysis-qual','analysis-pilot'],required=True)
    ap.add_argument('--gate',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); verify(a.gate)
    gate=json.loads((a.gate/('command.json' if a.stage=='precision' else 'summary.json')).read_text())
    if a.stage=='precision':
        if gate['returncode'] or not any(x.endswith('test_precision_suffix.py') for x in gate['command']):
            raise ValueError('precision CPU oracle qualification required')
    elif not gate['qualified']: raise ValueError('preceding independent gate incomplete')
    if a.stage=='analysis-pilot':
        if len(gate['arms'])!=4: raise ValueError('all four analysis qualifications required')
        for arm in gate['arms']:
            for source, value in arm['sources'].items():
                if digest(source)!=value: raise ValueError('qualified execution source changed')
    out=snapshot(a.out); jobs=[]
    for b in (range(3) if a.stage=='analysis-pilot' else (0,)):
        for model,(scope,reference,batch) in INPUTS.items():
            algorithms=(None,) if a.stage=='precision' else (('batch_two','serial') if b==1 else ('serial','batch_two'))
            for algorithm in algorithms:
                if a.stage=='precision':
                    name=f'20260907_r9f2_precision_{model}_v1'; script='precision_run.py'
                    extra=['--batch',str(ROOT/batch)]
                else:
                    mode='qualify' if a.stage=='analysis-qual' else 'pilot'
                    name=f'20260907_r9f2_analysis_{mode}_{model}_{algorithm}_b{b}_v1'; script='analysis_run.py'
                    extra=['--precision',str(ROOT/f'20260907_r9f2_precision_{model}_v1'),
                           '--algorithm',algorithm,'--mode',mode,'--block',str(b)]
                capture=ROOT/name
                command=['../.venv-a40-py311/bin/python','OSDI_Evaluation/resubmission_pilot/run_guarded.py',
                    '--exclusive-host','--timeout','2400','--log',str(ROOT/'20260907_r9f2_gpu_logs_v1'/(name+'.log')),
                    '--','../.venv-a40-py311/bin/python','OSDI_Evaluation/resubmission_continuation/'+script,
                    '--scope',str(ROOT/scope),'--reference',str(ROOT/reference),'--out',str(capture)]+extra
                jobs.append({'name':name,'model':model,'algorithm':algorithm,'block':b,'capture':str(capture),
                    'cmd':'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '+shlex.join(command)})
    write_json(out/'gate.json',{'path':str(a.gate),'manifest_sha256':digest(a.gate/'manifest.json')})
    write_json(out/'planned_commands.json',jobs)
    print(json.dumps({'stage':a.stage,'jobs':len(jobs),'out':str(out)}))


if __name__=='__main__': main()
