"""Freeze the original A40 readiness/full200 jobs. This command never uses CUDA."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
from OSDI_Evaluation.resubmission_continuation.evidence import write_json, seal
from . import protocol as p
from . import service

MODULE='OSDI_Evaluation.resubmission_replay.campaign_readiness.selected_switching'
GUARD='OSDI_Evaluation.resubmission_replay.campaign_readiness.guard'


def commands(experiment,stage_root,python):
    rows=[]
    for entry in experiment['entries']:
        command=[python,'-B','-m',service.MODULE,entry['role'],'--scope',entry['scope_path'],
                 '--out',entry['out'],'--i-have-gpu-approval']
        rows.append(dict(name=entry['name'],argv=[python,'-B','-m',GUARD,'--lane','selected_switching',
            '--scope',entry['scope_path'],'--log',str(Path(entry['guard']).with_suffix('').with_suffix('.log')),
            '--',*command],environment=dict(PYTHONPATH=str(p.REPO),CUDA_VISIBLE_DEVICES='0',
                PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')))
    rows.append(dict(name='reduce',argv=[python,'-B','-m',MODULE+'.reduce','--experiment',
        str(stage_root/'experiment.json'),'--through',p.ORDER[-1],'--out',str(stage_root/'reduction')],
        environment=dict(PYTHONPATH=str(p.REPO),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
                         OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')))
    return rows


def prepare(base_path,out,python):
    # Verify the ORIGINAL full checkpoint identities and accepted historical
    # input seals; these remain provenance links, never qualify the new run.
    base=p.old.load_scope(base_path,verify_payloads=True)
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    files=service.source_files()
    sources={str(path.relative_to(p.REPO)):p.file_sha(path) for path in files}
    frozen=out/'frozen_source';frozen.mkdir()
    for name,digest in sources.items():
        target=frozen/'executed_source'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p.REPO/name,target)
        p.require(p.file_sha(target)==digest==p.file_sha(p.REPO/name),'source changed during freeze')
    write_json(frozen/'source_manifest.json',dict(schema='e1-selected-prospective-source/1',
        source_sha256=p.fingerprint(sources),files=sources,base_scope=str(Path(base_path).resolve()),
        base_scope_file_sha256=p.file_sha(base_path),checkpoint_payloads_verified=True))
    seal(frozen)
    jobs={}
    for stage in p.STAGES:
        stage_root=out/stage;stage_root.mkdir();(stage_root/'runs').mkdir()
        readiness=None if stage=='control12' else dict(reduction=str(out/'control12/reduction'),
            experiment=str(out/'control12/experiment.json'),source_sha256=p.fingerprint(sources))
        specs={}
        for mode in p.MODES:
            original=copy.deepcopy(base);original['retirement_mode']=mode
            specs[mode]=p.make_scope(original,stage,sources,readiness)
            write_json(stage_root/(mode+'.json'),specs[mode])
        experiment=p.make_experiment(stage_root,specs)
        p.validate_experiment(experiment)
        write_json(stage_root/'experiment.json',experiment)
        jobs[stage]=commands(experiment,stage_root,python)
    p.require(all(p.file_sha(p.REPO/name)==digest for name,digest in sources.items()),'source changed during preparation')
    result=dict(schema='e1-selected-jobs/1',source_sha256=p.fingerprint(sources),jobs=jobs,
        order=list(p.STAGES),rule='run all control12 roles and its independent reduction first; full200 guard refuses without that complete same-source qualified result',
        acquisition=False,hardware='local NVIDIA A40 only; no H100/L4 transfer',
        timing='single instrumented comparison; original retained endpoints; no publication or isolated RPC claim')
    write_json(out/'commands.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-scope',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--python',default=sys.executable)
    args=parser.parse_args(argv)
    value=prepare(args.base_scope,args.out,args.python)
    print(json.dumps(dict(source_sha256=value['source_sha256'],acquisition=False,commands=str(args.out/'commands.json'))))
    return 0


if __name__=='__main__':raise SystemExit(main())
