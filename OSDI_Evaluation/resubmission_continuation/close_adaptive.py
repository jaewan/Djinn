"""Copy-only R9-K closure; require unchanged runtime and independently audited data."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from close_packet import patch_sections
from evidence import REPO, digest, seal, snapshot, verify, write_json


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True); ap.add_argument('--backup',type=Path,required=True)
    a=ap.parse_args(); root=REPO/'artifacts/resubmission'; prefix='20260908_r9k'
    approved=Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z').resolve()
    backup=a.backup.resolve()
    if backup==approved or not backup.is_relative_to(approved) or backup.exists(): raise ValueError('fresh approved backup child required')
    before=root/(prefix+'_preintegration_v1'); verify(before)
    old=patch_sections((before/'tracked.patch').read_text())
    now=patch_sections(subprocess.check_output(['git','diff','HEAD'],cwd=REPO,text=True))
    changed=sorted(k for k in old.keys()|now.keys() if old.get(k)!=now.get(k))
    if not set(changed)<={'DJINN_RESUBMISSION_MASTER_PLAN.md'}: raise ValueError('unscoped tracked change')
    prior=root/'20260908_r9j_closure_v1'; verify(prior)
    entries=json.loads((prior/'source_manifest.json').read_text())['files']
    runtime=[e for e in entries if Path(e['original']).is_relative_to(REPO/'djinn')]
    actual={str(p.resolve()) for p in (REPO/'djinn').rglob('*.py')}
    if actual!={e['original'] for e in runtime} or any(digest(e['original'])!=e['sha256'] for e in runtime):
        raise ValueError('runtime source drift from completed R9-J')
    audit=root/(prefix+'_audit_v2'); verify(audit)
    summary=json.loads((audit/'summary.json').read_text())
    if not summary['acquisition_valid'] or not all(m['rejected'] for m in summary['mutations']): raise ValueError('independent audit incomplete')
    native=Path(summary['inputs']['capture']); verify(native)
    if digest(native/'manifest.json')!=summary['inputs']['manifest_sha256']: raise ValueError('audit binding drift')
    for e in json.loads((native/'source_manifest.json').read_text())['files']:
        if Path(e['original']).name in ('adaptive_probe.py','adaptive_protocol.json','head_patching_reference.py','head_patching_screen.py'):
            if digest(e['original'])!=e['sha256']: raise ValueError('native execution source drift')
    wave_audit=root/(prefix+'_wavefront_audit_v1'); verify(wave_audit)
    wave=json.loads((wave_audit/'summary.json').read_text())
    if not wave['qualified'] or not all(m['rejected'] for m in wave['mutations']): raise ValueError('wavefront audit incomplete')
    for name in ('wavefront_cpu_v1','wavefront_nn_cpu_v1'):
        gate=root/(prefix+'_'+name); verify(gate)
        if json.loads((gate/'command.json').read_text())['returncode']: raise ValueError('CPU gate failed')
    wave_capture=Path(wave['inputs']['capture']); verify(wave_capture)
    if digest(wave_capture/'manifest.json')!=wave['inputs']['manifest_sha256']: raise ValueError('wavefront input drift')
    for e in json.loads((wave_capture/'source_manifest.json').read_text())['files']:
        if Path(e['original']).name=='wavefront_probe.py' and digest(e['original'])!=e['sha256']: raise ValueError('wavefront source drift')
    for name,command in (('gpu_logs_v1','adaptive'),('wavefront_gpu_logs_v1','wavefront')):
        logs=root/(prefix+'_'+name)
        status=json.loads((logs/(command+'.status.json')).read_text())
        if status['returncode'] or status['failure'] or status['final_gpu_census'] or not status['exclusive_host']:
            raise ValueError('GPU guard incomplete')
        if not (logs/'manifest.json').exists(): seal(logs)
    captures=sorted(p for p in root.glob(prefix+'*') if p.is_dir())
    for p in captures: verify(p)
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise ValueError('GPU not idle; no process touched')
    out=snapshot(a.out)
    write_json(out/'closure.json',{'packet':'R9-K','backup':str(backup),
        'disposition':'NARROW', 'adaptive_instance_disposition':'NO_SELECTED_DIFFERENCE_FOR_THIS_INSTANCE',
        'next_packet':'R9-L bounded symmetric growing-batch integration; not yet executed',
        'runtime_changed':False,'unchanged_runtime_files':len(runtime),'changed_tracked_patches':changed,
        'other_tracked_patches_preserved':True,'independent_storage_replication':False,
        'r9j_runtime_source_manifest_sha256':digest(prior/'source_manifest.json'),
        'audit_manifest_sha256':digest(audit/'manifest.json'),
        'wavefront_audit_manifest_sha256':digest(wave_audit/'manifest.json'),
        'captures':[{'path':str(p),'manifest_sha256':digest(p/'manifest.json')} for p in captures]})
    seal(out); backup.mkdir(parents=True,exist_ok=False); receipt=[]
    for p in captures+[out]:
        target=backup/p.resolve().relative_to(REPO); target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(p,target); verify(target)
        if digest(p/'manifest.json')!=digest(target/'manifest.json'): raise ValueError('backup mismatch')
        receipt.append({'source':str(p),'copy':str(target),'manifest_sha256':digest(target/'manifest.json')})
    write_json(backup/'BACKUP_RECEIPT.json',{'verified':True,'copy_only':True,'captures':receipt})
    print(json.dumps({'verified_captures':len(receipt),'unchanged_runtime_files':len(runtime),
        'receipt':str(backup/'BACKUP_RECEIPT.json')}))


if __name__=='__main__': main()
