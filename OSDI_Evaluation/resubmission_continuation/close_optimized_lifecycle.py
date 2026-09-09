"""R9-G source continuity, preserved patches and approved copy-only custody."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from evidence import REPO,snapshot,seal,verify,digest,write_json
from close_packet import patch_sections


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--backup',type=Path,required=True);a=ap.parse_args()
    approved=Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z').resolve()
    backup=a.backup.resolve()
    if backup==approved or not backup.is_relative_to(approved) or backup.exists():raise ValueError('fresh approved backup child required')
    root=REPO/'artifacts/resubmission';captures=sorted(p for p in root.glob('20260907_r9g*') if p.is_dir())
    gates={};sources=[]
    for name in ('20260907_r9g_qualification_audit_v2','20260907_r9g_pilot_audit_v1'):
        p=root/name;verify(p);audit=json.loads((p/'summary.json').read_text())
        if not audit['qualified']:raise ValueError('incomplete independent gate')
        gates[name]=digest(p/'manifest.json')
        for arm in audit['arms']:
            for source,h in (arm['sources']|arm['external_sources']).items():
                if digest(source)!=h:raise ValueError('current execution source drift: '+source)
            sources.append({'capture':arm['path'],'files':len(arm['sources'])+len(arm['external_sources'])})
    for name in ('20260907_r9g_cpu_nn_v1','20260907_r9g_cpu_main_v1','20260907_r9g_cpu_main_v2'):
        p=root/name;verify(p)
        if json.loads((p/'command.json').read_text())['returncode']!=0:raise ValueError('CPU gate incomplete')
        gates[name]=digest(p/'manifest.json')
    synthesis=root/'20260907_r9g_synthesis_v1';verify(synthesis)
    for value in json.loads((synthesis/'summary.json').read_text())['inputs'].values():
        if value['manifest_sha256']!=gates[Path(value['path']).name]:raise ValueError('synthesis audit mismatch')
    guards=[]
    for logs in (root/'20260907_r9g_gpu_logs_v1',):
        statuses=sorted(logs.glob('*.status.json'))
        if len(statuses)!=24 or len(statuses)!=len(list(logs.glob('*.log'))):raise ValueError('incomplete GPU matrix')
        for p in statuses:
            s=json.loads(p.read_text())
            if s['failure'] is not None or s['returncode']!=0 or s['final_gpu_census'] or not s['exclusive_host']:
                raise ValueError('GPU guard not clean: '+str(p))
            guards.append({'path':str(p),'sha256':digest(p)})
        if not (logs/'manifest.json').exists():seal(logs)
    before=root/'20260907_r9g_preintegration_v1';verify(before)
    old=patch_sections((before/'tracked.patch').read_text())
    new=patch_sections(subprocess.check_output(['git','diff','HEAD'],cwd=REPO,text=True))
    changed=sorted(p for p in old.keys()|new.keys() if old.get(p)!=new.get(p))
    if not set(changed)<={'DJINN_RESUBMISSION_MASTER_PLAN.md'}:raise ValueError('unexpected tracked change: '+repr(changed))
    runtime=[];evaluation=[]
    for entry in json.loads((before/'source_manifest.json').read_text())['files']:
        p=Path(entry['original'])
        if p.is_relative_to(REPO/'djinn'):
            if digest(p)!=entry['sha256']:raise ValueError('runtime changed: '+str(p))
            runtime.append(str(p.relative_to(REPO)))
        elif p.is_relative_to(REPO/'OSDI_Evaluation/resubmission_continuation') and digest(p)!=entry['sha256']:
            evaluation.append(str(p.relative_to(REPO)))
    for p in captures:verify(p)
    census=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True)
    if census.strip():raise ValueError('GPU no longer idle; no foreign process is terminated')
    out=snapshot(a.out)
    write_json(out/'closure.json',{'packet':'R9-G','head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'runtime_changed':False,'verified_unchanged_runtime':runtime,'changed_tracked_patches':changed,
        'changed_preexisting_evaluation_files':evaluation,'other_tracked_patches_preserved':True,
        'gates':gates,'current_execution_source_continuity':sources,'guard_statuses':guards,'final_gpu_census':[],
        'backup':str(backup),'independent_storage_replication':False,
        'capture_manifests':[{'path':str(p),'sha256':digest(p/'manifest.json')} for p in captures]})
    seal(out);backup.mkdir(parents=True,exist_ok=False);entries=[]
    for p in captures+[out]:
        target=backup/p.resolve().relative_to(REPO);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(p,target);verify(target)
        if digest(p/'manifest.json')!=digest(target/'manifest.json'):raise ValueError('copy mismatch')
        entries.append({'source':str(p),'copy':str(target),'manifest_sha256':digest(target/'manifest.json')})
    write_json(backup/'BACKUP_RECEIPT.json',{'verified':True,'copy_only':True,'captures':entries})
    print(json.dumps({'copied_captures':len(entries),'runtime_changed':False,'changed_tracked_patches':changed,'receipt':str(backup/'BACKUP_RECEIPT.json')}))


if __name__=='__main__':main()
