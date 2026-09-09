"""Close R9-F source/evidence custody; no publication verdict or Git mutation."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from evidence import REPO, snapshot, seal, verify, digest, write_json
from close_packet import patch_sections


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--backup',type=Path,required=True); a=ap.parse_args()
    approved=Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z').resolve()
    backup=a.backup.resolve()
    if backup==approved or not backup.is_relative_to(approved) or backup.exists(): raise ValueError('fresh approved backup child required')
    root=REPO/'artifacts/resubmission'; captures=sorted(p for p in root.glob('20260907_r9f*') if p.is_dir())
    gates={}
    for name in ('20260907_r9f1_qual_audit_v1','20260907_r9f1_pilot_audit_v1',
                 '20260907_r9f2_precision_audit_v1','20260907_r9f2_analysis_qual_audit_v1','20260907_r9f2_analysis_pilot_audit_v1'):
        p=root/name; verify(p); value=json.loads((p/'summary.json').read_text())
        if not value['qualified']: raise ValueError('closure gate incomplete: '+name)
        gates[name]=digest(p/'manifest.json')
    continuity=[]
    for name in ('20260907_r9f1_qual_audit_v1','20260907_r9f1_pilot_audit_v1',
                 '20260907_r9f2_precision_audit_v1',
                 '20260907_r9f2_analysis_qual_audit_v1','20260907_r9f2_analysis_pilot_audit_v1'):
        audit=json.loads((root/name/'summary.json').read_text())
        for arm in audit.get('arms', audit.get('models', [])):
            drift=[p for p,value in arm['sources'].items() if not Path(p).is_file() or digest(p)!=value]
            if drift: raise ValueError('current qualified execution source drift: '+repr(drift))
            continuity.append({'capture':arm['path'],'execution_files':len(arm['sources']),'drift':drift})
    supporting={}
    for name in ('20260907_r9f_cpu_v4','20260907_r9f3_mutation_v1'):
        p=root/name; verify(p)
        if json.loads((p/'command.json').read_text())['returncode'] != 0:
            raise ValueError('CPU gate did not pass: '+name)
        supporting[name]=digest(p/'manifest.json')
    for name, authority in (('20260907_r9f1_synthesis_v1','20260907_r9f1_pilot_audit_v1'),
                            ('20260907_r9f2_analysis_synthesis_v1','20260907_r9f2_analysis_pilot_audit_v1')):
        p=root/name; verify(p); value=json.loads((p/'summary.json').read_text())
        if value['audit_manifest_sha256'] != gates[authority]:
            raise ValueError('synthesis used another audit: '+name)
        supporting[name]=digest(p/'manifest.json')
    reuse=root/'20260907_r9f3_reuse_v2'; verify(reuse)
    supporting[reuse.name]=digest(reuse/'manifest.json')
    guards=[]
    for logs in (root/'20260907_r9f1_gpu_logs_v1',root/'20260907_r9f2_gpu_logs_v1'):
        statuses=sorted(logs.glob('*.status.json'))
        if not statuses or len(statuses)!=len(list(logs.glob('*.log'))): raise ValueError('unfinished GPU guard')
        for p in statuses:
            s=json.loads(p.read_text())
            if s['failure'] is not None or s['returncode'] != 0 or s['final_gpu_census'] or not s['exclusive_host']:
                raise ValueError('GPU guard contamination/finalization issue: '+str(p))
            guards.append({'path':str(p),'returncode':s['returncode']})
        if not (logs/'manifest.json').exists(): seal(logs)
    before=root/'20260907_r9f_preintegration_v1'; verify(before)
    old=patch_sections((before/'tracked.patch').read_text())
    now=patch_sections(subprocess.check_output(['git','diff','HEAD'],cwd=REPO,text=True))
    changed=sorted(p for p in old.keys()|now.keys() if old.get(p)!=now.get(p))
    if not set(changed)<={'DJINN_RESUBMISSION_MASTER_PLAN.md'}: raise ValueError('unexpected tracked mutation: '+repr(changed))
    runtime=[]
    for entry in json.loads((before/'source_manifest.json').read_text())['files']:
        p=Path(entry['original'])
        if p.is_relative_to(REPO/'djinn'):
            if digest(p)!=entry['sha256']: raise ValueError('runtime bytes changed: '+str(p))
            runtime.append(str(p.relative_to(REPO)))
    for p in captures: verify(p)
    census=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True)
    if census.strip(): raise ValueError('GPU is not idle; closure does not terminate it')
    out=snapshot(a.out)
    write_json(out/'closure.json',{'packet':'R9-F','head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'runtime_changed':False,'verified_unchanged_runtime_files':runtime,'changed_tracked_patches':changed,
        'other_tracked_patches_preserved':True,'current_execution_source_continuity':continuity,'gates':gates,
        'supporting_captures':supporting,
        'guard_statuses':guards,'final_gpu_census':[],'backup':str(backup),'independent_storage_replication':False,
        'capture_manifests':[{'path':str(p),'sha256':digest(p/'manifest.json')} for p in captures]})
    seal(out); backup.mkdir(parents=True,exist_ok=False); entries=[]
    for capture in captures+[out]:
        target=backup/capture.resolve().relative_to(REPO); target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(capture,target); verify(target)
        if digest(capture/'manifest.json')!=digest(target/'manifest.json'): raise ValueError('backup digest mismatch')
        entries.append({'source':str(capture),'copy':str(target),'manifest_sha256':digest(target/'manifest.json')})
    write_json(backup/'BACKUP_RECEIPT.json',{'verified':True,'copy_only':True,'captures':entries})
    print(json.dumps({'copied_captures':len(entries),'runtime_changed':False,'changed_tracked_patches':changed,'receipt':str(backup/'BACKUP_RECEIPT.json')}))


if __name__=='__main__': main()
