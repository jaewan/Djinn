"""R9-H/I scoped-patch/source continuity and fresh approved copy-only custody."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from evidence import REPO,snapshot,seal,verify,digest,write_json
from close_packet import patch_sections


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--packet',choices=['R9-H','R9-I'],default='R9-H')
    ap.add_argument('--tag',default='v1')
    ap.add_argument('--backup',type=Path,required=True);a=ap.parse_args()
    if not a.tag.isalnum():raise ValueError('simple tag required')
    if a.packet=='R9-I' and a.tag!='v2':raise ValueError('R9-I v1 pilot failed; only the complete replacement may close')
    approved=Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z').resolve();backup=a.backup.resolve()
    if backup==approved or not backup.is_relative_to(approved) or backup.exists():raise ValueError('fresh approved backup child required')
    root=REPO/'artifacts/resubmission';gates={};sources=[]
    prefix='20260908_'+a.packet.lower().replace('-','')
    for name in (prefix+'_qualification_audit_'+a.tag,prefix+'_pilot_audit_'+a.tag):
        p=root/name;verify(p);audit=json.loads((p/'summary.json').read_text())
        if not audit['qualified']:raise ValueError('incomplete independent gate')
        gates[name]=digest(p/'manifest.json')
        for arm in audit['arms']:
            for source,h in (arm['sources']|arm['external_sources']).items():
                if digest(source)!=h:raise ValueError('current execution source drift: '+source)
            sources.append({'capture':arm['path'],'files':len(arm['sources'])+len(arm['external_sources'])})
    cpu_names=(('cpu_main_v2','cpu_nn_v2','cpu_ring_regression_v1') if a.packet=='R9-H'
               else ('cpu_main_v3','cpu_nn_v2','cpu_assessment_v1',
                     'application_value_command_v1','observations_command_v2'))
    for suffix in cpu_names:
        name=prefix+'_'+suffix
        p=root/name;verify(p)
        if json.loads((p/'command.json').read_text())['returncode']!=0:raise ValueError('CPU gate incomplete')
        gates[name]=digest(p/'manifest.json')
    synthesis=root/(prefix+('_synthesis_v3' if a.packet=='R9-I' else '_synthesis_'+a.tag));verify(synthesis)
    for value in json.loads((synthesis/'summary.json').read_text())['inputs'].values():
        if value['manifest_sha256']!=gates[Path(value['path']).name]:raise ValueError('synthesis audit mismatch')
    if a.packet=='R9-I':
        observations=root/(prefix+'_observations_'+a.tag);verify(observations)
        observed=json.loads((observations/'summary.json').read_text())
        if not observed['observed_memory_gate_pass'] or observed['complete_djinn_startup_gpu_peak_established']:
            raise ValueError('observed memory gate failed or startup coverage overstated')
        if observed['pilot_audit_manifest_sha256']!=gates[Path(observed['pilot_audit']).name]:raise ValueError('memory audit binding differs')
        q=observed['qualification_audit']
        if q['manifest_sha256']!=gates[Path(q['path']).name]:raise ValueError('qualification memory audit binding differs')
    guards=[];logs=root/(prefix+'_gpu_logs_'+a.tag);statuses=sorted(logs.glob('*.status.json'))
    expected_jobs=28 if a.packet=='R9-H' else 16
    if len(statuses)!=expected_jobs or len(statuses)!=len(list(logs.glob('*.log'))):raise ValueError('incomplete GPU matrix')
    for p in statuses:
        s=json.loads(p.read_text())
        if s['failure'] is not None or s['returncode']!=0 or s['final_gpu_census'] or not s['exclusive_host']:
            raise ValueError('GPU guard not clean: '+str(p))
        guards.append({'path':str(p),'sha256':digest(p)})
    if not (logs/'manifest.json').exists():seal(logs)
    historical_guards=[]
    for historical in sorted(root.glob(prefix+'_gpu_logs_*')):
        if historical==logs:continue
        # Preserve a failed acquisition as failed. It is not part of the new
        # clean matrix and its output-only producer flag cannot promote it.
        if not (historical/'manifest.json').exists():seal(historical)
        verify(historical)
        historical_guards.extend({'path':str(p),'sha256':digest(p),
            'returncode':json.loads(p.read_text())['returncode']}
            for p in sorted(historical.glob('*.status.json')))
    before=root/(prefix+'_preintegration_v1');verify(before)
    old=patch_sections((before/'tracked.patch').read_text());new=patch_sections(subprocess.check_output(['git','diff','HEAD'],cwd=REPO,text=True))
    changed=sorted(p for p in old.keys()|new.keys() if old.get(p)!=new.get(p))
    allowed={'DJINN_RESUBMISSION_MASTER_PLAN.md'}
    if a.packet=='R9-H':allowed.add('djinn/backend/runtime/ring_buffer.py')
    else:allowed.add('djinn/server/gpu_serialization.py')
    if not set(changed)<=allowed:raise ValueError('unexpected tracked change: '+repr(changed))
    runtime=[];evaluation=[]
    for entry in json.loads((before/'source_manifest.json').read_text())['files']:
        p=Path(entry['original'])
        if p.is_relative_to(REPO/'djinn'):
            if str(p.relative_to(REPO)) not in allowed and digest(p)!=entry['sha256']:raise ValueError('unscoped runtime change: '+str(p))
            runtime.append({'path':str(p.relative_to(REPO)),'changed':digest(p)!=entry['sha256']})
        elif p.is_relative_to(REPO/'OSDI_Evaluation/resubmission_continuation') and digest(p)!=entry['sha256']:
            evaluation.append(str(p.relative_to(REPO)))
    captures=sorted(p for p in root.glob(prefix+'*') if p.is_dir())
    for p in captures:verify(p)
    census=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True)
    if census.strip():raise ValueError('GPU no longer idle; no foreign process terminated')
    out=snapshot(a.out)
    write_json(out/'closure.json',{'packet':a.packet,'head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'runtime_files':runtime,'changed_tracked_patches':changed,'changed_preexisting_evaluation_files':evaluation,
        'other_tracked_patches_preserved':True,'gates':gates,'current_execution_source_continuity':sources,
        'guard_statuses':guards,'preserved_historical_guard_statuses':historical_guards,
        'replacement_tag':a.tag,'final_gpu_census':[],'backup':str(backup),'independent_storage_replication':False,
        'complete_djinn_startup_gpu_peak_established':False if a.packet=='R9-I' else None,
        'capture_manifests':[{'path':str(p),'sha256':digest(p/'manifest.json')} for p in captures]})
    seal(out);backup.mkdir(parents=True,exist_ok=False);entries=[]
    for p in captures+[out]:
        target=backup/p.resolve().relative_to(REPO);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(p,target);verify(target)
        if digest(p/'manifest.json')!=digest(target/'manifest.json'):raise ValueError('copy mismatch')
        entries.append({'source':str(p),'copy':str(target),'manifest_sha256':digest(target/'manifest.json')})
    write_json(backup/'BACKUP_RECEIPT.json',{'verified':True,'copy_only':True,'captures':entries})
    print(json.dumps({'copied_captures':len(entries),'changed_tracked_patches':changed,'receipt':str(backup/'BACKUP_RECEIPT.json')}))


if __name__=='__main__':main()
