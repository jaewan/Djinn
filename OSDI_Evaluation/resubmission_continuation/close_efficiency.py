"""Seal R9-E records, verify unrelated patches, and copy to approved storage."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from close_packet import patch_sections
from evidence import REPO, digest, seal, snapshot, verify, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--backup', type=Path, required=True)
    args = parser.parse_args()
    approved = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z').resolve()
    backup = args.backup.resolve()
    if not backup.is_relative_to(approved) or backup == approved or backup.exists():
        raise ValueError('new child of approved backup directory required')
    captures = sorted((REPO / 'artifacts/resubmission').glob('20260907_r9e_*'))
    if args.out.resolve() in [p.resolve() for p in captures]: raise FileExistsError(args.out)
    captures = [p for p in captures if p.is_dir()]
    guard_records = []
    for path in captures:
        if not (path / 'manifest.json').exists():
            if not (path.name.startswith('20260907_r9e_gpu_logs_')
                    or path.name == '20260907_r9e_teardown_logs_v1'):
                raise ValueError('unexpected unsealed record: ' + str(path))
            logs = list(path.glob('*.log'))
            statuses = list(path.glob('*.status.json'))
            if not logs or len(logs) != len(statuses): raise ValueError('unfinished guard logs')
            for status in statuses:
                record = json.loads(status.read_text())
                if record['failure'] is not None or record['final_gpu_census']:
                    raise ValueError('unresolved contamination/cleanup: ' + str(status))
                guard_records.append({'path': str(status), 'returncode': record['returncode']})
            seal(path)
        verify(path)
    pre = REPO / 'artifacts/resubmission/20260907_r9e_preintegration_v1'
    before = patch_sections((pre / 'tracked.patch').read_text())
    now = patch_sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    changed = sorted(p for p in before.keys() | now.keys() if before.get(p) != now.get(p))
    allowed = {'DJINN_RESUBMISSION_MASTER_PLAN.md', 'djinn/config.py',
               'djinn/backend/runtime/unified_vmu.py', 'djinn/server/resilient_model_handler.py'}
    preserved = set(changed) <= allowed
    if not preserved: raise ValueError('unexpected tracked patch change: ' + repr(changed))
    source_checks = []
    current_drift = []
    gate_path = REPO / 'artifacts/resubmission/20260907_r9e_qualification_campaign_v2'
    if (gate_path / 'campaign.json').exists():
        # The qualification driver additionally captures CPU test files under
        # tests/. Acquisition workers do not execute or recopy those files.
        # Compare the complete common execution/campaign source set instead.
        frozen = {e['original']: e['sha256'] for e in json.loads((gate_path / 'source_manifest.json').read_text())['files']
                  if Path(e['original']).suffix in ('.py', '.json')
                  and not Path(e['original']).is_relative_to(REPO / 'tests')}
        current_drift = [p for p, sha in frozen.items() if Path(p).resolve() != Path(__file__).resolve()
                         and (not Path(p).exists() or digest(p) != sha)]
        if current_drift: raise ValueError('current execution/campaign source changed after qualification')
        for stage in ('qualification', 'pilot'):
            campaign = REPO / f'artifacts/resubmission/20260907_r9e_{stage}_campaign_v2/campaign.json'
            if not campaign.exists(): continue
            for name in json.loads(campaign.read_text())['captures']:
                path = Path(name)
                if not (path / 'source_manifest.json').exists(): continue
                captured = {e['original']: e['sha256'] for e in json.loads((path / 'source_manifest.json').read_text())['files']}
                drift = [p for p, sha in frozen.items() if captured.get(p) != sha]
                source_checks.append({'path': name, 'frozen_files': len(frozen), 'drift': drift})
        if any(row['drift'] for row in source_checks): raise ValueError('source drift across v2 arms')
    out = snapshot(args.out, [REPO / 'tests/test_vmu_text_capacity_cap.py'])
    write_json(out / 'closure.json', {'packet': 'R9-E', 'changed_tracked_patches': changed,
        'other_tracked_patches_preserved': preserved, 'guard_records': guard_records,
        'v2_source_continuity': source_checks,
        'current_execution_source_drift': current_drift,
        'backup': str(backup), 'independent_storage_replication': False,
        'inputs': [{'path': str(p), 'manifest_sha256': digest(p / 'manifest.json')} for p in captures]})
    seal(out)
    backup.mkdir(parents=True, exist_ok=False)
    entries = []
    for capture in captures + [out]:
        target = backup / capture.resolve().relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(capture, target)
        verify(target)
        if digest(capture / 'manifest.json') != digest(target / 'manifest.json'):
            raise ValueError('copy identity mismatch')
        entries.append({'source': str(capture), 'copy': str(target), 'manifest_sha256': digest(target / 'manifest.json')})
    write_json(backup / 'BACKUP_RECEIPT.json', {'verified': True, 'copy_only': True, 'captures': entries})
    print(json.dumps({'copied_captures': len(entries), 'other_tracked_patches_preserved': preserved,
                      'receipt': str(backup / 'BACKUP_RECEIPT.json')}))
    return 0


if __name__ == '__main__': raise SystemExit(main())
