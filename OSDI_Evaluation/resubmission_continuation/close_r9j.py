"""R9-J scoped-source checks and copy-only custody, including failed attempts."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from evidence import REPO, digest, seal, snapshot, verify, write_json
from close_packet import patch_sections


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--backup', type=Path, required=True)
    a = ap.parse_args()
    root = REPO/'artifacts/resubmission'; prefix = '20260908_r9j'
    approved = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z').resolve()
    backup = a.backup.resolve()
    if backup == approved or not backup.is_relative_to(approved) or backup.exists():
        raise ValueError('fresh approved backup child required')
    before = root/(prefix+'_preintegration_v1'); verify(before)
    old = patch_sections((before/'tracked.patch').read_text())
    current = patch_sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    changed = sorted(key for key in old.keys() | current.keys() if old.get(key) != current.get(key))
    allowed_tracked = {'DJINN_RESUBMISSION_MASTER_PLAN.md', 'djinn/server/gpu_serialization.py',
                       'djinn/server/server.py', 'djinn/server/hybrid_executor.py'}
    if not set(changed) <= allowed_tracked: raise ValueError('unscoped tracked change: '+repr(changed))
    allowed_runtime = (allowed_tracked - {'DJINN_RESUBMISSION_MASTER_PLAN.md'}) | {
        'djinn/server/continuation_contract.py', 'djinn/server/continuation_executor.py'}
    runtime = []
    for entry in json.loads((before/'source_manifest.json').read_text())['files']:
        path = Path(entry['original'])
        if path.is_relative_to(REPO/'djinn'):
            modified = digest(path) != entry['sha256']
            if modified and str(path.relative_to(REPO)) not in allowed_runtime: raise ValueError('unscoped runtime change: '+str(path))
            runtime.append({'path': str(path.relative_to(REPO)), 'changed': modified})
    synthesis = root/(prefix+'_synthesis_v1'); verify(synthesis)
    decision = json.loads((synthesis/'summary.json').read_text())
    if decision['disposition'] != 'NARROW' or decision['strong_resubmission_core_established']:
        raise ValueError('unexpected scientific promotion')
    for entry in decision['inputs'].values():
        path = Path(entry['path']); verify(path)
        if digest(path/'manifest.json') != entry['manifest_sha256']: raise ValueError('synthesis binding mismatch')
    audit = json.loads((root/(prefix+'_confirmation_audit_v1')/'summary.json').read_text())
    continuity = []
    for arm in audit['arms']:
        capture = Path(arm['capture'])
        entries = json.loads((capture/'source_manifest.json').read_text())['files']
        selected = [e for e in entries if Path(e['original']).is_relative_to(REPO/'djinn') or
                    Path(e['original']).name in {'head_service.py', 'head_nnsight_backend.py', 'head_patching_reference.py', 'public.py', 'allocator_observer.py'}]
        for entry in selected:
            if digest(entry['original']) != entry['sha256']: raise ValueError('execution source changed: '+entry['original'])
        continuity.append({'capture': str(capture), 'files_checked': len(selected)})
    # The scientific screen hashed the local checkpoint before execution. Record
    # continued identity now without pretending each later load rehashed it.
    identity = json.loads((root/(prefix+'_head_scope_v1')/'identity.json').read_text())
    for entry in identity['files'].values():
        if digest(entry['path']) != entry['sha256']: raise ValueError('checkpoint source drift')
    captures = sorted(p for p in root.glob(prefix+'*') if p.is_dir())
    guards = []
    for capture in captures:
        if not (capture/'manifest.json').exists():
            statuses = sorted(capture.glob('*.status.json'))
            if not statuses or len(statuses) != len(list(capture.glob('*.log'))):
                raise ValueError('unexpected incomplete capture: '+str(capture))
            # Historical failed launches are retained as failures, not promoted.
            for path in statuses:
                status = json.loads(path.read_text())
                if status['final_gpu_census']: raise ValueError('nonempty final GPU census')
                guards.append({'path': str(path), 'sha256': digest(path), 'returncode': status['returncode'], 'failure': status['failure']})
            seal(capture)
        verify(capture)
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip():
        raise ValueError('GPU not idle; no foreign process touched')
    # Preserve the complete current local Python runtime as well as the selected
    # executed-source sets in each capture; untracked imports are not in git diff.
    out = snapshot(a.out, list((REPO/'djinn').rglob('*.py')))
    write_json(out/'closure.json', {'packet': 'R9-J', 'disposition': decision['disposition'], 'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'other_tracked_patches_preserved': True, 'changed_tracked_patches': changed, 'preexisting_runtime_files': runtime,
        'new_runtime_files': ['djinn/server/head_continuation.py'], 'confirmation_execution_source_continuity': continuity,
        'synthesis_manifest_sha256': digest(synthesis/'manifest.json'), 'guard_statuses_including_failures': guards,
        'checkpoint_identity_rechecked_at_closure': True, 'per_load_checkpoint_rehash_claim': False,
        'current_local_djinn_python_sources_preserved': True,
        'backup': str(backup), 'copy_only': True, 'independent_storage_replication': False, 'committed': False,
        'captures': [{'path': str(p), 'manifest_sha256': digest(p/'manifest.json')} for p in captures]})
    seal(out); backup.mkdir(parents=True, exist_ok=False); receipt = []
    for path in captures+[out]:
        target = backup/path.resolve().relative_to(REPO); target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(path, target); verify(target)
        if digest(path/'manifest.json') != digest(target/'manifest.json'): raise ValueError('copy mismatch')
        receipt.append({'source': str(path), 'copy': str(target), 'manifest_sha256': digest(target/'manifest.json')})
    write_json(backup/'BACKUP_RECEIPT.json', {'verified': True, 'copy_only': True, 'captures': receipt})
    print(json.dumps({'verified_captures': len(receipt), 'other_tracked_patches_preserved': True,
                      'receipt': str(backup/'BACKUP_RECEIPT.json')}))


if __name__ == '__main__': main()
