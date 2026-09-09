"""Seal/copy R9-R captures to the already approved backup; never move originals."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

from fleet_common import HERE, REPO, capture, digest, seal, verify, write_json


def sections(patch):
    result = {}
    for block in re.split(r'(?m)(?=^diff --git )', patch):
        if block.startswith('diff --git '):
            match = re.match(r'diff --git a/(.+) b/(.+)\n', block)
            if not match:
                raise ValueError('unexpected diff header')
            result[match[2]] = block
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--backup', type=Path, required=True)
    a = ap.parse_args()
    approved = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z').resolve()
    if not a.root.resolve().is_relative_to((REPO / 'artifacts/resubmission').resolve()):
        raise ValueError('out-of-scope artifact root')
    if a.backup.exists() or a.backup.resolve() == approved or not a.backup.resolve().is_relative_to(approved):
        raise ValueError('backup must be a fresh child of the approved destination')
    record_path = HERE / 'CLOSURE_R9R_20260908.json'
    if record_path.exists():
        raise FileExistsError(record_path)
    logs = a.root / 'logs'
    statuses = sorted(logs.glob('*.status.json'))
    if len(statuses) != 9 or len(list(logs.glob('*.log'))) != 9:
        raise ValueError('expected nine completed GPU acquisitions')
    expected_failure = 'native8192_n80_v1.status.json'
    for path in statuses:
        data = json.loads(path.read_text())
        expected_code = 2 if path.name == expected_failure else 0
        if data['returncode'] != expected_code or data['failure'] is not None or data['final_gpu_census']:
            raise ValueError('unexpected GPU acquisition status: ' + path.name)
    for path in logs.glob('*.census.jsonl'):
        if any(json.loads(line).get('foreign') for line in path.read_text().splitlines()):
            raise ValueError('foreign GPU contamination: ' + path.name)
    if not (logs / 'manifest.json').exists():
        seal(logs)
    inputs = sorted(p for p in a.root.iterdir() if p.is_dir())
    for path in inputs:
        verify(path)
    scope = a.root / 'native512_v1'
    old = sections((scope / 'tracked.patch').read_text())
    now = sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    changed = sorted(k for k in old.keys() | now.keys() if old.get(k) != now.get(k))
    if not set(changed) <= {'DJINN_RESUBMISSION_MASTER_PLAN.md'}:
        raise ValueError('unrelated tracked patches changed: ' + repr(changed))
    runtime = [r for r in json.loads((scope / 'source_manifest.json').read_text())['files']
               if Path(r['original']).is_relative_to(REPO / 'djinn')]
    if not runtime or any(digest(r['original']) != r['sha256'] for r in runtime):
        raise ValueError('runtime changed since first capture')
    out = capture(a.root / 'closure_v1')
    write_json(out / 'closure.json', {'packet': 'R9-R', 'runtime_sources_unchanged': len(runtime),
        'tracked_patch_changes_since_first_capture': changed, 'other_tracked_patches_preserved': True,
        'backup_destination': str(a.backup), 'independent_storage_replication': False,
        'gpu_launches': 9, 'expected_nonzero_native_gate': expected_failure,
        'pressure_matrix_executed': False,
        'failed_audit_preserved': 'qualification_audit_v2: overstrict maximal-prefix assertion, not the binding reuse requirement',
        'inputs': [{'path': str(p), 'manifest_sha256': digest(p / 'manifest.json')} for p in inputs]})
    seal(out)
    a.backup.mkdir(parents=True, exist_ok=False)
    copies = []
    for source in inputs + [out]:
        destination = a.backup / source.resolve().relative_to(REPO)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination)
        verify(destination)
        if digest(source / 'manifest.json') != digest(destination / 'manifest.json'):
            raise ValueError('copied manifest differs')
        copies.append({'source': str(source), 'copy': str(destination),
                       'manifest_sha256': digest(destination / 'manifest.json')})
    receipt = a.backup / 'BACKUP_RECEIPT.json'
    write_json(receipt, {'verified': True, 'copy_only': True, 'captures': copies})
    record = {'packet': 'R9-R', 'backup_verified': True, 'copy_only': True, 'capture_count': len(copies),
              'backup_destination': str(a.backup), 'backup_receipt_sha256': digest(receipt),
              'independent_storage_replication': False, 'runtime_sources_unchanged': len(runtime),
              'tracked_patch_changes_since_first_capture': changed, 'head': subprocess.check_output(
                  ['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(), 'pressure_matrix_executed': False,
              'closure_capture': str(out), 'closure_manifest_sha256': digest(out / 'manifest.json')}
    write_json(record_path, record)
    shutil.copyfile(record_path, a.backup / record_path.name)
    if digest(record_path) != digest(a.backup / record_path.name):
        raise ValueError('final closure record copy differs')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
