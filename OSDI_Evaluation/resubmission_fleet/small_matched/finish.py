"""Copy-only custody for the completed/stopped R9-X packet, including failures.

Post-acquisition utility; it is not part of the frozen serving/comparison code.
No passing scientific result is required to preserve an unsuccessful experiment.
All writers must have stopped and sealed their captures. Unsealed interrupted
directories require an explicit recovery wrapper; this utility never seals them.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from close_packet import sections
from close_r9s import APPROVED, resource_locks, gpu_census, _publish_record
from fleet_common import REPO, capture, digest, seal, verify, write_json
from public_resource_gate.finish import verify_closure_sources

ROOT = REPO / 'artifacts/resubmission/20260909_r9x'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def scope():
    before = ROOT / 'prework_v1'
    verify(before)
    manifest = json.loads((before / 'source_manifest.json').read_text())
    original = {row['original']: row['sha256'] for row in manifest['files']}
    runtime = {str(path.resolve()): digest(path) for path in (REPO / 'djinn').rglob('*.py')}
    expected = {name: sha for name, sha in original.items() if Path(name).is_relative_to(REPO / 'djinn')}
    require(len(runtime) == 285 and runtime == expected, 'any runtime edit is outside R9-X scope')
    changed = sorted(name for name, sha in original.items() if not Path(name).is_file() or digest(name) != sha)
    require(set(changed) <= {str(REPO / 'DJINN_RESUBMISSION_MASTER_PLAN.md')}, 'unrelated pre-existing source changed')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    require(head == manifest['head'], 'HEAD changed during packet')
    old = sections((before / 'tracked.patch').read_text())
    current = sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    delta = sorted(name for name in set(old) | set(current) if old.get(name) != current.get(name))
    require(set(delta) <= {'DJINN_RESUBMISSION_MASTER_PLAN.md'}, 'unrelated tracked work changed')
    return {'head': head, 'runtime_sources': 285, 'all_runtime_unchanged': True,
            'preexisting_sources': len(original), 'changed_preexisting': changed,
            'tracked_patch_changes': delta, 'baseline_manifest_sha256': digest(before / 'manifest.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backup', type=Path, required=True)
    args = parser.parse_args()
    backup = args.backup.resolve()
    closure = ROOT / 'closure_v1'
    official = HERE / 'CLOSURE_R9X_20260909.json'
    require(not args.backup.is_symlink() and backup.parent == APPROVED and not backup.exists(),
            'fresh child of approved backup destination required')
    require(not closure.exists() and not closure.is_symlink()
        and not official.exists() and not official.is_symlink(),
        'closure already attempted; preserve it and inspect before recovery')
    with resource_locks():
        require(gpu_census() == [], 'GPU not empty before custody')
        before = scope()
        inputs = sorted(ROOT.iterdir())
        hashes = {}
        for path in inputs:
            require(path.is_dir() and not path.is_symlink(), 'unexpected artifact root member')
            verify(path)
            hashes[path] = digest(path / 'manifest.json')
        closure = capture(closure, extra=[*HERE.glob('*.py'), *HERE.glob('*.md')])
        write_json(closure / 'closure.json', {'packet': 'R9-X', 'scope': before,
            'inputs': [{'path': str(path), 'manifest_sha256': hashes[path]} for path in inputs],
            'backup': str(backup), 'copy_only': True, 'scientific_success_inferred': False,
            'independent_storage_replication': False})
        seal(closure)
        inputs.append(closure)
        hashes[closure] = digest(closure / 'manifest.json')
        source_sha = digest(closure / 'source_manifest.json')
        verify_closure_sources(closure, source_sha)
        backup.mkdir()
        copies = []
        for path in inputs:
            verify(path)
            require(digest(path / 'manifest.json') == hashes[path], 'original changed before copy')
            destination = backup / path.name
            shutil.copytree(path, destination)
            verify(destination)
            require(digest(destination / 'manifest.json') == hashes[path], 'copied manifest differs')
            copies.append({'source': str(path), 'copy': str(destination), 'manifest_sha256': hashes[path]})
        require(sorted(ROOT.iterdir()) == sorted(inputs) and scope() == before, 'source/artifact scope changed during custody')
        for path in inputs:
            verify(path)
            require(digest(path / 'manifest.json') == hashes[path], 'original changed after copying')
        source_binding = verify_closure_sources(closure, source_sha)
        require(gpu_census() == [], 'GPU not empty after custody')
        receipt = {'packet': 'R9-X', 'backup_verified': True, 'backup': str(backup),
            'capture_count': len(inputs), 'captures': copies, 'scope': before,
            'copy_only': True, 'independent_storage_replication': False,
            'final_gpu_census': [], 'closure_source_binding': source_binding}
        write_json(backup / 'BACKUP_RECEIPT.json', receipt)
        receipt['backup_receipt_sha256'] = digest(backup / 'BACKUP_RECEIPT.json')
        verify_closure_sources(closure, source_sha)
        write_json(backup / official.name, receipt)
        _publish_record(official, receipt, digest(backup / official.name))
        print(json.dumps({'captures': len(inputs), 'backup': str(backup), 'all_runtime_unchanged': True}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
