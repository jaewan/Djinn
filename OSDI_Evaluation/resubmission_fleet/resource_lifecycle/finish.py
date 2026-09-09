"""Verify R9-V scope and preserve every capture, including failed diagnostics."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from close_r9s import APPROVED, resource_locks, gpu_census, _publish_record
from close_packet import sections
from fleet_common import REPO, capture, digest, seal, verify, write_json

RUNTIME_MODIFIED = set()


def verify_scope(root):
    before = root / 'prework_v1'
    verify(before)
    source = json.loads((before / 'source_manifest.json').read_text())
    baseline = {str(Path(r['original']).relative_to(REPO)): r['sha256'] for r in source['files']
                if Path(r['original']).is_relative_to(REPO / 'djinn')}
    current = {str(p.relative_to(REPO)): digest(p) for p in (REPO / 'djinn').rglob('*.py')}
    if len(baseline) != 285 or set(current) != set(baseline):
        raise ValueError('runtime inventory changed outside packet')
    changed = {name for name in baseline if baseline[name] != current[name]}
    if changed != RUNTIME_MODIFIED:
        raise ValueError('unexpected runtime changes: ' + repr(changed))
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    if head != source['head']:
        raise ValueError('HEAD changed during packet')
    old = sections((before / 'tracked.patch').read_text())
    now = sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    tracked = sorted(name for name in set(old) | set(now) if old.get(name) != now.get(name))
    if not set(tracked) <= RUNTIME_MODIFIED | {'DJINN_RESUBMISSION_MASTER_PLAN.md'}:
        raise ValueError('unrelated tracked patch changed: ' + repr(tracked))
    return dict(head=head, runtime_sources=len(current),
        preexisting_runtime_sources_unchanged=len(baseline) - len(changed),
        modified_runtime_paths=sorted(changed), runtime_digests=current,
        tracked_patch_changes=tracked, unrelated_tracked_patches_preserved=True,
        baseline_manifest_sha256=digest(before / 'manifest.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--backup', type=Path, required=True)
    args = parser.parse_args()
    root, backup = args.root.resolve(), args.backup.resolve()
    if args.root.is_symlink() or root != REPO / 'artifacts/resubmission/20260909_r9v':
        raise ValueError('only this R9-V artifact root is selected')
    if args.backup.is_symlink() or backup.exists() or backup.parent != APPROVED:
        raise ValueError('backup must be a fresh child of the approved destination')
    official_path = HERE / 'CLOSURE_R9V_20260909.json'
    if official_path.exists() or official_path.is_symlink():
        raise ValueError('official closure already exists')
    with resource_locks():
        if gpu_census():
            raise ValueError('GPU must be empty before custody')
        scope = verify_scope(root)
        inputs, hashes = sorted(root.iterdir()), {}
        for path in inputs:
            if path.is_symlink() or not path.is_dir():
                raise ValueError('unexpected artifact-root entry')
            verify(path)
            hashes[path] = digest(path / 'manifest.json')
        closure = capture(root / 'closure_v1', extra=[*HERE.glob('*.py'), *HERE.glob('*.md')])
        write_json(closure / 'closure.json', dict(packet='R9-V', **scope, backup=str(backup),
            inputs=[dict(path=str(path), manifest_sha256=hashes[path]) for path in inputs],
            copy_only=True, independent_storage_replication=False, scientific_success_inferred=False))
        seal(closure)
        inputs.append(closure)
        hashes[closure] = digest(closure / 'manifest.json')
        backup.mkdir()
        copies = []
        for path in inputs:
            verify(path)
            if digest(path / 'manifest.json') != hashes[path]:
                raise ValueError('original changed during copy')
            destination = backup / path.name
            shutil.copytree(path, destination)
            verify(destination)
            if digest(destination / 'manifest.json') != hashes[path]:
                raise ValueError('copied manifest differs')
            copies.append(dict(source=str(path), copy=str(destination), manifest_sha256=hashes[path]))
        if sorted(root.iterdir()) != sorted(inputs) or verify_scope(root) != scope:
            raise ValueError('source/artifact scope changed during custody')
        for path in inputs:
            verify(path)
            if digest(path / 'manifest.json') != hashes[path]:
                raise ValueError('original changed after copy')
        if gpu_census():
            raise ValueError('GPU not empty after custody')
        receipt = dict(packet='R9-V', backup_verified=True, capture_count=len(inputs), captures=copies,
            copy_only=True, independent_storage_replication=False, final_gpu_census=[], **scope)
        write_json(backup / 'BACKUP_RECEIPT.json', receipt)
        official = dict(receipt, backup=str(backup), receipt_sha256=digest(backup / 'BACKUP_RECEIPT.json'))
        write_json(backup / official_path.name, official)
        _publish_record(official_path, official, digest(backup / official_path.name))
        print(json.dumps(dict(backup_verified=True, captures=len(inputs),
            runtime_sources=scope['runtime_sources'],
            unchanged_runtime_sources=scope['preexisting_runtime_sources_unchanged'], final_gpu_census=[])))


if __name__ == '__main__':
    main()
