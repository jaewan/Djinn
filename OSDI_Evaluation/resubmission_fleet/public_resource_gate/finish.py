"""Verify the selected R9-W delta and copy-preserve all captures, even failures."""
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

RUNTIME_MODIFIED = {'djinn/server/server.py', 'djinn/server/multi_tenant/kv_session_manager.py'}
EXISTING_ALLOWED = RUNTIME_MODIFIED | {'DJINN_RESUBMISSION_MASTER_PLAN.md',
    'OSDI_Evaluation/resubmission_fleet/public_fleet.py'}


def verify_scope(root):
    before = root / 'prework_v1'
    verify(before)
    source = json.loads((before / 'source_manifest.json').read_text())
    baseline = {str(Path(row['original']).relative_to(REPO)): row['sha256']
        for row in source['files'] if Path(row['original']).is_relative_to(REPO)}
    runtime = {name: value for name, value in baseline.items() if name.startswith('djinn/')}
    current = {str(p.relative_to(REPO)): digest(p) for p in (REPO / 'djinn').rglob('*.py')}
    if len(runtime) != 285 or set(current) != set(runtime):
        raise ValueError('runtime inventory changed outside packet')
    changed = {name for name in runtime if runtime[name] != current[name]}
    if changed != RUNTIME_MODIFIED:
        raise ValueError('unexpected runtime delta: ' + repr(changed))
    # Include captured untracked helpers/documents, not just git diff or runtime.
    existing_changes = []
    for name, value in baseline.items():
        path = REPO / name
        if not path.is_file():
            raise ValueError('pre-existing captured source removed: ' + name)
        if digest(path) != value:
            existing_changes.append(name)
    if not set(existing_changes) <= EXISTING_ALLOWED:
        raise ValueError('unrelated captured source changed: ' + repr(existing_changes))
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    if head != source['head']:
        raise ValueError('HEAD changed during packet')
    old = sections((before / 'tracked.patch').read_text())
    now = sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    tracked = sorted(name for name in set(old) | set(now) if old.get(name) != now.get(name))
    if not set(tracked) <= EXISTING_ALLOWED:
        raise ValueError('unrelated tracked patch changed: ' + repr(tracked))
    return dict(head=head, runtime_sources=len(current),
        preexisting_runtime_sources_unchanged=len(runtime) - len(changed),
        modified_runtime_paths=sorted(changed), runtime_digests=current,
        tracked_patch_changes=tracked, unrelated_tracked_patches_preserved=True,
        captured_existing_sources=len(baseline), captured_existing_changes=sorted(existing_changes),
        baseline_manifest_sha256=digest(before / 'manifest.json'))


def verify_closure_sources(closure, source_manifest_sha256):
    """Bind every current original to the immutable closure snapshot, not HEAD."""
    manifest_path = closure / 'source_manifest.json'
    if digest(manifest_path) != source_manifest_sha256:
        raise ValueError('closure source manifest changed during custody')
    rows = json.loads(manifest_path.read_text())['files']
    if not rows or len({row['original'] for row in rows}) != len(rows):
        raise ValueError('closure source inventory is empty or duplicated')
    for row in rows:
        original = Path(row['original'])
        if not original.is_absolute() or original.is_symlink() or not original.is_file():
            raise ValueError('closure source missing or replaced: ' + str(original))
        if original.stat().st_size != row['bytes'] or digest(original) != row['sha256']:
            raise ValueError('closure source changed during custody: ' + str(original))
    return dict(source_manifest_sha256=source_manifest_sha256, current_sources_verified=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--backup', type=Path, required=True)
    args = parser.parse_args()
    root, backup = args.root.resolve(), args.backup.resolve()
    if args.root.is_symlink() or root != REPO / 'artifacts/resubmission/20260909_r9w':
        raise ValueError('only this R9-W artifact root is selected')
    official_path = HERE / 'CLOSURE_R9W_20260909.json'
    if official_path.exists() or official_path.is_symlink():
        raise ValueError('official closure already exists')
    closure = root / 'closure_v1'
    if closure.exists() or closure.is_symlink():
        raise ValueError('closure_v1 already exists; preserve it and all partial backups. '
                         'Automatic resume is not supported: inspect the retained attempt and '
                         'request an explicit recovery/new-identity procedure. Nothing was removed or overwritten.')
    if args.backup.is_symlink() or backup.exists() or backup.parent != APPROVED:
        raise ValueError('backup must be a fresh child of the approved destination')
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
        closure = capture(closure, extra=[*HERE.glob('*.py'), *HERE.glob('*.md')])
        write_json(closure / 'closure.json', dict(packet='R9-W', **scope, backup=str(backup),
            inputs=[dict(path=str(path), manifest_sha256=hashes[path]) for path in inputs],
            copy_only=True, independent_storage_replication=False, scientific_success_inferred=False))
        seal(closure)
        inputs.append(closure)
        hashes[closure] = digest(closure / 'manifest.json')
        source_manifest_sha256 = digest(closure / 'source_manifest.json')
        verify_closure_sources(closure, source_manifest_sha256)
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
        verify_closure_sources(closure, source_manifest_sha256)
        if sorted(root.iterdir()) != sorted(inputs) or verify_scope(root) != scope:
            raise ValueError('source/artifact scope changed during custody')
        for path in inputs:
            verify(path)
            if digest(path / 'manifest.json') != hashes[path]:
                raise ValueError('original changed after copy')
        if gpu_census():
            raise ValueError('GPU not empty after custody')
        source_binding = verify_closure_sources(closure, source_manifest_sha256)
        receipt = dict(packet='R9-W', backup_verified=True, capture_count=len(inputs), captures=copies,
            copy_only=True, independent_storage_replication=False, final_gpu_census=[],
            closure_source_binding=source_binding, **scope)
        write_json(backup / 'BACKUP_RECEIPT.json', receipt)
        official = dict(receipt, backup=str(backup), receipt_sha256=digest(backup / 'BACKUP_RECEIPT.json'))
        write_json(backup / official_path.name, official)
        _publish_record(official_path, official, digest(backup / official_path.name))
        print(json.dumps(dict(backup_verified=True, captures=len(inputs),
            runtime_sources=scope['runtime_sources'],
            unchanged_runtime_sources=scope['preexisting_runtime_sources_unchanged'], final_gpu_census=[])))


if __name__ == '__main__':
    main()
