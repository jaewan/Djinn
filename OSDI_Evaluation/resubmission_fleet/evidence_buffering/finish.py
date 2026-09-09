"""Copy-only R9-Y custody, including failures; not an acquisition source."""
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

ROOT = REPO / 'artifacts/resubmission/20260909_r9y'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def scope():
    before = ROOT / 'prework_v1'
    verify(before)
    manifest = json.loads((before / 'source_manifest.json').read_text())
    originals = {row['original']: row['sha256'] for row in manifest['files']}
    current_runtime = {str(path.resolve()): digest(path) for path in (REPO / 'djinn').rglob('*.py')}
    expected = {path: sha for path, sha in originals.items() if Path(path).is_relative_to(REPO / 'djinn')}
    require(len(current_runtime) == 285 and current_runtime == expected, 'runtime edits outside R9-Y scope')
    changed = sorted(path for path, sha in originals.items() if not Path(path).is_file() or digest(path) != sha)
    require(set(changed) <= {str(REPO / 'DJINN_RESUBMISSION_MASTER_PLAN.md')}, 'pre-existing or R9-X source changed')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    require(head == manifest['head'], 'HEAD changed')
    old = sections((before / 'tracked.patch').read_text())
    current = sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    delta = sorted(path for path in set(old) | set(current) if old.get(path) != current.get(path))
    require(set(delta) <= {'DJINN_RESUBMISSION_MASTER_PLAN.md'}, 'unrelated tracked work changed')
    return dict(head=head, runtime_sources=285, all_runtime_unchanged=True,
        preexisting_sources=len(originals), changed_preexisting=changed,
        tracked_patch_changes=delta, prework_manifest_sha256=digest(before / 'manifest.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backup', type=Path, required=True)
    args = parser.parse_args()
    backup, closure, official = args.backup.resolve(), ROOT / 'closure_v1', HERE / 'CLOSURE_R9Y_20260909.json'
    require(not args.backup.is_symlink() and backup.parent == APPROVED and not backup.exists(),
        'fresh child of approved copy-only destination required')
    require(not closure.exists() and not closure.is_symlink() and not official.exists() and not official.is_symlink(),
        'closure already attempted; inspect/preserve before recovery')
    with resource_locks():
        require(gpu_census() == [], 'GPU not empty before custody')
        before = scope()
        inputs, hashes = sorted(ROOT.iterdir()), {}
        for path in inputs:
            require(path.is_dir() and not path.is_symlink(), 'unexpected artifact root member')
            verify(path)
            hashes[path] = digest(path / 'manifest.json')
        capture(closure, extra=[*HERE.glob('*.py'), *HERE.glob('*.md')])
        write_json(closure / 'closure.json', dict(packet='R9-Y', scope=before,
            inputs=[dict(path=str(path), manifest_sha256=hashes[path]) for path in inputs],
            backup=str(backup), copy_only=True, scientific_success_inferred=False,
            independent_storage_replication=False))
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
            copies.append(dict(source=str(path), copy=str(destination), manifest_sha256=hashes[path]))
        require(sorted(ROOT.iterdir()) == sorted(inputs) and scope() == before, 'source/artifact changed during custody')
        for path in inputs:
            verify(path)
            require(digest(path / 'manifest.json') == hashes[path], 'original changed after copying')
        binding = verify_closure_sources(closure, source_sha)
        require(gpu_census() == [], 'GPU not empty after custody')
        receipt = dict(packet='R9-Y', backup_verified=True, backup=str(backup),
            capture_count=len(inputs), captures=copies, scope=before, copy_only=True,
            independent_storage_replication=False, final_gpu_census=[], closure_source_binding=binding)
        write_json(backup / 'BACKUP_RECEIPT.json', receipt)
        receipt['backup_receipt_sha256'] = digest(backup / 'BACKUP_RECEIPT.json')
        verify_closure_sources(closure, source_sha)
        write_json(backup / official.name, receipt)
        _publish_record(official, receipt, digest(backup / official.name))
        print(json.dumps(dict(captures=len(inputs), backup=str(backup), all_runtime_unchanged=True)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
