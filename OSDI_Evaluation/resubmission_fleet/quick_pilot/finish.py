"""Copy-only custody for the bounded R9-T packet, including failed diagnostics."""
import argparse
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
# Import the fleet closer before fleet_common adds continuation helpers to
# sys.path: both directories contain a module named close_packet.
from close_r9s import APPROVED, resource_locks, gpu_census, verify_scope, _publish_record
from fleet_common import REPO, capture, digest, seal, verify, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--backup', type=Path, required=True)
    args = parser.parse_args()
    root, backup = args.root.resolve(), args.backup.resolve()
    if args.root.is_symlink() or root != REPO/'artifacts/resubmission/20260909_r9t':
        raise ValueError('only the named R9-T packet is in scope')
    if args.backup.is_symlink() or backup.exists() or backup.parent != APPROVED:
        raise ValueError('backup must be a fresh child of the owner-approved destination')
    record = HERE/'CLOSURE_R9T_20260909.json'
    if record.exists() or record.is_symlink():
        raise ValueError('official R9-T closure record already exists')
    with resource_locks():
        if gpu_census():
            raise RuntimeError('GPU must be empty before custody')
        scope = verify_scope(REPO/'artifacts/resubmission/20260908_r9s/fixtures_v1')
        inputs = sorted(root.iterdir())
        initial = {}
        for path in inputs:
            if path.is_symlink() or not path.is_dir():
                raise ValueError('unexpected R9-T artifact-root entry')
            verify(path)
            initial[path] = digest(path/'manifest.json')
        closure = capture(root/'closure_v1', extra=[*HERE.glob('*.py'), *HERE.glob('*.md')])
        write_json(closure/'closure.json', dict(packet='R9-T', **scope,
            inputs=[dict(path=str(p),manifest_sha256=digest(p/'manifest.json')) for p in inputs],
            backup_destination=str(backup), copy_only=True, independent_storage_replication=False,
            scientific_pass_inferred=False))
        seal(closure)
        inputs.append(closure)
        initial[closure] = digest(closure/'manifest.json')
        backup.mkdir()
        copied=[]
        for source in inputs:
            verify(source)
            destination=backup/source.name
            shutil.copytree(source,destination)
            verify(destination)
            if initial[source] != digest(source/'manifest.json') or initial[source] != digest(destination/'manifest.json'):
                raise ValueError('copy manifest differs')
            copied.append(dict(source=str(source),copy=str(destination),manifest_sha256=digest(destination/'manifest.json')))
        if sorted(root.iterdir()) != sorted(inputs) or verify_scope(REPO/'artifacts/resubmission/20260908_r9s/fixtures_v1') != scope:
            raise ValueError('source/artifact scope changed during backup')
        for source in inputs:
            verify(source)
            if digest(source/'manifest.json') != initial[source]:
                raise ValueError('original capture changed during backup')
        if gpu_census():
            raise RuntimeError('GPU not clean after custody')
        receipt=dict(packet='R9-T', backup_verified=True,capture_count=len(inputs),captures=copied,
            copy_only=True,independent_storage_replication=False,final_gpu_census=[],**scope)
        write_json(backup/'BACKUP_RECEIPT.json',receipt)
        official = dict(receipt,backup=str(backup),receipt_sha256=digest(backup/'BACKUP_RECEIPT.json'))
        write_json(backup/record.name,official)
        _publish_record(record,official,digest(backup/record.name))
        print(json.dumps({k:receipt[k] for k in ('backup_verified','capture_count','runtime_sources_unchanged','final_gpu_census')}))


if __name__ == '__main__':
    main()
