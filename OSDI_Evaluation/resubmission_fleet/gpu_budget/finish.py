"""Copy-only custody of R9-Z and its independent pre-repair C3 diagnostics."""
import argparse
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gpu_budget import run
from evidence_buffering import finish as previous
from evidence_buffering.incumbent import bindings
from close_r9s import APPROVED, resource_locks, gpu_census, _publish_record
from fleet_common import capture, digest, seal, verify, write_json
from public_resource_gate.finish import verify_closure_sources

ROOT = run.ROOT
C3 = run.REPO / 'OSDI_Evaluation/resubmission_composition/c3_boundary'
DIAGNOSTICS = [run.REPO / 'artifacts/resubmission' / ('20260909_c3_boundary_v' + str(i)) for i in (1, 2)]


def scope():
    with bindings(previous, ROOT=ROOT):
        return previous.scope()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backup', type=Path, required=True)
    args = parser.parse_args()
    backup = args.backup.resolve()
    closure, official = ROOT / 'closure_v1', HERE / 'CLOSURE_R9Z_20260909.json'
    run.require(not args.backup.is_symlink() and backup.parent == APPROVED and not backup.exists(),
        'fresh approved copy-only destination required')
    run.require(not closure.exists() and not official.exists(), 'inspect existing custody attempt; never overwrite')
    with resource_locks():
        run.require(gpu_census() == [], 'GPU must be quiescent for source closure')
        before, frozen = scope(), run.freeze()
        root_inputs = sorted(ROOT.iterdir())
        inputs, hashes = root_inputs + DIAGNOSTICS, {}
        run.require(len({path.name for path in inputs}) == len(inputs), 'ambiguous backup names')
        for path in inputs:
            run.require(path.is_dir() and not path.is_symlink(), 'unexpected source capture')
            verify(path)
            hashes[path] = digest(path / 'manifest.json')
        capture(closure, extra=[*HERE.glob('*.py'), *HERE.glob('*.md'), previous.HERE / 'finish.py',
            *[C3 / name for name in ('probe.py', 'test_probe.py', 'README.md')]])
        write_json(closure / 'closure.json', dict(packet='R9-Z', scope=before,
            captures=[dict(path=str(path), manifest_sha256=hashes[path]) for path in inputs],
            backup=str(backup), copy_only=True, scientific_success_inferred=False,
            diagnostics_are_known_defect_reproductions=True, independent_storage_replication=False))
        seal(closure)
        inputs.append(closure)
        hashes[closure] = digest(closure / 'manifest.json')
        source_sha = digest(closure / 'source_manifest.json')
        verify_closure_sources(closure, source_sha)
        backup.mkdir()
        copied = []
        for path in inputs:
            verify(path)
            run.require(digest(path / 'manifest.json') == hashes[path], 'source changed before copy')
            destination = backup / path.name
            shutil.copytree(path, destination)
            verify(destination)
            run.require(digest(destination / 'manifest.json') == hashes[path], 'backup differs')
            copied.append(dict(source=str(path), copy=str(destination), manifest_sha256=hashes[path]))
        run.require(sorted(ROOT.iterdir()) == sorted(root_inputs + [closure])
            and scope() == before and run.freeze() == frozen, 'source changed during custody')
        for path in inputs:
            verify(path)
            run.require(digest(path / 'manifest.json') == hashes[path], 'original changed after copy')
        binding = verify_closure_sources(closure, source_sha)
        run.require(gpu_census() == [], 'GPU not quiescent at final custody')
        receipt = dict(packet='R9-Z', backup_verified=True, backup=str(backup), capture_count=len(inputs),
            captures=copied, scope=before, copy_only=True, independent_storage_replication=False,
            final_gpu_census=[], closure_source_binding=binding)
        write_json(backup / 'BACKUP_RECEIPT.json', receipt)
        receipt['backup_receipt_sha256'] = digest(backup / 'BACKUP_RECEIPT.json')
        verify_closure_sources(closure, source_sha)
        write_json(backup / official.name, receipt)
        _publish_record(official, receipt, digest(backup / official.name))
        print(json.dumps(dict(captures=len(inputs), backup=str(backup), all_runtime_unchanged=True)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
