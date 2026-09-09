"""Verify bounded repair scope and copy-only custody, including failed captures."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import qualify_repair as run
from fleet_common import capture, digest, seal, verify, write_json
# fleet_common adds continuation helpers to sys.path; the fleet closer requires
# its own same-named close_packet module, not continuation/close_packet.py.
sys.path.insert(0, str(run.FLEET))
from close_r9s import APPROVED, resource_locks, gpu_census, _publish_record

HERE, ROOT, REPO = run.HERE, run.ROOT, run.REPO
ALLOWED_RUNTIME = {
    'djinn/server/state_program_effects.py', 'djinn/server/state_program_executor.py',
    'djinn/server/subgraph_executor.py', 'djinn/server/server.py',
    'djinn/server/persistent_state_store.py', 'djinn/core/persistent_state.py',
}
MASTER = 'DJINN_RESUBMISSION_MASTER_PLAN.md'


def segments(data):
    parts = re.split(r'(?=^diff --git )', data, flags=re.M)
    result = {}
    for part in parts:
        if not part.strip():
            continue
        line = part.splitlines()[0]
        found = re.fullmatch(r'diff --git a/(.+) b/\1', line)
        run.require(found is not None, 'unhandled tracked patch header')
        run.require(found.group(1) not in result, 'duplicate tracked patch path')
        result[found.group(1)] = part
    return result


def scope():
    pre = ROOT / 'prework_v1'
    verify(pre)
    source = run.read(pre / 'source_manifest.json')
    run.require(source['head'] == subprocess.check_output(['git','rev-parse','HEAD'], cwd=REPO,text=True).strip(),
        'HEAD changed during bounded repair')
    old = {row['original']:row['sha256'] for row in source['files']}
    runtime = {str(path):digest(path) for path in (REPO/'djinn').rglob('*.py')}
    old_runtime = {name:sha for name,sha in old.items() if Path(name).is_relative_to(REPO/'djinn')}
    changed_runtime = {str(Path(name).relative_to(REPO)) for name in set(runtime)|set(old_runtime)
        if runtime.get(name) != old_runtime.get(name)}
    run.require(changed_runtime == ALLOWED_RUNTIME, 'runtime changes outside exact six-file scope')
    permitted = {str(REPO/name) for name in ALLOWED_RUNTIME | {MASTER}}
    permitted.add(str(HERE/'test_cancellation_guard.py'))
    changed_old = [name for name,sha in old.items() if not Path(name).is_file() or digest(name) != sha]
    run.require(set(changed_old) <= permitted, 'unrelated captured source changed')
    before = segments((pre/'tracked.patch').read_text())
    after = segments(subprocess.check_output(['git','diff','HEAD'],cwd=REPO,text=True))
    tracked = {name for name in set(before)|set(after) if before.get(name) != after.get(name)}
    run.require(tracked <= ALLOWED_RUNTIME | {MASTER}, 'unrelated tracked edit changed')
    return dict(head=source['head'], runtime_sources=len(runtime),
        changed_runtime=sorted(changed_runtime), changed_preexisting=sorted(changed_old),
        changed_tracked_patch_paths=sorted(tracked),
        prework_manifest_sha256=digest(pre/'manifest.json'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backup',type=Path,required=True)
    parser.add_argument('--cpu-gate',type=Path,required=True)
    parser.add_argument('--gpu-capture',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    args=parser.parse_args()
    backup=args.backup.resolve()
    official=HERE/'CLOSURE_C3_REPAIR_20260909.json'
    closure=ROOT/'closure_v1'
    run.require(not args.backup.is_symlink() and backup.parent==APPROVED and not backup.exists(),
        'fresh approved copy-only backup required')
    run.require(not closure.exists() and not official.exists(),'inspect existing closure; never overwrite')
    with resource_locks():
        run.require(gpu_census()==[], 'GPU must be empty before closure')
        frozen=run.freeze()
        run.gate(args.cpu_gate,frozen,'cpu')
        run.gate(args.gpu_capture,frozen,'gpu')
        audit=run.gate(args.audit,frozen,'audit')
        run.require(audit['cpu_manifest_sha256']==digest(args.cpu_gate/'manifest.json')
            and audit['gpu_manifest_sha256']==digest(args.gpu_capture/'manifest.json'),
            'audit/gate identity differs')
        before=scope()
        inputs=sorted(ROOT.iterdir())
        hashes={}
        for path in inputs:
            run.require(path.is_dir() and not path.is_symlink(),'unexpected root member')
            verify(path)
            hashes[path]=digest(path/'manifest.json')
        capture(closure,extra=run.sources()+[HERE/'RESULTS_C3_REPAIR_20260909.md'])
        write_json(closure/'closure.json',dict(scope=before, scientific_scope='bounded validity only',
            audit_manifest_sha256=digest(args.audit/'manifest.json'),
            backup=str(backup), copy_only=True, independent_storage_replication=False))
        seal(closure)
        inputs.append(closure)
        hashes[closure]=digest(closure/'manifest.json')
        backup.mkdir()
        copies=[]
        for path in inputs:
            verify(path)
            run.require(digest(path/'manifest.json')==hashes[path],'source drift before copy')
            target=backup/path.name
            shutil.copytree(path,target)
            verify(target)
            run.require(digest(target/'manifest.json')==hashes[path],'copy differs')
            copies.append(dict(source=str(path),copy=str(target),manifest_sha256=hashes[path]))
        run.require(sorted(ROOT.iterdir())==sorted(inputs) and scope()==before
            and run.freeze()==frozen, 'scope/source/root changed during custody')
        for path in inputs:
            verify(path)
            run.require(digest(path/'manifest.json')==hashes[path],'original changed after copying')
        for entry in run.read(closure/'source_manifest.json')['files']:
            run.require(digest(entry['original'])==entry['sha256'],'closure source changed')
        run.require(gpu_census()==[], 'GPU not empty after custody')
        receipt=dict(packet='C3-bounded-repair',backup_verified=True,backup=str(backup),
            capture_count=len(inputs),captures=copies,scope=before,copy_only=True,
            independent_storage_replication=False,final_gpu_census=[],
            closure_manifest_sha256=hashes[closure])
        write_json(backup/'BACKUP_RECEIPT.json',receipt)
        receipt['backup_receipt_sha256']=digest(backup/'BACKUP_RECEIPT.json')
        write_json(backup/official.name,receipt)
        _publish_record(official,receipt,digest(backup/official.name))
        print(json.dumps(dict(captures=len(inputs),backup=str(backup),scope=before)))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
