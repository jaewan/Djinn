"""Verify the bounded R9-U source delta and copy all captures, failures included."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE)]
# Fleet and continuation directories both contain close_packet.py. Resolve the
# fleet closer before fleet_common adds continuation helpers to sys.path.
from close_r9s import APPROVED, resource_locks, gpu_census, _publish_record
from close_packet import sections
from fleet_common import REPO,capture,digest,seal,verify,write_json

RUNTIME_MODIFIED={
    'djinn/server/hybrid_executor.py','djinn/server/server.py',
    'djinn/core/model_execution_serializer.py',
}
RUNTIME_NEW={'djinn/server/generation_projection.py','djinn/server/generation_workspace.py'}


def verify_scope(root):
    before=root/'preintegration_v1'
    verify(before)
    source=json.loads((before/'source_manifest.json').read_text())
    baseline={str(Path(r['original']).relative_to(REPO)):r['sha256'] for r in source['files']
              if Path(r['original']).is_relative_to(REPO/'djinn')}
    current={str(p.relative_to(REPO)):digest(p) for p in (REPO/'djinn').rglob('*.py')}
    if len(baseline)!=283 or set(current)-set(baseline)!=RUNTIME_NEW or set(baseline)-set(current):
        raise ValueError('unexpected runtime file inventory')
    changed={p for p in baseline if baseline[p]!=current[p]}
    if changed!=RUNTIME_MODIFIED:
        raise ValueError('runtime changes differ from selected three seams: '+repr(changed))
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    patch=subprocess.check_output(['git','diff','HEAD'],cwd=REPO,text=True)
    if head!=source['head']:
        raise ValueError('HEAD changed during packet')
    old,new=sections((before/'tracked.patch').read_text()),sections(patch)
    tracked=sorted(p for p in set(old)|set(new) if old.get(p)!=new.get(p))
    if not set(tracked)<=RUNTIME_MODIFIED|{'DJINN_RESUBMISSION_MASTER_PLAN.md'}:
        raise ValueError('unrelated tracked patches changed: '+repr(tracked))
    return dict(head=head,runtime_sources=len(current),preexisting_runtime_sources_unchanged=283-len(changed),
        modified_runtime_paths=sorted(changed),added_runtime_paths=sorted(RUNTIME_NEW),
        tracked_patch_changes=tracked,unrelated_tracked_patches_preserved=True,
        runtime_digests=current,baseline_manifest_sha256=digest(before/'manifest.json'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--backup',type=Path,required=True)
    args=parser.parse_args()
    root,backup=args.root.resolve(),args.backup.resolve()
    if args.root.is_symlink() or root!=REPO/'artifacts/resubmission/20260909_r9u':
        raise ValueError('only the named R9-U packet is in scope')
    if args.backup.is_symlink() or backup.exists() or backup.parent!=APPROVED:
        raise ValueError('backup must be a fresh child of approved destination')
    official_path=HERE/'CLOSURE_R9U_20260909.json'
    if official_path.exists() or official_path.is_symlink():
        raise ValueError('official closure already exists')
    with resource_locks():
        if gpu_census():
            raise ValueError('GPU must be empty before custody')
        scope=verify_scope(root)
        inputs=sorted(root.iterdir())
        initial={}
        for p in inputs:
            if p.is_symlink() or not p.is_dir():
                raise ValueError('unexpected artifact-root entry')
            verify(p)
            initial[p]=digest(p/'manifest.json')
        closure=capture(root/'closure_v1',extra=[*HERE.glob('*.py'),*HERE.glob('*.md'),
            *[REPO/name for name in ('tests/test_generation_projection.py',
                'tests/test_generation_projection_plumbing.py','tests/test_generation_workspace.py')]])
        write_json(closure/'closure.json',dict(packet='R9-U',**scope,backup=str(backup),
            inputs=[dict(path=str(p),manifest_sha256=initial[p]) for p in inputs],
            copy_only=True,independent_storage_replication=False,scientific_success_inferred=False))
        seal(closure)
        inputs.append(closure)
        initial[closure]=digest(closure/'manifest.json')
        backup.mkdir()
        copies=[]
        for p in inputs:
            verify(p)
            if digest(p/'manifest.json')!=initial[p]:
                raise ValueError('input changed during custody')
            copied=backup/p.name
            shutil.copytree(p,copied)
            verify(copied)
            if digest(copied/'manifest.json')!=initial[p]:
                raise ValueError('copied manifest differs')
            copies.append(dict(source=str(p),copy=str(copied),manifest_sha256=initial[p]))
        if sorted(root.iterdir())!=sorted(inputs) or verify_scope(root)!=scope:
            raise ValueError('source/artifact scope changed during custody')
        for p in inputs:
            verify(p)
            if digest(p/'manifest.json')!=initial[p]:
                raise ValueError('original changed after copy')
        if gpu_census():
            raise ValueError('GPU not empty after custody')
        receipt=dict(packet='R9-U',backup_verified=True,capture_count=len(inputs),captures=copies,
            copy_only=True,independent_storage_replication=False,final_gpu_census=[],**scope)
        write_json(backup/'BACKUP_RECEIPT.json',receipt)
        official=dict(receipt,backup=str(backup),receipt_sha256=digest(backup/'BACKUP_RECEIPT.json'))
        write_json(backup/official_path.name,official)
        _publish_record(official_path,official,digest(backup/official_path.name))
        print(json.dumps(dict(backup_verified=True,captures=len(inputs),runtime_sources=scope['runtime_sources'],
                              unchanged_runtime_sources=scope['preexisting_runtime_sources_unchanged'],final_gpu_census=[])))


if __name__=='__main__':
    main()
