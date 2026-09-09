"""Snapshot pilot sources, hash the complete capture set, optionally copy/verify it.

Copy-only. The destination must already be owner-approved; this tool does not
choose independent storage or delete any original. A manifest is not a backup.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

from native_quality import HERE, REPO


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root):
    return {str(p.relative_to(root)):{'size':p.stat().st_size,'sha256':digest(p)}
            for p in sorted(root.rglob('*')) if p.is_file() and p!=root/'MANIFEST.json'}


def verify(root):
    manifest=json.loads((root/'MANIFEST.json').read_text())
    actual=inventory(root)
    if actual!=manifest['files']:raise ValueError('full file set/size/hash mismatch')
    return len(actual)


def runtime_patch(text):
    return [s for s in text.split('diff --git ')[1:] if s.startswith('a/djinn/')]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--verify-only',action='store_true');ap.add_argument('--backup',type=Path)
    ap.add_argument('--baseline-patch',type=Path)
    ap.add_argument('--schema',default='r7-capture/1')
    ap.add_argument('--input',type=Path,action='append',default=[])
    a=ap.parse_args();root=a.root.resolve()
    if a.verify_only:print(json.dumps({'verified_files':verify(root)}));return
    if (root/'MANIFEST.json').exists():raise FileExistsError('capture already sealed; do not overwrite')
    if a.backup and a.backup.exists():raise FileExistsError('backup target already exists')
    src=root/'closure_source';src.mkdir()
    for p in HERE.iterdir():
        if p.is_file():shutil.copy2(p,src/p.name)
    shutil.copy2(REPO/'DJINN_RESUBMISSION_MASTER_PLAN.md',src/'master_plan.md')
    for p in (REPO/'djinn').rglob('*.py'):
        target=src/p.relative_to(REPO);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    # The installed external-connector implementation is part of the evidence,
    # even though dependencies were intentionally isolated from Djinn.
    site=REPO.parent/'.venv-r7-incumbent-complete-py311/lib/python3.11/site-packages'
    selected=[site/'lmcache/integration/vllm',site/'lmcache/v1/multiprocess',
              site/'vllm/v1/core/sched',site/'vllm/v1/core/kv_cache_manager.py',
              site/'vllm/v1/core/block_pool.py',site/'vllm/entrypoints/llm.py']
    for item in selected:
        for p in (item.rglob('*.py') if item.is_dir() else [item]):
            target=src/'incumbent'/p.relative_to(site);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    patch=subprocess.check_output(['git','diff','HEAD'],cwd=REPO,text=True)
    (src/'tracked.patch').write_text(patch)
    (src/'git_status.txt').write_text(subprocess.check_output(['git','status','--short','--untracked-files=normal'],cwd=REPO,text=True))
    inputs=[]
    for i,p in enumerate(a.input):
        target=src/'evidence_inputs'/f'{i:02d}_{p.name}'
        target.parent.mkdir(exist_ok=True);shutil.copy2(p,target)
        inputs.append({'original_path':str(p.resolve()),'copy':str(target.relative_to(root)),
                       'size':p.stat().st_size,'sha256':digest(p)})
    (src/'evidence_inputs.json').write_text(json.dumps(inputs,indent=2))
    first=a.baseline_patch or root/'c2_native_attempt1/executed_source/tracked.patch'
    unchanged=runtime_patch(patch)==runtime_patch(first.read_text())
    (src/'runtime_change_check.json').write_text(json.dumps({'runtime_patch_unchanged_since_first_capture':unchanged},indent=2))
    manifest={'schema':a.schema,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              'files':inventory(root),'scope':'all current files under this packet root, excluding this manifest'}
    (root/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    count=verify(root);receipt={'source':str(root),'verified_files':count,
        'manifest_sha256':digest(root/'MANIFEST.json'),'runtime_patch_unchanged':unchanged}
    if a.backup:
        shutil.copytree(root,a.backup)
        verify(a.backup)
        if digest(a.backup/'MANIFEST.json')!=receipt['manifest_sha256']:raise ValueError('copied manifest mismatch')
        receipt.update(backup=str(a.backup.resolve()),copy_verified=True,independent_storage=False)
    receipt_path=root.parent/(root.name+'_preservation_receipt.json')
    with receipt_path.open('x') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
