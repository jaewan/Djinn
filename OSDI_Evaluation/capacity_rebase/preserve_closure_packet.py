#!/usr/bin/env python3
"""Copy a closed evidence packet to an existing owner-approved backup root.

No deletion, overwrite of an existing destination, or independent-storage claim.
Run only after capture writers have stopped. Sources remain untouched.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

REPO = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--backup-root', type=Path, required=True)
    ap.add_argument('--artifacts', type=Path, required=True)
    ap.add_argument('--file', type=Path, nargs='+', required=True)
    ap.add_argument('--receipt', type=Path, required=True,
                    help='New repository-local pointer to the authoritative backup manifest.')
    a = ap.parse_args()
    root, artifacts = a.backup_root.resolve(), a.artifacts.resolve()
    receipt = a.receipt.resolve()
    assert receipt.is_relative_to(REPO) and not receipt.exists(), 'receipt must be a new local file'
    assert root.is_dir() and root.name.startswith('djinn_evidence_backup_'), 'use an existing task-specific approved root'
    worktrees = subprocess.check_output(['git', 'worktree', 'list', '--porcelain'], cwd=REPO, text=True)
    assert all(not root.is_relative_to(Path(line[9:]).resolve())
               for line in worktrees.splitlines() if line.startswith('worktree ')), 'backup is inside a worktree'
    assert artifacts.is_dir() and artifacts.is_relative_to(REPO) and artifacts != REPO
    source = sorted(set([p.resolve() for p in a.file] +
                        [p for p in artifacts.rglob('*') if p.is_file()]))
    assert all(p.is_file() and p.is_relative_to(REPO) and not p.is_symlink() for p in source)
    destination = Path(tempfile.mkdtemp(prefix='closure_20260906_', dir=root))
    record = dict(status='COPYING', source_root=str(REPO), artifacts=str(artifacts),
                  destination=str(destination), started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  protection='Same-disk copy outside worktrees; not independent storage.', files=[])
    try:
        for src in source:
            relative = src.relative_to(REPO)
            expected = digest(src)
            dst = destination/relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            assert digest(dst) == expected == digest(src), f'copy mismatch or changing source: {relative}'
            record['files'].append(dict(path=str(relative), size=dst.stat().st_size, sha256=expected))
        metadata = {
            'head.txt': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO),
            'worktree_status.txt': subprocess.check_output(['git', 'status', '--short'], cwd=REPO),
            'tracked.patch': subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO),
            'worktrees.txt': worktrees.encode(),
        }
        for name, data in metadata.items():
            dst = destination/name
            dst.write_bytes(data)
            record['files'].append(dict(path=name, size=len(data), sha256=digest(dst), generated_metadata=True))
        # The receipt is a pointer, not its own PASS assertion. The linked
        # manifest remains authoritative even if a later write fails.
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps(dict(destination=str(destination),
            authoritative_manifest=str(destination/'MANIFEST.json'),
            instruction='Read the manifest status and verify its file hashes.',
            protection=record['protection']), indent=2))
        dst = destination/receipt.relative_to(REPO)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(receipt, dst)
        assert digest(receipt) == digest(dst)
        record['files'].append(dict(path=str(receipt.relative_to(REPO)), size=dst.stat().st_size,
                                    sha256=digest(dst), generated_metadata=True))
        record['status'] = 'PASS'
    except BaseException as exc:
        record['status'] = 'FAILED_COPY_PRESERVED'
        record['error'] = repr(exc)
        raise
    finally:
        record['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        (destination/'MANIFEST.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(dict(status=record['status'], destination=str(destination), files=len(record['files']))))


if __name__ == '__main__':
    main()
