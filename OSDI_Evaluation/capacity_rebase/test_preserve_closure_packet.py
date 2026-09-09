"""Copy-only custody checks using a tiny isolated fixture, not real evidence."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

import preserve_closure_packet as backup


@pytest.fixture()
def packet(tmp_path, monkeypatch):
    repo = tmp_path/'repo'
    artifacts = repo/'artifacts'/'packet'
    artifacts.mkdir(parents=True)
    source = repo/'source.py'
    source.write_text('unchanged source')
    (artifacts/'raw.json').write_text('{"raw": true}')
    root = tmp_path/'djinn_evidence_backup_test'
    root.mkdir()
    receipt = artifacts/'backup_receipt.json'
    monkeypatch.setattr(backup, 'REPO', repo)
    monkeypatch.setattr(backup.subprocess, 'check_output', lambda cmd, **kw:
        f'worktree {repo}\n' if cmd[1]=='worktree' else b'identity\n')
    monkeypatch.setattr(sys, 'argv',
        ['preserve', '--backup-root', str(root), '--artifacts', str(artifacts),
         '--file', str(source), '--receipt', str(receipt)])
    return repo, root, receipt, source


def test_copy_manifest_receipt_and_originals(packet):
    repo, root, receipt, source = packet
    backup.main()
    pointer = json.loads(receipt.read_text())
    manifest = json.loads(Path(pointer['authoritative_manifest']).read_text())
    assert manifest['status'] == 'PASS'
    assert source.read_text() == 'unchanged source'
    assert len(manifest['files']) == 7
    for item in manifest['files']:
        path = Path(pointer['destination'])/item['path']
        assert path.stat().st_size == item['size']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256']
    with pytest.raises(AssertionError, match='new local file'):
        backup.main()
    assert len(list(root.iterdir())) == 1, 'retry must not overwrite or start another copy'


def test_corrupted_copy_is_preserved_as_failed_not_pass(packet, monkeypatch):
    _, root, receipt, source = packet
    real = backup.shutil.copy2
    def corrupt(src, dst):
        real(src, dst)
        Path(dst).write_text('corrupted copy')
    monkeypatch.setattr(backup.shutil, 'copy2', corrupt)
    with pytest.raises(AssertionError, match='copy mismatch'):
        backup.main()
    destination = next(root.iterdir())
    assert json.loads((destination/'MANIFEST.json').read_text())['status'] == 'FAILED_COPY_PRESERVED'
    assert source.read_text() == 'unchanged source'
    assert not receipt.exists()
