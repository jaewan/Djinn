"""CPU-only custody guards; all publication/copy fixtures live in pytest tmp_path."""
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import Mock

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('r9w_finish_under_test', HERE / 'finish.py')
finish = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(finish)

SOURCE_NAMES = (
    'OSDI_Evaluation/resubmission_fleet/public_resource_gate/untracked_helper.py',
    'DJINN_RESUBMISSION_MASTER_PLAN.md',
    'OSDI_Evaluation/resubmission_fleet/public_fleet.py',
    'djinn/server/server.py',
)


def sources(repo):
    originals = []
    for name in SOURCE_NAMES:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('original source\n')
        originals.append(path)
    return originals


def snapshot(out, originals):
    out.mkdir(parents=True)
    rows = []
    for index, original in enumerate(originals):
        target = out / 'executed_source' / str(index)
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(original, target)
        rows.append(dict(original=str(original), file=str(target.relative_to(out)),
                         sha256=finish.digest(target), bytes=target.stat().st_size))
    finish.write_json(out / 'source_manifest.json', dict(files=rows))
    return out


def source_fixture(tmp_path):
    originals = sources(tmp_path / 'repo')
    closure = snapshot(tmp_path / 'closure', originals)
    finish.seal(closure)
    return closure, originals, finish.digest(closure / 'source_manifest.json')


def test_unchanged_current_sources_match_the_sealed_closure(tmp_path):
    closure, originals, binding = source_fixture(tmp_path)
    assert finish.verify_closure_sources(closure, binding) == dict(
        source_manifest_sha256=binding, current_sources_verified=len(originals))
    finish.verify(closure)


@pytest.mark.parametrize('index', range(len(SOURCE_NAMES)), ids=SOURCE_NAMES)
def test_source_edits_fail_even_for_untracked_or_scope_allowed_files(tmp_path, index):
    closure, originals, binding = source_fixture(tmp_path)
    # Same-length bytes make this a content-hash check, not a size-only check.
    originals[index].write_text('modified source\n')
    with pytest.raises(ValueError, match='closure source changed'):
        finish.verify_closure_sources(closure, binding)
    finish.verify(closure)
    assert originals[index].read_text() == 'modified source\n'


def test_missing_original_fails_without_changing_its_captured_copy(tmp_path):
    closure, originals, binding = source_fixture(tmp_path)
    originals[0].unlink()
    with pytest.raises(ValueError, match='closure source missing or replaced'):
        finish.verify_closure_sources(closure, binding)
    finish.verify(closure)


def test_changed_source_manifest_cannot_rebind_current_sources(tmp_path):
    closure, originals, binding = source_fixture(tmp_path)
    originals[0].write_text('modified source\n')
    manifest = closure / 'source_manifest.json'
    value = json.loads(manifest.read_text())
    value['files'][0]['sha256'] = finish.digest(originals[0])
    manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='closure source manifest changed'):
        finish.verify_closure_sources(closure, binding)


def main_fixture(tmp_path, monkeypatch, *, mutate_at=None):
    repo = tmp_path / 'repo'
    originals = sources(repo)
    here = repo / 'OSDI_Evaluation/resubmission_fleet/public_resource_gate'
    root = repo / 'artifacts/resubmission/20260909_r9w'
    prework = root / 'prework_v1'
    prework.mkdir(parents=True)
    finish.write_json(prework / 'retained.json', {'failed_attempt_is_preserved': True})
    finish.seal(prework)
    approved = tmp_path / 'approved'
    approved.mkdir()
    backup = approved / 'fresh_backup'
    scope = dict(runtime_sources=285, preexisting_runtime_sources_unchanged=283)
    monkeypatch.setattr(finish, 'REPO', repo)
    monkeypatch.setattr(finish, 'HERE', here)
    monkeypatch.setattr(finish, 'APPROVED', approved)
    monkeypatch.setattr(finish, 'verify_scope', Mock(return_value=scope))
    locks = Mock(side_effect=nullcontext)
    monkeypatch.setattr(finish, 'resource_locks', locks)

    def mutate():
        originals[0].write_text('modified source\n')

    def fake_capture(path, extra):
        captured = snapshot(path, originals)
        if mutate_at == 'before_copy':
            mutate()
        return captured
    monkeypatch.setattr(finish, 'capture', fake_capture)
    real_copytree = shutil.copytree

    def copying(source, destination, *args, **kwargs):
        copied = real_copytree(source, destination, *args, **kwargs)
        if mutate_at == 'after_copy' and Path(source).name == 'closure_v1':
            mutate()
        return copied
    monkeypatch.setattr(finish.shutil, 'copytree', copying)
    census_calls = []

    def empty_census():
        census_calls.append(None)
        if mutate_at == 'before_receipt' and len(census_calls) == 2:
            mutate()
        return []
    census = Mock(side_effect=empty_census)
    monkeypatch.setattr(finish, 'gpu_census', census)
    published = Mock()
    monkeypatch.setattr(finish, '_publish_record', published)
    monkeypatch.setattr(sys, 'argv', ['finish.py', '--root', str(root), '--backup', str(backup)])
    return root, backup, originals, published, locks, census


@pytest.mark.parametrize('when', ['before_copy', 'after_copy', 'before_receipt'])
def test_each_source_checkpoint_refuses_drift_and_preserves_partial_work(tmp_path, monkeypatch, when):
    root, backup, originals, published, _, _ = main_fixture(tmp_path, monkeypatch, mutate_at=when)
    with pytest.raises(ValueError, match='closure source changed'):
        finish.main()
    published.assert_not_called()
    finish.verify(root / 'prework_v1')
    finish.verify(root / 'closure_v1')
    assert originals[0].read_text() == 'modified source\n'
    assert not (backup / 'BACKUP_RECEIPT.json').exists()
    if when == 'before_copy':
        assert not backup.exists()
    else:
        finish.verify(backup / 'prework_v1')
        finish.verify(backup / 'closure_v1')


def test_unchanged_cpu_fixture_copies_and_records_bound_sources(tmp_path, monkeypatch):
    root, backup, originals, published, _, census = main_fixture(tmp_path, monkeypatch)
    finish.main()
    published.assert_called_once()
    assert census.call_count == 2
    receipt = json.loads((backup / 'BACKUP_RECEIPT.json').read_text())
    assert receipt['closure_source_binding'] == dict(current_sources_verified=len(originals),
        source_manifest_sha256=finish.digest(root / 'closure_v1/source_manifest.json'))
    for name in ['prework_v1', 'closure_v1']:
        finish.verify(root / name)
        finish.verify(backup / name)
        assert finish.digest(root / name / 'manifest.json') == finish.digest(backup / name / 'manifest.json')


def test_existing_unsealed_closure_refuses_before_gpu_or_copy_and_preserves_backup(tmp_path, monkeypatch):
    root, backup, _, published, locks, census = main_fixture(tmp_path, monkeypatch)
    closure = root / 'closure_v1'
    closure.mkdir()
    (closure / 'partial.txt').write_text('retained partial closure\n')
    backup.mkdir()
    (backup / 'partial.txt').write_text('retained partial backup\n')
    with pytest.raises(ValueError, match='preserve it and all partial backups.*Automatic resume is not supported'):
        finish.main()
    assert (closure / 'partial.txt').read_text() == 'retained partial closure\n'
    assert (backup / 'partial.txt').read_text() == 'retained partial backup\n'
    published.assert_not_called()
    locks.assert_not_called()
    census.assert_not_called()
