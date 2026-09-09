"""Real tiny manifests discriminate Y from successful but stale X captures."""
import copy
from pathlib import Path
import sys

import pytest

FLEET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLEET))
from evidence_buffering import run
from fleet_common import digest, identity, seal, write_json


def source_copy(root, original):
    root.mkdir()
    (root / 'copy.py').write_bytes(original.read_bytes())
    frozen = {str(original): digest(original)}
    write_json(root / 'source_manifest.json', {'files': [dict(original=str(original),
        file='copy.py', sha256=digest(original))]})
    return frozen


def cpu_fixture(tmp_path, **overrides):
    original = tmp_path / 'original.py'
    original.write_text('answer = 42\n')
    root = tmp_path / 'cpu'
    frozen = source_copy(root, original)
    write_json(root / 'source_check.json', dict(unchanged=True, changed=[]))
    write_json(root / 'result.json', dict(packet='R9-Y', stage='cpu', returncode=0,
        passed=True, frozen_sources=frozen, prerequisites=dict(qualified=True), **overrides))
    seal(root)
    return root, frozen


def rewrite(root, name, change):
    value = run.read(root / name)
    change(value)
    (root / name).unlink()
    write_json(root / name, value)
    (root / 'manifest.json').unlink()
    seal(root)


def test_cpu_positive_and_identity(tmp_path):
    root, frozen = cpu_fixture(tmp_path)
    assert run.cpu_gate(root, frozen)['manifest_sha256'] == digest(root / 'manifest.json')
    with pytest.raises(ValueError):
        run.cpu_gate(root, {key: 'f' * 64 for key in frozen})


@pytest.mark.parametrize('field,value', [('packet', 'R9-X'), ('passed', False),
    ('returncode', False), ('returncode', 2), ('stage', 'djinn_park'), ('prerequisites', {})])
def test_qualifying_cpu_cannot_be_asserted_only(tmp_path, field, value):
    root, frozen = cpu_fixture(tmp_path)
    rewrite(root, 'result.json', lambda row: row.update({field: value}))
    with pytest.raises(ValueError):
        run.cpu_gate(root, frozen)


def test_preserved_failure_and_source_corruption_refuse(tmp_path):
    root, frozen = cpu_fixture(tmp_path)
    (root / 'copy.py').write_text('changed\n')
    with pytest.raises(ValueError):
        run.cpu_gate(root, frozen)


def test_only_selected_order(tmp_path):
    assert run.previous_gate(None, 'djinn_park', {}) is None
    for path, arm in ((tmp_path, 'djinn_park'), (None, 'incumbent_lmcache'), (None, 'incumbent_none')):
        with pytest.raises(ValueError):
            run.previous_gate(path, arm, {})


def prior_fixture(tmp_path, monkeypatch):
    cpu, frozen = cpu_fixture(tmp_path)
    original = Path(next(iter(frozen)))
    root = tmp_path / 'acquisition'
    source_copy(root, original)
    cpu_gate = run.cpu_gate(cpu, frozen)
    attempt = dict(arm='djinn_park', capture_id=root.name, run_id=root.name,
        command=['actual', 'command'], source_lock_sha256=identity(frozen), timings_reused_from=None)
    write_json(root / 'result.json', dict(packet='R9-Y', stage='djinn_park', arm='djinn_park',
        frozen_sources=frozen, cpu_gate=cpu_gate, command=attempt['command'], monitor={'actual': True}))
    write_json(root / 'attempt.json', attempt)
    write_json(root / 'source_check.json', dict(unchanged=True, changed=[]))
    write_json(root / 'worker.status.json', {'actual': True})
    (root / 'worker.events.jsonl').write_text('{}\n')
    seal(root)
    audit = tmp_path / 'audit'
    source_copy(audit, original)
    parts = {key: dict(valid=True) for key in ('monitor', 'output', 'lifecycle', 'execution',
        'shutdown', 'owner_files', 'processes', 'endpoints', 'evidence')}
    write_json(audit / 'reduction.json', dict(schema='r9y-cell-audit/1', arm='djinn_park', qualified=True,
        failures=[], source_manifests_verified=True, frozen_sources=frozen,
        source_capture=str(root), source_manifest_sha256=digest(root / 'manifest.json'),
        attempt=attempt, parts=parts, source_manifests={str(root): digest(root / 'manifest.json')}))
    seal(audit)
    monkeypatch.setattr(run, 'ROOT', tmp_path)
    import resource_lifecycle.audit as resource_audit
    monkeypatch.setattr(resource_audit, 'monitor_facts', lambda status, events: {'monitor_valid': True})
    return audit, root, frozen


def test_real_seal_predecessor_positive_control(tmp_path, monkeypatch):
    audit, root, frozen = prior_fixture(tmp_path, monkeypatch)
    got = run.previous_gate(audit, 'incumbent_lmcache', frozen)
    assert got['capture'] == str(root) and got['audit_manifest_sha256'] == digest(audit / 'manifest.json')


@pytest.mark.parametrize('mutation', [
    lambda r: r.update(schema='r9x-cell-audit/1'),
    lambda r: r.update(arm='incumbent_lmcache'),
    lambda r: r.update(qualified=False),
    lambda r: r.update(failures=['known failure']),
    lambda r: r.update(source_manifests_verified=False),
    lambda r: r['parts'].pop('evidence'),
    lambda r: r['parts']['lifecycle'].update(valid=False),
    lambda r: r['attempt'].update(timings_reused_from='R9-X'),
    lambda r: r.update(source_manifest_sha256='0' * 64),
])
def test_predecessor_mutations_refuse(tmp_path, monkeypatch, mutation):
    audit, _, frozen = prior_fixture(tmp_path, monkeypatch)
    rewrite(audit, 'reduction.json', mutation)
    with pytest.raises(ValueError):
        run.previous_gate(audit, 'incumbent_lmcache', frozen)


def test_foreign_capture_and_unbound_monitor_refuse(tmp_path, monkeypatch):
    audit, root, frozen = prior_fixture(tmp_path, monkeypatch)
    import resource_lifecycle.audit as resource_audit
    monkeypatch.setattr(resource_audit, 'monitor_facts', lambda *a: {'monitor_valid': False})
    with pytest.raises(ValueError):
        run.previous_gate(audit, 'incumbent_lmcache', frozen)
    monkeypatch.setattr(run, 'ROOT', tmp_path / 'other')
    with pytest.raises(ValueError):
        run.previous_gate(audit, 'incumbent_lmcache', frozen)
