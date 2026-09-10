import copy
import json
import sys
from pathlib import Path
import pytest
from ..retirement.test_protocol import scope_fixture
from ..retirement import protocol as legacy
from .. import guard
from OSDI_Evaluation.resubmission_replay.campaign_readiness.retirement_owned import protocol as p
from OSDI_Evaluation.resubmission_replay.campaign_readiness.retirement_owned import service, reduce


@pytest.mark.parametrize('fault', [None, 'legacy', 'hash', 'mutable', 'missing', 'extra', 'resource', 'trace'])
def test_versioned_scope(tmp_path, fault):
    old = scope_fixture(tmp_path)
    spec = p.upgrade(old)
    assert p.legacy(spec) == old
    if fault == 'legacy': spec = old
    elif fault == 'hash': spec['output_evidence']['hash_during_receive'] = False
    elif fault == 'mutable': spec['output_evidence']['concurrency'] = 0
    elif fault == 'missing': spec.pop('output_evidence')
    elif fault == 'extra': spec['unqualified'] = True
    elif fault == 'resource': spec['device_limit_bytes'] += 1
    elif fault == 'trace': spec['trace'].reverse()
    if fault:
        with pytest.raises((ValueError, KeyError)): p.validate_scope(spec)
    else:
        assert p.validate_scope(spec) is spec
        with pytest.raises(ValueError): legacy.validate_scope(spec)


def test_experiment_hashes_and_order(tmp_path):
    specs = {mode: p.upgrade(scope_fixture(tmp_path, mode)) for mode in p.MODES}
    root = tmp_path / 'fresh'
    experiment = p.make_experiment(root, specs)
    p.validate_experiment(experiment)
    assert [r['name'] for r in experiment['entries']] == list(p.ORDER)
    assert all(r['scope_sha256'] == p.fingerprint(specs[r['mode']]) for r in experiment['entries'])
    experiment['entries'].reverse()
    with pytest.raises(ValueError): p.validate_experiment(experiment)


@pytest.mark.parametrize('fault', [None, 'module', 'role', 'scope', 'flag', 'extra'])
def test_guard_binds_new_lane(tmp_path, monkeypatch, fault):
    spec = p.upgrade(scope_fixture(tmp_path))
    path = tmp_path / 'scope.json'
    path.write_text(json.dumps(spec))
    monkeypatch.setattr(p, 'load_scope', lambda path: p.validate_scope(p.read(path)))
    command = [sys.executable, '-B', '-m', service.MODULE, 'public', '--scope', str(path),
               '--out', str(tmp_path / 'run'), '--i-have-gpu-approval']
    if fault == 'module': command[3] = service.old.MODULE
    elif fault == 'role': command[4] = 'client'
    elif fault == 'scope': command[6] += '.other'
    elif fault == 'flag': command[-1] = '--skip-guard'
    elif fault == 'extra': command.append('--unsafe')
    if fault:
        with pytest.raises(ValueError): guard.validate_launch('retirement_owned', path, command)
    else:
        _, binding = guard.validate_launch('retirement_owned', path, command)
        assert binding['lane'] == 'retirement_owned'
        assert binding['scope_sha256'] == p.fingerprint(spec)


def test_service_installs_and_restores_exact_adapters(monkeypatch):
    old = service.old
    saved = old.p, old.MODULE, old.raw_responses, old.source_files
    def fail(argv):
        assert old.p is p and old.MODULE == service.MODULE
        assert old.raw_responses is service.owned_responses
        names = {str(v) for v in old.source_files()}
        assert str(Path(service.__file__)) in names
        assert any(v.endswith('/retirement/owned_capture.py') for v in names)
        raise RuntimeError('startup')
    monkeypatch.setattr(old, 'main', fail)
    with pytest.raises(RuntimeError): service.main([])
    assert (old.p, old.MODULE, old.raw_responses, old.source_files) == saved


def test_reader_requires_owned_loader_and_captures_dependencies(monkeypatch):
    old = reduce.old
    saved = old.p, old.MODULE, old.raw_wire_loader
    def fail(argv, extra_sources):
        assert old.p is p and old.MODULE == service.MODULE
        assert old.raw_wire_loader is reduce.owned_reduce.owned_wire_loader
        assert Path(reduce.__file__) in extra_sources
        assert Path(reduce.owned_reduce.__file__) in extra_sources
        raise RuntimeError('read')
    monkeypatch.setattr(old, 'main', fail)
    with pytest.raises(RuntimeError): reduce.main([])
    assert (old.p, old.MODULE, old.raw_wire_loader) == saved
