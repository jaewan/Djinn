"""CPU controls for R9-V source/prerequisite and selected-command binding."""
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('r9v_selected_runner', HERE / 'run.py')
RUN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUN)


def captured(path, data, filename='result.json'):
    path.mkdir()
    RUN.write_json(path / filename, data)
    RUN.seal(path)
    return path


def test_missing_cpu_gate_refuses():
    with pytest.raises(ValueError, match='requires'):
        RUN.checked_cpu(None, {})


@pytest.mark.parametrize('passed', [False, None, 1, 'true'])
def test_cpu_gate_requires_actual_boolean_pass(tmp_path, passed):
    gate = captured(tmp_path / 'cpu', dict(passed=passed, frozen_sources={'a.py': 'abc'}))
    with pytest.raises(ValueError, match='failed or stale'):
        RUN.checked_cpu(gate, {'a.py': 'abc'})


def test_cpu_gate_requires_identical_source_inventory(tmp_path):
    gate = captured(tmp_path / 'cpu', dict(passed=True, frozen_sources={'a.py': 'abc'}))
    assert RUN.checked_cpu(gate, {'a.py': 'abc'}) == RUN.digest(gate / 'manifest.json')
    for current in ({'a.py': 'changed'}, {'a.py': 'abc', 'new.py': 'def'}, {}):
        with pytest.raises(ValueError, match='failed or stale'):
            RUN.checked_cpu(gate, current)


def prerequisite(tmp_path, stage='flat_cached_exit', frozen=None, flags=None, wrong_hash=False):
    frozen = {'a.py': 'abc'} if frozen is None else frozen
    source = captured(tmp_path / 'source', dict(stage=stage, frozen_sources=frozen))
    return captured(tmp_path / 'audit', dict(source_capture=str(source),
        source_manifest_sha256='wrong' if wrong_hash else RUN.digest(source / 'manifest.json'),
        selected_next_stage_flags=flags or {'allow_flat_explicit_release': True}), 'reduction.json')


def test_baseline_exception_requires_explicit_independent_gate(tmp_path):
    gate = prerequisite(tmp_path)
    result = RUN.checked_previous(gate, 'flat_explicit_release', {'a.py': 'abc'})
    assert result['source_capture'] == str(tmp_path / 'source')
    assert result['audit_manifest'] == RUN.digest(gate / 'manifest.json')


@pytest.mark.parametrize('flag', [False, None, 1, 'true'])
def test_baseline_body_success_alone_does_not_grant_next_stage(tmp_path, flag):
    gate = prerequisite(tmp_path, flags={'allow_flat_explicit_release': flag})
    with pytest.raises(ValueError, match='next-stage gate'):
        RUN.checked_previous(gate, 'flat_explicit_release', {'a.py': 'abc'})


@pytest.mark.parametrize('stage', ['pressure', 'leaf_explicit_release', 'flat_explicit_release'])
def test_changed_arm_cannot_substitute_a_different_prerequisite(tmp_path, stage):
    gate = prerequisite(tmp_path, stage=stage)
    with pytest.raises(ValueError, match='wrong prior stage'):
        RUN.checked_previous(gate, 'flat_explicit_release', {'a.py': 'abc'})


def test_prior_source_change_requires_new_selection_not_silent_rerun(tmp_path):
    gate = prerequisite(tmp_path)
    with pytest.raises(ValueError, match='changed source'):
        RUN.checked_previous(gate, 'flat_explicit_release', {'a.py': 'different'})


def test_prior_manifest_binding_is_enforced(tmp_path):
    gate = prerequisite(tmp_path, wrong_hash=True)
    with pytest.raises(ValueError, match='no longer binds'):
        RUN.checked_previous(gate, 'flat_explicit_release', {'a.py': 'abc'})


def test_leaf_gate_requires_fully_qualified_flat_release_flag(tmp_path):
    gate = prerequisite(tmp_path, stage='flat_explicit_release',
        flags={'allow_leaf_explicit_release': True})
    assert RUN.checked_previous(gate, 'leaf_explicit_release', {'a.py': 'abc'})


@pytest.mark.parametrize('stage,mode,geometry', [
    ('flat_cached_exit', 'baseline_cached_exit', 'flat80'),
    ('flat_explicit_release', 'explicit_cache_release', 'flat80'),
    ('leaf_explicit_release', 'explicit_cache_release', 'kv80_leaves'),
])
def test_exact_host_mode_and_geometry(stage, mode, geometry):
    command = RUN.probe_command(stage, Path('/tmp/selected_acquisition'))
    assert command[command.index('--mode') + 1] == mode
    assert command[command.index('--geometry') + 1] == geometry
    assert command[command.index('--out') + 1] == '/tmp/selected_acquisition'


def test_pressure_has_explicit_unchanged_selected_limits():
    command = RUN.probe_command('pressure', Path('/tmp/selected_acquisition'))
    expected = {'--blocker-images': 4, '--copy-batch-size': 8,
        '--max-live-device-bytes': 40 * 1024**3, '--max-ballast-bytes': 40 * 1024**3,
        '--max-host-bytes': 16 * 1024**3, '--target-shortfall-bytes': 128 * 1024**2,
        '--min-host-available-bytes': 8 * 1024**3,
        '--tolerance-bytes': 32 * 1024**2}
    assert all(int(command[command.index(flag) + 1]) == value for flag, value in expected.items())
    assert command[-1] == '--execute'
    assert '--safety-margin' not in command
