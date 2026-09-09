"""Fail-closed source/CPU/predecessor gates, with real tiny sealed files."""
import copy
import importlib.util
from pathlib import Path
import sys

import pytest

FLEET = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FLEET), str(FLEET / 'small_matched')]
from small_matched import run
from fleet_common import digest, seal, write_json


def make_cpu(tmp_path, *, returned=0, passed=True, changed=False, failure=False):
    source = tmp_path / 'original.py'
    source.write_text('x = 1\n')
    capture = tmp_path / 'cpu'
    capture.mkdir()
    (capture / 'copy.py').write_bytes(source.read_bytes())
    frozen = {str(source): digest(source)}
    write_json(capture / 'source_manifest.json', {'files': [
        {'original': str(source), 'file': 'copy.py', 'sha256': digest(source)}]})
    write_json(capture / 'source_check.json', {'unchanged': not changed, 'changed': ['original.py'] if changed else []})
    write_json(capture / 'result.json', {'stage': 'cpu', 'returncode': returned, 'passed': passed,
        'frozen_sources': frozen, 'prerequisites': {'qualified': True}})
    if failure:
        write_json(capture / 'failure.json', {'error': 'failed'})
    seal(capture)
    return capture, frozen


def test_actual_cpu_and_freeze_bind(tmp_path):
    capture, frozen = make_cpu(tmp_path)
    assert run.cpu_gate(capture, frozen)['manifest_sha256'] == digest(capture / 'manifest.json')


@pytest.mark.parametrize('kwargs', [{'returned': 1}, {'returned': False}, {'passed': False}, {'changed': True}, {'failure': True}])
def test_failed_or_changed_cpu_cannot_grant_execution(tmp_path, kwargs):
    capture, frozen = make_cpu(tmp_path, **kwargs)
    with pytest.raises(ValueError):
        run.cpu_gate(capture, frozen)


def test_stale_freeze_refuses_even_passing_cpu(tmp_path):
    capture, frozen = make_cpu(tmp_path)
    stale = {key: 'f' * 64 for key in frozen}
    with pytest.raises(ValueError):
        run.cpu_gate(capture, stale)


def test_captured_source_corruption_refuses(tmp_path):
    capture, frozen = make_cpu(tmp_path)
    (capture / 'copy.py').write_text('x = 2\n')
    with pytest.raises(ValueError):
        run.cpu_gate(capture, frozen)


def test_first_arm_cannot_import_prior_and_second_cannot_omit(tmp_path):
    assert run.previous_gate(None, 'djinn_park', {}) is None
    with pytest.raises(ValueError):
        run.previous_gate(tmp_path, 'djinn_park', {})
    with pytest.raises(ValueError):
        run.previous_gate(None, 'incumbent_lmcache', {})


def test_source_manifest_duplicates_and_escape_rejected(tmp_path):
    capture, frozen = make_cpu(tmp_path)
    original = next(iter(frozen))
    row = {'original': original, 'file': 'copy.py', 'sha256': frozen[original]}
    for rows in ([row, row], [dict(row, file='../original.py')], []):
        (capture / 'source_manifest.json').unlink()
        write_json(capture / 'source_manifest.json', {'files': rows})
        with pytest.raises(ValueError):
            run.source_bound(capture, frozen)


def test_only_real_single_a40_device(monkeypatch):
    monkeypatch.setattr(run.subprocess, 'check_output', lambda *a, **k: 'NVIDIA A40, GPU-test, 45518\n')
    assert run.device_record()['total_bytes'] == 45518 * 2**20
    for raw in ('NVIDIA H100, GPU-test, 81000\n', 'NVIDIA A40, a, 45518\nNVIDIA A40, b, 45518\n', ''):
        monkeypatch.setattr(run.subprocess, 'check_output', lambda *a, **k: raw)
        with pytest.raises(ValueError):
            run.device_record()


def test_no_source_count_substitutes_for_content(tmp_path):
    capture, frozen = make_cpu(tmp_path)
    assert run.source_bound(capture, frozen)
    with pytest.raises(ValueError):
        run.source_bound(capture, {str(tmp_path / 'not_the_source.py'): next(iter(frozen.values()))})


def test_auditor_revision_does_not_relabel_execution_identity():
    path = str(run.HERE / 'reduce.py')
    old, new = {path: 'a' * 64}, {path: 'b' * 64}
    result = run.source_compatibility(old, new)
    assert result['valid'] and result['changed_verification_paths'] == [path]
    assert result['original_source_lock_sha256'] != result['current_source_lock_sha256']


@pytest.mark.parametrize('path', [run.HERE / 'public_arm.py', run.HERE / 'incumbent.py',
    run.HERE / 'PROTOCOL_R9X.md', run.FLEET / 'quick_pilot/monitor.py', run.REPO / 'djinn/server/server.py'])
def test_auditor_revision_cannot_hide_runtime_protocol_or_monitor_edits(path):
    with pytest.raises(ValueError):
        run.source_compatibility({str(path): 'a' * 64}, {str(path): 'b' * 64})


def test_auditor_revision_cannot_hide_added_sources():
    path = str(run.HERE / 'reduce.py')
    with pytest.raises(ValueError):
        run.source_compatibility({path: 'a' * 64}, {path: 'b' * 64, '/extra': 'c' * 64})


@pytest.mark.parametrize('old,new,allowed', [
    ('import socket', 'import socket as replaced_socket', False),
    ("ARMS = ('djinn_park', 'incumbent_lmcache', 'incumbent_none')",
     "ARMS = ('incumbent_none', 'djinn_park', 'incumbent_lmcache')", False),
    ('Config(timeout=1500)', 'Config(timeout=1501)', False),
    ("paths = [*[HERE / name for name in LOCAL_FILES]",
     "paths = [*[HERE / name for name in LOCAL_FILES[1:]]", False),
    ("'CPU capture failed or stale'", "'changed CPU gate message'", False),
    ('raise SystemExit(main())', 'raise SystemExit(0)', False),
    ("'wrong/unqualified/stale predecessor'", "'revised predecessor message'", True),
])
def test_runner_revision_protects_whole_acquisition_environment(tmp_path, monkeypatch, old, new, allowed):
    current = tmp_path / 'current'
    current.mkdir()
    capture = tmp_path / 'capture'
    capture.mkdir()
    original = Path(run.__file__).read_text()
    assert old in original and old != new
    (current / 'run.py').write_text(original.replace(old, new))
    (capture / 'run.py').write_text(original)
    write_json(capture / 'source_manifest.json', {'files': [
        {'original': str(current / 'run.py'), 'file': 'run.py'}]})
    monkeypatch.setattr(run, 'HERE', current)
    if allowed:
        assert run.runner_body_unchanged(capture)
    else:
        with pytest.raises(ValueError, match='acquisition/environment/source-selection'):
            run.runner_body_unchanged(capture)


def observer_revision(monkeypatch):
    worker = str(run.HERE / 'incumbent.py')
    tests = str(run.HERE / 'test_incumbent.py')
    serializer, dispatch = '/selected/vllm/serial_utils.py', '/selected/vllm/import_utils.py'
    old = {worker: 'a' * 64, tests: 'b' * 64, '/selected/runtime.py': 'c' * 64}
    new = {**old, worker: 'd' * 64, tests: 'e' * 64, serializer: 'f' * 64, dispatch: '1' * 64}
    monkeypatch.setattr(run, 'BASELINE_OBSERVER_REVISION', {
        worker: (old[worker], new[worker]), tests: (old[tests], new[tests])})
    monkeypatch.setattr(run, 'BASELINE_OBSERVER_ADDITIONS', {serializer: new[serializer], dispatch: new[dispatch]})
    return old, new


def test_exact_reviewed_observer_revision_preserves_only_earlier_djinn(monkeypatch):
    old, new = observer_revision(monkeypatch)
    result = run.source_compatibility(old, new, acquisition_arm='djinn_park')
    assert result['nonexecuted_baseline_revision']['original_acquisition_arm'] == 'djinn_park'
    assert result['inner_arms_runtime_protocol_monitor_dependencies_unchanged'] is False
    assert result['original_source_lock_sha256'] != result['current_source_lock_sha256']
    assert 'nonexecuted_baseline_revision' not in run.source_compatibility(new, new, acquisition_arm='incumbent_lmcache')


@pytest.mark.parametrize('arm', [None, 'incumbent_lmcache', 'incumbent_none', 'unknown'])
def test_old_baseline_never_qualifies_across_observer_revision(monkeypatch, arm):
    old, new = observer_revision(monkeypatch)
    with pytest.raises(ValueError):
        run.source_compatibility(old, new, acquisition_arm=arm)


@pytest.mark.parametrize('mutation', ['worker', 'runtime', 'extra', 'missing', 'wrong_dependency', 'old_worker'])
def test_observer_revision_is_exact_bytes_not_a_file_allowlist(monkeypatch, mutation):
    old, new = observer_revision(monkeypatch)
    if mutation == 'worker':
        new[str(run.HERE / 'incumbent.py')] = '2' * 64
    elif mutation == 'runtime':
        new['/selected/runtime.py'] = '2' * 64
    elif mutation == 'extra':
        new['/unreviewed/extra.py'] = '2' * 64
    elif mutation == 'missing':
        del new['/selected/vllm/import_utils.py']
    elif mutation == 'wrong_dependency':
        new['/selected/vllm/import_utils.py'] = '2' * 64
    else:
        old[str(run.HERE / 'incumbent.py')] = '2' * 64
    with pytest.raises(ValueError):
        run.source_compatibility(old, new, acquisition_arm='djinn_park')
