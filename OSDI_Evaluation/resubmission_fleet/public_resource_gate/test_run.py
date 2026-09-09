"""CPU-only fail-closed launch gates, using real temporary artifact seals."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('r9w_run_gate_under_test', HERE / 'run.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
FROZEN = {'/selected/runtime.py': 'a' * 64, '/selected/helper.py': 'b' * 64}


def capture_files(tmp_path, name, files):
    out = tmp_path / name
    out.mkdir()
    for filename, value in files.items():
        runner.write_json(out / filename, value)
    runner.seal(out)
    return out


def cpu_capture(tmp_path, *, result=None, source_check=None, failure=False):
    raw = dict(stage='cpu', returncode=0, passed=True, frozen_sources=FROZEN)
    raw.update(result or {})
    files = {'result.json': raw,
             'source_check.json': source_check if source_check is not None else dict(unchanged=True, changed=[])}
    if failure:
        files['failure.json'] = {'error': 'recorded CPU acquisition failure'}
    return capture_files(tmp_path, 'cpu', files)


def prior_capture(tmp_path, *, previous_stage='small', frozen=FROZEN,
                  qualified=True, flags=None, source_check=None, failure=False,
                  source_manifest=None):
    files = {'result.json': dict(stage=previous_stage, frozen_sources=frozen),
             'source_check.json': source_check if source_check is not None else dict(unchanged=True, changed=[])}
    if failure:
        files['failure.json'] = {'error': 'recorded predecessor acquisition failure'}
    source = capture_files(tmp_path, 'previous', files)
    audit = capture_files(tmp_path, 'audit', {'reduction.json': dict(
        qualified=qualified, selected_next_stage_flags=flags if flags is not None else {'allow_fleet': True},
        source_capture=str(source), source_manifest_sha256=(source_manifest if source_manifest is not None
                                                          else runner.digest(source / 'manifest.json')))})
    return audit, source


def test_matching_cpu_gate_returns_actual_manifest_digest(tmp_path):
    cpu = cpu_capture(tmp_path)
    assert runner.cpu_gate(cpu, FROZEN) == runner.digest(cpu / 'manifest.json')


@pytest.mark.parametrize('missing', ['argument', 'directory', 'manifest', 'result', 'source_check'])
def test_missing_cpu_gate_fails_closed(tmp_path, missing):
    path = None if missing == 'argument' else tmp_path / 'missing'
    if missing == 'manifest':
        path.mkdir()
        runner.write_json(path / 'result.json', {'passed': True})
    elif missing == 'result':
        path = capture_files(tmp_path, 'incomplete', {'source_check.json': dict(unchanged=True, changed=[])})
    elif missing == 'source_check':
        path = capture_files(tmp_path, 'incomplete', {'result.json': dict(stage='cpu', returncode=0,
                                                                      passed=True, frozen_sources=FROZEN)})
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.cpu_gate(path, FROZEN)


@pytest.mark.parametrize('change', [dict(stage='fleet'), dict(returncode=1), dict(passed=False),
                                    dict(passed=1), dict(frozen_sources={}),
                                    dict(frozen_sources=dict(FROZEN, unexpected='c' * 64))])
def test_failed_wrong_stage_or_stale_cpu_result_rejected(tmp_path, change):
    with pytest.raises(ValueError, match='CPU gate failed or stale'):
        runner.cpu_gate(cpu_capture(tmp_path, result=change), FROZEN)


@pytest.mark.parametrize('checks', [dict(unchanged=False, changed=[]),
                                    dict(unchanged=True, changed=['runtime.py']),
                                    dict(unchanged=True), {}])
def test_cpu_source_check_must_explicitly_be_clean(tmp_path, checks):
    with pytest.raises(ValueError, match='CPU gate failed or stale'):
        runner.cpu_gate(cpu_capture(tmp_path, source_check=checks), FROZEN)


def test_cpu_recorded_failure_cannot_be_hidden_by_passed_true(tmp_path):
    with pytest.raises(ValueError, match='CPU gate failed or stale'):
        runner.cpu_gate(cpu_capture(tmp_path, failure=True), FROZEN)


def test_actual_current_source_digest_change_stales_the_cpu_gate(tmp_path, monkeypatch):
    source = tmp_path / 'selected_runtime.py'
    source.write_text('original source\n')
    monkeypatch.setattr(runner, 'sources', lambda: [source])
    first = runner.freeze()
    cpu = cpu_capture(tmp_path, result={'frozen_sources': first})
    assert runner.cpu_gate(cpu, first)
    source.write_text('changed source\n')
    with pytest.raises(ValueError, match='CPU gate failed or stale'):
        runner.cpu_gate(cpu, runner.freeze())


@pytest.mark.parametrize('stage,previous,flag', [('fleet', 'small', 'allow_fleet'),
                                               ('pressure', 'fleet', 'allow_pressure')])
def test_matching_independent_predecessor_gate(tmp_path, stage, previous, flag):
    audit, source = prior_capture(tmp_path, previous_stage=previous, flags={flag: True})
    value = runner.prior_gate(audit, stage, FROZEN)
    assert value['source_capture'] == str(source.resolve())
    assert value['source_manifest_sha256'] == runner.digest(source / 'manifest.json')
    assert value['audit_manifest_sha256'] == runner.digest(audit / 'manifest.json')


@pytest.mark.parametrize('stage,wrong_previous,flag', [('fleet', 'fleet', 'allow_fleet'),
                                                     ('pressure', 'small', 'allow_pressure'),
                                                     ('pressure', 'pressure', 'allow_pressure')])
def test_wrong_predecessor_rejected_even_when_requested_flag_is_true(tmp_path, stage, wrong_previous, flag):
    audit, _ = prior_capture(tmp_path, previous_stage=wrong_previous, flags={flag: True})
    with pytest.raises(ValueError, match='wrong stage or changed source'):
        runner.prior_gate(audit, stage, FROZEN)


@pytest.mark.parametrize('change', [dict(qualified=False), dict(qualified=1), dict(flags={}),
                                    dict(flags={'allow_pressure': True}), dict(flags={'allow_fleet': 1})])
def test_predecessor_requires_its_independent_selected_stage_flag(tmp_path, change):
    audit, _ = prior_capture(tmp_path, **change)
    with pytest.raises(ValueError, match='prerequisite has not qualified'):
        runner.prior_gate(audit, 'fleet', FROZEN)


@pytest.mark.parametrize('change', [dict(frozen={}), dict(source_check=dict(unchanged=False, changed=[])),
                                    dict(source_check=dict(unchanged=True, changed=['changed.py'])),
                                    dict(source_check={}), dict(failure=True)])
def test_prior_changed_sources_or_recorded_failure_rejected(tmp_path, change):
    audit, _ = prior_capture(tmp_path, **change)
    with pytest.raises(ValueError, match='wrong stage or changed source'):
        runner.prior_gate(audit, 'fleet', FROZEN)


def test_missing_prior_and_mismatched_bound_source_seal_rejected(tmp_path):
    with pytest.raises(ValueError, match='qualified prerequisite is required'):
        runner.prior_gate(None, 'fleet', FROZEN)
    audit, _ = prior_capture(tmp_path, source_manifest='0' * 64)
    with pytest.raises(ValueError, match='audit/source seal mismatch'):
        runner.prior_gate(audit, 'fleet', FROZEN)


@pytest.mark.parametrize('target', ['cpu', 'prior_audit', 'prior_source'])
@pytest.mark.parametrize('tamper', ['changed_bytes', 'extra_file'])
def test_actual_artifact_seal_drift_fails_closed(tmp_path, target, tamper):
    if target == 'cpu':
        path = cpu_capture(tmp_path)
        call = lambda: runner.cpu_gate(path, FROZEN)
    else:
        audit, source = prior_capture(tmp_path)
        path = audit if target == 'prior_audit' else source
        call = lambda: runner.prior_gate(audit, 'fleet', FROZEN)
    if tamper == 'changed_bytes':
        filename = 'reduction.json' if target == 'prior_audit' else 'result.json'
        with (path / filename).open('a') as stream:
            stream.write(' ')
    else:
        (path / 'unsealed_extra.txt').write_text('extra artifact')
    with pytest.raises(ValueError, match='artifact drift|complete capture'):
        call()


def minimal_main(monkeypatch, tmp_path, argv, freezes=None):
    """Replace capture population only; real failure recording/sealing still runs."""
    out = tmp_path / 'attempt'
    def capture(path, extra):
        path.mkdir()
        return path
    monkeypatch.setattr(runner, 'capture', capture)
    monkeypatch.setattr(runner, 'sources', lambda: [])
    monkeypatch.setattr(runner, 'freeze', Mock(side_effect=freezes) if freezes else lambda: dict(FROZEN))
    monkeypatch.setattr(sys, 'argv', ['run.py', *argv, '--out', str(out)])
    monitor = SimpleNamespace(Config=Mock(), run=Mock())
    monkeypatch.setitem(sys.modules, 'monitor', monitor)
    return out, monitor


@pytest.mark.parametrize('kind', ['missing_cpu', 'stale_cpu', 'wrong_prior'])
def test_main_refuses_before_monitor_configuration_or_launch(tmp_path, monkeypatch, kind):
    args = ['small']
    if kind != 'missing_cpu':
        cpu = cpu_capture(tmp_path, result={'frozen_sources': {}} if kind == 'stale_cpu' else None)
        args += ['--cpu-gate', str(cpu)]
    if kind == 'wrong_prior':
        audit, _ = prior_capture(tmp_path, previous_stage='small', flags={'allow_pressure': True})
        args[0] = 'pressure'
        args += ['--gate', str(audit)]
    out, monitor = minimal_main(monkeypatch, tmp_path, args)
    with pytest.raises(ValueError):
        runner.main()
    monitor.Config.assert_not_called()
    monitor.run.assert_not_called()
    assert (out / 'failure.json').exists()
    assert json.loads((out / 'source_check.json').read_text()) == dict(unchanged=True, changed=[])
    runner.verify(out)


def test_cpu_main_source_drift_cannot_later_serve_as_a_passing_gate(tmp_path, monkeypatch):
    changed = dict(FROZEN, added='c' * 64)
    out, monitor = minimal_main(monkeypatch, tmp_path, ['cpu'], freezes=[FROZEN, changed])
    command = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(runner.subprocess, 'run', command)
    with pytest.raises(RuntimeError, match='source changed during acquisition'):
        runner.main()
    assert json.loads((out / 'result.json').read_text())['passed'] is True
    assert json.loads((out / 'source_check.json').read_text()) == dict(unchanged=False, changed=['added'])
    runner.verify(out)
    with pytest.raises(ValueError, match='CPU gate failed or stale'):
        runner.cpu_gate(out, FROZEN)
    monitor.run.assert_not_called()
