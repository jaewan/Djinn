"""Adversarial controls for the benchmark's accept/refuse decisions."""
import pytest

from OSDI_Evaluation.remote_tensor.baseline_protocol import (
    ABS_RESOLUTION_MS, summarize, calibrate, validate_holdout,
)


def run(value):
    return {'summary': summarize([value] * 512)}


@pytest.mark.parametrize('values', [[], [1.] * 511, [0.] * 512,
                                   [float('nan')] * 512, [float('inf')] * 512])
def test_malformed_or_incomplete_measurements_refuse(values):
    with pytest.raises(ValueError):
        summarize(values)


def test_coincident_run_medians_do_not_imply_zero_noise_floor():
    calibration = calibrate([run(5.) for _ in range(4)])
    assert calibration['qualified']
    assert calibration['envelope_ms'] == ABS_RESOLUTION_MS


def test_middle_drift_cannot_hide_behind_matching_endpoints():
    result = summarize([10.] * 128 + [12.] * 256 + [10.] * 128)
    assert not result['stationary']
    assert not calibrate([{'summary': result}] + [run(10.)] * 3)['qualified']


def test_unstable_runs_cannot_qualify_by_widening_the_envelope():
    result = calibrate([run(value) for value in (8., 9., 10., 11.)])
    assert not result['qualified']
    assert result['envelope_ms'] > result['noise_limit_ms']


def test_holdout_cannot_recalibrate_its_own_threshold():
    calibration = calibrate([run(10.)] * 4)
    before = dict(calibration)
    assert not validate_holdout(calibration, [run(11.)] * 4)['qualified']
    assert calibration == before
    assert validate_holdout(calibration, [run(10.1)] * 4)['qualified']


@pytest.mark.parametrize('function,args', [(calibrate, ([run(10.)] * 3,)),
    (validate_holdout, (calibrate([run(10.)] * 4), [run(10.)] * 3))])
def test_independent_worker_count_is_mandatory(function, args):
    with pytest.raises(ValueError):
        function(*args)


@pytest.mark.parametrize('gpu_pids', [[], [33], [11, 22], [11, 33]])
def test_gpu_owner_discovery_rejects_absent_or_ambiguous_owners(gpu_pids):
    from OSDI_Evaluation.remote_tensor.planner_baseline import select_gpu_owner
    with pytest.raises(RuntimeError):
        select_gpu_owner([11, 22], gpu_pids)


def test_transient_helper_descendants_are_not_gpu_workers():
    from OSDI_Evaluation.remote_tensor.planner_baseline import select_gpu_owner
    assert select_gpu_owner([11, 22], [11]) == 11


@pytest.mark.parametrize('partial_setting_failure', [False, True])
def test_cpu_governors_restore_after_body_or_partial_setting_failure(monkeypatch, tmp_path, partial_setting_failure):
    import json
    from pathlib import Path
    from OSDI_Evaluation.remote_tensor import planner_baseline as runner
    state = {f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor': 'ondemand'
             for cpu in (888, 889)}
    original = dict(state)
    read = Path.read_text
    failed = False

    def read_text(path, *args, **kwargs):
        return state[str(path)] if str(path) in state else read(path, *args, **kwargs)

    def write(command, **kwargs):
        nonlocal failed
        assert command[:3] == ['sudo', '-n', '/usr/bin/tee']
        state[command[-1]] = kwargs['input'].strip()
        if partial_setting_failure and not failed and 'cpu889/' in command[-1]:
            failed = True
            raise RuntimeError('injected setting failure after effect')

    monkeypatch.setattr(Path, 'read_text', read_text)
    monkeypatch.setattr(runner.subprocess, 'run', write)
    artifact = tmp_path / 'restoration.json'
    with pytest.raises(RuntimeError, match='injected'):
        with runner.performance_governors([888, 889], artifact):
            assert set(state.values()) == {'performance'}
            raise RuntimeError('injected measurement failure')
    assert state == original
    assert json.loads(artifact.read_text())['restored']
