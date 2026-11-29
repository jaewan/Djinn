"""Opt-in mutations of loaded evidence; never modify the sealed capture."""
import os
from pathlib import Path
import pytest
from OSDI_Evaluation.resubmission_fleet.idle_signal import read_episode as reader


@pytest.mark.parametrize('fault', [None, 'missing_visit', 'wrong_token', 'wire_hash',
    'parked_bytes', 'close_failure', 'late_ready', 'foreign_gpu'])
def test_saved_capture_controls(monkeypatch, fault):
    selected = os.environ.get('DJINN_IDLE_DIAGNOSTIC_CAPTURE')
    if not selected:
        pytest.skip('requires explicitly selected sealed diagnostic capture')
    root = Path(selected).resolve()
    original = reader.read
    def altered(path):
        value = original(path)
        if path == root / 'acquisition/client_report.json':
            if fault == 'missing_visit': value['rows'].pop()
            elif fault == 'wrong_token': value['rows'][0]['metrics']['generation']['generated_ids'][0] += 1
            elif fault == 'wire_hash': value['rows'][0]['decoded_responses'][0]['wire_sha256'] = '0' * 64
            elif fault == 'parked_bytes':
                host = value['observations']['parked_s000']['host_mappings']
                host[next(iter(host))] -= 1
            elif fault == 'close_failure': next(iter(value['close'].values()))['status'] = 'error'
        if path == root / 'acquisition/schedule.json' and fault == 'late_ready':
            next(e for e in value['events'] if e['event'] == 'dispatch')['ready_s'] = 1e12
        if path == root / 'worker.status.json' and fault == 'foreign_gpu':
            value['final_gpu_census'] = [{'pid': 1}]
        return value
    monkeypatch.setattr(reader, 'read', altered)
    result = reader.evaluate(root)
    assert result['diagnostic_valid'] == (fault is None)
    assert not result['comparative_qualified'] and not result['pressure_qualified']
