"""CPU tests of the Y client evidence seam; no engine or GPU execution."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evidence_buffering import incumbent as y
from small_matched import incumbent as x
from small_matched.test_incumbent import ObservedBackend
from test_r9s_incumbent import fixture


def test_worker_is_exact_original_function_not_reimplemented():
    assert y.worker is x.worker
    assert Path(y.worker.__code__.co_filename).resolve() == Path(x.__file__).resolve()


def test_bindings_restore_on_success_and_exception():
    item = SimpleNamespace(value='old')
    with y.bindings(item, value='new'):
        assert item.value == 'new'
    assert item.value == 'old'
    with pytest.raises(RuntimeError):
        with y.bindings(item, value='failure'):
            raise RuntimeError('control')
    assert item.value == 'old'


def test_client_changes_only_protocol_binding_and_restores():
    original = x.complete_protocol
    def client(*args):
        assert x.complete_protocol is y.complete_protocol
        assert x.worker is y.worker
        return 7
    with patch.object(x, 'client', client):
        assert y.client(Path('/unused'), {}, 'lmcache') == 7
    assert x.complete_protocol is original


def test_launcher_routes_children_without_changing_worker_or_policy(tmp_path):
    old_file, old_capture = x.__file__, x.capture
    def original_run(out, fixture_path, fx, connector):
        assert Path(x.__file__).resolve() == Path(y.__file__).resolve()
        assert x.worker is y.worker
        assert x.complete_protocol is not y.complete_protocol
        assert x.base.engine_config()['enable_prefix_caching'] is True
        raise RuntimeError('launch probe')
    with patch.object(x, 'run', original_run), pytest.raises(RuntimeError, match='launch probe'):
        y.run(tmp_path, tmp_path / 'fixture.json', {}, 'lmcache')
    assert x.__file__ == old_file and x.capture is old_capture


def test_whole_cohort_snapshot_precedes_service_and_flush_is_charged(tmp_path):
    backend = ObservedBackend('lmcache', 'timed')
    markers = []
    def emit(kind, **fields):
        markers.append(kind)
        if kind == 'service_complete':
            assert not (tmp_path / 'complete_receipt.json').exists()
            assert not (tmp_path / y.CLIENT_JOURNAL).exists()
        if kind == 'cohort_receipt_durable':
            assert (tmp_path / y.SINK_RECEIPT).is_file()
            assert (tmp_path / 'complete_receipt.json').is_file()
    with patch.object(x, 'emit_child_event', emit):
        report = y.complete_protocol(tmp_path, fixture(), 'lmcache', backend)
    assert report['acquisition_valid'] is True and report['all_requests_finished'] is True
    assert [len(rows) for rows in backend.batches] == [2, 2]
    assert backend.batches[1][1]['prompt_ids'] == [4, 5, 6, 13, 14, 10, 11]
    assert 'reset' not in backend.calls and 'stop' not in backend.calls
    assert markers == ['cohort_started', 'service_complete', 'cohort_receipt_durable']
    start = report['service_complete']['started_monotonic_ns']
    service = report['service_complete']['ended_monotonic_ns']
    durable = report['evidence_durable']['monotonic_ns']
    assert start < service < durable == report['complete_cohort']['ended_monotonic_ns']
    assert report['service_complete']['duration_s'] == (service - start) / 1e9
    assert report['complete_cohort']['duration_s'] == (durable - start) / 1e9
    core = json.loads((tmp_path / 'complete_receipt.json').read_text())
    assert 'service_complete' not in core and 'complete_cohort' not in core
    assert all(value == report[key] for key, value in core.items())
    # Mutating the later report cannot rewrite a snapshot already captured.
    report['rows'][0]['generated_ids'][0] = 12345
    assert json.loads((tmp_path / 'complete_receipt.json').read_text()) == core
    events = [json.loads(line) for line in (tmp_path / y.CLIENT_JOURNAL).read_text().splitlines()]
    assert [event['kind'] for event in events] == ['phase_submitted', 'phase_response', 'phase_observations'] * 2
    assert not (tmp_path / 'events.jsonl').exists()  # Only the actual worker owns this file now.
    assert y.LIMIT_BYTES == 512 * 2**20


def test_missing_finished_request_observation_remains_failure(tmp_path):
    class Pending(ObservedBackend):
        def __call__(self, op, **kwargs):
            reply = super().__call__(op, **kwargs)
            if op == 'metrics':
                reply['resource_observation']['unfinished_requests'] = 1
            return reply
    with patch.object(x, 'emit_child_event'):
        report = y.complete_protocol(tmp_path, fixture(), 'lmcache', Pending('lmcache', 'timed'))
    assert report['acquisition_valid'] is False and report['all_requests_finished'] is False


def test_spool_limit_never_falls_back_to_success(tmp_path):
    with patch.object(y, 'LIMIT_BYTES', 1), patch.object(x, 'emit_child_event'), pytest.raises(Exception):
        y.complete_protocol(tmp_path, fixture(), 'lmcache', ObservedBackend('lmcache', 'timed'))
    failure = json.loads((tmp_path / 'buffering_failure.json').read_text())
    assert failure['unflushed_client_bytes_may_be_lost'] is True
    assert not (tmp_path / y.SINK_RECEIPT).exists()


def test_unselected_baseline_refuses_before_shared_launcher(tmp_path):
    with patch.object(x, 'run') as launch, pytest.raises(ValueError, match='only'):
        y.run(tmp_path, tmp_path / 'fixture.json', {}, 'none')
    launch.assert_not_called()
