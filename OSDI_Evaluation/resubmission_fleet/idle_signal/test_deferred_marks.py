import json
import os
import threading
from types import SimpleNamespace
import pytest
from OSDI_Evaluation.resubmission_fleet.idle_signal.deferred_marks import DeferredMarks, FILES


def gate():
    return SimpleNamespace(lock=threading.RLock(), report={'events': []})


def test_immutable_ordered_capture_has_no_record_time_fsync(tmp_path, monkeypatch):
    monkeypatch.setenv('DJINN_MONITOR_ANCHOR_NS', '0')
    g, sink = gate(), DeferredMarks(tmp_path)
    original = os.fsync
    def refuse(fd): raise AssertionError('record must not sync')
    monkeypatch.setattr(os, 'fsync', refuse)
    values = {'index': 0, 'session_id': 's', 'direction': 'allocate_and_swap'}
    stamp = sink.record(g, 'copy_begin', values)
    values['index'] = 99
    sink.record(g, 'copy_return', {'index': 0, 'success': True})
    assert not list(tmp_path.iterdir()) and stamp == g.report['events'][0]['monotonic_ns']
    monkeypatch.setattr(os, 'fsync', original)
    receipt = sink.flush()
    rows = [json.loads(s) for s in (tmp_path / FILES[0]).read_text().splitlines()]
    assert [r['event'] for r in rows] == ['copy_begin', 'copy_return'] and rows[0]['index'] == 0
    assert receipt['count'] == 2 and receipt['state'] == 'durable'
    assert receipt['bytes'] == sum((tmp_path / name).stat().st_size for name in FILES)
    with pytest.raises(RuntimeError): sink.flush()
    with pytest.raises(RuntimeError): sink.record(g, 'copy_begin', {})


@pytest.mark.parametrize('limit', ['bytes', 'marks'])
def test_overflow_fails_closed_without_partial_record(tmp_path, monkeypatch, limit):
    monkeypatch.setenv('DJINN_MONITOR_ANCHOR_NS', '0')
    sink = DeferredMarks(tmp_path, byte_limit=1 if limit == 'bytes' else 10000, mark_limit=1)
    g = gate()
    if limit == 'marks': sink.record(g, 'copy_begin', {})
    before = len(g.report['events'])
    with pytest.raises(RuntimeError, match='bound'): sink.record(g, 'copy_return', {})
    assert len(g.report['events']) == before and sink.state == 'failed'
    with pytest.raises(RuntimeError): sink.flush()


def test_durability_failure_cannot_publish_success(tmp_path, monkeypatch):
    monkeypatch.setenv('DJINN_MONITOR_ANCHOR_NS', '0')
    sink = DeferredMarks(tmp_path)
    sink.record(gate(), 'copy_begin', {})
    def fail(fd): raise OSError('disk failed')
    monkeypatch.setattr(os, 'fsync', fail)
    with pytest.raises(OSError, match='disk failed'): sink.flush()
    assert sink.state == 'failed'


def test_real_gate_noncopy_events_unchanged_and_hooks_restore(tmp_path, monkeypatch):
    from OSDI_Evaluation.resubmission_fleet.idle_signal import public_episode
    from OSDI_Evaluation.resubmission_fleet.public_resource_gate.shutdown import ShutdownGate
    monkeypatch.setenv('DJINN_MONITOR_ANCHOR_NS', '0')
    g = ShutdownGate(tmp_path / 'gate', enabled=True)
    sink = DeferredMarks(tmp_path)
    original = ShutdownGate._mark
    with sink.install():
        g._mark('ordinary')
        g._mark('copy_begin', index=0)
        assert len(g.report['events']) == 2
    assert ShutdownGate._mark is original
    rows = [json.loads(s) for s in (g.out / 'events.jsonl').read_text().splitlines()]
    assert [r['event'] for r in rows] == ['ordinary']
