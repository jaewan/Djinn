"""CPU flow/real binary-adapter controls, not public GPU qualification."""
import asyncio
import copy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from OSDI_Evaluation.resubmission_fleet.evidence_buffering import public_arm as arm
from OSDI_Evaluation.resubmission_fleet.evidence_buffering.sink import Sink, SpoolError


def cases():
    return [dict(id=f'r9r-s{i:03d}', prompt_ids=[11 + i] * 8192,
                 tool_ids=list(range(i, i + 8))) for i in range(80)]


class IO:
    def __init__(self, out, sink, *, park_noop=False):
        self.out, self.run_id = Path(out), 'abcdef012345'
        self.active_sessions, self.states, self.events = set(), {}, []
        self.report = dict(rows=[], close={}, observations={})
        self.journal = arm.BufferedJournal(out, sink, arm.shared.Journal)
        self.park_noop = park_noop

    async def request(self, label, sid, sent, full, hints, **metadata):
        self.events.append(('request', label, sid))
        index = int(label[1:4])
        generated = [1000 + index, 2000 + index]
        generation = dict(generated_ids=generated, pending_suffix=generated[-1:], cached_generated_tokens=1)
        row = dict(metadata, label=label, id=sid, hints=copy.deepcopy(hints), sent_ids=list(sent),
                   full_prompt_ids=list(full), metrics={'generation': generation})
        self.report['rows'].append(row)
        self.states[sid] = dict(length=len(full) + 1, parked=False)
        return row

    async def phase(self, sid, phase):
        self.events.append(('phase', sid, phase))
        if phase != 'IO_WAIT' or not self.park_noop:
            self.states[sid]['parked'] = phase == 'IO_WAIT'

    async def close(self, sid):
        self.events.append(('close', sid))
        self.report['close'][sid] = dict(status='success', session_id=sid)
        self.states.pop(sid)
        self.active_sessions.remove(sid)

    async def observe(self, tag):
        self.events.append(('observe', tag))
        observed = {'sessions': {}, 'host_mappings': {}}
        for sid, state in self.states.items():
            length, parked = state['length'], state['parked']
            observed['sessions'][sid] = dict(cache_len=None if parked else length,
                device_bytes=0 if parked else length * 57344, kv_resident=not parked, is_swapped=parked)
            if parked:
                observed['host_mappings'][sid] = length * 57344
        self.report['observations'][tag] = copy.deepcopy(observed)
        return observed


def read(path):
    return json.loads(Path(path).read_text())


def test_full_original_160_flow_keeps_all_parks_restores_closes_and_distinct_endpoints(tmp_path, monkeypatch):
    sink, events = Sink(tmp_path), []
    io = IO(tmp_path, sink)
    fixture = cases()
    monkeypatch.setattr(arm.shared, 'emit_child_event', lambda event, **kw: events.append((
        'public_acquisition_loop_end' if event == 'public_cohort_end' else event, kw)))
    asyncio.run(arm.buffered_cohort(io, fixture, sink=sink, acquire=arm.shared.acquire_cohort,
        emit=lambda event, **kw: events.append((event, kw))))
    assert len(io.report['rows']) == 160 and len(io.report['close']) == 80
    assert len(io.report['observations']['barrier_parked']['host_mappings']) == 80
    assert io.report['observations']['final'] == {'sessions': {}, 'host_mappings': {}}
    assert len([row for row in io.events if row[0] == 'phase']) == 160
    for index in range(80):
        first, resumed = io.report['rows'][index], io.report['rows'][index + 80]
        assert resumed['sent_ids'] == [2000 + index] + fixture[index]['tool_ids']
        assert resumed['full_prompt_ids'] == first['full_prompt_ids'] + [1000 + index, 2000 + index] + fixture[index]['tool_ids']
    preflush = read(tmp_path / arm.PREFLUSH_REPORT)
    assert all(key not in preflush for key in (*arm.COHORT_FIELDS, 'service_complete', 'evidence_durable'))
    assert all(io.report[key] == value for key, value in preflush.items())
    loop, service, durable = (io.report[name] for name in ('acquisition_loop_timing', 'service_complete', 'evidence_durable'))
    receipt = read(tmp_path / arm.SINK_RECEIPT)
    assert loop['cohort_ended_ns'] <= service['ended_monotonic_ns'] <= receipt['flush_started_ns']
    assert receipt['flush_ended_ns'] <= durable['monotonic_ns'] == io.report['cohort_ended_ns']
    assert io.report['cohort_s'] > service['duration_s'] > 0
    buffered = [json.loads(line) for line in (tmp_path / arm.CLIENT_JOURNAL).read_text().splitlines()]
    persisted = [json.loads(line) for line in (tmp_path / 'client_events.jsonl').read_text().splitlines()]
    assert len([r for r in buffered if r['event'] == 'acquisition_loop_end']) == 1
    assert not any(r['event'] == 'cohort_end' for r in buffered)
    assert [r['event'] for r in persisted] == ['cohort_end']
    assert persisted[0]['cohort_ended_ns'] == durable['monotonic_ns']
    assert [event for event, _ in events].count('public_cohort_end') == 1
    assert [event for event, _ in events].count('public_acquisition_loop_end') == 1


def test_unobserved_park_still_refuses_before_any_durable_endpoint(tmp_path, monkeypatch):
    sink = Sink(tmp_path)
    io = IO(tmp_path, sink, park_noop=True)
    monkeypatch.setattr(arm.shared, 'emit_child_event', lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match='80 genuine host'):
        asyncio.run(arm.buffered_cohort(io, cases(), sink=sink, acquire=arm.shared.acquire_cohort,
                                      emit=lambda *a, **kw: None))
    assert 'service_complete' not in io.report and 'evidence_durable' not in io.report
    assert not list(tmp_path.iterdir())


def test_receipt_or_flush_failure_cannot_publish_service_qualification(tmp_path, monkeypatch):
    sink = Sink(tmp_path)
    io = IO(tmp_path, sink)
    events = []
    async def completed(io, _):
        start = time.monotonic_ns()
        io.report.update(cohort_started_ns=start, cohort_started=start / 1e9,
            cohort_ended_ns=start + 1, cohort_ended=(start + 1) / 1e9, cohort_s=1e-9,
            acquisition_complete=True)
    monkeypatch.setattr(arm, 'durable_json', lambda *a: (_ for _ in ()).throw(OSError('receipt failed')))
    with pytest.raises(OSError, match='receipt failed'):
        asyncio.run(arm.buffered_cohort(io, [], sink=sink, acquire=completed,
            emit=lambda event, **kw: events.append(event)))
    assert 'service_complete' not in io.report and 'evidence_durable' not in io.report
    assert 'public_evidence_durable' not in events and 'public_cohort_end' not in events
    assert (tmp_path / arm.PREFLUSH_REPORT).is_file()  # Retain partial evidence; no erase/retry.


def test_real_decoder_and_public_request_capture_before_coordinator_mutation(tmp_path, monkeypatch):
    import torch
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as serializer
    monkeypatch.setenv('DJINN_MONITOR_ANCHOR_NS', str(time.monotonic_ns() - 1))
    events, retained = [], {}
    original_descriptor = serializer.__dict__['deserialize_execute_response']
    original_bindings = (arm.shared.Journal, arm.smoke.save_tensor_tree, arm.smoke.emit_child_event)

    class Manager:
        async def execute_model(self, model, inputs, **options):
            assert inputs['input_ids'].device.type == 'cpu'
            generation = dict(generated_ids=[7, 8], pending_suffix=[8], cached_generated_tokens=1)
            wire = serializer.serialize_execute_response(torch.tensor([[[1., 2., 3.]]]),
                metrics={'generation': generation}, status='success')
            decoded = serializer.deserialize_execute_response(wire)
            decoded[0].add_(10)  # Deliberate CPU coordinator mutation after original snapshot.
            decoded[1]['generation']['generated_ids'][0] = 77
            return decoded[0], decoded[1]

    async def original_acquire(io, _):
        start = time.monotonic_ns()
        await io.request('s000_v0', 'owner', [2, 3], [2, 3], {}, visit=0)
        assert not list(tmp_path.iterdir())
        end = time.monotonic_ns()
        io.report.update(cohort_started_ns=start, cohort_started=start / 1e9,
            cohort_ended_ns=end, cohort_ended=end / 1e9, cohort_s=(end - start) / 1e9,
            acquisition_complete=True)
        io.journal.emit('cohort_end', **{key: io.report[key] for key in arm.COHORT_FIELDS})
        arm.shared.emit_child_event('public_cohort_end')

    async def original_client(out):
        journal = arm.shared.Journal(out / 'client_events.jsonl')
        decoded = arm.shared.DecodedCapture(out, journal)
        io = arm.shared.CohortClient(out, SimpleNamespace(config=SimpleNamespace(vocab_size=3)), Manager(), None, decoded)
        with decoded.installed():
            await arm.shared.acquire_cohort(io, [])
        retained['report'] = io.report

    monkeypatch.setattr(arm.shared, 'client', original_client)
    monkeypatch.setattr(arm.shared, 'acquire_cohort', original_acquire)
    monkeypatch.setattr(arm.shared, 'emit_child_event', lambda event, **kw: events.append(event))
    asyncio.run(arm.client(tmp_path))
    assert (arm.shared.Journal, arm.smoke.save_tensor_tree, arm.smoke.emit_child_event) == original_bindings
    assert serializer.__dict__['deserialize_execute_response'] is original_descriptor
    row = retained['report']['rows'][0]
    raw = torch.load(tmp_path / row['decoded_responses'][0]['file'], map_location='cpu', weights_only=True)
    returned = torch.load(tmp_path / row['returned_tensor'], map_location='cpu', weights_only=True)
    assert raw[0].tolist() == [[[1., 2., 3.]]] and raw[1]['generation']['generated_ids'] == [7, 8]
    assert returned.tolist() == [[[11., 12., 13.]]] and row['generated_ids'] == [77, 8]
    request_events = [json.loads(line) for line in (tmp_path / arm.REQUEST_JOURNAL).read_text().splitlines()]
    assert [event['event'] for event in request_events] == ['public_request_begin', 'public_request_end']
    assert 'public_request_begin' not in events and 'public_request_end' not in events
    assert events.count('public_acquisition_loop_end') == events.count('public_cohort_end') == 1


def test_client_exception_restores_all_bindings_and_keeps_failure(tmp_path, monkeypatch):
    before = (arm.shared.Journal, arm.shared.acquire_cohort, arm.shared.emit_child_event,
              arm.smoke.save_tensor_tree, arm.smoke.emit_child_event)
    async def broken(_):
        raise ValueError('controlled client failure')
    monkeypatch.setattr(arm.shared, 'client', broken)
    with pytest.raises(ValueError, match='controlled client failure'):
        asyncio.run(arm.client(tmp_path))
    assert before == (arm.shared.Journal, arm.shared.acquire_cohort, arm.shared.emit_child_event,
                      arm.smoke.save_tensor_tree, arm.smoke.emit_child_event)
    assert read(tmp_path / 'buffering_failure.json')['unflushed_client_bytes_may_be_lost'] is True


def test_worker_role_delegates_without_changing_worker_or_runtime_bindings(tmp_path, monkeypatch):
    original_argv = sys.argv
    worker, extension, source = arm.shared.public_worker, arm.shared.CohortExtension, arm.shared.__file__
    def execute():
        assert sys.argv == [source, 'worker', '--out', str(tmp_path)]
        assert arm.shared.public_worker is worker and arm.shared.CohortExtension is extension
        return 17
    monkeypatch.setattr(arm.shared, 'main', execute)
    assert arm.worker(tmp_path) == 17
    assert sys.argv is original_argv


@pytest.mark.parametrize('failure', [False, True])
def test_launcher_routes_real_child_cli_and_preserves_original_protocol_source(tmp_path, monkeypatch, failure):
    source, writer = arm.shared.__file__, arm.shared.write_json
    out = tmp_path / 'capture'
    def launch(path, reference, oracle):
        path.mkdir()
        assert arm.shared.__file__ == str(Path(arm.__file__).resolve())
        arm.shared.write_json(path / 'input.json', {'original_input_preserved': True})
        if failure:
            raise RuntimeError('launch refused')
        return 3
    monkeypatch.setattr(arm.shared, 'driver', launch)
    if failure:
        with pytest.raises(RuntimeError, match='launch refused'):
            arm.run(out, Path('native'), Path('oracle'))
    else:
        assert arm.run(out, Path('native'), Path('oracle')) == 3
    assert arm.shared.__file__ == source and arm.shared.write_json is writer
    policy = read(out / 'evidence_buffering_protocol.json')
    assert policy['shared_worker_source'] == source
    assert policy['shared_worker_source_sha256'] == arm.shared.digest(source)
    assert policy['cohort_fields_retain_durable_meaning'] is True
    assert read(out / 'input.json') == {'original_input_preserved': True}


def test_receipt_directory_is_fsynced_after_file_before_durable_marker(tmp_path, monkeypatch):
    calls = []
    real_fsync = arm.os.fsync
    import stat
    def observed(fd):
        calls.append('directory' if stat.S_ISDIR(arm.os.fstat(fd).st_mode) else 'file')
        return real_fsync(fd)
    monkeypatch.setattr(arm.os, 'fsync', observed)
    arm.durable_json(tmp_path / 'receipt.json', {'true': True})
    assert calls == ['file', 'directory']


def test_unexpected_binding_mutation_is_not_silently_hidden():
    module = SimpleNamespace(value='original')
    with pytest.raises(RuntimeError, match='unexpectedly'):
        with arm.bindings(module, value='ours'):
            module.value = 'different owner'
    assert module.value == 'original'
