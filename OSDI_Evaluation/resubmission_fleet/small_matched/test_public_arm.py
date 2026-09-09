"""CPU flow/observation controls; these do not qualify any GPU result."""
import asyncio
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import public_arm as arm


class Journal:
    def __init__(self):
        self.events = []

    def emit(self, event, **values):
        self.events.append((event, copy.deepcopy(values)))


def cases():
    return [dict(id=f'r9r-s{i:03d}', prompt_ids=[11 + i] * 8192,
                 tool_ids=list(range(i, i + 8))) for i in range(80)]


class IO:
    def __init__(self, *, park_noop=False, close_noop=False, broken=None, phase_fail=None):
        self.run_id = 'abcdef012345'
        self.active_sessions, self.states, self.events = set(), {}, []
        self.report = {'rows': [], 'close': {}, 'observations': {}}
        self.journal = Journal()
        self.park_noop, self.close_noop = park_noop, close_noop
        self.broken, self.phase_fail = broken, phase_fail

    async def request(self, label, sid, sent, full, hints, **metadata):
        self.events.append(('request', label, sid))
        index = int(label[1:4])
        generated = [1000 + index, 2000 + index]
        generation = dict(generated_ids=generated, pending_suffix=generated[-1:], cached_generated_tokens=1)
        if label == self.broken:
            generation['pending_suffix'] = generated
        row = dict(metadata, label=label, id=sid, hints=copy.deepcopy(hints), sent_ids=list(sent),
                   full_prompt_ids=list(full), metrics={'generation': generation})
        self.report['rows'].append(row)
        self.states[sid] = dict(length=len(full) + 1, parked=False)
        return row

    async def phase(self, sid, phase):
        self.events.append(('phase', sid, phase))
        if phase == self.phase_fail:
            raise RuntimeError('actual phase refused')
        if phase != 'IO_WAIT' or not self.park_noop:
            self.states[sid]['parked'] = phase == 'IO_WAIT'

    async def close(self, sid):
        self.events.append(('close', sid))
        self.report['close'][sid] = {'status': 'success', 'session_id': sid}
        if not self.close_noop:
            self.states.pop(sid)
            self.active_sessions.discard(sid)

    async def observe(self, tag):
        self.events.append(('observe', tag))
        observed = {'sessions': {}, 'host_mappings': {}}
        for sid, state in self.states.items():
            length, parked = state['length'], state['parked']
            observed['sessions'][sid] = dict(cache_len=None if parked else length,
                device_bytes=0 if parked else length * 57344,
                kv_resident=not parked, is_swapped=parked)
            if parked:
                observed['host_mappings'][sid] = length * 57344
        self.report['observations'][tag] = copy.deepcopy(observed)
        return observed


@pytest.fixture(autouse=True)
def no_child_log(monkeypatch):
    monkeypatch.setattr(arm, 'emit_child_event', lambda *args, **kwargs: None)


def test_complete_160_inventory_and_all_actual_continuation_suffixes():
    io, fixture = IO(), cases()
    asyncio.run(arm.acquire_cohort(io, fixture))
    assert [row['label'] for row in io.report['rows']] == arm.offered_labels()
    assert len({row['id'] for row in io.report['rows']}) == 80
    for index in range(80):
        first, second = io.report['rows'][index], io.report['rows'][index + 80]
        assert first['case_id'] == second['case_id'] == fixture[index]['id']
        assert first['sent_ids'] == first['full_prompt_ids'] == fixture[index]['prompt_ids']
        assert second['sent_ids'] == [2000 + index] + fixture[index]['tool_ids']
        assert second['full_prompt_ids'] == fixture[index]['prompt_ids'] + [1000 + index, 2000 + index] + fixture[index]['tool_ids']
        assert second['id'] == first['id'] == arm.owner_id(io.run_id, index)
    assert io.report['acquisition_complete'] is True
    assert io.report['cohort_s'] > 0


def test_projection_on_every_request_common_ready_time_and_cohort_brackets():
    io = IO()
    asyncio.run(arm.acquire_cohort(io, cases()))
    for row in io.report['rows']:
        assert row['hints'] == arm.generation_hints(row['id'], opted_in=True)
        assert row['hints']['generation_projection'] == 'qwen2_last_position_v1'
    for visit in range(2):
        selected = io.report['rows'][visit * 80:(visit + 1) * 80]
        timing = io.report['round_timings'][visit]
        assert {row['ready_at'] for row in selected} == {timing['ready_at']}
        assert {row['ready_ns'] for row in selected} == {timing['ready_ns']}
        assert io.report['cohort_started_ns'] <= timing['ready_ns'] <= timing['work_ended_ns'] <= timing['observation_ended_ns'] <= io.report['cohort_ended_ns']
    assert io.report['cohort_s'] == (io.report['cohort_ended_ns'] - io.report['cohort_started_ns']) / 1e9


def test_park_all_then_restore_and_close_every_owner_without_close79_shortcut():
    io = IO()
    asyncio.run(arm.acquire_cohort(io, cases()))
    barrier = io.events.index(('observe', 'barrier_parked'))
    assert sum(event[0] == 'close' for event in io.events[:barrier]) == 0
    phases = [event for event in io.events if event[0] == 'phase']
    assert phases == [('phase', arm.owner_id(io.run_id, i), p) for p in ('IO_WAIT', 'COMPUTE') for i in range(80)]
    for index in range(80):
        sid = arm.owner_id(io.run_id, index)
        restore = io.events.index(('phase', sid, 'COMPUTE'))
        request = io.events.index(('request', f's{index:03d}_v1', sid))
        close = io.events.index(('close', sid))
        assert barrier < restore < request < close
        if index != 79:
            assert close < io.events.index(('phase', arm.owner_id(io.run_id, index + 1), 'COMPUTE'))
    assert len(io.report['observations']['barrier_parked']['host_mappings']) == 80
    assert io.report['observations']['final'] == {'sessions': {}, 'host_mappings': {}}
    assert io.active_sessions == set()
    assert [event for event in io.events if event[0] == 'observe'] == [('observe', 'barrier_parked'), ('observe', 'final')]


@pytest.mark.parametrize('mutation', ['partial', 'duplicate', 'order', 'prompt', 'tool', 'bool_token'])
def test_malformed_original_fixture_stops_before_offered_work(mutation):
    fx, io = cases(), IO()
    if mutation == 'partial':
        fx.pop()
    elif mutation == 'duplicate':
        fx[79] = copy.deepcopy(fx[78])
    elif mutation == 'order':
        fx.reverse()
    elif mutation == 'prompt':
        fx[0]['prompt_ids'].pop()
    elif mutation == 'tool':
        fx[0]['tool_ids'].append(8)
    else:
        fx[0]['prompt_ids'][0] = True
    with pytest.raises(ValueError, match='complete ordered original'):
        asyncio.run(arm.acquire_cohort(io, fx))
    assert io.events == [] and io.journal.events == []


@pytest.mark.parametrize('kwargs,error', [({'park_noop': True}, '80 genuine host'),
    ({'close_noop': True}, '80 authoritative closes'),
    ({'broken': 's078_v0'}, 'unusable continuation boundary'),
    ({'broken': 's078_v1'}, 'unusable continuation boundary'),
    ({'phase_fail': 'IO_WAIT'}, 'actual phase refused'),
    ({'phase_fail': 'COMPUTE'}, 'actual phase refused')])
def test_noops_broken_boundaries_and_phase_refusals_cannot_produce_complete_timing(kwargs, error):
    io = IO(**kwargs)
    with pytest.raises(RuntimeError, match=error):
        asyncio.run(arm.acquire_cohort(io, cases()))
    assert 'cohort_ended_ns' not in io.report and 'cohort_s' not in io.report
    assert io.report.get('acquisition_complete') is not True
    assert not any(event == 'cohort_end' for event, _ in io.journal.events)


def close_client():
    client = object.__new__(arm.CohortClient)
    client.report, client.active_sessions, client.journal = {'close': {}}, {'owner'}, Journal()
    return client


def test_actual_close_ack_retained_without_per_close_stats(monkeypatch):
    calls = []
    async def close(sid):
        calls.append(sid)
        return {'status': 'success', 'session_id': sid, 'closed': {'kv_bytes': 123}}
    monkeypatch.setitem(sys.modules, 'djinn', SimpleNamespace(close_session_async=close))
    client = close_client()
    asyncio.run(client.close('owner'))
    assert calls == ['owner'] and client.active_sessions == set()
    assert client.report['close']['owner']['closed']['kv_bytes'] == 123
    receipt, = client.report['close_calls']
    assert receipt['started_at'] <= receipt['ended_at'] and receipt['error'] is None
    with pytest.raises(RuntimeError, match='cannot be repeated'):
        asyncio.run(client.close('owner'))
    assert calls == ['owner']


@pytest.mark.parametrize('reply', [{'status': 'error', 'session_id': 'owner'},
                                  {'status': 'success', 'session_id': 'other'}])
def test_wrong_close_ack_preserves_failure_and_owner(monkeypatch, reply):
    async def close(sid):
        return reply
    monkeypatch.setitem(sys.modules, 'djinn', SimpleNamespace(close_session_async=close))
    client = close_client()
    with pytest.raises(RuntimeError, match='public close refused'):
        asyncio.run(client.close('owner'))
    assert client.active_sessions == {'owner'}
    assert client.report['close_calls'][0]['error']
    assert client.report['close']['owner'] == reply


def test_close_exception_is_recorded_not_relabelled_as_success(monkeypatch):
    async def close(sid):
        raise ValueError('injected close failure')
    monkeypatch.setitem(sys.modules, 'djinn', SimpleNamespace(close_session_async=close))
    client = close_client()
    with pytest.raises(ValueError, match='injected close failure'):
        asyncio.run(client.close('owner'))
    assert client.report['close'] == {} and client.active_sessions == {'owner'}
    assert 'injected close failure' in client.report['close_calls'][0]['error']


def test_publication_and_close_hooks_read_actual_result_state_and_preserve_returns(tmp_path, monkeypatch):
    import torch
    from shutdown import ShutdownGate
    assert not torch.cuda.is_initialized()
    instance = object.__new__(arm.CohortExtension)
    instance.shutdown = ShutdownGate(tmp_path / 'shutdown', enabled=True, torch_module=torch)
    instance.cache_publications, instance.owner_closes = [], []
    monkeypatch.setattr(arm.GateExtension, 'bind', lambda *args: None)
    manager = SimpleNamespace(_sessions={})
    actual = SimpleNamespace(kv_cache=None, is_swapped=False, bytes_used=0,
                             had_authoritative_kv=False, step_count=1)
    manager._sessions['owner'] = actual
    async def update(sid, cache):
        assert sid == 'owner'
        actual.kv_cache = cache
        actual.bytes_used = sum(t.numel() * t.element_size() for pair in cache for t in pair)
        actual.step_count += 1
        actual.had_authoritative_kv = True
        return actual
    async def close(sid):
        state = manager._sessions.pop(sid)
        old = state.bytes_used
        state.kv_cache = None
        return old
    manager.update_kv, manager.close_session = update, close
    instance.bind(None, manager, {}, None)
    cache = ((torch.ones(1, 4, 6, 128, dtype=torch.float16), torch.zeros(1, 4, 6, 128, dtype=torch.float16)),)
    result = asyncio.run(manager.update_kv('owner', cache))
    assert result is actual
    row, = instance.cache_publications
    assert row['success'] and row['published_in_manager']
    assert row['state']['cache_len'] == 6 and row['state']['step_count'] == 2
    assert row['state']['leaves'][0]['data_ptr'] == cache[0][0].data_ptr()
    assert row['state']['leaves'][1]['data_ptr'] == cache[0][1].data_ptr()
    expected_bytes = actual.bytes_used
    assert asyncio.run(manager.close_session('owner')) == expected_bytes
    closed, = instance.owner_closes
    assert closed['before']['cache_len'] == 6 and closed['before']['resident']
    assert closed['session_absent'] and closed['released_bytes'] == expected_bytes
    assert closed['success'] and manager._sessions == {}
    assert not torch.cuda.is_initialized()


def test_admission_receipts_preserve_actual_changing_controller_and_measurement(monkeypatch):
    import torch
    import djinn.server.generation_workspace as workspace
    assert not torch.cuda.is_initialized()
    instance = object.__new__(arm.CohortExtension)
    instance.admission_receipts = []
    values = iter([dict(workspace_highwater_bytes={'prefill': 768 * 1024**2},
                        last_sample={'required_bytes': 768 * 1024**2}),
                   dict(workspace_highwater_bytes={'prefill': 1600 * 1024**2},
                        last_sample={'required_bytes': 1600 * 1024**2})])
    instance.controller_state = lambda: next(values)
    monkeypatch.setattr(arm.GateExtension, 'execution_begin', lambda *a, **k: 'parent-token')
    monkeypatch.setattr(arm.GateExtension, 'execution_end', lambda *a, **k: None)
    monkeypatch.setattr(workspace, 'generation_workspace_floor', lambda *a: 912384)
    for i, peak in enumerate([1600.0, 1700.0]):
        token = instance.execution_begin(None, None,
            dict(input_ids=torch.tensor([[1, 2]]), _generation_params={'max_new_tokens': 2}),
            (), dict(session_id=f'owner{i}', execution_phase='llm_prefill'))
        instance.execution_end(token, result=({}, SimpleNamespace(memory_peak_mb=peak, success=True, duration_ms=2.0)))
    assert [row['controller_before']['last_sample']['required_bytes'] for row in instance.admission_receipts] == [768 * 1024**2, 1600 * 1024**2]
    assert [row['memory_peak_bytes'] for row in instance.admission_receipts] == [1600 * 1024**2, 1700 * 1024**2]
    assert all(row['success'] and row['known_logits_floor_bytes'] == 912384 for row in instance.admission_receipts)
    assert not torch.cuda.is_initialized()


def test_inner_driver_refuses_without_outer_monitor_before_any_capture(tmp_path, monkeypatch):
    monkeypatch.delenv('DJINN_MONITOR_ANCHOR_NS', raising=False)
    out = tmp_path / 'never_created'
    with pytest.raises(RuntimeError, match='exclusive outer bounded monitor'):
        arm.driver(out, tmp_path / 'native', tmp_path / 'fp32')
    assert not out.exists()


@pytest.mark.parametrize('client_exit', [0, 2])
def test_driver_episode_binds_actual_parent_wait_not_cleanup_or_capture_seal(tmp_path, monkeypatch, client_exit):
    reference, oracle, out = tmp_path / 'reference', tmp_path / 'oracle', tmp_path / 'out'
    reference.mkdir()
    (reference / 'reference.json').write_text(json.dumps({'fixture': {'fixture_role': 'workload', 'rows': cases()}}))
    monkeypatch.setenv('DJINN_MONITOR_ANCHOR_NS', '1')
    monkeypatch.setattr(arm, 'verify', lambda path: None)
    monkeypatch.setattr(arm, 'digest', lambda path: 'test-only-manifest')
    monkeypatch.setattr(arm, 'reference_ready', lambda value: True)
    monkeypatch.setattr(arm, 'preflight_ports', lambda: None)
    monkeypatch.setattr(arm, 'process_identity', lambda pid: {'pid': pid, 'test_only': True})
    stamps, processes = {}, []

    class Process:
        def __init__(self, command, **kwargs):
            self.role = command[3]
            self.pid, self.returncode = len(processes) + 1000, None
            processes.append(self)
            stamps[self.role + '_popen'] = arm.time.monotonic_ns()
            if self.role == 'worker':
                arm.write_json(out / 'ready.json', {'pid': self.pid})

        def poll(self):
            return self.returncode

        def wait(self, **kwargs):
            self.returncode = client_exit if self.role == 'client' else 0
            stamps[self.role + '_wait'] = arm.time.monotonic_ns()

    monkeypatch.setattr(arm.subprocess, 'Popen', Process)

    def cleanup(child, *args):
        stamps[child.role + '_cleanup'] = arm.time.monotonic_ns()
        if child.returncode is None:
            child.returncode = -15

    def seal(path):
        stamps['seal'] = arm.time.monotonic_ns()
        episode = json.loads((path / 'episode.json').read_text())
        assert episode['completed'] is (client_exit == 0)

    monkeypatch.setattr(arm, 'stop_owned', cleanup)
    monkeypatch.setattr(arm, 'seal', seal)
    assert arm.driver(out, reference, oracle) == (0 if client_exit == 0 else 2)
    episode = json.loads((out / 'episode.json').read_text())
    assert episode['started_monotonic_ns'] <= stamps['worker_popen']
    if client_exit == 0:
        assert stamps['worker_wait'] <= episode['ended_monotonic_ns'] < stamps['client_cleanup'] < stamps['seal']
        assert episode['completed'] is True
    else:
        assert episode['ended_monotonic_ns'] is None and episode['completed'] is False
        assert (out / 'failure.json').exists()
    assert json.loads((out / 'exit.json').read_text())['identities']['worker']['pid'] == 1000
