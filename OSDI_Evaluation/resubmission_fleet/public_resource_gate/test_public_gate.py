"""CPU schedule/negative controls; real placement and outputs require GPU acquisition."""
import asyncio
import copy
import sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from public_gate import acquire_shutdown, acquire_pressure, offered_labels


def cases(n):
    return [dict(id=f'r9r-s{i:03d}', prompt_ids=[11 + i] * 8192, tool_ids=list(range(8))) for i in range(n)]


class IO:
    def __init__(self, drop_placement=False, unexpected_admission=False):
        self.run_id = 'abcdef012345'
        self.active_sessions = set()
        self.report = {'rows': []}
        self.states, self.events = {}, []
        self.drop_placement = drop_placement
        self.unexpected_admission = unexpected_admission

    async def request(self, label, sid, sent, full, hints, **metadata):
        self.events.append(('request', label, sid))
        row = dict(metadata, label=label, id=sid, hints=copy.deepcopy(hints), sent_ids=list(sent), full_prompt_ids=list(full))
        self.report['rows'].append(row)
        if label == 'target_refused' and not self.unexpected_admission:
            row['decoded_responses'] = [{'status': 'error'}]
            raise RuntimeError('fake admission refusal')
        g = {'generated_ids': [17, 19], 'pending_suffix': [19], 'cached_generated_tokens': 1}
        row['metrics'] = {'generation': g}
        row['generation'] = g
        self.states[sid] = dict(cache_len=len(full) + 1, parked=False)
        return row

    async def observe(self, tag):
        self.events.append(('observe', tag, copy.deepcopy(self.states)))
        sessions, host = {}, {}
        for sid, value in self.states.items():
            length, parked = value['cache_len'], value['parked']
            sessions[sid] = dict(kv_resident=not parked, is_swapped=parked,
                device_bytes=0 if parked else length * 57344, cache_len=None if parked else length)
            if parked:
                host[sid] = length * 57344
        return {'sessions': {} if self.drop_placement else sessions, 'host_mappings': host}

    async def phase(self, sid, phase):
        self.events.append(('phase', sid, phase))
        self.states[sid]['parked'] = phase == 'IO_WAIT'

    async def close(self, sid):
        self.events.append(('close', sid))
        self.states.pop(sid, None)
        self.active_sessions.discard(sid)

    async def command(self, tag, op, **kwargs):
        self.events.append(('command', tag, op, kwargs))
        return {}


@pytest.mark.parametrize('stage,n', [('small', 1), ('fleet', 80)])
def test_real_schedule_population_and_continuation_boundary(stage, n):
    io = IO()
    asyncio.run(acquire_shutdown(io, cases(n), stage))
    assert [r['label'] for r in io.report['rows']] == offered_labels(stage)
    barrier = next(e for e in io.events if e[:2] == ('observe', 'barrier_parked'))
    assert len(barrier[2]) == n
    assert all(s['parked'] and s['cache_len'] == 8193 for s in barrier[2].values())
    resume = io.report['rows'][-1]
    assert resume['sent_ids'] == [19, *range(8)]
    assert len(resume['full_prompt_ids']) == 8202
    assert io.states == {} and io.active_sessions == set()
    if stage == 'fleet':
        barrier_index = io.events.index(barrier)
        restored = next(i for i, e in enumerate(io.events) if e[0] == 'phase' and e[-1] == 'COMPUTE')
        assert sum(e[0] == 'close' for e in io.events[barrier_index:restored]) == 79


def test_missing_observed_state_cannot_be_acknowledged_as_placement():
    with pytest.raises(RuntimeError, match='placement'):
        asyncio.run(acquire_shutdown(IO(drop_placement=True), cases(1), 'small'))


def test_partial_fleet_refused_before_requests():
    io = IO()
    with pytest.raises(ValueError, match='population'):
        asyncio.run(acquire_shutdown(io, cases(79), 'fleet'))
    assert io.events == []


def test_pressure_retries_same_owner_and_request_only_after_real_phase_calls():
    io = IO()
    asyncio.run(acquire_pressure(io, cases(1)[0]))
    assert [r['label'] for r in io.report['rows']] == offered_labels('pressure')
    refused, accepted = [r for r in io.report['rows'] if r['label'] in ('target_refused', 'target_v0')]
    assert refused['expected_refusal'] is True
    for field in ('id', 'hints', 'sent_ids', 'full_prompt_ids'):
        assert refused[field] == accepted[field]
    first = next(i for i, e in enumerate(io.events) if e[:2] == ('request', 'target_refused'))
    second = next(i for i, e in enumerate(io.events) if e[:2] == ('request', 'target_v0'))
    assert sum(e[0] == 'phase' and e[-1] == 'IO_WAIT' for e in io.events[first:second]) == 4
    assert io.states == {} and io.active_sessions == set()


def test_no_before_release_refusal_stops_the_pressure_sequence():
    io = IO(unexpected_admission=True)
    with pytest.raises(RuntimeError, match='unexpectedly succeeded'):
        asyncio.run(acquire_pressure(io, cases(1)[0]))
    assert not any(r['label'] == 'target_v0' for r in io.report['rows'])


def test_no_unknown_stage_default():
    with pytest.raises(ValueError):
        offered_labels('arbitrary')
