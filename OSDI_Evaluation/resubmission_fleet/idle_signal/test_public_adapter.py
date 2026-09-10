from types import SimpleNamespace
import pytest
from OSDI_Evaluation.resubmission_fleet.idle_signal.public_adapter import PublicAdapter
from OSDI_Evaluation.resubmission_fleet.idle_signal.schedule import Agent, run_episode


class IO:
    def __init__(self):
        self.run_id, self.active_sessions, self.calls = 'test', set(), []
    async def request(self, label, sid, sent, full, hints, **metadata):
        self.calls.append((label, sid, list(sent), list(full), hints, metadata))
        return dict(generated_ids=[7, 9], pending_suffix=[9])
    async def phase(self, sid, phase): self.calls.append((phase, sid))
    async def observe(self, name): self.calls.append(('observe', name))
    async def close(self, sid):
        self.active_sessions.remove(sid)
        self.calls.append(('close', sid))


def make():
    io = IO()
    adapter = PublicAdapter(io, [dict(id='a', prompt_ids=[1, 2], tool_ids=[3]),
        dict(id='b', prompt_ids=[4, 5], tool_ids=[6])],
        hints=lambda sid, opted_in: {'session_id': sid, 'projection': opted_in},
        boundary=lambda row, count: row)
    return adapter, io


@pytest.mark.asyncio
async def test_exact_pending_suffix_and_no_retokenization():
    a, io = make()
    await a.execute('s000', 0)
    await a.park('s000')
    await a.restore('s000')
    await a.execute('s000', 1)
    last = io.calls[-1]
    assert last[2] == [9, 3] and last[3] == [1, 2, 7, 9, 3]
    assert last[4]['projection'] is False
    await a.close('s000')
    assert not io.active_sessions


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['early_resume', 'duplicate', 'parked_execute', 'early_close', 'unknown'])
async def test_lifetime_refusals(fault):
    a, io = make()
    if fault in ('duplicate', 'parked_execute'):
        await a.execute('s000', 0)
    if fault == 'parked_execute': await a.park('s000')
    before = len(io.calls)
    with pytest.raises(ValueError):
        if fault == 'early_resume': await a.execute('s000', 1)
        elif fault == 'duplicate': await a.execute('s000', 0)
        elif fault == 'parked_execute': await a.execute('s000', 1)
        elif fault == 'early_close': await a.close('s000')
        else: await a.execute('other', 0)
    assert len(io.calls) == before


@pytest.mark.asyncio
async def test_schedule_adapter_composition_and_cleanup():
    a, io = make()
    result = await run_episode(a, [Agent('s000', 0, 'tool', 0),
        Agent('s001', 0, 'tool', 0)], 'signal')
    assert len(a.completed) == 4 and not io.active_sessions
    assert not result['performance_qualified']
