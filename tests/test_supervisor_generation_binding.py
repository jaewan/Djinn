"""Pre-dispatch generation validation, distinct from native pressure evidence."""
import asyncio
from types import SimpleNamespace

import pytest

from djinn.core.secure_serializer import SecureSerializer
from djinn.server.worker_supervisor import WorkerSupervisor
from tests.test_response_framing import Writer
from tests.test_supervisor_bounded_delivery import frame, rig


def decoded(writer):
    return SecureSerializer.deserialize_response(bytes(writer.transport.delivered)[9:])


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['replacement', 'dead_selected_process'])
async def test_stale_backend_is_refused_before_any_write(monkeypatch, change):
    h = rig(monkeypatch, frame(SecureSerializer.serialize_response({'status': 'success'})))
    original_connect = asyncio.open_connection
    replacement = SimpleNamespace(number=4, epoch='successor')

    async def changed_connection(*args, **kwargs):
        result = await original_connect(*args, **kwargs)
        if change == 'replacement':
            h.supervisor._generation = replacement
        else:
            h.generation.process.poll = lambda: 17
        return result

    monkeypatch.setattr(asyncio, 'open_connection', changed_connection)
    writer = Writer()
    await h.supervisor._handle_connection(h.reader, writer)
    assert not h.backend_writer.writes and h.backend_writer.is_closing()
    result = decoded(writer)
    assert result['reason'] == 'worker_generation_stale_before_dispatch'
    assert result['worker_generation'] == h.generation.number
    assert result['worker_process_epoch'] == h.generation.epoch
    assert h.supervisor._generation is (replacement if change == 'replacement' else h.generation)
    assert not h.fences
    assert h.supervisor.request_budget.used == h.supervisor.response_budget.used == 0


@pytest.mark.asyncio
async def test_old_backend_eof_after_dispatch_does_not_fence_successor(monkeypatch):
    h = rig(monkeypatch, b'', eof=False)
    # Exercise the real identity gate, rather than the rig's fence recorder.
    monkeypatch.setattr(h.supervisor, 'fence_generation',
                        WorkerSupervisor.fence_generation.__get__(h.supervisor))
    task = asyncio.create_task(h.supervisor._handle_connection(h.reader, writer := Writer()))
    try:
        # Header/body were written to the old connection before replacement.
        async with asyncio.timeout(1):
            while not h.backend_writer.writes:
                await asyncio.sleep(0)
        replacement = SimpleNamespace(number=4, epoch='successor')
        h.supervisor._generation = replacement
        h.backend_reader.feed_eof()
        await asyncio.wait_for(task, 1)
        result = decoded(writer)
        assert result['reason'] == 'worker_connection_lost'
        assert result['worker_generation'] == h.generation.number
        assert h.supervisor._generation is replacement
        assert h.supervisor.request_budget.used == h.supervisor.response_budget.used == 0
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_connection_attempt_retires_credit_without_dispatch(monkeypatch):
    h = rig(monkeypatch, b'')
    entered = asyncio.Event()

    async def connecting(*args, **kwargs):
        entered.set()
        await asyncio.Future()

    monkeypatch.setattr(asyncio, 'open_connection', connecting)
    writer = Writer()
    task = asyncio.create_task(h.supervisor._handle_connection(h.reader, writer))
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert not h.backend_writer.writes and not writer.writes
    assert h.supervisor._generation is h.generation and not h.fences
    assert h.supervisor.request_budget.used == h.supervisor.response_budget.used == 0
