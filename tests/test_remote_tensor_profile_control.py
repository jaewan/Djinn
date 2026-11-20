"""Untagged diagnostic collection drains evidence outside execution paths."""
import asyncio
import struct

import pytest

from djinn.core import remote_tensor_profile as profile
from djinn.core.secure_serializer import SecureSerializer
from djinn.server.worker_supervisor import WorkerSupervisor
from djinn.wire.transport.protocol import MessageType


@pytest.fixture(autouse=True)
def isolated_sink():
    assert profile.configure(None, timeout=1)['reconfigured']
    yield
    assert profile.configure(None, timeout=1)['reconfigured']


def frame(value):
    body = SecureSerializer.serialize_response(value)
    return bytes([MessageType.REMOTE_TENSOR]) + struct.pack('>Q', len(body)) + body


def decode(value):
    assert struct.unpack('>Q', value[1:9])[0] == len(value) - 9
    return SecureSerializer.deserialize_response(value[9:])


def test_supervisor_waits_for_tagged_handler_emission_before_flush(tmp_path):
    profile.configure(str(tmp_path))
    supervisor = WorkerSupervisor.__new__(WorkerSupervisor)
    supervisor._profile_producers = 1
    async def exercise():
        async def finish_producer():
            await asyncio.sleep(.01)
            profile.emit('supervisor', {'tag': 'last'})
            supervisor._profile_producers -= 1
        producer = asyncio.create_task(finish_producer())
        response = await supervisor._append_profile_flush(
            frame(dict(status='success', worker_profile_flush={'pid': 42})), .5)
        await producer
        return decode(response)
    result = asyncio.run(exercise())['supervisor_profile_flush']
    assert result['complete'] and not result['flush_timed_out']
    assert result['written_events'] == 1 and result['active_producers'] == 0


def test_unfinished_supervisor_producer_is_incomplete(tmp_path):
    profile.configure(str(tmp_path))
    supervisor = WorkerSupervisor.__new__(WorkerSupervisor)
    supervisor._profile_producers = 1
    result = decode(asyncio.run(supervisor._append_profile_flush(
        frame(dict(status='success', worker_profile_flush={'pid': 42})), 0)))
    summary = result['supervisor_profile_flush']
    assert not summary['complete'] and summary['flush_timed_out']
    assert summary['active_producers'] == 1


@pytest.mark.parametrize('payload', [dict(status='error', error='unauthorized'),
                                      dict(status='success', value=12)])
def test_no_flush_of_unauthorized_or_ordinary_response(tmp_path, monkeypatch, payload):
    profile.configure(str(tmp_path))
    supervisor = WorkerSupervisor.__new__(WorkerSupervisor)
    async def forbidden(*args):
        raise AssertionError('ordinary or refused requests cannot drain the sink')
    monkeypatch.setattr(profile, 'flush_async', forbidden)
    original = frame(payload)
    assert asyncio.run(supervisor._append_profile_flush(original, .1)) == original


def test_async_flush_does_not_occupy_executor_or_block_loop(tmp_path, monkeypatch):
    import threading
    entered, release = threading.Event(), threading.Event()
    def slow(*args):
        entered.set()
        assert release.wait(3)
    monkeypatch.setattr(profile, '_write_event', slow)
    profile.configure(str(tmp_path))
    profile.emit('worker', {'tag': 'slow'})
    assert entered.wait(1)
    async def exercise():
        ticks = []
        async def heartbeat():
            for _ in range(3):
                await asyncio.sleep(.005)
                ticks.append(1)
        task = asyncio.create_task(heartbeat())
        summary = await profile.flush_async(.03)
        await task
        return summary, ticks
    try:
        summary, ticks = asyncio.run(exercise())
        assert summary['flush_timed_out'] and len(ticks) == 3
    finally:
        release.set()
        profile.shutdown(1)


def test_async_flush_cannot_launder_failed_sink_by_reconfiguration(tmp_path, monkeypatch):
    import threading
    entered, release = threading.Event(), threading.Event()
    original_write = profile._write_event
    old_directory = str(tmp_path / 'old')
    def controlled_write(directory, *args):
        if directory == old_directory:
            entered.set()
            assert release.wait(3)
            raise OSError('failed old sink')
        return original_write(directory, *args)
    monkeypatch.setattr(profile, '_write_event', controlled_write)
    profile.configure(old_directory)
    profile.emit('worker', {'tag': 'old'})
    assert entered.wait(1)
    async def replace_during_wait(delay):
        release.set()
        assert profile.configure(str(tmp_path / 'new'), timeout=1)['reconfigured']
    monkeypatch.setattr(profile.asyncio, 'sleep', replace_during_wait)
    try:
        summary = asyncio.run(profile.flush_async(.5))
        assert not summary['complete']
        assert summary['configuration_changed']
        assert summary['accepted_events'] == summary['failed_events'] == 1
    finally:
        release.set()
