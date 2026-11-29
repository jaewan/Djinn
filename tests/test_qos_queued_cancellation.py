"""Queued cancellation must prevent model callbacks on the default QoS path."""
import asyncio

import pytest

from djinn.server.qos.basic_scheduler import BasicQosScheduler, QoSClass


async def wait_until(predicate):
    async def poll():
        while not predicate():
            await asyncio.sleep(0)
    await asyncio.wait_for(poll(), 2)


def drained(scheduler):
    return (
        scheduler._inflight_total == 0
        and not any(scheduler._inflight_per_class.values())
        and not any(scheduler._queues.values())
    )


async def assert_subsequent_request_works(scheduler):
    async def healthy():
        return "healthy"
    assert await scheduler.run(QoSClass.INTERACTIVE, healthy) == "healthy"
    await wait_until(lambda: drained(scheduler))


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", [{}, {"execution_phase": "decode"}])
async def test_default_cancelled_queued_callback_never_runs(metadata):
    scheduler = BasicQosScheduler(1)
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def occupy_slot():
        entered.set()
        await release.wait()

    async def model_callback():
        # No await: even an entirely synchronous model must not start after
        # its queued caller has already observed cancellation.
        calls.append("model ran")

    active = asyncio.create_task(scheduler.run(QoSClass.INTERACTIVE, occupy_slot))
    await entered.wait()
    queued = asyncio.create_task(scheduler.run(QoSClass.INTERACTIVE, model_callback, metadata))
    await wait_until(lambda: bool(scheduler._queues[QoSClass.INTERACTIVE]))
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    assert not calls and scheduler._inflight_total == 1
    release.set()
    await active
    await wait_until(lambda: drained(scheduler))
    assert not calls
    await assert_subsequent_request_works(scheduler)


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", [{}, {"execution_phase": "decode"}])
async def test_default_cancelled_dispatched_prestart_callback_never_runs(metadata, monkeypatch):
    scheduler = BasicQosScheduler(1)
    original = scheduler._execute_work
    dispatched, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def pause_before_first_instruction(qos_class, work):
        dispatched.set()
        await release.wait()
        await original(qos_class, work)

    async def model_callback():
        calls.append("model ran")

    monkeypatch.setattr(scheduler, "_execute_work", pause_before_first_instruction)
    request = asyncio.create_task(scheduler.run(QoSClass.INTERACTIVE, model_callback, metadata))
    await dispatched.wait()
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    assert not calls and scheduler._inflight_total == 1
    release.set()
    await wait_until(lambda: drained(scheduler))
    assert not calls
    monkeypatch.setattr(scheduler, "_execute_work", original)
    await assert_subsequent_request_works(scheduler)
