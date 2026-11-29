"""Configuration and real QoS callback custody for serial residency dispatch."""
import asyncio
from types import SimpleNamespace

import pytest
from djinn.server.server import DjinnServer
from djinn.server.qos.basic_scheduler import QoSClass


@pytest.fixture
def configure(monkeypatch):
    monkeypatch.setenv('DJINN_SERIAL_RESIDENCY_DISPATCH','1')
    monkeypatch.setenv('DJINN_REQUEST_LIFETIME_V1','1')
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH','1')
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION','1')
    monkeypatch.setenv('DJINN_CPU_DECODE_COHORT','0')
    monkeypatch.setenv('DJINN_CUDA_DECODE_COHORT','0')
    def make(*,enabled=True,devices=(0,)):
        server=DjinnServer.__new__(DjinnServer)
        server._central_config=SimpleNamespace(server=SimpleNamespace(enable_qos=enabled,
            qos_default_class='interactive',qos_max_concurrency=8,qos_class_shares=None,
            qos_escalation_delay_ms=800,use_lifo_on_overload=False))
        server.capabilities=SimpleNamespace(gpu_indices=devices)
        server._configure_qos_scheduler()
        return server
    return make


def test_default_keeps_configured_width(configure,monkeypatch):
    monkeypatch.setenv('DJINN_SERIAL_RESIDENCY_DISPATCH','0')
    assert configure().qos_scheduler._max_concurrency==8


def test_profile_selects_one_existing_scheduler_callback(configure):
    assert configure().qos_scheduler._max_concurrency==1


@pytest.mark.parametrize('flag,value',[('DJINN_REQUEST_LIFETIME_V1','0'),
    ('DJINN_SERIALIZE_GPU_EXECUTION','0'),
    ('DJINN_CPU_DECODE_COHORT','1'),('DJINN_CUDA_DECODE_COHORT','1'),
    ('DJINN_SERIAL_RESIDENCY_DISPATCH','typo')])
def test_incompatible_mode_refuses_before_fallback(configure,monkeypatch,flag,value):
    monkeypatch.setenv(flag,value)
    with pytest.raises(ValueError):configure()


def test_missing_scheduler_or_multiple_devices_refuses(configure):
    with pytest.raises(ValueError):configure(enabled=False)
    with pytest.raises(ValueError):configure(devices=(0,1))


def test_inline_backend_keeps_its_existing_liveness_contract(configure,monkeypatch):
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH','0')
    assert configure().qos_scheduler._max_concurrency==1


def test_scheduler_constructor_failure_cannot_silently_disable_profile(configure,monkeypatch):
    def fail(*a,**kw):raise RuntimeError('failed')
    monkeypatch.setattr('djinn.server.server.BasicQosScheduler',fail)
    with pytest.raises(RuntimeError,match='initialization failed'):configure()


@pytest.mark.asyncio
@pytest.mark.parametrize('cancel_queued',[False,True])
async def test_waiting_callback_does_not_restore_before_dispatch(configure,cancel_queued):
    scheduler=configure().qos_scheduler
    entered,finish=asyncio.Event(),asyncio.Event();calls=[]
    async def active():
        calls.append('first_restore');entered.set();await finish.wait()
        calls.append('first_completed');return 'first'
    async def queued():calls.append('second_restore');return 'second'
    first=asyncio.create_task(scheduler.run(QoSClass.INTERACTIVE,active,completion_safe=True))
    await entered.wait()
    second=asyncio.create_task(scheduler.run(QoSClass.INTERACTIVE,queued,completion_safe=True))
    async def enqueued():
        while not scheduler._queues[QoSClass.INTERACTIVE]:await asyncio.sleep(0)
    await asyncio.wait_for(enqueued(),1)
    assert calls==['first_restore']
    if cancel_queued:
        second.cancel()
        with pytest.raises(asyncio.CancelledError):await second
    finish.set();assert await first=='first'
    if not cancel_queued:assert await second=='second'
    assert calls==(['first_restore','first_completed'] if cancel_queued else
                   ['first_restore','first_completed','second_restore'])
    async def healthy():return 42
    assert await scheduler.run(QoSClass.INTERACTIVE,healthy)==42


@pytest.mark.asyncio
async def test_profile_revalidates_devices_after_actual_discovery(configure,monkeypatch):
    server=configure();server.node_id='scope-control';server.capabilities=None
    monkeypatch.setattr('djinn.server.server.CapabilityProvider.discover',
        lambda:SimpleNamespace(gpu_indices=(0,1),gpu_count=2))
    def forbidden(*a,**kw):pytest.fail('invalid profile initialized GPU state')
    monkeypatch.setattr('djinn.server.server_state.ServerState.get_instance',forbidden)
    stopped=[]
    async def stop():stopped.append(True)
    server.stop=stop  # This bare fixture owns no running services to tear down.
    assert await server.start() is False
    assert stopped==[True]


@pytest.mark.asyncio
async def test_queued_deadline_does_not_restore(configure):
    scheduler=configure().qos_scheduler;entered=asyncio.Event();release=asyncio.Event()
    async def active():entered.set();await release.wait()
    async def queued():pytest.fail('expired queued work restored state')
    first=asyncio.create_task(scheduler.run(QoSClass.INTERACTIVE,active,completion_safe=True))
    await entered.wait()
    with pytest.raises(asyncio.TimeoutError):
        async with asyncio.timeout(.02):
            await scheduler.run(QoSClass.INTERACTIVE,queued,completion_safe=True)
    release.set();await first
    assert not scheduler._queues[QoSClass.INTERACTIVE]
