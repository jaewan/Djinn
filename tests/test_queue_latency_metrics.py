"""Sequential queue boundaries must not overwrite one another's evidence."""
import asyncio
from types import SimpleNamespace

import pytest
import djinn.server.qos.basic_scheduler as module
from djinn.server.qos.basic_scheduler import BasicQosScheduler, QoSClass, ScheduledWork


@pytest.mark.asyncio
@pytest.mark.parametrize('guard_ms', [0., 1250.])
async def test_scheduler_preserves_gpu_wait_and_reports_total(monkeypatch, guard_ms):
    clock=[10.025]
    monkeypatch.setattr(module,'time',SimpleNamespace(monotonic=lambda:clock[0]))
    scheduler=BasicQosScheduler(1)
    request={}
    async def callback():
        clock[0]+=guard_ms/1000+.01
        # This is the response at the existing server/GPU-guard boundary.
        return {'metrics':{'gpu_guard_queue_latency_ms':guard_ms,'queue_latency_ms':guard_ms}}
    work=ScheduledWork(callback,asyncio.get_running_loop().create_future(),
        metadata={'_request_ref':request},enqueued_at=10.)
    await scheduler._execute_work(QoSClass.INTERACTIVE,work)
    metrics=work.future.result()['metrics']
    assert metrics['queue_latency_ms']==pytest.approx(25.+guard_ms)
    assert metrics['scheduler_queue_latency_ms']==pytest.approx(25.)
    assert metrics['gpu_guard_queue_latency_ms']==guard_ms
    assert request['_scheduler_queue_latency_ms']==pytest.approx(25.)
    assert work.metadata['_queue_latency_ms']==pytest.approx(25.)


@pytest.mark.asyncio
async def test_scheduler_without_gpu_boundary_retains_scheduler_only_metric(monkeypatch):
    monkeypatch.setattr(module,'time',SimpleNamespace(monotonic=lambda:10.1))
    scheduler=BasicQosScheduler(1)
    async def callback():return {'metrics':{}}
    work=ScheduledWork(callback,asyncio.get_running_loop().create_future(),enqueued_at=10.)
    await scheduler._execute_work(QoSClass.INTERACTIVE,work)
    metrics=work.future.result()['metrics']
    assert metrics['queue_latency_ms']==pytest.approx(100.)
    assert metrics['scheduler_queue_latency_ms']==pytest.approx(100.)
    assert 'gpu_guard_queue_latency_ms' not in metrics
