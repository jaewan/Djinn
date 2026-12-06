"""Materialized CPU output owns a host charge through public transport teardown."""
import asyncio
import concurrent.futures
import threading
import time

import pytest
import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget
from djinn.core.secure_serializer import SecureSerializer
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from tests.test_remote_tensor_rpc import worker  # noqa: F401


@pytest.mark.asyncio
async def test_weighted_output_admission_waits_fifo_for_releasable_capacity():
    from djinn.server.remote_tensor_runtime import _OutputAdmission

    budget = HostMemoryBudget(10)
    persistent = budget.reserve('parked', 'state', 6)
    admission = _OutputAdmission()
    first = await admission.reserve(budget, 'one', 'output', 4)
    second_task = asyncio.create_task(admission.reserve(
        budget, 'two', 'output', 4
    ))
    third_task = asyncio.create_task(admission.reserve(
        budget, 'three', 'output', 4
    ))
    await asyncio.sleep(0)
    assert not second_task.done() and not third_task.done()
    await asyncio.to_thread(first.release)
    second = await asyncio.wait_for(second_task, 1)
    assert not third_task.done()
    second.release()
    third = await asyncio.wait_for(third_task, 1)
    third.release()
    persistent.release()
    await asyncio.sleep(0)
    assert budget.snapshot()['reserved_bytes'] == 0


@pytest.mark.asyncio
async def test_weighted_output_admission_refuses_permanent_pressure_and_unlinks_cancel():
    from djinn.backend.runtime.host_memory import HostMemoryRejected
    from djinn.server.remote_tensor_runtime import _OutputAdmission

    budget = HostMemoryBudget(10)
    persistent = budget.reserve('parked', 'state', 6)
    admission = _OutputAdmission()
    with pytest.raises(HostMemoryRejected):
        await admission.reserve(budget, 'too-large', 'output', 5)

    first = await admission.reserve(budget, 'one', 'output', 4)
    cancelled = asyncio.create_task(admission.reserve(
        budget, 'cancelled', 'output', 4
    ))
    survivor = asyncio.create_task(admission.reserve(
        budget, 'survivor', 'output', 4
    ))
    await asyncio.sleep(0)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    first.release()
    lease = await asyncio.wait_for(survivor, 1)
    lease.release()
    persistent.release()
    await asyncio.sleep(0)
    assert budget.snapshot()['reserved_bytes'] == 0


@pytest.mark.asyncio
async def test_output_reservation_transfers_terminal_park_bytes_without_accounting_gap():
    from djinn.server.remote_tensor_runtime import _OutputAdmission

    budget = HostMemoryBudget(10)
    quota = budget.quota_account('persistent', 'parked')
    admission = _OutputAdmission()
    output = await admission.reserve(budget, 'phase', 'output', 10)
    output.transfer_pending_to_quota(quota, 4)
    assert budget.snapshot()['reserved_bytes'] == 10
    assert budget.snapshot()['categories']['parked']['quota_reserved_bytes'] == 4
    assert admission._outstanding_bytes == 6
    output.release()
    assert budget.snapshot()['reserved_bytes'] == 4
    assert admission._outstanding_bytes == 0
    quota.release(4)
    assert budget.snapshot()['reserved_bytes'] == 0


def test_persistent_store_consumes_transferred_terminal_park_reservation():
    from djinn.server.persistent_state_store import PersistentStateStore

    budget = HostMemoryBudget(64)
    store = PersistentStateStore(
        device='cpu', session_manager=None, host_capacity_bytes=64,
        host_budget=budget,
    )
    value = torch.arange(4.0)
    store._adopt_completed_backing(state_id='state', session_id='state', tensor=value)
    phase = budget.reserve('phase', 'output', 64)
    result = store.park_session(
        'state', reserved_state_ids={'state'}, reservation_lease=phase,
    )
    assert not result['failed_states'] and result['moved_bytes'] == 16
    phase.release()
    assert budget.snapshot()['reserved_bytes'] == 16
    assert store.release(state_id='state', session_id='state')
    assert budget.snapshot()['reserved_bytes'] == 0


def test_failed_terminal_park_leaves_reservation_with_output_lease(monkeypatch):
    from djinn.server.persistent_state_store import PersistentStateStore

    budget = HostMemoryBudget(64)
    store = PersistentStateStore(
        device='cpu', session_manager=None, host_capacity_bytes=64,
        host_budget=budget,
    )
    value = torch.arange(4.0)
    store._adopt_completed_backing(state_id='state', session_id='state', tensor=value)
    phase = budget.reserve('phase', 'output', 64)
    monkeypatch.setattr(store, '_copy_to_host', lambda value: (_ for _ in ()).throw(
        RuntimeError('injected copy failure')
    ))
    result = store.park_session(
        'state', reserved_state_ids={'state'}, reservation_lease=phase,
    )
    assert result['failed_states'] == 1
    snapshot = budget.snapshot()
    assert snapshot['pending_bytes'] == 64
    assert snapshot['quota_reserved_bytes'] == 0
    phase.release()
    assert budget.snapshot()['reserved_bytes'] == 0


def wait_released(budget):
    deadline = time.monotonic() + 2
    while budget.snapshot()['reserved_bytes'] and time.monotonic() < deadline:
        time.sleep(.005)
    assert budget.snapshot()['reserved_bytes'] == 0


def test_cpu_materialization_snapshot_does_not_alias_live_tensor():
    from djinn.server.remote_tensor_runtime import _materialized_cpu_snapshot

    live = torch.arange(8.0)
    snapshot = _materialized_cpu_snapshot(live)
    live.add_(10)
    assert torch.equal(snapshot, torch.arange(8.0))
    assert snapshot.untyped_storage()._cdata != live.untyped_storage()._cdata


@pytest.fixture
def budget(monkeypatch):
    import djinn.backend.runtime.host_memory as host
    value = HostMemoryBudget()
    monkeypatch.setattr(host, 'get_host_memory_budget', lambda: value)
    return value


def test_materialize_reserves_before_copy_and_holds_through_delivery(worker, budget, monkeypatch):
    import djinn.server.remote_tensor_runtime as runtime_module
    launched, sending, release = threading.Event(), threading.Event(), threading.Event()
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(4096.0))
        launch = runtime_module.run_completion_safe
        write = worker.transport.server._write_ingress_response

        async def observe_launch(*args, **kwargs):
            # One potentially strided transfer backing plus one contiguous
            # result; segmented serialization borrows the latter directly.
            assert budget.snapshot()['categories']['remote_tensor_output']['pending_bytes'] >= 2 * 4096 * 4
            launched.set()
            return await launch(*args, **kwargs)

        async def hold_delivery(writer, kind, body):
            response = SecureSerializer.deserialize_response(body)
            assert '_remote_tensor_output_lease' not in response
            if 'data' in response:
                sending.set()
                assert await asyncio.to_thread(release.wait, 3)
            return await write(writer, kind, body)

        with monkeypatch.context() as patch:
            patch.setattr(runtime_module, 'run_completion_safe', observe_launch)
            patch.setattr(worker.transport.server, '_write_ingress_response', hold_delivery)
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                result = pool.submit(x.materialize)
                try:
                    assert launched.wait(2) and sending.wait(2)
                    assert budget.snapshot()['reserved_bytes'] > 0
                    assert not result.done()
                finally:
                    release.set()
                assert torch.equal(result.result(timeout=3), torch.arange(4096.0))
        wait_released(budget)


def test_output_admission_refuses_before_cpu_launch(worker, budget, monkeypatch):
    import djinn.server.remote_tensor_runtime as runtime_module
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        budget.limit_bytes = 0

        async def forbidden(*args, **kwargs):
            pytest.fail('CPU materialization launched before host admission')

        with monkeypatch.context() as patch:
            patch.setattr(runtime_module, 'run_completion_safe', forbidden)
            with pytest.raises(RemoteTensorV2Error, match='HOST_PAYLOAD_LIMIT'):
                x.materialize()
        assert not session._ambiguous
        wait_released(budget)
        budget.limit_bytes = None
        assert torch.equal(x.materialize(), torch.ones(4))
        wait_released(budget)


def test_output_serialization_failure_releases_charge(worker, budget, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        serialize = SecureSerializer.serialize_response

        def fail_output(response):
            if 'data' in response:
                assert budget.snapshot()['reserved_bytes'] > 0
                raise RuntimeError('output serialization injected failure')
            return serialize(response)

        with monkeypatch.context() as patch:
            patch.setattr(SecureSerializer, 'serialize_response', staticmethod(fail_output))
            with pytest.raises(RemoteTensorV2Error, match='output serialization injected failure'):
                x.materialize()
        wait_released(budget)


def test_segmented_output_serialization_failure_releases_charge(worker, budget, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4096))
        serialize = SecureSerializer.serialize_response_segments

        def fail_output(response):
            if 'data' in response:
                assert budget.snapshot()['reserved_bytes'] > 0
                raise RuntimeError('segmented output serialization injected failure')
            return serialize(response)

        with monkeypatch.context() as patch:
            patch.setattr(
                SecureSerializer, 'serialize_response_segments',
                staticmethod(fail_output),
            )
            with pytest.raises(
                RemoteTensorV2Error,
                match='segmented output serialization injected failure',
            ):
                x.materialize()
        wait_released(budget)


def test_output_delivery_abandonment_releases_charge(worker, budget, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        write = worker.transport.server._write_ingress_response

        async def abandon(writer, kind, body):
            response = SecureSerializer.deserialize_response(body)
            if 'data' in response:
                assert budget.snapshot()['reserved_bytes'] > 0
                writer.transport.abort()
                raise ConnectionResetError('injected abandoned output')
            return await write(writer, kind, body)

        with monkeypatch.context() as patch:
            patch.setattr(worker.transport.server, '_write_ingress_response', abandon)
            with pytest.raises((EOFError, ConnectionError)):
                x.materialize()
        wait_released(budget)


def test_cancelled_delivery_releases_output_charge(worker, budget, monkeypatch):
    entered = threading.Event()
    owner = []
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        write = worker.transport.server._write_ingress_response

        async def block(writer, kind, body):
            response = SecureSerializer.deserialize_response(body)
            if 'data' in response:
                owner.append(asyncio.current_task())
                entered.set()
                await asyncio.Event().wait()
            return await write(writer, kind, body)

        with monkeypatch.context() as patch:
            patch.setattr(worker.transport.server, '_write_ingress_response', block)
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                result = pool.submit(x.materialize)
                assert entered.wait(2)
                assert budget.snapshot()['reserved_bytes'] > 0
                worker.transport._loop.call_soon_threadsafe(owner[0].cancel)
                with pytest.raises((EOFError, ConnectionError)):
                    result.result(timeout=3)
        wait_released(budget)


def test_unknown_completion_quarantines_materialization_charge(worker, budget, monkeypatch):
    import djinn.server.completion_safe_launch as completion
    import djinn.server.remote_tensor_runtime as runtime_module

    session = RemoteTensorSession(worker.address)
    try:
        x = session.tensor(torch.ones(4))

        async def unknown(*args, **kwargs):
            assert budget.snapshot()['reserved_bytes'] > 0
            completion.mark_gpu_completion_unknown(RuntimeError('injected materialization fence failure'))

        with monkeypatch.context() as patch:
            patch.setattr(runtime_module, 'run_completion_safe', unknown)
            with pytest.raises(RemoteTensorV2Error, match='GPU_COMPLETION_UNKNOWN'):
                x.materialize()
        assert budget.snapshot()['reserved_bytes'] > 0
        assert worker.runtime.sessions[session.session_id].lease.resource_borrows == 1
    finally:
        # Test-only recovery: no actual GPU work was issued by the injected launch.
        with completion._fault_lock:
            completion._completion_fault = None
            retained = list(completion._quarantine)
            completion._quarantine.clear()
        for entry in retained:
            if isinstance(entry, tuple) and len(entry) == 3 and entry[0] is worker.runtime:
                entry[1].release()
                entry[2][1].release()
        session.close()
    wait_released(budget)


@pytest.mark.parametrize('release_mode', ['explicit', 'collection'])
def test_direct_materialize_response_owns_lease(worker, budget, release_mode):
    import gc
    import weakref
    from djinn.core.remote_tensor_contract import SCHEMA, OUTCOME_SCHEMA

    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(4.0))
        request = dict(schema=SCHEMA, outcome_schema=OUTCOME_SCHEMA,
                       session_id=session.session_id, epoch=session.epoch,
                       sequence=session._sequence, op='materialize', handle=x.handle_id,
                       **session._credentials)
        session._sequence += 1

        def direct_call():
            return asyncio.run_coroutine_threadsafe(
                worker.runtime.handle(request), worker.transport._loop
            ).result(timeout=3)

        response = direct_call()
        assert response['status'] == 'success'
        assert len(response['data']) == 16
        lease = weakref.ref(response['_remote_tensor_output_lease'])
        assert lease() is not None
        assert budget.snapshot()['reserved_bytes'] > 0
        assert worker.runtime.sessions[session.session_id].lease.resource_borrows == 0
        if release_mode == 'explicit':
            response['_remote_tensor_output_lease'].release()
            assert budget.snapshot()['reserved_bytes'] == 0
            del response
        else:
            del response
            gc.collect()
        wait_released(budget)
        assert lease() is None


def test_cancelled_cpu_copy_joins_before_releasing_charge(worker, budget, monkeypatch):
    import djinn.server.remote_tensor_runtime as runtime_module

    entered, finish = threading.Event(), threading.Event()
    task = []
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(4.0))
        original = runtime_module.run_completion_safe

        async def delayed(operation, *args, **kwargs):
            task.append(asyncio.current_task())

            def slow_copy():
                result = operation()
                entered.set()
                assert finish.wait(3)
                return result

            return await original(slow_copy, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(runtime_module, 'run_completion_safe', delayed)
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                result = pool.submit(x.materialize)
                try:
                    assert entered.wait(2)
                    worker.transport._loop.call_soon_threadsafe(task[0].cancel)
                    # A loop barrier ensures cancellation was delivered; an
                    # event-loop delay lets cancellation handlers make progress.
                    asyncio.run_coroutine_threadsafe(
                        asyncio.sleep(.02), worker.transport._loop
                    ).result(timeout=1)
                    assert not task[0].done()
                    assert not result.done()
                    assert budget.snapshot()['reserved_bytes'] > 0
                    assert worker.runtime.sessions[session.session_id].lease.resource_borrows == 1
                finally:
                    finish.set()
                with pytest.raises((EOFError, ConnectionError)):
                    result.result(timeout=3)
        wait_released(budget)
        assert worker.runtime.sessions[session.session_id].lease.resource_borrows == 0
