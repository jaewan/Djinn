"""Parent-to-owner handoff controls, before any model or scheduler callback.

The real server/manager/QoS harness is intentional. Cancelling a scheduler child
after it starts is a different schedule from cancelling its logical owner before
Python has entered the owner's cleanup scope.
"""
import asyncio

import pytest
import pytest_asyncio

import djinn.server.server as server_module
from tests.request_lifetime_harness import build_harness, enable_real_scheduler


@pytest_asyncio.fixture
async def harness(monkeypatch):
    value = build_harness(monkeypatch, retention_seconds=60)
    enable_real_scheduler(value)
    monkeypatch.setenv('DJINN_REQUEST_CLEANUP_TIMEOUT_SECONDS', '0.2')
    cleanup_tasks = []
    create_task = asyncio.create_task

    def tracked_create(coroutine, *args, **kwargs):
        task = create_task(coroutine, *args, **kwargs)
        if coroutine.cr_code.co_name == '_cleanup_task':
            cleanup_tasks.append(task)
        return task

    monkeypatch.setattr(server_module.asyncio, 'create_task', tracked_create)
    yield value
    for task in cleanup_tasks:
        task.cancel()
    await asyncio.gather(*cleanup_tasks, return_exceptions=True)
    value.shutdown()


def request(async_mode):
    return {'session_id': 's', 'epoch': 1, 'fingerprint': 'fp', 'inputs': {},
            '_request_id': 'one', '_async_mode': async_mode,
            'execution_id': 'one'}


def assert_unstarted_released(harness):
    lease = harness.manager.sessions['s']
    assert lease.resource_borrows == 0
    assert not lease.terminal_obligations
    assert not harness.server._v1_requests
    assert not harness.server._pending_tasks
    assert harness.tenant.usage() == 0
    assert not harness.server._v1_output_charges
    assert harness.trace.count('request_release') == 1
    assert harness.trace.count('terminal_discharge') == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('async_mode', [False, True])
@pytest.mark.parametrize('cause', ['cancel', 'deadline'])
async def test_owner_cancelled_before_first_instruction_has_parent_cleanup(
        harness, monkeypatch, async_mode, cause):
    calls = []

    async def body(_request):
        calls.append('model')
        return {'status': 'success', 'result': 'unexpected'}

    harness.server._execute_model_impl = body
    create_task = asyncio.create_task

    def cancel_before_entry(coroutine, *args, **kwargs):
        is_owner = coroutine.cr_code.co_name == '_enter_v1_owner'
        if is_owner and cause == 'deadline':
            record = harness.server._v1_requests[('s', 1, 'one')]
            # Schedule the deadline ahead of the newly created owner. The
            # callback runs only once its owner reference has been published.
            asyncio.get_running_loop().call_soon(
                harness.server._on_v1_deadline, record)
        task = create_task(coroutine, *args, **kwargs)
        if is_owner and cause == 'cancel':
            task.cancel()
        return task

    monkeypatch.setattr(server_module.asyncio, 'create_task', cancel_before_entry)
    result = await harness.server._handle_execute_model(request(async_mode))
    expected = ('REQUEST_DEADLINE_EXCEEDED' if cause == 'deadline'
                else 'REQUEST_CANCELLED')
    assert result['code'] == expected
    assert calls == []
    assert_unstarted_released(harness)
    if async_mode:
        queried = await harness.server._handle_query_result(request(True))
        assert queried['code'] == expected
        retried = await harness.server._handle_execute_model(request(True))
        assert retried == queried
        assert harness.trace.count('request_admit') == 1
    closed = await harness.server._handle_close_session({'session_id': 's', 'epoch': 1})
    assert closed['status'] == 'success'
    assert harness.manager.sessions['s'].state.value == 'cleaned'


@pytest.mark.asyncio
@pytest.mark.parametrize('async_mode', [False, True])
@pytest.mark.parametrize('all_task_creation_fails', [False, True])
async def test_task_creation_failure_closes_coroutine_and_records_disposition(
        harness, monkeypatch, async_mode, all_task_creation_fails):
    created = []
    create_task = asyncio.create_task

    def refuse_owner(coroutine, *args, **kwargs):
        if all_task_creation_fails or coroutine.cr_code.co_name == '_enter_v1_owner':
            created.append(coroutine)
            raise RuntimeError('injected owner task creation failure')
        return create_task(coroutine, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(server_module.asyncio, 'create_task', refuse_owner)
        result = await harness.server._handle_execute_model(request(async_mode))
    assert result['code'] == 'REQUEST_START_FAILED'
    assert created and all(coroutine.cr_frame is None for coroutine in created)
    assert_unstarted_released(harness)
    if async_mode:
        queried = await harness.server._handle_query_result(request(True))
        assert queried == result
        assert await harness.server._handle_execute_model(request(True)) == result
        assert harness.trace.count('request_admit') == 1
    closed = await harness.server._handle_close_session({'session_id': 's', 'epoch': 1})
    assert closed['status'] == 'success'


@pytest.mark.asyncio
async def test_queued_ack_then_immediate_close_never_strands_owner(harness):
    """The original observed public-handler schedule, with no artificial yield."""
    async def body(_request):
        await asyncio.Event().wait()

    harness.server._execute_model_impl = body
    queued = await harness.server._handle_execute_model(request(True))
    assert queued['status'] == 'queued'
    closed = await harness.server._handle_close_session({'session_id': 's', 'epoch': 1})
    assert closed['status'] == 'success'
    result = await harness.server._handle_query_result(request(True))
    assert result['code'] == 'REQUEST_CANCELLED'
    assert_unstarted_released(harness)


@pytest.mark.asyncio
@pytest.mark.parametrize('async_mode', [False, True])
async def test_repeated_parent_cancel_cannot_abandon_prestart_disposition(
        harness, monkeypatch, async_mode):
    create_task = asyncio.create_task
    rollback_entered = asyncio.Event()
    finalize = harness.server._finalize_v1_before_start

    async def observed_finalize(*args, **kwargs):
        rollback_entered.set()
        return await finalize(*args, **kwargs)

    monkeypatch.setattr(harness.server, '_finalize_v1_before_start', observed_finalize)

    def cancel_owner(coroutine, *args, **kwargs):
        task = create_task(coroutine, *args, **kwargs)
        if coroutine.cr_code.co_name == '_enter_v1_owner':
            task.cancel()
        return task

    monkeypatch.setattr(server_module.asyncio, 'create_task', cancel_owner)
    submit = asyncio.create_task(harness.server._handle_execute_model(request(async_mode)))
    await asyncio.sleep(0)  # Submit has created its owner and awaits startup.
    await harness.server._task_lock.acquire()
    try:
        submit.cancel()
        await asyncio.wait_for(rollback_entered.wait(), 2)
        lease = harness.manager.sessions['s']
        assert lease.resource_borrows == 0
        assert lease.terminal_obligations == {'one'}
        assert not submit.done()
        submit.cancel()
        await asyncio.sleep(0)
        assert lease.terminal_obligations == {'one'}
    finally:
        harness.server._task_lock.release()
    with pytest.raises(asyncio.CancelledError):
        await submit
    assert_unstarted_released(harness)
    if async_mode:
        result = await harness.server._handle_query_result(request(True))
        assert result['code'] == 'REQUEST_CANCELLED'


@pytest.mark.asyncio
async def test_started_owner_publishes_without_allocating_an_insertion_task(
        harness, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()

    async def body(_request):
        entered.set()
        await release.wait()
        return {'status': 'success', 'result': 'completed'}

    harness.server._execute_model_impl = body
    queued = await harness.server._handle_execute_model(request(True))
    assert queued['status'] == 'queued'
    await entered.wait()
    owner = harness.server._v1_requests[('s', 1, 'one')].owner
    ensure_future = asyncio.ensure_future
    rejected = []

    def refuse_insertion_task(value, *args, **kwargs):
        if getattr(getattr(value, 'cr_code', None), 'co_name', '') == '_store_v1_outcome':
            rejected.append(value)
            value.close()
            raise RuntimeError('injected terminal insertion task allocation failure')
        return ensure_future(value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(server_module.asyncio, 'ensure_future', refuse_insertion_task)
        release.set()
        await owner
    assert rejected == [], 'terminal insertion must not allocate a mandatory task'
    result = await harness.server._handle_query_result(request(True))
    assert result['status'] == 'success' and result['result'] == 'completed'
    assert_unstarted_released(harness)


@pytest.mark.asyncio
async def test_started_owner_retains_disposition_if_retention_timer_cannot_start(
        harness, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()

    async def body(_request):
        entered.set()
        await release.wait()
        return {'status': 'success', 'result': 'completed'}

    harness.server._execute_model_impl = body
    assert (await harness.server._handle_execute_model(request(True)))['status'] == 'queued'
    await entered.wait()
    owner = harness.server._v1_requests[('s', 1, 'one')].owner
    create_task = asyncio.create_task
    refused = []

    def refuse_timer(coroutine, *args, **kwargs):
        if coroutine.cr_code.co_name == '_cleanup_task':
            refused.append(coroutine)
            raise RuntimeError('injected result retention timer allocation failure')
        return create_task(coroutine, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(server_module.asyncio, 'create_task', refuse_timer)
        release.set()
        await owner
    assert refused and all(coroutine.cr_frame is None for coroutine in refused)
    result = await harness.server._handle_query_result(request(True))
    assert result['status'] == 'success' and result['result'] == 'completed'
    assert await harness.server._handle_execute_model(request(True)) == result
    assert harness.trace.count('request_admit') == 1
    assert_unstarted_released(harness)
