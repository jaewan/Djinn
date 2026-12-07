"""CPU controls for real QoS/V1/public cohort wiring; not CUDA qualification."""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from djinn.server.qos.basic_scheduler import BasicQosScheduler, QoSClass
from djinn.server.qos.decode_coordinator import DecodeCoordinator
from djinn.server.tenant_resource_policy import TenantLimits, TenantResourcePolicy
from djinn.server.hybrid_executor import run_generation_loop
from OSDI_Evaluation.resubmission_replay.dormancy.test_decode_cohort import fixture
from OSDI_Evaluation.resubmission_replay.dormancy.test_owned_decode_cohort import owned


async def until(predicate):
    async def poll():
        while not predicate():
            await asyncio.sleep(0)
    await asyncio.wait_for(poll(), 3)


@pytest.mark.asyncio
async def test_aged_batch_precedes_new_realtime_decode():
    scheduler = BasicQosScheduler(1, escalation_delay_ms=100, aging_enabled=True)
    entered, release = asyncio.Event(), asyncio.Event()
    order = []
    async def blocker():
        entered.set()
        await release.wait()
    async def body(name):
        order.append(name)
    active = asyncio.create_task(scheduler.run(QoSClass.REALTIME, blocker, completion_safe=True))
    await entered.wait()
    old = asyncio.create_task(scheduler.run(QoSClass.BATCH, lambda: body('old'), completion_safe=True))
    await until(lambda: scheduler._queues[QoSClass.BATCH])
    scheduler._queues[QoSClass.BATCH][0].enqueued_at -= 1
    fresh = asyncio.create_task(scheduler.run(QoSClass.REALTIME, lambda: body('fresh'),
                         {'execution_phase': 'decode'}, completion_safe=True))
    await until(lambda: scheduler._queues[QoSClass.REALTIME])
    release.set()
    await asyncio.gather(active, old, fresh)
    assert order == ['old', 'fresh']
    assert scheduler._inflight_total == 0


@pytest.mark.asyncio
async def test_output_memory_does_not_consume_request_slot():
    policy = TenantResourcePolicy()
    policy.configure_tenant('t', TenantLimits(max_vram_gb=2, max_concurrent_requests=1))
    assert (await policy.admit_and_reserve('t', .5))[0]
    assert (await policy.reserve_memory('t', .75))[0]
    assert not (await policy.reserve_memory('t', 1))[0]
    assert (await policy.get_current_usage('t'))['active_requests'] == 1
    await policy.release_resources('t', .5)
    usage = await policy.get_current_usage('t')
    assert usage['active_requests'] == 0 and usage['vram_used_gb'] == .75
    assert (await policy.admit_and_reserve('t', .5))[0]
    await policy.release_memory('t', .75)
    assert (await policy.get_current_usage('t'))['active_requests'] == 1
    await policy.release_resources('t', .5)
    assert (await policy.get_current_usage('t'))['vram_used_gb'] == 0


def prepare_public(owned, monkeypatch, slots=2):
    h, cache, model, requests, budget = owned
    import djinn.server.server as server_module
    import djinn.server.hybrid_executor as hybrid
    import djinn.server.model_cache_v23 as caches
    import djinn.backend.runtime.host_memory as memory
    monkeypatch.setenv('DJINN_CPU_DECODE_COHORT', '1')
    monkeypatch.setattr(memory, '_budget', budget)
    monkeypatch.setattr(caches, 'get_model_cache_v23', lambda: cache)
    # Only leaf lookup/device services replaced. Execute handler/
    # V1 outcome and cohort model execution stay real; no wire transport here.
    cache.get_model = lambda fp: model
    monkeypatch.setattr(hybrid, 'get_hybrid_executor', lambda: SimpleNamespace())
    monkeypatch.setattr(server_module, 'get_vmu', lambda: h.vmu)
    h.vmu.get_stats = lambda: {}
    h.server.capabilities = None
    h.server.qos_scheduler = BasicQosScheduler(slots)
    h.server.tenant_resource_policy = TenantResourcePolicy()
    h.server._cpu_decode_coordinator = DecodeCoordinator(budget=budget, workspace_bytes=4096)
    messages = []
    for r in requests:
        m = r.snapshot()
        messages.append({'session_id': r.session_id, 'epoch': r.epoch,
                         '_session_id': r.session_id, 'fingerprint': 'fp',
                         'use_generate': True, 'max_new_tokens': 3,
                         'inputs': {'input_ids': m.pending_token,
                                    'past_key_values': m.past_key_values},
                         '_generation_response': 'tokens', '_v1_transport_owned': True,
                         '_exactness': 'tolerance'})  # batched decode is the tolerance tier
    return h, messages


@pytest.mark.asyncio
@pytest.mark.parametrize('slots,expected_sizes', [(1, [1, 1]), (2, [2])])
async def test_real_public_path_batches_without_second_admission(owned, monkeypatch, slots, expected_sizes):
    h, messages = prepare_public(owned, monkeypatch, slots)
    references = [run_generation_loop(owned[2], dict(m['inputs']), {'max_new_tokens': 3})
                  for m in messages]
    responses = await asyncio.wait_for(asyncio.gather(
        *(h.server._handle_execute_model(m) for m in messages)), 5)
    assert all(r['status'] == 'success' for r in responses), responses
    assert h.server._cpu_decode_coordinator.batch_sizes == expected_sizes
    assert h.trace.count('request_admit') == 2
    assert h.trace.count('request_started') == 2
    assert h.trace.count('request_release') == 2
    assert h.trace.count('terminal_discharge') == 2
    assert h.server.qos_scheduler._inflight_total == 0
    assert not h.server._v1_requests
    assert not owned[1]._placement_borrows
    for message, response, reference in zip(messages, responses, references):
        # Generation contract is produced by the normal server response builder.
        assert response['metrics']['generation']['generated_ids'] == reference['generated_ids'].reshape(-1).tolist()
        await h.server._release_v1_output_charge(message['_v1_transport_release_key'])
    assert owned[-1].snapshot()['reserved_bytes'] == 0
    usage = await h.server.tenant_resource_policy.get_current_usage('default')
    assert usage['active_requests'] == 0 and usage['vram_used_gb'] == 0


@pytest.mark.asyncio
async def test_member_cancellation_joins_shared_completion_before_releasing(owned, monkeypatch):
    h, messages = prepare_public(owned, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    def fence():
        entered.set()
        assert release.wait(3)
    h.server._cpu_decode_coordinator.synchronize = fence
    tasks = [asyncio.create_task(h.server._handle_execute_model(m)) for m in messages]
    await until(entered.is_set)
    for _ in range(3):
        tasks[0].cancel()
        await asyncio.sleep(0)
    assert not any(t.done() for t in tasks)
    assert h.server.qos_scheduler._inflight_total == 2
    assert all(s.resource_borrows == 1 for s in h.manager.sessions.values())
    release.set()
    results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 5)
    assert results[0]['code'] == 'REQUEST_CANCELLED'
    assert results[1]['status'] == 'error'
    assert h.trace.count('terminal_discharge') == 2
    assert not h.server._v1_requests
    assert not owned[1]._placement_borrows
    assert owned[-1].snapshot()['reserved_bytes'] == 0
    assert h.server.qos_scheduler._inflight_total == 0


@pytest.mark.asyncio
async def test_cancel_during_collection_does_not_abort_other_member(owned, monkeypatch):
    h, messages = prepare_public(owned, monkeypatch)
    coordinator = h.server._cpu_decode_coordinator
    coordinator.wait_seconds = .01
    tasks = [asyncio.create_task(h.server._handle_execute_model(m)) for m in messages]
    await until(lambda: any(len(g.members) == 2 for g in coordinator._pending.values()))
    tasks[0].cancel()
    results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 5)
    assert results[0]['code'] == 'REQUEST_CANCELLED'
    assert results[1]['status'] == 'success'
    assert coordinator.batch_sizes == [1]
    await h.server._release_v1_output_charge(messages[1]['_v1_transport_release_key'])
    assert owned[-1].snapshot()['reserved_bytes'] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('different', ['tenant', 'length', 'qos'])
async def test_incompatible_requests_do_not_merge(owned, monkeypatch, different):
    h, messages = prepare_public(owned, monkeypatch)
    if different == 'tenant':
        messages[1]['tenant_id'] = 'another'
    elif different == 'length':
        messages[1]['max_new_tokens'] = 2
    else:
        h.server._classify_qos = lambda r: (QoSClass.REALTIME if r['session_id'] == '0'
                                           else QoSClass.INTERACTIVE)
    responses = await asyncio.wait_for(asyncio.gather(
        *(h.server._handle_execute_model(m) for m in messages)), 5)
    assert all(r['status'] == 'success' for r in responses), responses
    assert h.server._cpu_decode_coordinator.batch_sizes == [1, 1]
    for m in messages:
        await h.server._release_v1_output_charge(m['_v1_transport_release_key'])
    assert owned[-1].snapshot()['reserved_bytes'] == 0


@pytest.mark.asyncio
async def test_public_close_waits_for_shared_fence(owned, monkeypatch):
    h, messages = prepare_public(owned, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    def fence():
        entered.set()
        assert release.wait(3)
    h.server._cpu_decode_coordinator.synchronize = fence
    await h.start_cleanup_loop()
    try:
        tasks = [asyncio.create_task(h.server._handle_execute_model(m)) for m in messages]
        await until(entered.is_set)
        close = asyncio.create_task(h.server._handle_close_session({'session_id': '0', 'epoch': 1}))
        await until(lambda: h.manager.sessions['0'].hard_revoked)
        assert not close.done() and h.manager.sessions['0'].resource_borrows == 1
        assert not h.vmu.arenas['0'].freed
        release.set()
        responses = await asyncio.wait_for(asyncio.gather(*tasks), 5)
        closed = await asyncio.wait_for(close, 5)
        assert closed['status'] == 'success'
        assert all(r['status'] == 'error' for r in responses)
        assert h.vmu.arenas['0'].freed
        assert not h.manager.sessions['0'].terminal_obligations
        assert owned[-1].snapshot()['reserved_bytes'] == 0
    finally:
        release.set()
        await h.stop_cleanup_loop()


@pytest.mark.asyncio
async def test_deadline_during_collection_issues_no_forward(owned, monkeypatch):
    h, messages = prepare_public(owned, monkeypatch, slots=1)
    h.server._cpu_decode_coordinator.wait_seconds = .01
    # Actual public deadline timer, rather than only a mock batch clock.
    messages[0]['request_timeout_ms'] = 1
    calls = []
    hook = owned[2].register_forward_pre_hook(lambda *args: calls.append(True))
    try:
        result = await asyncio.wait_for(h.server._handle_execute_model(messages[0]), 5)
    finally:
        hook.remove()
    assert result['code'] == 'REQUEST_DEADLINE_EXCEEDED', result
    assert not calls
    assert not h.server._cpu_decode_coordinator._pending
    assert owned[-1].snapshot()['reserved_bytes'] == 0
    assert h.trace.count('terminal_discharge') == 1


@pytest.mark.asyncio
async def test_public_retained_device_charge_reuses_request_slot(owned):
    h = owned[0]
    policy = h.server.tenant_resource_policy = TenantResourcePolicy()
    policy.configure_tenant('t', TenantLimits(max_vram_gb=2, max_concurrent_requests=1))
    assert (await policy.admit_and_reserve('t', .5))[0]
    key = ('s', 1, 'retained')
    request = {'_v1_record_key': key}
    plan = SimpleNamespace(cuda_bytes=1024**3, host_bytes=0)
    # This exercises the server reservation route, using byte metadata only;
    # no CUDA allocation is made by this CPU test.
    await h.server._reserve_v1_output_charge(request, plan, 't')
    assert (await policy.get_current_usage('t'))['active_requests'] == 1
    await policy.release_resources('t', .5)
    assert (await policy.get_current_usage('t'))['vram_used_gb'] == 1
    await h.server._release_v1_output_charge(key)
    await h.server._release_v1_output_charge(key)
    assert (await policy.get_current_usage('t'))['vram_used_gb'] == 0


@pytest.mark.asyncio
async def test_cancel_during_memory_admission_releases_host_reservation(owned):
    h, _, _, _, budget = owned
    import djinn.backend.runtime.host_memory as memory
    old_budget = memory._budget
    memory._budget = budget
    entered = asyncio.Event()
    async def reserve(*args):
        entered.set()
        await asyncio.Event().wait()
    h.server.tenant_resource_policy = SimpleNamespace(reserve_memory=reserve)
    task = asyncio.create_task(h.server._reserve_v1_output_charge(
        {'_v1_record_key': ('s', 1, 'r')},
        SimpleNamespace(cuda_bytes=1, host_bytes=256), 't'))
    try:
        await entered.wait()
        assert budget.snapshot()['reserved_bytes'] == 256
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert budget.snapshot()['reserved_bytes'] == 0
    finally:
        memory._budget = old_budget


@pytest.mark.asyncio
async def test_async_public_batch_records_one_terminal_and_replays(owned, monkeypatch):
    h, messages = prepare_public(owned, monkeypatch)
    h.server.execution_result_retention_seconds = 60
    for i, message in enumerate(messages):
        message['_async_mode'] = True
        message['execution_id'] = f'e{i}'
    queued = await asyncio.gather(*(h.server._handle_execute_model(m) for m in messages))
    assert all(r['status'] == 'queued' for r in queued)
    await until(lambda: len(h.server._task_results) == 2)
    assert h.trace.count('request_admit') == 2
    assert h.trace.count('terminal_discharge') == 2
    replay = await h.server._handle_execute_model(messages[0])
    assert replay['status'] == 'success'
    assert h.trace.count('request_admit') == 2
    assert h.server._cpu_decode_coordinator.batch_sizes == [2]
    for key in list(h.server._v1_output_charges):
        await h.server._release_v1_output_charge(key)
    h.server._task_results.clear()
    assert owned[-1].snapshot()['reserved_bytes'] == 0


@pytest.mark.asyncio
async def test_unknown_completion_quarantines_public_holds_and_charges(owned, monkeypatch):
    h, messages = prepare_public(owned, monkeypatch)
    def fence():
        raise RuntimeError('injected unknown completion')
    h.server._cpu_decode_coordinator.synchronize = fence
    results = await asyncio.wait_for(asyncio.gather(
        *(h.server._handle_execute_model(m) for m in messages)), 5)
    assert all(r['status'] == 'error' for r in results)
    assert all(lease.resource_borrows == 1 for lease in h.manager.sessions.values())
    assert owned[1]._placement_borrows
    assert owned[-1].snapshot()['reserved_bytes'] > 0
    usage = await h.server.tenant_resource_policy.get_current_usage('default')
    assert usage['active_requests'] == 2
    assert h.trace.count('request_release') == 0
    assert h.trace.count('terminal_discharge') == 2
    # owned fixture clears only these injected CPU faults and their quarantine.


@pytest.mark.asyncio
async def test_offloop_public_owners_drain_with_shared_cohort(owned, monkeypatch):
    h, messages = prepare_public(owned, monkeypatch)
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH', '1')
    responses = await asyncio.wait_for(asyncio.gather(
        *(h.server._handle_execute_model(m) for m in messages)), 5)
    assert all(r['status'] == 'success' for r in responses), responses
    assert h.server._cpu_decode_coordinator.batch_sizes == [2]
    assert not h.server._offloop_request_owners
    assert not h.server._offloop_execution_children
    for m in messages:
        await h.server._release_v1_output_charge(m['_v1_transport_release_key'])
    assert owned[-1].snapshot()['reserved_bytes'] == 0


@pytest.mark.asyncio
async def test_host_refusal_publishes_no_success_and_releases_parents(owned, monkeypatch):
    h, messages = prepare_public(owned, monkeypatch)
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    h.server._cpu_decode_coordinator.budget = HostMemoryBudget(1)
    calls = []
    hook = owned[2].register_forward_pre_hook(lambda *args: calls.append(True))
    try:
        responses = await asyncio.wait_for(asyncio.gather(
            *(h.server._handle_execute_model(m) for m in messages)), 5)
    finally:
        hook.remove()
    assert all(r['status'] == 'error' for r in responses)
    assert not calls
    assert h.trace.count('request_release') == 2
    assert h.trace.count('terminal_discharge') == 2
    assert h.server.qos_scheduler._inflight_total == 0
    assert not owned[1]._placement_borrows


@pytest.mark.asyncio
async def test_output_handoff_reuses_existing_host_charge_at_exact_budget(owned, monkeypatch):
    h = owned[0]
    import djinn.backend.runtime.host_memory as memory
    budget = memory.HostMemoryBudget(16)
    monkeypatch.setattr(memory, '_budget', budget)
    tensor = torch.ones(4)
    source = budget.retain('batch', 'retained_output', [tensor])
    key = ('s', 1, 'r')
    request = {'_v1_record_key': key, '_v1_retained_value': {'result': tensor}}
    from djinn.server.server import _plan_v1_detach
    from tests.test_request_lease_schedules_v1 import _slab_vmu
    plan = _plan_v1_detach({'result': tensor}, _slab_vmu())
    assert plan.host_bytes == 0
    await h.server._reserve_v1_output_charge(request, plan, 't')
    await h.server._commit_v1_output_charge(request, plan, {'result': tensor})
    source.release()
    assert budget.snapshot()['reserved_bytes'] == 16
    await h.server._release_v1_output_charge(key)
    assert budget.snapshot()['reserved_bytes'] == 0


@pytest.mark.asyncio
async def test_workspace_wait_can_abort_without_releasing_another_groups_slot(owned):
    from djinn.server.qos.decode_coordinator import CohortAborted
    coordinator=DecodeCoordinator(budget=owned[-1])
    await coordinator._working_slot.acquire()
    group=SimpleNamespace(abort=asyncio.Event(),members=[])
    waiting=asyncio.create_task(coordinator._acquire_working_slot(group))
    await asyncio.sleep(0)
    group.abort.set()
    with pytest.raises(CohortAborted):
        await asyncio.wait_for(waiting,1)
    assert coordinator._working_slot.locked()
    coordinator._working_slot.release()
    await coordinator._acquire_working_slot(SimpleNamespace(abort=asyncio.Event(),members=[]))
    coordinator._working_slot.release()


@pytest.mark.asyncio
async def test_workspace_acquire_cleanup_cancellation_does_not_leak_slot(owned):
    coordinator=DecodeCoordinator(budget=owned[-1])
    def cancel_self():asyncio.current_task().cancel()
    group=SimpleNamespace(abort=asyncio.Event(),members=[SimpleNamespace(hold=SimpleNamespace(check=cancel_self))])
    task=asyncio.create_task(coordinator._acquire_working_slot(group))
    with pytest.raises(asyncio.CancelledError):await task
    assert not coordinator._working_slot.locked()


@pytest.mark.asyncio
async def test_workspace_slot_survives_until_all_output_transfers_finish(owned):
    h,cache,model,requests,budget=owned
    coordinator=DecodeCoordinator(budget=budget,workspace_bytes=4096)
    holds=[]
    outputs=[]
    try:
        for r in requests:
            hold=h.manager.admit_request(r.session_id,r.epoch,r.request_id,r.deadline_monotonic)
            hold.grant_started();holds.append(hold)
        outputs=await asyncio.gather(*(coordinator.submit(hold=hold,model=model,cache=cache,
            fingerprint='fp',inputs={'input_ids':r.snapshot().pending_token,'past_key_values':r.snapshot().past_key_values},
            steps=3,tenant_id='default',qos_class=QoSClass.INTERACTIVE) for hold,r in zip(holds,requests)))
        assert coordinator._working_slot.locked()
        await outputs[0].close()
        assert coordinator._working_slot.locked()
        await outputs[1].close()
        assert not coordinator._working_slot.locked()
        assert budget.snapshot()['reserved_bytes']==0
    finally:
        for output in outputs:await output.close()
        for hold in holds:
            hold.release();h.manager.discharge_terminal_obligation(hold)
