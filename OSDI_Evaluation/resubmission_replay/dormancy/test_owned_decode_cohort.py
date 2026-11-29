import asyncio
from dataclasses import replace
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget, HostMemoryRejected
from djinn.server import completion_safe_launch as completion
from djinn.server.model_cache_v23 import ModelCacheV23
from djinn.server.hybrid_executor import run_generation_loop
from tests.request_lifetime_harness import build_harness
from OSDI_Evaluation.resubmission_replay.dormancy.test_decode_cohort import fixture
from OSDI_Evaluation.resubmission_replay.dormancy.owned_decode_cohort import (
    CohortRequest, execute_owned_cohort,
)


@pytest.fixture
def owned(fixture, monkeypatch):
    model, members = fixture
    harness = build_harness(monkeypatch)
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    cache = ModelCacheV23.__new__(ModelCacheV23)
    cache.lock = threading.RLock()
    cache.vmu = SimpleNamespace(device=torch.device('cpu'))
    cache.models = {'fp': model}
    identity = {'incarnation': 1}
    model._djinn_placement_identity = identity
    cache._placements = {'fp': {'identity': identity, 'model': model, 'registration': None}}
    cache._placement_borrows = {}
    requests = [CohortRequest(m.session_id, m.epoch, 'request', time.monotonic() + 30,
                             lambda m=m: m) for m in members]
    budget = HostMemoryBudget(10**7)
    yield harness, cache, model, requests, budget
    # Only fake CPU completion failures are injected by these tests. Production
    # exposes no restart-free recovery from an unknown CUDA completion.
    completion._completion_fault = None
    for entry in completion._quarantine:
        if isinstance(entry, tuple) and len(entry) == 5 and isinstance(entry[0], list):
            holds, _, placement, temporary, retained = entry
            placement.close()
            for lease in (temporary, retained):
                if lease is not None:
                    lease.release()
            for hold in holds:
                hold.release()
    completion._quarantine.clear()
    harness.shutdown()


def execute(owned, **kwargs):
    h, cache, model, requests, budget = owned
    return execute_owned_cohort(h.manager, cache, model, 'fp', requests,
        budget=budget, steps=3, max_packed_kv_bytes=100000,
        workspace_bytes=4096, **kwargs)


def no_borrows(owned):
    h, cache, *_ = owned
    assert not cache._placement_borrows
    assert all(not lease.resource_borrows for lease in h.manager.sessions.values())


@pytest.mark.parametrize('layout', ['dynamic', 'static', 'reserved'])
def test_real_owners_span_launch_and_output_charge_survives_return(owned, layout):
    h, cache, model, requests, budget = owned
    references = [run_generation_loop(model, {'input_ids': r.snapshot().pending_token,
                  'past_key_values': r.snapshot().past_key_values}, {'max_new_tokens': 3})
                  for r in requests]
    observations = []
    def fence():
        observations.append(1)
        assert cache._placement_borrows == {1: 1}
        assert all(lease.resource_borrows == 1 for lease in h.manager.sessions.values())
        assert budget.snapshot()['categories']['working']['leases'] == 1
    owner = asyncio.run(execute(owned, synchronize=fence, cache_layout=layout))
    assert len(observations) == 5  # pack + three decode steps + detach
    no_borrows(owned)
    assert budget.snapshot()['reserved_bytes'] == owner.result.detached_output_bytes
    for actual, expected in zip(owner.result.members, references):
        assert torch.equal(actual.generated_ids, expected['generated_ids'])
        torch.testing.assert_close(actual.final_logits, expected['logits'][:, -1:, :],
                                   rtol=1e-5, atol=1e-6)
    owner.close()
    assert budget.snapshot()['reserved_bytes'] == 0
    owner.close()


def test_budget_refusal_rolls_back_before_forward(owned):
    h, cache, model, requests, budget = owned
    owned = (h, cache, model, requests, HostMemoryBudget(1))
    hook = model.register_forward_pre_hook(lambda *args: pytest.fail('unadmitted forward'))
    try:
        with pytest.raises(HostMemoryRejected):
            asyncio.run(execute(owned))
    finally:
        hook.remove()
    no_borrows(owned)
    assert owned[-1].snapshot()['reserved_bytes'] == 0


def test_authority_checks_scale_with_members_not_member_pairs(owned, monkeypatch):
    h, cache, model, requests, budget = owned
    expanded = []
    for i in range(8):
        original = requests[i % 2]
        member = replace(original.snapshot(), session_id=str(i))
        expanded.append(replace(original, session_id=str(i), snapshot=lambda member=member: member))
    calls = []
    check = h.manager.check_request_authority
    def observed(hold):
        calls.append(hold)
        return check(hold)
    monkeypatch.setattr(h.manager, 'check_request_authority', observed)
    owner = asyncio.run(execute((h, cache, model, expanded, budget)))
    owner.close()
    assert len(calls) <= 8 * 10  # Three steps and a bounded number of handoffs.


@pytest.mark.parametrize('layout', ['dynamic', 'static', 'reserved'])
def test_fp16_qwen_reserves_its_fp32_output_logits(owned, layout):
    h, cache, model, requests, budget = owned
    model.half()
    for index, request in enumerate(requests):
        original = request.snapshot()
        member = replace(original, past_key_values=tuple(
            tuple(t.half() for t in pair) for pair in original.past_key_values))
        requests[index] = replace(request, snapshot=lambda member=member: member)
    owner = asyncio.run(execute(owned, cache_layout=layout))
    try:
        assert all(m.final_logits.dtype == torch.float32 for m in owner.result.members)
        assert budget.snapshot()['reserved_bytes'] == owner.result.detached_output_bytes
    finally:
        owner.close()
    no_borrows(owned)


def test_partial_admission_failure_releases_earlier_member(owned):
    h, cache, model, requests, budget = owned
    requests[1] = replace(requests[1], epoch=-1)
    with pytest.raises((ValueError, RuntimeError)):
        asyncio.run(execute(owned))
    no_borrows(owned)
    assert budget.snapshot()['reserved_bytes'] == 0


def test_snapshot_identity_refused_before_allocation(owned):
    h, cache, model, requests, budget = owned
    original = requests[0].snapshot()
    requests[0] = replace(requests[0], snapshot=lambda: replace(original, epoch=2))
    with pytest.raises(ValueError, match='incarnation'):
        asyncio.run(execute(owned))
    no_borrows(owned)
    assert budget.snapshot()['reserved_bytes'] == 0


def test_cleanup_failure_does_not_strand_unpublished_output(owned, monkeypatch):
    h, cache, model, requests, budget = owned
    reserve = budget.reserve
    def failing_release(owner, category, nbytes):
        lease = reserve(owner, category, nbytes)
        if category == 'working':
            release = lease.release
            def fail():
                release()
                raise RuntimeError('injected cleanup failure')
            monkeypatch.setattr(lease, 'release', fail)
        return lease
    monkeypatch.setattr(budget, 'reserve', failing_release)
    with pytest.raises(RuntimeError, match='injected cleanup failure'):
        asyncio.run(execute(owned))
    no_borrows(owned)
    assert budget.snapshot()['reserved_bytes'] == 0


@pytest.mark.parametrize('blocked_operation', [1, 2, 5])
@pytest.mark.parametrize('layout', ['dynamic', 'static', 'reserved'])
def test_repeated_cancellation_waits_for_completion_before_releasing(owned, blocked_operation, layout):
    h, cache, model, requests, budget = owned
    entered, release = threading.Event(), threading.Event()
    calls = []
    def fence():
        calls.append(1)
        if len(calls) == blocked_operation:
            entered.set()
            assert release.wait(5), 'test did not release fence'
    async def scenario():
        task = asyncio.create_task(execute(owned, synchronize=fence, cache_layout=layout))
        try:
            async def wait_entered():
                while not entered.is_set():
                    await asyncio.sleep(0.001)
            await asyncio.wait_for(wait_entered(), 3)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert cache._placement_borrows == {1: 1}
            assert all(l.resource_borrows == 1 for l in h.manager.sessions.values())
            assert budget.snapshot()['reserved_bytes'] > 0
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(scenario())
    no_borrows(owned)
    assert budget.snapshot()['reserved_bytes'] == 0


@pytest.mark.parametrize('failed_operation', [1, 2, 5])
@pytest.mark.parametrize('layout', ['dynamic', 'static', 'reserved'])
def test_unknown_completion_quarantines_every_owner_and_blocks_reuse(owned, failed_operation, layout):
    h, cache, model, requests, budget = owned
    calls = []
    def fail_fence():
        calls.append(1)
        if len(calls) == failed_operation:
            raise RuntimeError('injected unknown completion')
    with pytest.raises(completion.GpuCompletionUnknown):
        asyncio.run(execute(owned, synchronize=fail_fence, cache_layout=layout))
    assert cache._placement_borrows == {1: 1}
    assert all(l.resource_borrows == 1 for l in h.manager.sessions.values())
    assert budget.snapshot()['reserved_bytes'] > 0
    assert completion._quarantine
    with pytest.raises(completion.GpuCompletionUnknown):
        completion.assert_gpu_completion_known()


@pytest.mark.parametrize('revoke_at', [1, 4, 5])
def test_revocation_during_completion_refuses_publication(owned, revoke_at):
    h, cache, model, requests, budget = owned
    calls = []
    def fence():
        calls.append(1)
        if len(calls) == revoke_at:
            lease = h.manager.sessions[requests[0].session_id]
            hold = next(iter(lease.request_holds.values()))
            h.manager.revoke_request_hold(hold, reason='test_close')
    with pytest.raises(RuntimeError):
        asyncio.run(execute(owned, synchronize=fence))
    assert calls == [1] * revoke_at
    no_borrows(owned)
    assert budget.snapshot()['reserved_bytes'] == 0


def test_real_server_close_waits_for_cohort_completion(owned):
    h, cache, model, requests, budget = owned
    entered, release = threading.Event(), threading.Event()
    def fence():
        entered.set()
        assert release.wait(5)
    async def scenario():
        await h.start_cleanup_loop()
        task = asyncio.create_task(execute(owned, synchronize=fence))
        closer = None
        try:
            async def wait_entered():
                while not entered.is_set():
                    await asyncio.sleep(0.001)
            await asyncio.wait_for(wait_entered(), 3)
            closer = asyncio.create_task(h.server._close_v1_session('0', 1))
            for _ in range(100):
                if h.manager.sessions['0'].hard_revoked:
                    break
                await asyncio.sleep(0.001)
            assert h.manager.sessions['0'].hard_revoked
            assert not closer.done()
            assert h.manager.sessions['0'].resource_borrows == 1
            assert '0' in h.vmu.live_generations()
            release.set()
            with pytest.raises(RuntimeError):
                await asyncio.wait_for(task, 3)
            await asyncio.wait_for(closer, 3)
            assert '0' not in h.vmu.live_generations()
        finally:
            release.set()
            await asyncio.gather(task, *([closer] if closer else []), return_exceptions=True)
            await h.stop_cleanup_loop()
    asyncio.run(scenario())
    no_borrows(owned)
    assert budget.snapshot()['reserved_bytes'] == 0
