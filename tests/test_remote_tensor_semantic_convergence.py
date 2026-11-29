"""Shared semantic helpers must preserve eager versus group commit boundaries."""
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from tests.test_remote_tensor_rpc import worker
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error


@pytest.mark.parametrize('grouped', [False, True], ids=['eager', 'group'])
def test_offset_transpose_alias_repeated_writes_preserve_independent_snapshot(worker, grouped):
    initial = torch.arange(30., dtype=torch.float32).reshape(5, 6)
    expected = initial.clone()
    expected_view = expected[1:4].t()
    expected_view.add_(3)
    snapshot = expected_view.clone()
    expected_view.mul_(2)
    with RemoteTensorSession(worker.address) as session:
        base = session.tensor(initial)
        with session.group() if grouped else nullcontext():
            view = base[1:4].t()
            assert view.add_(3) is view
            independent = view.clone()
            assert view.mul_(2) is view
        assert torch.equal(base.materialize(), expected)
        assert torch.equal(view.materialize(), expected_view)
        assert torch.equal(independent.materialize(), snapshot)
        assert view.storage_id == base.storage_id
        assert independent.storage_id != base.storage_id
        assert view.remote_view.storage_offset == 6
        assert view.remote_view.stride == (1, 6)
        assert base.remote_view.version == view.remote_view.version == 2
        assert independent.remote_view.version == 0


@pytest.mark.parametrize('grouped', [False, True], ids=['eager', 'group'])
def test_out_nonzero_offset_destination_updates_all_aliases(worker, grouped):
    original = torch.arange(24., dtype=torch.float32).reshape(4, 6)
    expected = original.clone()
    expected_out = expected[1:3].t()
    torch.add(torch.ones(6, 2), torch.ones(6, 2), out=expected_out)
    expected_out.add_(4)
    with RemoteTensorSession(worker.address) as session:
        base = session.tensor(original)
        left = session.tensor(torch.ones(6, 2))
        with session.group() if grouped else nullcontext():
            destination = base[1:3].t()
            assert torch.add(left, left, out=destination) is destination
            assert destination.add_(4) is destination
        assert torch.equal(base.materialize(), expected)
        assert torch.equal(destination.materialize(), expected_out)
        assert destination.storage_id == base.storage_id
        assert destination.remote_view.version == base.remote_view.version == 2


@pytest.mark.parametrize('grouped', [False, True], ids=['eager-prefix-commits', 'group-prefix-rolls-back'])
def test_late_native_failure_preserves_correct_transaction_boundary(worker, monkeypatch, grouped):
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.ones(4))
        original = worker.runtime._prepare
        calls = []
        def prepare(record, request):
            prepared = original(record, request)
            if request['op'] != 'execute':
                return prepared
            calls.append(request['operator'])
            if len(calls) == 2:
                def fail_after_write():
                    prepared.operation()
                    raise RuntimeError('convergence late native failure')
                return replace(prepared, operation=fail_after_write)
            return prepared
        monkeypatch.setattr(worker.runtime, '_prepare', prepare)
        with pytest.raises(RemoteTensorV2Error, match='convergence late native failure'):
            with session.group() if grouped else nullcontext():
                value.add_(2)
                value.mul_(3)
        monkeypatch.setattr(worker.runtime, '_prepare', original)
        assert len(calls) == 2
        assert torch.equal(value.materialize(), torch.full((4,), 1. if grouped else 3.))
        assert value.remote_view.version == (0 if grouped else 1)
        # A proven uncommitted second request/group remains usable, not replayed.
        value.add_(1)
        assert torch.equal(value.materialize(), torch.full((4,), 2. if grouped else 4.))


@pytest.mark.parametrize('grouped', [False, True], ids=['eager', 'group'])
def test_immutable_offset_alias_refusal_preserves_private_prefix_boundary(worker, grouped):
    initial = torch.arange(16., dtype=torch.float32).reshape(4, 4)
    with RemoteTensorSession(worker.address) as session:
        shared = session.tensor(initial, immutable=True)
        private = session.tensor(torch.ones(4))
        with pytest.raises((RemoteTensorV2Error, ValueError), match='immutable'):
            with session.group() if grouped else nullcontext():
                private.add_(2)
                shared[1:, 1:].t().add_(9)
        assert torch.equal(shared.materialize(), initial)
        assert shared.remote_view.version == 0
        assert torch.equal(private.materialize(), torch.full((4,), 1. if grouped else 3.))
        assert private.remote_view.version == (0 if grouped else 1)


@pytest.mark.parametrize('grouped', [False, True], ids=['eager', 'group'])
def test_uncertain_strided_write_remains_refused_without_mutation(worker, grouped):
    original = torch.arange(30., dtype=torch.float32).reshape(5, 6)
    assert torch._debug_has_internal_overlap(original[1:4, 1:5].t()) == 2
    with RemoteTensorSession(worker.address) as session:
        base = session.tensor(original)
        with pytest.raises((RemoteTensorV2Error, ValueError), match='overlapping/uncertain'):
            with session.group() if grouped else nullcontext():
                base[1:4, 1:5].t().add_(1)
        assert torch.equal(base.materialize(), original)
        assert base.remote_view.version == 0


def test_slow_preparation_keeps_other_admission_and_both_renewals_live(worker, monkeypatch):
    import asyncio
    import threading
    import time
    # Exclude first-import setup from this deliberately short diagnostic lease.
    with RemoteTensorSession(worker.address) as warm:
        warm.tensor(torch.ones(4)).add_(1)
    worker.manager.heartbeat_timeout_secs = .6
    with RemoteTensorSession(worker.address) as first, RemoteTensorSession(worker.address) as other:
        value = first.tensor(torch.ones(4))
        entered = threading.Event()
        original = worker.runtime._prepare
        def prepare(record, request):
            if request['op'] == 'execute' and record.lease.session_id == first.session_id:
                entered.set()
                time.sleep(2.0)
            return original(record, request)
        monkeypatch.setattr(worker.runtime, '_prepare', prepare)
        errors = []
        def mutation():
            try:
                value.add_(2)
            except BaseException as error:
                errors.append(error)
        def another():
            try:
                other.stats()
            except BaseException as error:
                errors.append(error)
        before = {s.session_id: worker.manager.sessions[s.session_id].last_heartbeat_monotonic
                  for s in (first, other)}
        thread = threading.Thread(target=mutation)
        second = threading.Thread(target=another)
        thread.start()
        try:
            assert entered.wait(2)
            second.start()
            # A separate event-loop task must run before the two-second prepare
            # completes; the second request may wait for GPU admission normally.
            asyncio.run_coroutine_threadsafe(asyncio.sleep(.01), worker.transport._loop).result(.5)
            deadline = time.monotonic() + .5
            while not worker.manager.sessions[other.session_id].resource_borrows and time.monotonic() < deadline:
                time.sleep(.001)
            assert worker.manager.sessions[other.session_id].resource_borrows == 1
            time.sleep(.8)
            assert thread.is_alive()
            for s in (first, other):
                lease = worker.manager.sessions[s.session_id]
                assert lease.last_heartbeat_monotonic > before[s.session_id]
                assert not lease.is_expired
        finally:
            thread.join(5)
            if second.ident is not None:
                second.join(5)
        assert not errors and not thread.is_alive() and not second.is_alive()
        assert worker.runtime.sessions[first.session_id].sequence == 2
        assert worker.runtime.sessions[other.session_id].sequence == 1
        assert torch.equal(value.materialize(), torch.full((4,), 3.0))


def test_prelaunch_preparation_refusal_does_not_issue_cuda_fence(worker, monkeypatch):
    import asyncio
    import djinn.server.remote_tensor_runtime as module
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.ones(4))
        def refuse(*args):
            raise ValueError('preparation refused before GPU launch')
        monkeypatch.setattr(worker.runtime, '_prepare', refuse)
        # Exercise CUDA-placement fence selection without initializing CUDA or
        # running kernels. The real launch wrapper decides whether a fence is
        # necessary; this seam simply executes both supplied callbacks.
        monkeypatch.setattr(worker.runtime, 'device', torch.device('cuda:0'))
        def forbidden(*args, **kwargs):
            pytest.fail('prelaunch refusal issued a CUDA fence')
        monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
        async def joined(launch, synchronize, **kwargs):
            try:
                return await asyncio.to_thread(launch)
            finally:
                synchronize()
        monkeypatch.setattr(module, 'run_completion_safe', joined)
        outcomes = []
        original = worker.runtime.handle
        async def observed(request):
            result = await original(request)
            outcomes.append(result)
            return result
        monkeypatch.setattr(worker.runtime, 'handle', observed)
        with pytest.raises(RemoteTensorV2Error, match='preparation refused'):
            value.add_(2)
        assert outcomes[-1]['commit_state'] == 'uncommitted'
        assert outcomes[-1]['completion_state'] == 'not_launched'
        assert outcomes[-1]['worker_health'] == 'usable'
        monkeypatch.setattr(worker.runtime, 'device', torch.device('cpu'))
