"""Shared physical capacity and independent owner/host limits."""
from contextlib import ExitStack, contextmanager
import threading
import pytest
import torch
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from djinn.server.remote_tensor_runtime import RemoteTensorRuntime
from tests.test_remote_tensor_rpc import worker


@pytest.fixture(params=['cpu', 'cuda:0'])
def capacity_worker(worker, request):
    if request.param == 'cuda:0' and not torch.cuda.is_available():
        pytest.skip('requires CUDA worker')
    # The fixture has no sessions/backing yet; qualify the same protocol on
    # actual CUDA in addition to the deterministic CPU composition controls.
    worker.runtime.device = torch.device(request.param)
    worker.runtime.residency.store.device = worker.runtime.device
    return worker


def test_shared_join_at_full_worker_capacity_and_duplicate_owner(capacity_worker):
    worker = capacity_worker
    worker.runtime.max_bytes = 64
    worker.runtime.worker_capacity_bytes = 256
    with ExitStack() as stack:
        sessions = [stack.enter_context(RemoteTensorSession(worker.address)) for _ in range(6)]
        first = sessions[0].tensor(torch.zeros(16), immutable=True)
        for i in range(1, 4):
            sessions[i].tensor(torch.full((16,), float(i)))
        assert worker.runtime.stats()['unique_tensor_bytes'] == 256
        joined = sessions[4].tensor(torch.zeros(16), immutable=True)
        duplicate = sessions[4].tensor(torch.zeros(16), immutable=True)
        assert joined.storage_id == duplicate.storage_id == first.storage_id
        assert worker.runtime.stats()['unique_tensor_bytes'] == 256
        assert torch.equal(joined.materialize(), torch.zeros(16))
        with pytest.raises(RemoteTensorV2Error, match='worker quota'):
            sessions[5].tensor(torch.ones(16))
        worker.runtime.max_handles = 2
        with pytest.raises(RemoteTensorV2Error, match='session quota'):
            sessions[4].tensor(torch.zeros(16), immutable=True)
    assert worker.runtime.stats()['unique_tensor_bytes'] == 0


def test_worker_owned_large_profile_is_negotiated_and_bounds_full_response(worker):
    profile = 32 * 1024**2
    worker.runtime.max_bytes = profile
    value = torch.arange(17 * 1024**2 // 4, dtype=torch.float32)
    with RemoteTensorSession(worker.address, expected_max_bytes=profile) as session:
        assert session.max_bytes == profile
        remote = session.tensor(value)
        assert torch.equal(remote.materialize(), value)
    assert worker.runtime.stats()['unique_tensor_bytes'] == 0


def test_profile_mismatch_is_refused_before_session_admission(worker):
    with pytest.raises(RemoteTensorV2Error, match='capacity profile mismatch'):
        RemoteTensorSession(worker.address, expected_max_bytes=32 * 1024**2)
    assert worker.manager.get_stats()['active_sessions'] == 0
    assert worker.runtime.sessions == {}


def test_configured_profile_keeps_default_and_enforces_ceiling(monkeypatch):
    from djinn.core.remote_tensor_contract import (
        MAX_BYTES, MAX_CONFIGURED_BYTES, configured_max_bytes,
    )
    monkeypatch.delenv('DJINN_REMOTE_TENSOR_MAX_BYTES', raising=False)
    assert configured_max_bytes() == MAX_BYTES
    monkeypatch.setenv('DJINN_REMOTE_TENSOR_MAX_BYTES', str(64 * 1024**2))
    assert configured_max_bytes() == 64 * 1024**2
    for invalid in ('x', str(MAX_BYTES - 1), str(MAX_CONFIGURED_BYTES + 1)):
        monkeypatch.setenv('DJINN_REMOTE_TENSOR_MAX_BYTES', invalid)
        with pytest.raises(ValueError):
            configured_max_bytes()


def test_shared_join_still_obeys_owner_byte_limit(worker):
    worker.runtime.max_bytes = 64
    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        a.tensor(torch.ones(16), immutable=True)
        b.tensor(torch.zeros(16))
        with pytest.raises(RemoteTensorV2Error, match='session quota'):
            b.tensor(torch.ones(16), immutable=True)


def test_independent_worker_and_host_limits(worker):
    runtime = RemoteTensorRuntime(worker.manager, 'cpu', max_bytes=64,
        worker_capacity_bytes=128, host_capacity_bytes=32)
    assert runtime.worker_capacity_bytes == 128
    assert runtime.residency.store.host_capacity_bytes == 32
    assert runtime.max_bytes == 64


@pytest.mark.parametrize('value', [0, -1, True, 1.5])
def test_invalid_capacity_is_refused_before_runtime_registration(worker, value):
    with pytest.raises(ValueError):
        RemoteTensorRuntime(worker.manager, 'cpu', worker_capacity_bytes=value)


def test_queue_report_tracks_execution_and_waiting_until_completion(worker, monkeypatch):
    import asyncio
    import time
    from concurrent.futures import ThreadPoolExecutor
    import djinn.server.remote_tensor_runtime as module
    from djinn.server.resource_report import ResourceReporter
    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        x = a.tensor(torch.ones(4))
        y = b.tensor(torch.ones(4))
        original = module.run_completion_safe
        released = threading.Event()
        async def delayed(*args, **kwargs):
            while not released.is_set():
                await asyncio.sleep(.001)
            return await original(*args, **kwargs)
        monkeypatch.setattr(module, 'run_completion_safe', delayed)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(lambda: x + x)
            second = pool.submit(lambda: y + y)
            try:
                deadline = time.monotonic() + 3
                expected = dict(admitted=2, waiting=1, executing=1)
                while worker.runtime.request_stats() != expected and time.monotonic() < deadline:
                    time.sleep(.001)
                assert worker.runtime.request_stats() == expected
                report = ResourceReporter('test').sample(worker.transport.server)
                assert report['remote_requests'] == expected
                assert report['queue_depth']['remote'] == 2
                assert report['queue_depth']['total'] >= 2
            finally:
                released.set()
            first.result(timeout=3)
            second.result(timeout=3)
        assert worker.runtime.request_stats() == dict(admitted=0, waiting=0, executing=0)


def test_shared_hit_reserves_no_new_device_allocation(worker, monkeypatch):
    import djinn.server.remote_tensor_runtime as module
    observed = []
    @contextmanager
    def preflight(device, size, **kwargs):
        observed.append(size)
        yield
    monkeypatch.setattr(module, 'device_allocation_preflight', preflight)
    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        a.tensor(torch.ones(16), immutable=True)
        assert observed[-1] == 64
        b.tensor(torch.ones(16), immutable=True)
        assert observed[-1] == 0


def test_shared_join_at_full_capacity_restores_parked_backing(capacity_worker):
    worker = capacity_worker
    worker.runtime.max_bytes = 64
    worker.runtime.worker_capacity_bytes = 64
    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        x = a.tensor(torch.ones(16), immutable=True)
        a.park()
        assert worker.runtime.stats()['parked_tensor_bytes'] == 64
        y = b.tensor(torch.ones(16), immutable=True)
        assert y.storage_id == x.storage_id
        assert worker.runtime.stats()['unique_tensor_bytes'] == 64
        assert worker.runtime.stats()['parked_tensor_bytes'] == 0
        assert torch.equal(y.materialize(), torch.ones(16))
