"""Repaired-source actual CUDA controls; root admits GPU execution serially."""

import pytest
import torch

from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from tests.test_remote_tensor_rpc import worker  # noqa: F401
from tests.test_remote_tensor_phase_retain_gpu import _cuda_worker
from tests.test_remote_tensor_placement_repairs import direct


@pytest.mark.gpu
def test_cuda_restore_capacity_refuses_before_h2d_and_release_allows_exact_retry(worker, monkeypatch):
    _cuda_worker(worker)
    runtime = worker.runtime
    store = runtime.residency.store
    nbytes = 1024 * 1024
    runtime.worker_capacity_bytes = nbytes
    store.host_capacity_bytes = nbytes
    native = torch.arange(nbytes // 4, dtype=torch.float32)
    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        x = a.tensor(native)
        a.park()
        host = store._entries[x.storage_id].host_tensor
        y = b.tensor(torch.zeros_like(native))
        copies = []
        copy = store._copy_to_device
        def observe(source):
            copies.append(source.untyped_storage().nbytes())
            return copy(source)
        monkeypatch.setattr(store, '_copy_to_device', observe)
        with pytest.raises(RemoteTensorV2Error, match='worker quota'):
            a.restore()
        assert copies == []
        assert store._entries[x.storage_id].host_tensor is host
        assert store.stats()['host_reserved_bytes'] == nbytes
        assert runtime.resident_bytes() == nbytes
        b.release(y)
        a.restore()
        assert copies == [nbytes]
        assert runtime.resident_bytes() == nbytes
        assert store.stats()['host_reserved_bytes'] == 0
        assert torch.equal(x.materialize(), native)


@pytest.mark.gpu
@pytest.mark.parametrize('shared', [False, True])
def test_cuda_interrupted_park_retry_repairs_metadata_without_copy_or_charge(worker, monkeypatch, shared):
    _cuda_worker(worker)
    runtime = worker.runtime
    residency = runtime.residency
    store = residency.store
    nbytes = 1024 * 1024
    runtime.worker_capacity_bytes = nbytes
    store.host_capacity_bytes = nbytes
    native = torch.arange(nbytes // 4, dtype=torch.float32)
    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        x = a.tensor(native, immutable=shared)
        if shared:
            y = b.tensor(native, immutable=True)
            assert y.storage_id == x.storage_id
            assert a.park()['blocked_shared'] == [x.storage_id]
        target = b if shared else a
        first = runtime.sessions[a.session_id]
        original = residency._prepare_rebind
        def partial(storage, flat, *, parked):
            def install():
                first.handles = {h: (sid, flat.as_strided(v.shape, v.stride(), v.storage_offset()))
                                 for h, (sid, v) in first.handles.items()}
                raise MemoryError('actual CUDA partial park publication')
            return install
        with monkeypatch.context() as patch:
            patch.setattr(residency, '_prepare_rebind', partial)
            failed = direct(worker, target, 'park')
        assert failed['status'] == 'error' and failed['placement_state'] == 'unknown'
        assert residency._prepare_rebind == original
        entry = store._entries[x.storage_id]
        host = entry.host_tensor
        before = (entry.parks, entry.restores, entry.version, entry.last_access,
                  store.stats()['host_reserved_bytes'])
        def forbidden(*args, **kwargs):
            pytest.fail('metadata-only park repair submitted a copy or host reservation')
        with monkeypatch.context() as patch:
            for name in ('_copy_to_device', '_copy_to_host', '_reserve_host_bytes', '_adopt_host_reservation'):
                patch.setattr(store, name, forbidden)
            result = target.park()
        assert result['moved_bytes'] == 0
        assert entry.host_tensor is host
        assert before == (entry.parks, entry.restores, entry.version, entry.last_access,
                          store.stats()['host_reserved_bytes'])
        assert all(value.device.type == 'meta' for owner in runtime.sessions.values()
                   for sid, value in owner.handles.values() if sid == x.storage_id)
        if shared:
            assert runtime.shared[x.storage_id][0].device.type == 'meta'
        assert torch.equal(x.materialize(), native)
        if shared:
            assert torch.equal(y.materialize(), native)
