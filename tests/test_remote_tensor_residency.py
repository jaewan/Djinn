"""Placement adapter counterexamples over the real operator protocol."""

import torch
import pytest
from tests import test_remote_tensor_rpc as rpc_tests

worker = rpc_tests.worker
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error


def test_park_preserves_full_backing_views_and_versions(worker):
    with RemoteTensorSession(worker.address) as s:
        native = torch.arange(20.0).reshape(4, 5)
        x = s.tensor(native)
        transposed = x.t()
        sliced = x[1:3]
        storage = x.storage_id
        before = x.remote_view.version
        result = s.park()
        assert not result["failed_storages"]
        assert result["stats"]["resident_tensor_bytes"] == 0
        assert result["stats"]["parked_tensor_bytes"] == 80
        assert result["stats"]["host_reserved_bytes"] == 80
        assert all(v.device.type == "meta" for _, v in worker.runtime.sessions[s.session_id].handles.values())
        assert torch.equal(sliced.materialize(), native[1:3])
        assert torch.equal(transposed.materialize(), native.t())
        assert x.storage_id == storage and x.remote_view.version == before
        assert s.stats()["host_reserved_bytes"] == 0
        assert transposed.add_(2) is transposed
        assert torch.equal(x.materialize(), native + 2)
        s.park()
    assert worker.runtime.residency.store.stats()["host_reserved_bytes"] == 0
    assert not worker.runtime.residency.parked


def test_shared_parks_only_after_all_owners_idle_and_restores_one_backing(worker):
    a = RemoteTensorSession(worker.address)
    b = RemoteTensorSession(worker.address)
    try:
        x = a.tensor(torch.ones(4, 4), immutable=True)
        y = b.tensor(torch.ones(4, 4), immutable=True)
        first = a.park()
        assert first["blocked_shared"] == [x.storage_id]
        assert first["stats"]["parked_tensor_bytes"] == 0
        second = b.park()
        assert second["stats"]["parked_tensor_bytes"] == 64
        assert second["stats"]["resident_tensor_bytes"] == 0
        assert second["stats"]["host_reserved_bytes"] == 64
        assert a.stats()["logical_tensor_bytes"] == 128
        assert torch.equal((x + x).materialize(), torch.full((4, 4), 2.0))
        assert a.stats()["host_reserved_bytes"] == 0
        rx = worker.runtime.sessions[a.session_id].handles[x.handle_id][1]
        ry = worker.runtime.sessions[b.session_id].handles[y.handle_id][1]
        assert rx.untyped_storage()._cdata == ry.untyped_storage()._cdata
        with pytest.raises(RemoteTensorV2Error, match="immutable"):
            y.add_(2)
        a.park()
        b.park()
        a.close()
        assert b.stats()["host_reserved_bytes"] >= 64
        assert torch.equal(y.materialize(), torch.ones(4, 4))
    finally:
        a.close()
        b.close()
    assert worker.runtime.residency.store.stats()["host_reserved_bytes"] == 0


def test_host_refusal_preserves_resident_and_retry_works(worker):
    store = worker.runtime.residency.store
    store.host_capacity_bytes = 0
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.arange(4.0))
        refused = s.park()
        assert refused["failed_storages"]
        assert refused["stats"]["resident_tensor_bytes"] == 16
        assert refused["stats"]["host_reserved_bytes"] == 0
        assert store.stats()["entries"] == 0
        assert torch.equal(x.materialize(), torch.arange(4.0))
        store.host_capacity_bytes = 16
        assert s.park()["stats"]["parked_tensor_bytes"] == 16
        assert s.restore()["stats"]["host_reserved_bytes"] == 0


def test_copy_failure_preserves_old_placement(worker, monkeypatch):
    store = worker.runtime.residency.store
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.arange(4.0))
        original = store._copy_to_host

        def fail(_):
            raise RuntimeError("copy fault")

        monkeypatch.setattr(store, "_copy_to_host", fail)
        assert s.park()["failed_storages"]
        assert store.stats()["host_reserved_bytes"] == 0
        monkeypatch.setattr(store, "_copy_to_host", original)
        assert torch.equal(x.materialize(), torch.arange(4.0))
        s.park()
        original = store._copy_to_device
        monkeypatch.setattr(store, "_copy_to_device", fail)
        with pytest.raises(RemoteTensorV2Error, match="copy fault"):
            x.materialize()
        assert s.stats()["parked_tensor_bytes"] == 16
        assert s.stats()["host_reserved_bytes"] == 16
        monkeypatch.setattr(store, "_copy_to_device", original)
        assert torch.equal(x.materialize(), torch.arange(4.0))


def test_new_owner_upload_reuses_parked_shared_backing(worker):
    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        x = a.tensor(torch.ones(4), immutable=True)
        a.park()
        y = b.tensor(torch.ones(4), immutable=True)
        assert y.storage_id == x.storage_id
        assert b.stats()["resident_tensor_bytes"] == 16
        assert b.stats()["host_reserved_bytes"] == 0
        assert torch.equal(y.materialize(), torch.ones(4))


def test_cancelled_park_joins_copy_and_keeps_completed_placement(worker, monkeypatch):
    import asyncio
    import threading
    from djinn.core.remote_tensor_contract import SCHEMA

    s = RemoteTensorSession(worker.address)
    x = s.tensor(torch.arange(8.0))
    store = worker.runtime.residency.store
    entered, release = threading.Event(), threading.Event()
    original = store._copy_to_host

    def delayed(value):
        host = original(value)
        entered.set()
        assert release.wait(5)
        return host

    monkeypatch.setattr(store, "_copy_to_host", delayed)

    async def scenario():
        request = dict(
            schema=SCHEMA, session_id=s.session_id, epoch=1, op="park", sequence=s._sequence, **s._credentials
        )
        task = asyncio.create_task(worker.runtime.handle(request))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        assert worker.runtime.sessions[s.session_id].lease.resource_borrows == 1
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert worker.runtime.stats()["parked_tensor_bytes"] == 32
        assert worker.runtime.sessions[s.session_id].lease.resource_borrows == 0

    # Submit to the same worker loop that owns the GPU mutex.
    future = asyncio.run_coroutine_threadsafe(scenario(), worker.transport._loop)
    try:
        future.result(timeout=10)
    finally:
        release.set()
    s._sequence += 1
    assert torch.equal(x.materialize(), torch.arange(8.0))
    s.close()
    assert store.stats()["host_reserved_bytes"] == 0


def test_internal_adoption_is_zero_copy_and_rejects_managed_store(worker):
    from djinn.server.persistent_state_store import PersistentStateStore, StateOwnershipViolation

    store = worker.runtime.residency.store
    flat = torch.arange(4.0)
    entry = store._adopt_completed_backing(state_id="private-test", session_id="private-test", tensor=flat)
    assert entry.device_tensor.untyped_storage()._cdata == flat.untyped_storage()._cdata
    store.release(state_id="private-test", session_id="private-test")
    managed = PersistentStateStore(device="cpu", session_manager=worker.manager)
    with pytest.raises(StateOwnershipViolation):
        managed._adopt_completed_backing(state_id="bad", session_id="bad", tensor=flat)
    with pytest.raises(ValueError):
        store._adopt_completed_backing(state_id="bad", session_id="bad", tensor=flat[1:])


def test_competing_admission_does_not_block_event_loop_during_park(worker, monkeypatch):
    import asyncio
    import threading
    from djinn.core.remote_tensor_contract import SCHEMA

    s = RemoteTensorSession(worker.address)
    s.tensor(torch.arange(8.0))
    store = worker.runtime.residency.store
    entered, release = threading.Event(), threading.Event()
    original = store._copy_to_host

    def delayed(value):
        host = original(value)
        entered.set()
        assert release.wait(5)
        return host

    monkeypatch.setattr(store, "_copy_to_host", delayed)

    async def scenario():
        request = dict(
            schema=SCHEMA, session_id=s.session_id, epoch=1, op="park", sequence=s._sequence, **s._credentials
        )
        parking = asyncio.create_task(worker.runtime.handle(request))
        assert await asyncio.to_thread(entered.wait, 5)
        competitor = asyncio.create_task(
            worker.runtime.handle(dict(schema=SCHEMA, session_id="contender", epoch=1, op="open"))
        )
        # If admission synchronously blocks on the copy's RLock, this event-loop
        # timer cannot fire until the injected copy times out and fails.
        await asyncio.sleep(0.03)
        assert not competitor.done()
        assert not release.is_set()
        release.set()
        result = await parking
        assert not result["failed_storages"]
        assert "error" not in await competitor

    future = asyncio.run_coroutine_threadsafe(scenario(), worker.transport._loop)
    try:
        future.result(timeout=10)
    finally:
        release.set()
    s._sequence += 1
    s.close()


def test_unrelated_parked_owner_adds_no_launch_or_fence(worker, monkeypatch):
    import djinn.server.remote_tensor_runtime as module

    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        x = a.tensor(torch.ones(4))
        b.tensor(torch.ones(4))
        b.park()
        calls = []
        original = module.run_completion_safe

        async def observe(*args, **kwargs):
            calls.append(1)
            return await original(*args, **kwargs)

        monkeypatch.setattr(module, "run_completion_safe", observe)
        y = x + x
        assert len(calls) == 1
        assert torch.equal(y.materialize(), torch.full((4,), 2.0))
        assert b.stats()["parked_tensor_bytes"] == 16
