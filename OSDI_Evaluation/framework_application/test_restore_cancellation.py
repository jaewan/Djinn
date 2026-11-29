"""Fault control for cancellation during RemoteTensor parked-state restore."""

import asyncio
import threading

import pytest
import torch

from djinn.core.remote_tensor_contract import SCHEMA
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from tests.test_remote_tensor_rpc import worker  # noqa: F401


def test_cancelled_restore_joins_copy_and_keeps_completed_placement(worker, monkeypatch):
    session = RemoteTensorSession(worker.address)
    value = session.tensor(torch.arange(8.0))
    storage = value.storage_id
    session.park()
    assert storage in worker.runtime.residency.parked

    store = worker.runtime.residency.store
    entered = threading.Event()
    release = threading.Event()
    copies = []
    original = store._copy_to_device

    def delayed(host_value):
        restored = original(host_value)
        copies.append(restored.clone())
        entered.set()
        assert release.wait(5)
        return restored

    monkeypatch.setattr(store, "_copy_to_device", delayed)

    async def scenario():
        request = dict(
            schema=SCHEMA,
            session_id=session.session_id,
            epoch=1,
            op="restore",
            sequence=session._sequence,
            **session._credentials,
        )
        task = asyncio.create_task(worker.runtime.handle(request))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0.02)

        # Cancellation cannot abandon the issued physical copy or its request
        # custody. Placement is unpublished until that copy is joined.
        assert not task.done()
        assert storage in worker.runtime.residency.parked
        assert worker.runtime.sessions[session.session_id].lease.resource_borrows == 1

        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert len(copies) == 1
        assert torch.equal(copies[0], torch.arange(8.0))
        assert storage not in worker.runtime.residency.parked
        assert worker.runtime.sessions[session.session_id].lease.resource_borrows == 0

    future = asyncio.run_coroutine_threadsafe(scenario(), worker.transport._loop)
    try:
        future.result(timeout=10)
    finally:
        release.set()

    # The direct fault request consumed one protocol sequence even though its
    # requester observed cancellation. The completed placement remains usable.
    session._sequence += 1
    assert torch.equal(value.materialize(), torch.arange(8.0))
    session.close()
    assert store.stats()["host_reserved_bytes"] == 0
