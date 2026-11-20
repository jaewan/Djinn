"""Explicit immutable-backing delegation through the real wire protocol."""

from dataclasses import replace

import pytest
import torch

from djinn.frontend.core.remote_tensor_rpc import (
    RemoteTensorSession,
    SharedTensorCapability,
)
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from tests.test_remote_tensor_rpc import worker  # noqa: F401
from tests.test_remote_tensor_capacity_readiness import capacity_worker  # noqa: F401


def test_capability_attaches_exact_backing_without_reupload(worker):
    value = torch.arange(4096.0)
    with RemoteTensorSession(worker.address) as publisher:
        shared, capability = publisher.publish_immutable(value)
        with RemoteTensorSession(worker.address) as consumer:
            before = consumer.traffic_snapshot()["bytes_sent"]
            attached = consumer.attach_shared(capability)
            sent = consumer.traffic_snapshot()["bytes_sent"] - before

            assert attached.storage_id == shared.storage_id
            assert torch.equal(attached.materialize(), value)
            # The attach request is bounded metadata, not another 16 KiB body.
            assert sent < value.numel() * value.element_size()
            owners = worker.runtime.shared[shared.storage_id][1]
            assert owners == {
                id(worker.runtime.sessions[publisher.session_id].lease),
                id(worker.runtime.sessions[consumer.session_id].lease),
            }


def test_capability_is_explicit_generation_bound_authority(worker):
    with RemoteTensorSession(worker.address) as publisher, RemoteTensorSession(worker.address) as consumer:
        value, capability = publisher.publish_immutable(torch.ones(8))
        assert publisher.shared_capability(value) == capability

        with pytest.raises(RemoteTensorV2Error, match="foreign worker"):
            consumer.attach_shared(replace(capability, worker_epoch="another-generation"))
        assert consumer._sequence == 1  # local rejection sent no request

        forged = SharedTensorCapability(capability.worker_epoch, "x" * 43)
        with pytest.raises(RemoteTensorV2Error, match="expired"):
            consumer.attach_shared(forged)
        assert not consumer._ambiguous

        with pytest.raises(RemoteTensorV2Error, match="invalid"):
            consumer.attach_shared(dict(
                schema="djinn.remote-shared-capability/1",
                worker_epoch=None,
                token="x" * 43,
            ))


def test_capability_does_not_retain_backing_and_is_revoked_with_last_owner(worker):
    publisher = RemoteTensorSession(worker.address)
    shared, capability = publisher.publish_immutable(torch.ones(8))
    storage = shared.storage_id
    publisher.close()

    assert storage not in worker.runtime.shared
    assert capability.token not in worker.runtime.shared_capabilities
    with RemoteTensorSession(worker.address) as consumer:
        with pytest.raises(RemoteTensorV2Error, match="expired"):
            consumer.attach_shared(capability)
        assert not consumer._ambiguous


def test_attach_quota_refusal_publishes_no_owner_or_handle(worker):
    with RemoteTensorSession(worker.address) as publisher, RemoteTensorSession(worker.address) as consumer:
        shared, capability = publisher.publish_immutable(torch.ones(8))
        consumer.tensor(torch.ones(worker.runtime.max_bytes // 4))
        record = worker.runtime.sessions[consumer.session_id]
        handles = dict(record.handles)
        owners = set(worker.runtime.shared[shared.storage_id][1])

        with pytest.raises(RemoteTensorV2Error, match="session quota"):
            consumer.attach_shared(capability)

        assert not consumer._ambiguous
        assert record.handles == handles
        assert worker.runtime.shared[shared.storage_id][1] == owners


def test_attach_to_parked_backing_is_metadata_only_until_use(worker, monkeypatch):
    publisher = RemoteTensorSession(worker.address)
    consumer = RemoteTensorSession(worker.address)
    try:
        shared, capability = publisher.publish_immutable(torch.arange(8.0))
        publisher.park()
        assert shared.storage_id in worker.runtime.residency.parked

        original = worker.runtime.residency.restore
        calls = []

        def observe(storage):
            calls.append(storage)
            return original(storage)

        monkeypatch.setattr(worker.runtime.residency, "restore", observe)
        attached = consumer.attach_shared(capability)
        assert calls == []
        assert attached.storage_id in worker.runtime.residency.parked
        assert torch.equal(attached.materialize(), torch.arange(8.0))
        assert calls == [attached.storage_id]
    finally:
        publisher.close()
        consumer.close()


def test_capability_rotates_after_complete_retirement(worker):
    value = torch.ones(8)
    first = RemoteTensorSession(worker.address)
    _, old = first.publish_immutable(value)
    first.close()
    with RemoteTensorSession(worker.address) as second:
        _, new = second.publish_immutable(value)
        assert new.worker_epoch == old.worker_epoch
        assert new.token != old.token


def test_capability_attach_uses_existing_physical_backing(capacity_worker):
    """Runs on CPU and, when visible, on a real CUDA allocation."""
    worker = capacity_worker
    with RemoteTensorSession(worker.address) as publisher, RemoteTensorSession(worker.address) as consumer:
        shared, capability = publisher.publish_immutable(torch.arange(4096.0))
        allocated = worker.runtime.stats()["unique_tensor_bytes"]
        attached = consumer.attach_shared(capability)
        assert attached.storage_id == shared.storage_id
        assert worker.runtime.stats()["unique_tensor_bytes"] == allocated
        assert torch.equal(attached.materialize(), torch.arange(4096.0))
