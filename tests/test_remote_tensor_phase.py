"""One request owns grouped mutation through output capture and terminal park."""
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
from tests.test_remote_tensor_rpc import worker, completed_delivery  # noqa: F401


def test_phase_returns_exact_output_and_parks_before_acknowledgement(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(16.0))
        weight = session.tensor(torch.ones(16), immutable=True)
        with session.phase(x) as phase:
            x.add_(weight)
        assert torch.equal(phase.materialized, torch.arange(16.0) + 1)
        assert phase.placement["phase"] == "idle"
        assert not phase.placement["failed_storages"]
        stats = session.stats()
        assert stats["resident_tensor_bytes"] == 0
        assert stats["parked_tensor_bytes"] == 128
        # The ordinary transparent path can resume the same published value.
        assert torch.equal(x.materialize(), torch.arange(16.0) + 1)


def test_phase_output_refusal_precedes_group_mutation(worker, monkeypatch, completed_delivery):
    import djinn.backend.runtime.host_memory as host

    budget = HostMemoryBudget()
    monkeypatch.setattr(host, "get_host_memory_budget", lambda: budget)
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(4))
        budget.limit_bytes = 0
        with pytest.raises(RemoteTensorV2Error, match="HOST_PAYLOAD_LIMIT"):
            with session.phase(x):
                x.add_(1)
        budget.limit_bytes = None
        assert torch.equal(x.materialize(), torch.zeros(4))
        completed_delivery(session.session_id, "materialize")
        assert budget.snapshot()["reserved_bytes"] == 0


def test_allocating_phase_admits_new_backing_and_preserves_aliases(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(16.0))
        with session.phase(x) as phase:
            x.add_(1)
            y = x.clone()
            view = y.view(4, 4)
        assert torch.equal(phase.materialized, torch.arange(16.0) + 1)
        assert session.stats()["parked_tensor_bytes"] == 128
        assert view.storage_id == y.storage_id
        assert torch.equal(y.materialize(), torch.arange(16.0) + 1)


def test_allocating_phase_host_refusal_does_not_publish_mutation(worker, monkeypatch):
    # Use the store's existing budget: completed park transfers must retain
    # the same admission authority as the output lease.
    budget = worker.runtime.residency.store._shared_host_quota.budget
    monkeypatch.setattr(budget, "limit_bytes", None)
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(4))
        original = worker.runtime.output_admission.reserve
        charges = []

        async def observe_reserve(host_budget, owner, category, charge):
            charges.append(charge)
            return await original(host_budget, owner, category, charge)

        monkeypatch.setattr(worker.runtime.output_admission, "reserve", observe_reserve)
        with session.phase(x):
            x.add_(0)
        old_bound = charges[-1]
        # Restore before measuring an allocating phase; permit the previously
        # sufficient nonallocating bound but not the new clone's backing.
        assert torch.equal(x.materialize(), torch.zeros(4))
        charges.clear()
        budget.limit_bytes = old_bound
        with pytest.raises(RemoteTensorV2Error, match="HOST_PAYLOAD_LIMIT"):
            with session.phase(x):
                x.add_(1)
                x.clone()
        monkeypatch.setattr(worker.runtime.output_admission, "reserve", original)
        budget.limit_bytes = None
        assert len(charges) == 1
        # New retained backing and its prospective response descriptors are
        # both admitted before the first mutation/restore can launch.
        assert charges[0] >= old_bound + 16
        assert torch.equal(x.materialize(), torch.zeros(4))
        assert session.stats()["unique_tensor_bytes"] == 16
        assert budget.snapshot()["reserved_bytes"] == 0


def test_phase_rejects_foreign_output_before_capture(worker):
    with RemoteTensorSession(worker.address) as first, RemoteTensorSession(worker.address) as second:
        x = first.tensor(torch.ones(4))
        foreign = second.tensor(torch.ones(4))
        with pytest.raises(RemoteTensorV2Error, match="live owned"):
            with first.phase(foreign):
                x.add_(1)
        assert torch.equal(x.materialize(), torch.ones(4))


def test_phase_rechecks_custody_after_host_admission(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(4))
        original = worker.runtime.output_admission.reserve

        async def expire_after_admission(*args, **kwargs):
            lease = await original(*args, **kwargs)
            with worker.manager.lock:
                owner = worker.manager.sessions[session.session_id]
                for hold in owner.request_holds.values():
                    hold.deadline_monotonic = 0
            return lease

        monkeypatch.setattr(worker.runtime.output_admission, "reserve", expire_after_admission)
        with pytest.raises(RemoteTensorV2Error, match="request_deadline_exceeded"):
            with session.phase(x):
                x.add_(1)
                x.clone()
        monkeypatch.setattr(worker.runtime.output_admission, "reserve", original)
        assert torch.equal(x.materialize(), torch.zeros(4))
        assert session.stats()["unique_tensor_bytes"] == 16
        assert worker.runtime.output_admission._outstanding_bytes == 0


def test_phase_requires_work_and_preserves_session(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(4))
        with pytest.raises(RemoteTensorV2Error, match="captured operator"):
            with session.phase(x):
                pass
        assert torch.equal(x.materialize(), torch.ones(4))


def test_legacy_phase_without_size_hint_uses_conservative_compatibility(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(4))
        call = session._call

        def omit_hint(operation, **fields):
            if operation == "phase":
                fields.pop("materialize_bytes")
            return call(operation, **fields)

        session._call = omit_hint
        with session.phase(x) as phase:
            x.add_(1)
        assert torch.equal(phase.materialized, torch.ones(4))


def test_false_phase_size_hint_is_refused_before_mutation(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(4))
        call = session._call

        def corrupt_hint(operation, **fields):
            if operation == "phase":
                fields["materialize_bytes"] = 1
            return call(operation, **fields)

        session._call = corrupt_hint
        with pytest.raises(RemoteTensorV2Error, match="size mismatch"):
            with session.phase(x):
                x.add_(1)
        assert torch.equal(x.materialize(), torch.zeros(4))


def test_phase_delivery_uses_byte_admission_without_blocking_control_plane(worker, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    write = worker.transport.server._write_ingress_response

    async def hold_first_output(writer, kind, body):
        response = SecureSerializer.deserialize_response(body)
        if "data" in response and not entered.is_set():
            entered.set()
            assert await asyncio.to_thread(release.wait, 3)
        return await write(writer, kind, body)

    def phase(session, value):
        with session.phase(value) as result:
            value.add_(1)
        return result.materialized

    with RemoteTensorSession(worker.address) as first, RemoteTensorSession(worker.address) as second:
        x, y = first.tensor(torch.zeros(4)), second.tensor(torch.zeros(4))
        with monkeypatch.context() as patch:
            patch.setattr(worker.transport.server, "_write_ingress_response", hold_first_output)
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                one = pool.submit(phase, first, x)
                try:
                    assert entered.wait(2)
                    # Metadata/control traffic does not borrow the phase output slot.
                    assert second.stats()["sessions"] == 2
                    two = pool.submit(phase, second, y)
                    assert torch.equal(two.result(timeout=3), torch.ones(4))
                finally:
                    release.set()
                assert torch.equal(one.result(timeout=3), torch.ones(4))


def test_phase_serialization_failure_releases_both_delivery_slots(worker, monkeypatch):
    first = RemoteTensorSession(worker.address)
    try:
        x = first.tensor(torch.zeros(4096))

        def fail_output(response):
            if 'data' in response:
                raise RuntimeError('phase segmented serialization injected failure')
            return SecureSerializer.serialize_response(response)

        with monkeypatch.context() as patch:
            patch.setattr(
                SecureSerializer, 'serialize_response_segments',
                staticmethod(fail_output),
            )
            with pytest.raises(
                RemoteTensorV2Error,
                match='phase segmented serialization injected failure',
            ):
                with first.phase(x):
                    x.add_(1)
        assert first._ambiguous
    finally:
        first.close()

    # A leaked output charge would refuse this independent phase after the
    # injected committed-response failure.
    with RemoteTensorSession(worker.address) as second:
        y = second.tensor(torch.zeros(4096))
        with second.phase(y) as phase:
            y.add_(1)
        assert torch.equal(phase.materialized, torch.ones(4096))
