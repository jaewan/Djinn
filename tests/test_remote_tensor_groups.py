"""Transactional groups over the same real wire fixture as eager operators."""
from dataclasses import replace


import pytest
import torch
from tests import test_remote_tensor_rpc as rpc_tests
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error

worker = rpc_tests.worker


def test_group_matches_native_preserves_alias_and_out(worker, monkeypatch):
    import djinn.server.remote_tensor_runtime as module

    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.arange(12.0).reshape(3, 4))
        out = s.tensor(torch.zeros(3, 4))
        calls = []
        original = module.run_completion_safe

        async def observe(*args, **kwargs):
            calls.append(1)
            return await original(*args, **kwargs)

        monkeypatch.setattr(module, "run_completion_safe", observe)
        with s.group():
            view = x.t()
            assert view.add_(2) is view
            assert torch.add(x, x, out=out) is out
            result = torch.relu(out * 2).sum()
        assert len(calls) == 1
        assert view.storage_id == x.storage_id
        assert torch.equal(x.materialize(), torch.arange(12.0).reshape(3, 4) + 2)
        assert torch.equal(out.materialize(), (torch.arange(12.0).reshape(3, 4) + 2) * 2)
        assert torch.equal(result.materialize(), ((torch.arange(12.0) + 2) * 4).sum())
        assert x.remote_view.version == view.remote_view.version == 1


def test_capture_failure_and_caught_failure_commit_nothing(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(4))
        with pytest.raises(RemoteTensorV2Error):
            with s.group():
                y = x + 1
                x.add_(2)
                try:
                    x.materialize()
                except RemoteTensorV2Error:
                    pass
        assert torch.equal(x.materialize(), torch.ones(4))
        assert x.remote_view.version == 0
        with pytest.raises(RemoteTensorV2Error):
            _ = y.remote_view
        with pytest.raises(ValueError):
            with s.group():
                x.add_(3)
                raise ValueError("user abort")
        assert torch.equal(x.materialize(), torch.ones(4))


def test_worker_late_failure_rolls_back_entire_group(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(4))
        original = worker.runtime._prepare
        calls = []

        def fail(record, request):
            prepared = original(record, request)
            calls.append(1)
            if len(calls) == 2:
                operation = prepared.operation

                def failed():
                    operation()
                    raise RuntimeError("late group failure")

                return replace(prepared, operation=failed)
            return prepared

        monkeypatch.setattr(worker.runtime, "_prepare", fail)
        with pytest.raises(RemoteTensorV2Error, match="late group"):
            with s.group():
                x.add_(2)
                x.mul_(3)
        monkeypatch.setattr(worker.runtime, "_prepare", original)
        assert torch.equal(x.materialize(), torch.ones(4))
        assert x.remote_view.version == 0


def test_group_quota_counts_original_and_shadow_generations(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(4))
        worker.runtime.max_bytes = 40
        # Original16 + one protective shadow16 fit; later writes reuse it.
        with s.group():
            x.add_(2)
            x.mul_(3)
        assert torch.equal(x.materialize(), torch.full((4,), 9.))
        assert x.remote_view.version == 2
        # A further independent output still counts against the retained original.
        with pytest.raises(RemoteTensorV2Error, match="quota"):
            with s.group():
                x.add_(1)
                x.clone()
        assert torch.equal(x.materialize(), torch.full((4,), 9.))
        assert x.remote_view.version == 2


def test_group_shared_refusal_and_parked_restore(worker):
    with RemoteTensorSession(worker.address) as s:
        w = s.tensor(torch.ones(4), immutable=True)
        x = s.tensor(torch.arange(4.0))
        s.park()
        with s.group():
            y = torch.relu(x + w)
            z = y + y
        assert torch.equal(z.materialize(), (torch.arange(4.0) + 1) * 2)
        with pytest.raises(RemoteTensorV2Error, match="immutable"):
            with s.group():
                w.view(2, 2).add_(3)
        assert torch.equal(w.materialize(), torch.ones(4))


def test_group_rejects_nesting_and_operator_limit(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(4))
        with pytest.raises(RemoteTensorV2Error):
            with s.group():
                try:
                    with s.group():
                        pass
                except RemoteTensorV2Error:
                    pass
        with pytest.raises(RemoteTensorV2Error, match="oversized"):
            with s.group():
                for _ in range(33):
                    x = x + 1


def test_cancelled_group_waits_for_staged_work_without_publication(worker, monkeypatch):
    import asyncio
    import threading
    from djinn.core.remote_tensor_contract import SCHEMA
    from djinn.frontend.core.operator_identity import identity_from_callable

    s = RemoteTensorSession(worker.address)
    x = s.tensor(torch.ones(4))
    entered, release = threading.Event(), threading.Event()
    original = worker.runtime._prepare

    def delayed(record, request):
        prepared = original(record, request)

        def launch():
            value = prepared.operation()
            entered.set()
            assert release.wait(5)
            return value

        return replace(prepared, operation=launch)

    monkeypatch.setattr(worker.runtime, "_prepare", delayed)

    async def scenario():
        node = dict(
            operator=identity_from_callable(torch.ops.aten.add_.Scalar).to_dict(),
            args={"tuple": [{"tensor": x.handle_id}, 2]},
            kwargs={"dict": {}},
            outputs=["group:cancelled"],
        )
        request = dict(
            schema=SCHEMA,
            session_id=s.session_id,
            epoch=1,
            sequence=s._sequence,
            op="group",
            nodes=[node],
            expected_versions=dict(s._versions),
            **s._credentials,
        )
        task = asyncio.create_task(worker.runtime.handle(request))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        assert torch.equal(worker.runtime.sessions[s.session_id].handles[x.handle_id][1], torch.ones(4))
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert worker.runtime.sessions[s.session_id].versions[x.storage_id] == 0

    future = asyncio.run_coroutine_threadsafe(scenario(), worker.transport._loop)
    try:
        future.result(timeout=10)
    finally:
        release.set()
    s._sequence += 1
    monkeypatch.setattr(worker.runtime, "_prepare", original)
    assert torch.equal(x.materialize(), torch.ones(4))
    s.close()


def test_stale_group_versions_refuse_and_restore_client_metadata(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(4))
        original = s._call

        def stale(op, **fields):
            if op == "group":
                fields["expected_versions"] = {x.storage_id: 99}
            return original(op, **fields)

        monkeypatch.setattr(s, "_call", stale)
        before = s.stats()["executions"]
        with pytest.raises(RemoteTensorV2Error, match="stale"):
            with s.group():
                x.add_(2)
        assert x.remote_view.version == 0
        assert s.stats()["executions"] == before
        assert torch.equal(x.materialize(), torch.ones(4))


def test_malformed_success_disables_session_instead_of_replaying(worker, monkeypatch):
    s = RemoteTensorSession(worker.address)
    x = s.tensor(torch.ones(4))
    original = s._call

    def corrupt(op, **fields):
        reply = original(op, **fields)
        if op == "group":
            reply["bindings"] = {}
        return reply

    monkeypatch.setattr(s, "_call", corrupt)
    with pytest.raises(ValueError, match="bindings"):
        with s.group():
            _ = x + 1
    with pytest.raises(RemoteTensorV2Error, match="ambiguous"):
        x.materialize()
    s.close()


def test_unclassified_delivery_error_after_commit_is_ambiguous(worker, monkeypatch):
    from djinn.core.secure_serializer import SecureSerializer

    s = RemoteTensorSession(worker.address)
    x = s.tensor(torch.ones(4))
    original = SecureSerializer.deserialize_response

    def corrupt(payload):
        response = original(payload)
        if response.get("group_committed") is True:
            return dict(status="error", message="injected post-commit delivery error")
        return response

    monkeypatch.setattr(SecureSerializer, "deserialize_response", corrupt)
    with pytest.raises(RemoteTensorV2Error, match="post-commit"):
        with s.group():
            x.add_(2)
    assert torch.equal(worker.runtime.sessions[s.session_id].handles[x.handle_id][1], torch.full((4,), 3.0))
    with pytest.raises(RemoteTensorV2Error, match="ambiguous"):
        x.materialize()
    s.close()
