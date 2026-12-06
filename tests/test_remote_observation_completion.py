"""Observation compute and snapshot share custody through one terminal fence."""
import weakref

import pytest
import torch

from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from tests.test_remote_tensor_rpc import worker  # noqa: F401


@pytest.mark.parametrize("many", [False, True])
def test_observation_has_one_join_with_private_outputs_retained(worker, monkeypatch, many):
    import djinn.server.remote_tensor_runtime as runtime
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.arange(16.))
        plan = RemoteTensorPlan.capture(session, lambda x: (x + 1) * 2, value)
        expected = (torch.arange(16.) + 1) * 2
        assert torch.equal(plan.observe(session, value), expected)
        original = runtime.run_completion_safe
        outcomes = []

        async def counted(operation, synchronize, **kwargs):
            def launch():
                result = operation()
                # Outcome keeps the private candidate and owned CPU snapshot.
                private, snapshot, descriptions = result
                assert type(private) is list
                tensors = [tensor for row in private for tensor in row]
                outcomes.append(([weakref.ref(v) for v in tensors], snapshot))
                return result

            def fence():
                assert outcomes and all(ref() is not None for ref in outcomes[-1][0])
                synchronize()

            return await original(launch, fence, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(runtime, "run_completion_safe", counted)
            result = plan.observe_many(session, [(value,)] * 2) if many else plan.observe(session, value)
        assert len(outcomes) == 1
        assert all(torch.equal(row, expected) for row in (result if many else [result]))
        assert worker.runtime.stats()["handles"] == 1


@pytest.mark.parametrize("many", [False, True])
def test_failed_snapshot_joins_and_keeps_original_handles(worker, monkeypatch, many):
    import djinn.server.remote_tensor_runtime as runtime
    worker.runtime.region_executor = "fx"
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.arange(16.))
        plan = RemoteTensorPlan.capture(session, lambda x: x + 1, value)
        plan.observe(session, value)
        original = runtime.run_completion_safe
        joins = []

        async def counted(operation, synchronize, **kwargs):
            def fence():
                synchronize()
                joins.append(True)
            return await original(operation, fence, **kwargs)

        def fail(rows):
            assert rows and rows[0]
            raise RuntimeError("snapshot failure after compute")

        with monkeypatch.context() as patch:
            patch.setattr(runtime, "run_completion_safe", counted)
            patch.setattr(runtime, "_pack_cpu_snapshots", fail)
            with pytest.raises(RemoteTensorV2Error, match="snapshot failure"):
                if many:
                    plan.observe_many(session, [(value,)] * 2)
                else:
                    plan.observe(session, value)
        assert joins == [True]
        assert worker.runtime.stats()["handles"] == 1
        assert torch.equal(value.materialize(), torch.arange(16.))


@pytest.mark.parametrize("route", ["single", "many", "transient"])
@pytest.mark.parametrize("partial_pack", [False, True])
def test_failed_final_fence_quarantines_private_observation(worker, monkeypatch, route, partial_pack):
    import gc
    import djinn.server.remote_tensor_runtime as runtime
    import djinn.server.completion_safe_launch as completion
    from djinn.server.remote_region_executor import RegionExecutable
    worker.runtime.region_executor = "fx"
    session = RemoteTensorSession(worker.address)
    try:
        value = session.tensor(torch.arange(16.))
        plan = RemoteTensorPlan.capture(session, lambda x: x + 1, value)
        plan.observe(session, value)
        original = runtime.run_completion_safe
        execute = RegionExecutable.__call__
        refs = []

        def watch_staging(executable, inputs):
            refs.append(weakref.ref(inputs[0]))
            return execute(executable, inputs)

        def incomplete_pack(rows):
            snapshot = torch.empty_like(rows[0][0], device="cpu")
            snapshot.copy_(rows[0][0])
            refs.extend(weakref.ref(tensor) for row in rows for tensor in row)
            refs.append(weakref.ref(snapshot))
            raise RuntimeError("packing failed after first snapshot copy")

        async def broken_fence(operation, synchronize, **kwargs):
            def launch():
                result = operation()
                private = result[0]
                assert type(private) is list
                tensors = [tensor for row in private for tensor in row]
                refs.extend(weakref.ref(t) for t in tensors)
                refs.append(weakref.ref(result[1]))
                return result

            def fail():
                synchronize()
                raise RuntimeError("injected terminal fence failure")

            return await original(launch, fail, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(completion, "_completion_fault", None)
            patch.setattr(completion, "_quarantine", [])
            patch.setattr(runtime, "run_completion_safe", broken_fence)
            if route == "transient":
                patch.setattr(RegionExecutable, "__call__", watch_staging)
            if partial_pack:
                patch.setattr(runtime, "_pack_cpu_snapshots", incomplete_pack)
            with pytest.raises(RemoteTensorV2Error, match="synchronization"):
                if route == "many":
                    plan.observe_many(session, [(value,)] * 2)
                elif route == "transient":
                    plan.observe_with_input(session, 0, torch.ones(16), value)
                else:
                    plan.observe(session, value)
            gc.collect()
            assert refs and all(ref() is not None for ref in refs)
            assert completion._quarantine
            with pytest.raises(completion.GpuCompletionUnknown):
                completion.assert_gpu_completion_known()
            assert worker.runtime.stats()["handles"] == 1
            # Production intentionally has no reset. This fake CPU failure
            # must drain test-only quarantined request holds before teardown.
            retained = list(completion._quarantine)
            completion._completion_fault = None
            completion._quarantine.clear()
            for owner in retained:
                if isinstance(owner, tuple) and len(owner) == 3 and owner[0] is worker.runtime:
                    owner[1].release()
    finally:
        # Fake fence only: no actual device work is pending in this CPU control.
        session.close()
