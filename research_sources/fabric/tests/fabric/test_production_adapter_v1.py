import asyncio
import threading

import pytest
import torch

from djinn.core.coordinator import DjinnCoordinator
from djinn.fabric.production_adapter import (
    AdapterCapability,
    AdapterStaleEpochError,
    AdapterWorkerMismatchError,
    AsyncFabricIntegrationCoordinator,
    AsyncWorkerAdapter,
    ResourceTranslationConfig,
    UnsupportedOperationResult,
)
from djinn.fabric.resource_report import (
    ResourceReportValidationError,
    StaleResourceReportError,
)


def runtime_report(
    worker_id="worker-a",
    *,
    process_epoch="process-a",
    generation=1,
    private_states=None,
):
    private_states = [] if private_states is None else private_states
    parked = sum(item["bytes"] for item in private_states if item["residency"] == "parked")
    resident = sum(item["bytes"] for item in private_states if item["residency"] == "resident")
    return {
        "status": "success",
        "worker_id": worker_id,
        "generation": generation,
        "worker_process_epoch": process_epoch,
        "schema": "djinn.worker-resource/v1",
        "sampled_at_unix_s": 1.0,
        "hbm": {
            "total_bytes": 1000,
            "free_bytes": 500,
            "allocated_bytes": 400,
            "reclaimable_bytes": resident,
        },
        "pinned_host": {
            "capacity_bytes": 1000,
            "used_bytes": parked,
            "free_bytes": 1000 - parked,
            "reclaimable_bytes": parked,
        },
        "queue_depth": {"registration": 1, "execution": 2, "prefill": 1, "total": 4},
        "resident_model_keys": [],
        "private_states": private_states,
    }


class RuntimeDouble:
    def __init__(self):
        self.calls = []
        self.effects = 0
        self.results = {}
        self.execute_kwargs = []
        self.report = runtime_report()
        self.fail_import = None

    async def fence_remote_session(self, session_id, epoch, *, worker_id=None):
        self.calls.append(("fence", worker_id, session_id, epoch))
        return epoch

    async def execute_remote_model(self, fingerprint, inputs, **kwargs):
        self.execute_kwargs.append(kwargs)
        self.calls.append(("execute_rpc", kwargs["worker_id"], kwargs["execution_id"]))
        key = (kwargs["semantic_hints"]["session_id"], kwargs["execution_id"])
        if key not in self.results:
            self.effects += 1
            self.results[key] = {
                "status": "queued",
                "execution_id": kwargs["execution_id"],
                "fingerprint": fingerprint,
                "inputs": inputs,
            }
        return self.results[key]

    async def query_execution_result(self, execution_id, **kwargs):
        self.calls.append(("query", kwargs["worker_id"], execution_id))
        return {"status": "success", "execution_id": execution_id, "result": 7}

    async def send_signal_phase(
        self, session_id, phase, estimated_resume_ms=None, epoch=None, worker_id=None
    ):
        self.calls.append(("phase", worker_id, session_id, epoch, phase))
        return True

    async def get_worker_resource_report(self, worker_id=None):
        self.calls.append(("report", worker_id))
        return self.report

    async def move_remote_session_state(self, **kwargs):
        self.calls.append(("export", kwargs["source_worker_id"]))
        self.calls.append(("target_publish_begin", kwargs["target_worker_id"]))
        if self.fail_import is not None:
            self.calls.append(("source_abort", kwargs["source_worker_id"]))
            raise self.fail_import
        self.calls.append(("target_publish_all", kwargs["target_worker_id"]))
        self.calls.append(("source_commit_once", kwargs["source_worker_id"]))
        return {
            "status": "success",
            "source_worker_id": kwargs["source_worker_id"],
            "target_worker_id": kwargs["target_worker_id"],
        }


def adapter(worker_id="worker-a", runtime=None):
    return AsyncWorkerAdapter(
        worker_id,
        RuntimeDouble() if runtime is None else runtime,
        ResourceTranslationConfig(
            max_active_executions=4,
            max_queued_executions=4,
        ),
    )


def move_runtime(*, failure=None):
    """Real coordinator move algorithm over controlled transport primitives."""

    runtime = object.__new__(DjinnCoordinator)
    runtime.calls = []
    bundle = {
        "schema": "djinn.private-state/v1",
        "session_id": "session-a",
        "epoch": 5,
        "manifest": [{"state_id": "state-a"}],
        "bundle_digest": "bundle-a",
        "bundle_data": b"state-bytes",
    }

    async def fence(session_id, epoch, *, worker_id=None):
        runtime.calls.append(("fence", worker_id, session_id, epoch))
        return epoch

    async def export(**kwargs):
        runtime.calls.append(("export", kwargs["worker_id"]))
        return bundle

    async def import_(**kwargs):
        runtime.calls.append(("target_publish_begin", kwargs["worker_id"]))
        if failure is not None:
            raise failure
        runtime.calls.append(("target_publish_all", kwargs["worker_id"]))
        return {"imported_states": 1}

    async def commit(**kwargs):
        runtime.calls.append(("source_commit_once", kwargs["worker_id"]))
        return {"released_states": 1}

    async def abort(**kwargs):
        runtime.calls.append(("source_abort", kwargs["worker_id"]))
        return {"aborted": True}

    runtime.fence_remote_session = fence
    runtime.export_remote_session_state = export
    runtime.import_remote_session_state = import_
    runtime.commit_remote_session_export = commit
    runtime.abort_remote_session_export = abort
    return runtime


@pytest.mark.asyncio
async def test_worker_identity_is_bound_for_requests_and_reports():
    runtime = RuntimeDouble()
    worker = adapter(runtime=runtime)
    with pytest.raises(AdapterWorkerMismatchError):
        worker.require_worker("worker-b")

    runtime.report = runtime_report(worker_id="worker-b")
    with pytest.raises(AdapterWorkerMismatchError):
        await worker.resource_report()

    assert runtime.calls == [("report", "worker-a")]


@pytest.mark.asyncio
async def test_stale_epoch_is_rejected_before_adapter_effect():
    runtime = RuntimeDouble()
    worker = adapter(runtime=runtime)
    await worker.fence("session-a", 4)
    before = list(runtime.calls)

    with pytest.raises(AdapterStaleEpochError):
        await worker.execute("session-a", 3, "exec-a", "fingerprint-a", {})
    with pytest.raises(AdapterStaleEpochError):
        await worker.fence("session-a", 3)

    assert runtime.calls == before


@pytest.mark.asyncio
async def test_exact_execution_retry_reuses_runtime_result_and_executes_once():
    runtime = RuntimeDouble()
    worker = adapter(runtime=runtime)
    await worker.fence("session-a", 1)

    first = await worker.execute("session-a", 1, "exec-a", "fingerprint-a", {"x": 1})
    retry = await worker.execute("session-a", 1, "exec-a", "fingerprint-a", {"x": 1})
    completed = await worker.complete("session-a", 1, "exec-a")

    assert first is retry
    assert runtime.effects == 1
    assert completed["result"] == 7
    assert all(
        item["semantic_hints"]["_worker_id"] == "worker-a"
        for item in runtime.execute_kwargs
    )


@pytest.mark.asyncio
async def test_resource_generation_is_monotonic_and_resets_only_on_process_epoch():
    runtime = RuntimeDouble()
    worker = adapter(runtime=runtime)
    await worker.fence("session-a", 3)
    state = {
        "state_id": "state-a",
        "session_id": "session-a",
        "name": "private",
        "residency": "parked",
        "bytes": 20,
        "shape": [5],
        "dtype": "torch.float32",
    }
    runtime.report = runtime_report(generation=1, private_states=[state])
    runtime.report["_request_id"] = "transport-correlation-1"
    first = await worker.resource_report()
    assert first.worker_epoch == 1
    assert first.private_states[0].session_epoch == 3
    assert first.pinned_host.reclaimable_bytes == 20

    runtime.report = runtime_report(generation=2, private_states=[state])
    second = await worker.resource_report()
    assert (second.worker_epoch, second.generation) == (1, 2)

    with pytest.raises(StaleResourceReportError):
        await worker.resource_report()

    runtime.report = runtime_report(
        process_epoch="process-b", generation=1, private_states=[state]
    )
    restarted = await worker.resource_report()
    assert (restarted.worker_epoch, restarted.generation) == (2, 1)


@pytest.mark.asyncio
async def test_resource_translation_rejects_boolean_counts_and_tensor_values():
    runtime = RuntimeDouble()
    worker = adapter(runtime=runtime)
    runtime.report["hbm"]["total_bytes"] = True
    with pytest.raises(ResourceReportValidationError, match="bounded nonnegative integer"):
        await worker.resource_report()

    runtime.report = runtime_report()
    runtime.report["private_states"] = [
        {
            "state_id": "state-a",
            "session_id": "session-a",
            "name": "secret",
            "residency": "parked",
            "bytes": 8,
            "shape": [1],
            "dtype": "torch.int64",
            "tensor": torch.tensor([123456789]),
        }
    ]
    with pytest.raises(ResourceReportValidationError, match="tensor value is forbidden"):
        await worker.resource_report()

    runtime.report = runtime_report()
    runtime.report["invented_capacity"] = 0
    with pytest.raises(ResourceReportValidationError, match="unknown=.*invented_capacity"):
        await worker.resource_report()

    for invalid_request_id in (None, "", True, "x" * 257):
        runtime.report = runtime_report()
        runtime.report["_request_id"] = invalid_request_id
        with pytest.raises(ResourceReportValidationError, match="request ID is invalid"):
            await worker.resource_report()


@pytest.mark.asyncio
async def test_state_move_publishes_target_before_one_source_commit():
    runtime = move_runtime()
    source, target = adapter("worker-a", runtime), adapter("worker-b", runtime)
    await source.fence("session-a", 5)
    await target.fence("session-a", 5)
    runtime.calls.clear()

    result = await source.move_state_to(target, "session-a", 5)

    assert result["target_worker_id"] == "worker-b"
    assert runtime.calls.count(("target_publish_all", "worker-b")) == 1
    assert runtime.calls.count(("source_commit_once", "worker-a")) == 1
    assert runtime.calls.index(("target_publish_all", "worker-b")) < runtime.calls.index(
        ("source_commit_once", "worker-a")
    )


@pytest.mark.asyncio
async def test_target_failure_aborts_source_and_preserves_original_error():
    original = ValueError("target publication failed")
    runtime = move_runtime(failure=original)
    source, target = adapter("worker-a", runtime), adapter("worker-b", runtime)
    await source.fence("session-a", 5)
    await target.fence("session-a", 5)
    runtime.calls.clear()
    with pytest.raises(ValueError, match="target publication failed") as captured:
        await source.move_state_to(target, "session-a", 5)

    assert captured.value is original
    assert runtime.calls[-1] == ("source_abort", "worker-a")
    assert not any(event[0] == "source_commit_once" for event in runtime.calls)


@pytest.mark.asyncio
async def test_unsupported_capabilities_are_typed_and_effect_free():
    runtime = RuntimeDouble()
    worker = adapter(runtime=runtime)
    await worker.fence("session-a", 2)
    before = list(runtime.calls)

    results = (
        worker.cancel("session-a", 2, "exec-a"),
        worker.register("session-a", 2, "sha256:" + "0" * 64),
        worker.close("session-a", 2),
    )

    assert all(isinstance(item, UnsupportedOperationResult) for item in results)
    assert {item.capability for item in results} == {
        AdapterCapability.CANCELLATION,
        AdapterCapability.CANONICAL_MANIFEST_REGISTRATION,
        AdapterCapability.GENERAL_SESSION_CLOSE,
    }
    assert all(not item.supported and not item.effect_performed for item in results)
    assert runtime.calls == before


class TrackingLock:
    def __init__(self):
        self._lock = threading.RLock()
        self.held = False

    def __enter__(self):
        self._lock.acquire()
        self.held = True
        return self

    def __exit__(self, *_args):
        self.held = False
        self._lock.release()


@pytest.mark.asyncio
async def test_adapter_rpc_never_runs_under_reference_model_global_lock():
    lock = TrackingLock()
    release = asyncio.Event()
    runtime = RuntimeDouble()

    async def slow_execute(fingerprint, inputs, **kwargs):
        assert lock.held is False
        await release.wait()
        return {"status": "queued", "execution_id": kwargs["execution_id"]}

    runtime.execute_remote_model = slow_execute
    worker = adapter(runtime=runtime)
    coordinator = AsyncFabricIntegrationCoordinator(
        {"worker-a": worker}, reference_lock=lock
    )
    await coordinator.fence("session-a", 1, "worker-a")

    pending = asyncio.create_task(coordinator.execute(
        "session-a", 1, "worker-a", "exec-a", "fingerprint-a", {}
    ))
    await asyncio.sleep(0)
    # Local work can acquire the same process-wide lock while the RPC waits.
    coordinator.bind_session("session-b", 1, "worker-a")
    release.set()
    assert (await pending)["execution_id"] == "exec-a"


@pytest.mark.asyncio
async def test_every_integration_rpc_surface_runs_outside_reference_lock():
    lock = TrackingLock()
    runtime = RuntimeDouble()
    guarded_calls = []
    for name in (
        "fence_remote_session",
        "execute_remote_model",
        "query_execution_result",
        "send_signal_phase",
        "get_worker_resource_report",
        "move_remote_session_state",
    ):
        original = getattr(runtime, name)

        async def guarded(*args, _name=name, _original=original, **kwargs):
            assert lock.held is False
            guarded_calls.append(_name)
            return await _original(*args, **kwargs)

        setattr(runtime, name, guarded)

    source = adapter("worker-a", runtime)
    target = adapter("worker-b", runtime)
    coordinator = AsyncFabricIntegrationCoordinator(
        {"worker-a": source, "worker-b": target}, reference_lock=lock
    )
    await coordinator.fence("session-a", 1, "worker-a")
    await target.fence("session-a", 1)
    await coordinator.execute(
        "session-a", 1, "worker-a", "exec-a", "fingerprint-a", {}
    )
    await coordinator.complete("session-a", 1, "worker-a", "exec-a")
    await coordinator.park("session-a", 1, "worker-a")
    await coordinator.restore("session-a", 1, "worker-a")
    await coordinator.resource_report("worker-a")
    await coordinator.move_state("session-a", 1, "worker-a", "worker-b")

    assert set(guarded_calls) == {
        "fence_remote_session",
        "execute_remote_model",
        "query_execution_result",
        "send_signal_phase",
        "get_worker_resource_report",
        "move_remote_session_state",
    }
