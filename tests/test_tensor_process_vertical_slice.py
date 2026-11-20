"""Production MessageType plants for the Tensor Process vertical slice.

These plants speak 0x1E/0x1F on the existing DjinnServer framing. They are
component correctness, not a paper result.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import queue
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest
import torch

import djinn.server.compiler_selective_capsule as selective_module
import djinn.server.server as server_module
from djinn.core.coordinator import CoordinatorConfig, DjinnCoordinator
from djinn.core.tensor_process_wire import TENSOR_PROCESS_PROTOCOL_VERSION
from djinn.errors import RemoteExecutionError, StaleEpochError, StateTransitionCollisionError
from djinn.server.compiler_selective_capsule import (
    SelectiveCertificationError,
    _storage_token,
)
from djinn.server.flow_control import get_flow_controller
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.resource_report import ResourceReporter
from djinn.server.server import DjinnServer
from djinn.server.session_manager import SessionManager
from djinn.server.storage_graph_m0 import StorageGraphM0Worker
from djinn.server.tensor_process_runtime import TensorProcessRuntime
from djinn.wire.transport.protocol import (
    MessageType,
    WIRE_PROTOCOL_MIN_VERSION,
    WIRE_PROTOCOL_VERSION,
)
from tests.test_compiler_selective_capsule import TinyFrozenBackbone, _native_step


class _KvStub:
    async def close_session(self, session_id):
        del session_id
        return 0


class TensorProcessLoopback:
    def __init__(self, server: DjinnServer):
        self.server = server
        self._ready = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.address = None

    def start(self) -> str:
        self._thread.start()
        kind, value = self._ready.get(timeout=30)
        assert kind == "ok", value
        self.address = value
        return value

    def stop(self) -> None:
        loop = getattr(self, "_loop", None)
        stop = getattr(self, "_stop", None)
        if loop is not None and stop is not None:
            loop.call_soon_threadsafe(stop.set)
        self._thread.join(timeout=30)

    def _run(self) -> None:
        asyncio.run(self._serve())

    async def _serve(self) -> None:
        self.server._task_lock = asyncio.Lock()
        self.server._pending_tasks = {}
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        listener = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        port = listener.sockets[0].getsockname()[1]
        self._ready.put(("ok", f"127.0.0.1:{port}"))
        async with listener:
            await self._stop.wait()

    async def _handle(self, reader, writer) -> None:
        peer = writer.get_extra_info("peername")
        try:
            while True:
                try:
                    header = await reader.readexactly(1)
                except (asyncio.IncompleteReadError, ConnectionResetError):
                    break
                keep_alive = await self.server._handle_message_type_protocol(
                    reader, writer, header[0], peer,
                )
                if not keep_alive:
                    break
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


def _make_server(sessions, store, *, node_id="tp-worker"):
    server = DjinnServer.__new__(DjinnServer)
    server.node_id = node_id
    server.capabilities = None
    server.flow_controller = get_flow_controller()
    server._resource_reporter = ResourceReporter(node_id)
    server._pending_tasks = {}
    server._tensor_process_runtime = TensorProcessRuntime(
        device=torch.device("cpu"),
        sessions=sessions,
        store=store,
        worker_generation=1,
        worker_process_epoch=server._resource_reporter.process_epoch,
        worker_id=node_id,
    )
    return server


@pytest.fixture
def tp_worker(monkeypatch):
    sessions = SessionManager(
        vmu=None, heartbeat_timeout_secs=30, monitor_interval_secs=60,
    )
    store = PersistentStateStore(device=torch.device("cpu"), session_manager=sessions)
    monkeypatch.setattr(server_module, "get_session_manager", lambda: sessions)
    monkeypatch.setattr(server_module, "get_kv_session_manager", lambda: _KvStub())
    monkeypatch.setattr(
        "djinn.server.persistent_state_store.get_persistent_state_store",
        lambda: store,
    )
    server = _make_server(sessions, store)
    torch.manual_seed(7)
    module = TinyFrozenBackbone().train()
    inputs = torch.randn(8, 4)
    target = torch.randint(0, 2, (8,))
    native = copy.deepcopy(module)
    deployed = server._tensor_process_runtime.deploy_module(
        copy.deepcopy(module), (inputs,), target,
    )
    loopback = TensorProcessLoopback(server)
    address = loopback.start()
    ctx = SimpleNamespace(
        server=server, runtime=server._tensor_process_runtime, sessions=sessions,
        store=store, address=address, deployed=deployed, inputs=inputs,
        target=target, native=native, loopback=loopback,
    )
    try:
        yield ctx
    finally:
        loopback.stop()
        server._tensor_process_runtime.close()
        sessions.cleanup_all()
        sessions.close()


def _coordinator(address: str) -> DjinnCoordinator:
    return DjinnCoordinator(CoordinatorConfig(node_id="tp-client", server_address=address))


async def _ready_client(address: str) -> DjinnCoordinator:
    coordinator = _coordinator(address)
    report = await coordinator._query_remote_capabilities()
    coordinator._worker_capabilities[coordinator.workers.default_worker_id] = report
    return coordinator


async def _adopt(coordinator, ctx, session_id, epoch, request_id):
    return await coordinator.adopt_remote_tensor_process(
        session_id=session_id, session_epoch=epoch,
        certificate_identity_digest=ctx.deployed["certificate_identity_digest"],
        text_artifact_digest=ctx.deployed["text_artifact_digest"],
        request_id=request_id,
    )


async def _execute(coordinator, ctx, adopted, session_id, epoch, request_id, inputs=None, target=None, **kwargs):
    return await coordinator.execute_remote_tensor_process(
        session_id=session_id, session_epoch=epoch,
        certificate_identity_digest=ctx.deployed["certificate_identity_digest"],
        text_artifact_digest=ctx.deployed["text_artifact_digest"],
        graph_id=adopted["graph_id"],
        continuation_id=adopted["continuation_id"],
        request_id=request_id,
        expected_logical_data_versions=adopted["logical_data_versions"],
        inputs=ctx.inputs if inputs is None else inputs,
        target=ctx.target if target is None else target,
        **kwargs,
    )


def test_storage_graph_injection_keeps_private_default_constructor():
    private = StorageGraphM0Worker(device="cpu", worker_generation=3)
    assert private._owns_sessions is True
    sessions = SessionManager(vmu=None, heartbeat_timeout_secs=5, monitor_interval_secs=5)
    store = PersistentStateStore(device=torch.device("cpu"), session_manager=sessions)
    injected = StorageGraphM0Worker(
        device="cpu", worker_generation=9, sessions=sessions, store=store,
        worker_process_epoch="epoch-9", worker_id="worker-9",
    )
    assert injected.sessions is sessions
    assert injected.store is store
    assert injected._owns_sessions is False
    injected.close()
    assert sessions.monitor_thread.is_alive()
    private.close()
    sessions.cleanup_all()
    sessions.close()


def test_v6_is_negotiated_successor_and_v5_still_intersects():
    assert WIRE_PROTOCOL_VERSION == 6
    assert WIRE_PROTOCOL_MIN_VERSION == 5
    assert TENSOR_PROCESS_PROTOCOL_VERSION == 6
    assert MessageType.TENSOR_PROCESS_ADOPT == 0x1E
    assert MessageType.TENSOR_PROCESS_EXECUTE == 0x1F


def test_coordinator_tensor_process_client_does_not_import_server():
    source = inspect.getsource(DjinnCoordinator.adopt_remote_tensor_process)
    source += inspect.getsource(DjinnCoordinator.execute_remote_tensor_process)
    source += inspect.getsource(DjinnCoordinator._tensor_process_identity)
    assert "djinn.server" not in source


def test_plants_1_8_10_15_17_18_two_sessions_share_physical_text(tp_worker):
    ctx = tp_worker

    async def body():
        client_a = await _ready_client(ctx.address)
        client_b = await _ready_client(ctx.address)
        adopted_a = await _adopt(client_a, ctx, "session-a", 1, "adopt-a")
        adopted_b = await _adopt(client_b, ctx, "session-b", 1, "adopt-b")
        assert adopted_a["text_storage_tokens"] == adopted_b["text_storage_tokens"]
        assert len(set(adopted_a["text_storage_tokens"].values())) == adopted_a["accounting"]["unique_text_tokens"]

        first_native = _native_step(ctx.native, ctx.inputs, ctx.target)
        first = await _execute(client_a, ctx, adopted_a, "session-a", 1, "step-1")
        torch.testing.assert_close(first["loss"], first_native, rtol=1e-7, atol=1e-8)
        adopted_a["logical_data_versions"] = first["logical_data_versions"]

        second_native = _native_step(ctx.native, ctx.inputs, ctx.target)
        second = await _execute(
            client_a, ctx, adopted_a, "session-a", 1, "step-2",
            output_mode="audit",
        )
        torch.testing.assert_close(second["loss"], second_native, rtol=1e-7, atol=1e-8)
        assert second["R_guard_snapshot_bytes"] == ctx.runtime.physical_inventory()["R_bytes"]
        assert second["R_guard_snapshot_bytes"] > 0

        replay = await _execute(
            client_a, ctx, adopted_a, "session-a", 1, "step-2",
            output_mode="audit",
        )
        assert replay["replayed"] is True
        assert replay["R_guard_snapshot_bytes"] == second["R_guard_snapshot_bytes"]
        torch.testing.assert_close(replay["loss"], second["loss"], rtol=0, atol=0)

        with pytest.raises(StateTransitionCollisionError):
            await _execute(
                client_a, ctx, adopted_a, "session-a", 1, "step-2",
                inputs=ctx.inputs + 1, output_mode="audit",
            )
        adopted_a["logical_data_versions"] = second["logical_data_versions"]

        views = second["views"]
        for name, view in views.items():
            assert "stride" in view
            assert len(view["stride"]) == len(view["shape"])
            assert "storage_offset" in view
            assert int(view["storage_offset"]) >= 0
            assert view["nbytes"] >= 0
            if view["shape"]:
                assert view["stride"]
                assert view["nbytes"] > 0

        accounting = ctx.runtime.physical_inventory()
        assert accounting["unique_text_tokens"] == len(set(adopted_a["text_storage_tokens"].values()))
        assert accounting["N_sessions"] == 2
        assert accounting["physical_state_bytes"] == accounting["expected_steady_bytes"]
        assert accounting["unique_data_tokens"] * min(accounting["D_bytes"], 1) >= 1
        assert accounting["construction_seed_bytes"] >= 0
        tokens_a = adopted_a["text_storage_tokens"]
        executed_b = await _execute(client_b, ctx, adopted_b, "session-b", 1, "b-step-1")
        assert executed_b["status"] == "success"
        assert "views" not in executed_b
        assert "text_storage_tokens" not in executed_b
        tokens_b = adopted_b["text_storage_tokens"]
        assert tokens_a == tokens_b

        with pytest.raises(RemoteExecutionError, match="graph_id mismatch"):
            await client_b.execute_remote_tensor_process(
                session_id="session-b", session_epoch=1,
                certificate_identity_digest=ctx.deployed["certificate_identity_digest"],
                text_artifact_digest=ctx.deployed["text_artifact_digest"],
                graph_id=adopted_a["graph_id"],
                continuation_id=adopted_b["continuation_id"],
                request_id="steal",
                expected_logical_data_versions=adopted_b["logical_data_versions"],
                inputs=ctx.inputs, target=ctx.target,
            )

    asyncio.run(body())


def test_plant_2_omitted_bn_mutation_refuses_at_worker_registration(tp_worker, monkeypatch):
    original = selective_module._mutation_targets

    def omit_running_mean(signature, buffers):
        return tuple(name for name in original(signature, buffers) if name != "bn.running_mean")

    monkeypatch.setattr(selective_module, "_mutation_targets", omit_running_mean)
    module = TinyFrozenBackbone().train()
    inputs, target = torch.randn(8, 4), torch.randint(0, 2, (8,))
    with pytest.raises(SelectiveCertificationError, match="uncertified R storage"):
        tp_worker.runtime.deploy_module(module, (inputs,), target)


def test_plants_3_4_lineage_and_graph_edits_refuse_before_operator(tp_worker):
    ctx = tp_worker

    async def body():
        client = await _ready_client(ctx.address)
        adopted = await _adopt(client, ctx, "session-lineage", 1, "adopt")
        capsule = ctx.runtime._programs[ctx.deployed["certificate_identity_digest"]].capsule
        original_token = capsule._lineage_token
        capsule._lineage_token = "separately-exported-program"
        with pytest.raises(RemoteExecutionError, match="lineage"):
            await _execute(client, ctx, adopted, "session-lineage", 1, "bad-lineage")
        capsule._lineage_token = original_token
        original_ids = capsule._graph_object_ids
        capsule._graph_object_ids = (id(object()), id(object()))
        with pytest.raises(RemoteExecutionError, match="lineage|graph object"):
            await _execute(client, ctx, adopted, "session-lineage", 1, "bad-graph")
        capsule._graph_object_ids = original_ids
    asyncio.run(body())


def test_steady_admit_uses_pinned_lineage_fence(tp_worker):
    ctx = tp_worker
    capsule = ctx.runtime._programs[ctx.deployed["certificate_identity_digest"]].capsule
    calls = {"n": 0}
    original = capsule._validate_lineage

    def counted() -> None:
        calls["n"] += 1
        original()

    capsule._validate_lineage = counted  # type: ignore[method-assign]

    async def body():
        client = await _ready_client(ctx.address)
        adopted = await _adopt(client, ctx, "session-fence", 1, "adopt")
        adopt_validates = calls["n"]
        assert adopt_validates >= 1
        first = await _execute(client, ctx, adopted, "session-fence", 1, "s1")
        adopted["logical_data_versions"] = first["logical_data_versions"]
        second = await _execute(client, ctx, adopted, "session-fence", 1, "s2")
        assert second["status"] == "success"
        assert "views" not in second
        assert second["receipt_id"] == "s2"
        assert calls["n"] == adopt_validates
        receipt = ctx.runtime.graph.authority_store._transition_receipts[
            ("session-fence", "s2")
        ]
        assert receipt["views"]

    asyncio.run(body())


def test_plant_5_schema_visible_text_write_refuses(tp_worker):
    frozen = torch.ones(4)
    from djinn.server.compiler_selective_capsule import _ReadOnlyStorageBarrier
    token = (str(frozen.device), _storage_token(frozen))
    with pytest.raises(SelectiveCertificationError, match="write to protected storage"):
        with _ReadOnlyStorageBarrier({token}):
            frozen.add_(1)
    assert torch.equal(frozen, torch.ones(4))


def test_plant_a1_live_r_mutation_refuses_and_restores_shared_text(tp_worker):
    ctx = tp_worker
    digest = ctx.deployed["certificate_identity_digest"]
    capsule = ctx.runtime._programs[digest].capsule
    original = capsule.compute_on_staged

    def planted(state, inputs, target):
        result = original(state, inputs, target)
        with torch.no_grad():
            state["backbone.weight"].view(-1)[0].add_(1)
        return result

    async def body():
        client = await _ready_client(ctx.address)
        adopted = await _adopt(client, ctx, "session-a1", 1, "adopt")
        text = ctx.runtime._text[ctx.deployed["text_artifact_digest"]].tensors
        before = text["backbone.weight"].detach().clone()
        versions = dict(adopted["logical_data_versions"])
        capsule.compute_on_staged = planted  # type: ignore[method-assign]
        with pytest.raises(RemoteExecutionError, match="uncertified R storage"):
            await _execute(client, ctx, adopted, "session-a1", 1, "mutate-r")
        assert adopted["logical_data_versions"] == versions
        assert torch.equal(text["backbone.weight"], before)

    asyncio.run(body())


def test_plant_9_stale_generation_and_data_version_are_effect_free(tp_worker):
    ctx = tp_worker

    async def body():
        client = await _ready_client(ctx.address)
        adopted = await _adopt(client, ctx, "session-stale", 1, "adopt")
        first = await _execute(client, ctx, adopted, "session-stale", 1, "ok")
        adopted["logical_data_versions"] = {
            key: value + 1 for key, value in first["logical_data_versions"].items()
        }
        with pytest.raises(RemoteExecutionError, match="stale Data version"):
            await _execute(client, ctx, adopted, "session-stale", 1, "stale-data")
        client._worker_capabilities[client.workers.default_worker_id]["worker_generation"] = 99
        with pytest.raises(RemoteExecutionError, match="stale worker generation"):
            await _adopt(client, ctx, "session-stale-gen", 1, "stale-gen")

    asyncio.run(body())


def test_plant_11_crash_cuts(tp_worker):
    ctx = tp_worker

    async def body():
        client = await _ready_client(ctx.address)
        adopted = await _adopt(client, ctx, "session-crash", 1, "adopt")
        versions = dict(adopted["logical_data_versions"])

        ctx.runtime._injected_crash_cut = "before_staging"
        with pytest.raises(RemoteExecutionError, match="before staging"):
            await _execute(client, ctx, adopted, "session-crash", 1, "cut-1")
        assert adopted["logical_data_versions"] == versions

        ctx.runtime._injected_crash_cut = "before_publication"
        with pytest.raises(RemoteExecutionError, match="before publication"):
            await _execute(client, ctx, adopted, "session-crash", 1, "cut-2")
        ctx.runtime._injected_crash_cut = None
        first = await _execute(client, ctx, adopted, "session-crash", 1, "cut-2-retry")
        assert first["replayed"] is False

        ctx.runtime._injected_crash_cut = "after_publication"
        adopted["logical_data_versions"] = first["logical_data_versions"]
        with pytest.raises(RemoteExecutionError, match="after publication"):
            await _execute(client, ctx, adopted, "session-crash", 1, "cut-3")
        ctx.runtime._injected_crash_cut = None
        replay = await _execute(client, ctx, adopted, "session-crash", 1, "cut-3")
        assert replay["replayed"] is True

    asyncio.run(body())


def test_plant_13_adoption_policy(tp_worker):
    ctx = tp_worker

    async def body():
        client = await _ready_client(ctx.address)
        with pytest.raises(RemoteExecutionError, match="unknown certificate"):
            await client.adopt_remote_tensor_process(
                session_id="session-unknown", session_epoch=1,
                certificate_identity_digest="missing",
                text_artifact_digest=ctx.deployed["text_artifact_digest"],
                request_id="unknown-cert",
            )
        with pytest.raises(RemoteExecutionError, match="text artifact digest mismatch"):
            await client.adopt_remote_tensor_process(
                session_id="session-mismatch", session_epoch=1,
                certificate_identity_digest=ctx.deployed["certificate_identity_digest"],
                text_artifact_digest="0" * 64,
                request_id="mismatch-text",
            )
        adopted = await _adopt(client, ctx, "session-ok", 1, "ok")
        assert adopted["text_artifact_digest"] == ctx.deployed["text_artifact_digest"]

    asyncio.run(body())


def test_plant_14_close_reclaims_data_remaining_session_keeps_text(tp_worker):
    ctx = tp_worker

    async def body():
        client_a = await _ready_client(ctx.address)
        client_b = await _ready_client(ctx.address)
        adopted_a = await _adopt(client_a, ctx, "session-close-a", 1, "adopt-a")
        adopted_b = await _adopt(client_b, ctx, "session-close-b", 1, "adopt-b")
        tokens = dict(adopted_b["text_storage_tokens"])
        await client_a.close_remote_session("session-close-a", epoch=1)
        assert "session-close-a" not in ctx.runtime._bindings
        assert "session-close-b" in ctx.runtime._bindings
        executed = await _execute(client_b, ctx, adopted_b, "session-close-b", 1, "after-close")
        assert executed["status"] == "success"
        assert tokens == adopted_b["text_storage_tokens"]

    asyncio.run(body())


def test_plant_14_lease_expiry_reclaims_data(monkeypatch):
    sessions = SessionManager(
        vmu=None, heartbeat_timeout_secs=30, monitor_interval_secs=0.015,
    )
    store = PersistentStateStore(device=torch.device("cpu"), session_manager=sessions)
    monkeypatch.setattr(server_module, "get_session_manager", lambda: sessions)
    monkeypatch.setattr(server_module, "get_kv_session_manager", lambda: _KvStub())
    monkeypatch.setattr(
        "djinn.server.persistent_state_store.get_persistent_state_store",
        lambda: store,
    )
    server = _make_server(sessions, store)
    torch.manual_seed(7)
    module = TinyFrozenBackbone().train()
    inputs, target = torch.randn(8, 4), torch.randint(0, 2, (8,))
    server._tensor_process_runtime.deploy_module(module, (inputs,), target)
    loopback = TensorProcessLoopback(server)
    address = loopback.start()
    ctx = SimpleNamespace(
        deployed=server._tensor_process_runtime._programs[
            next(iter(server._tensor_process_runtime._programs))
        ],
        address=address, inputs=inputs, target=target,
        runtime=server._tensor_process_runtime, server=server,
    )
    ctx.deployed = {
        "certificate_identity_digest": next(iter(server._tensor_process_runtime._programs)),
        "text_artifact_digest": next(
            iter(server._tensor_process_runtime._programs.values())
        ).text_digest,
    }
    try:
        async def body():
            client = await _ready_client(address)
            adopted = await _adopt(client, ctx, "lease-session", 1, "adopt")
            # Establish a live graph before expiring it. An 80 ms lease could
            # expire during adoption on a loaded CPU host, testing startup
            # timing instead of the cleanup property named by this control.
            assert adopted['graph_id'] in server._tensor_process_runtime.graph._graphs
            with sessions.lock:
                lease = sessions.sessions['lease-session']
                lease.last_heartbeat_monotonic = time.monotonic() - lease.timeout_secs - 1
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if adopted["graph_id"] not in server._tensor_process_runtime.graph._graphs:
                    break
                await asyncio.sleep(0.02)
            assert adopted["graph_id"] not in server._tensor_process_runtime.graph._graphs
        asyncio.run(body())
    finally:
        loopback.stop()
        server._tensor_process_runtime.close()
        sessions.cleanup_all()
        sessions.close()


@pytest.mark.gpu
def test_plant_16_resnet18_cuda_registration_oracle_on_production_runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if "lzma" not in sys.modules:
        stub = types.ModuleType("lzma")
        stub.open = lambda *args, **kwargs: None
        sys.modules["lzma"] = stub
    torchvision = pytest.importorskip("torchvision")
    sessions = SessionManager(vmu=None, heartbeat_timeout_secs=30, monitor_interval_secs=60)
    store = PersistentStateStore(device=torch.device("cuda:0"), session_manager=sessions)
    runtime = TensorProcessRuntime(
        device=torch.device("cuda:0"), sessions=sessions, store=store,
        worker_generation=1, worker_process_epoch="cuda-epoch", worker_id="tp-cuda",
    )
    try:
        torch.manual_seed(20260821)
        torch.cuda.manual_seed_all(20260821)
        module = torchvision.models.resnet18(weights=None).cuda().train()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        module.fc = torch.nn.Linear(module.fc.in_features, 10, device="cuda")
        inputs = torch.randn(2, 3, 64, 64, device="cuda")
        target = torch.tensor([2, 7], device="cuda")
        deployed = runtime.deploy_module(module, (inputs,), target)
        assert deployed["certificate_identity_digest"]
        capsule = runtime._programs[deployed["certificate_identity_digest"]].capsule
        assert len(capsule.certificate.mutation_targets) == 60
    finally:
        runtime.close()
        sessions.cleanup_all()
        sessions.close()
