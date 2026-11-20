"""CPU controls for the real off-loop seam; fake fences are not CUDA evidence."""
import asyncio
import contextvars
import contextlib
import gc
import threading
import time
from types import SimpleNamespace
import weakref

import pytest
import torch

import djinn.server.completion_safe_launch as launch_module
import djinn.server.gpu_serialization as serialization
from djinn.core.types import ExecutionPhase
from djinn.server.gpu_reservation import GpuReservationController
from djinn.server.hybrid_executor import HybridExecutor
from djinn.server.model_cache_v23 import ModelCacheV23


@pytest.fixture(autouse=True)
def isolated_worker(monkeypatch):
    monkeypatch.setattr(serialization, "_lock", None)
    monkeypatch.setattr(serialization, "_owner_task", None)
    # Production intentionally exposes no reset/retry for unknown completion.
    monkeypatch.setattr(launch_module, "_completion_fault", None)
    monkeypatch.setattr(launch_module, "_quarantine", [])
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
    monkeypatch.setenv("DJINN_OFFLOOP_MODEL_LAUNCH", "0")
    monkeypatch.setenv("DJINN_OFFLOOP_QWEN2_PROJECTION", "0")
    monkeypatch.setenv("DJINN_ENABLE_RING_TURNOVER", "1")
    monkeypatch.setenv("DJINN_RING_TURNOVER_ALLOWED_MODELS", "cpu-control")


def executor_fixture():
    executor = HybridExecutor.__new__(HybridExecutor)
    executor.meta_simulator = None
    executor.stream_compute = None
    executor.phase_executor = None
    executor._resolve_phase = lambda *args: ExecutionPhase.LLM_DECODE
    executor._prepare_inputs_for_phase = lambda _phase, inputs: inputs
    executor._ensure_model_on_gpu = lambda model: model
    executor._move_inputs_to_gpu = lambda inputs: inputs
    executor.vmu = SimpleNamespace(
        lock=threading.Lock(), reset_stack=lambda: None,
        get_stats=lambda: dict(vmu_total_allocated_mb=0, vmu_total_capacity_mb=0,
                               vmu_utilization_percent=0, persistent_allocated_mb=0))
    return executor


class CpuModel(torch.nn.Module):
    def __init__(self, callback):
        super().__init__()
        self.callback = callback
        self.config = SimpleNamespace(_name_or_path="cpu-control", _commit_hash="a" * 40)

    def forward(self, input_ids):
        self.callback()
        return input_ids + 1


async def wait_thread_event(event):
    deadline = asyncio.get_running_loop().time() + 2
    while not event.is_set():
        assert asyncio.get_running_loop().time() < deadline, "worker did not reach barrier"
        await asyncio.sleep(0.001)


def placement_fixture(model):
    # Actual cache contextmanager, with only READY lookup stubbed (no GPU/ring).
    cache = ModelCacheV23.__new__(ModelCacheV23)
    cache.lock = threading.RLock()
    cache._placement_borrows = {}
    record = {"identity": {"incarnation": 1}, "model": model}
    cache._ready_placement_locked = lambda fingerprint: record
    return cache


def mock_hbm(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (10_000, 20_000))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: 100)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _device: 200)


@pytest.mark.asyncio
async def test_actual_executor_offloop_heartbeat_and_output(monkeypatch):
    monkeypatch.setenv("DJINN_OFFLOOP_MODEL_LAUNCH", "1")
    entered, release = threading.Event(), threading.Event()
    origin = threading.get_ident()
    observed = {}

    def forward():
        observed["thread"] = threading.get_ident()
        observed["worker_owns_guard"] = serialization.gpu_guard_owned_by_current_task()
        entered.set()
        assert release.wait(2), "event loop failed to release worker"

    async def heartbeat():
        await wait_thread_event(entered)
        observed["heartbeat"] = True
        release.set()

    beat = asyncio.create_task(heartbeat())
    async with serialization.gpu_execution_guard():
        output, metrics = await executor_fixture().execute_with_lazy_outputs(
            CpuModel(forward), {"input_ids": torch.tensor([[1]])}, return_lazy=False)
        assert serialization.gpu_guard_owned_by_current_task()
    await beat
    assert observed == {"thread": observed["thread"], "worker_owns_guard": False, "heartbeat": True}
    assert observed["thread"] != origin
    assert output.tolist() == [[2]] and metrics.success


@pytest.mark.asyncio
async def test_default_executor_inline_negative_control():
    fired = []
    origin = threading.get_ident()
    threads = []
    handle = asyncio.get_running_loop().call_later(0.005, lambda: fired.append(True))

    def forward():
        threads.append(threading.get_ident())
        time.sleep(0.03)

    output, metrics = await executor_fixture().execute_with_lazy_outputs(
        CpuModel(forward), {"input_ids": torch.tensor([[1]])}, return_lazy=False)
    assert not fired and threads == [origin]
    assert output.tolist() == [[2]] and metrics.success
    handle.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["turnover", "roster", "revision", "guard"])
async def test_profile_refuses_before_placement_or_launch(monkeypatch, missing):
    monkeypatch.setenv("DJINN_OFFLOOP_MODEL_LAUNCH", "1")
    model = CpuModel(lambda: pytest.fail("launched"))
    executor = executor_fixture()
    executor._ensure_model_on_gpu = lambda _: pytest.fail("placement mutated")
    if missing == "turnover":
        monkeypatch.setenv("DJINN_ENABLE_RING_TURNOVER", "0")
    if missing == "roster":
        monkeypatch.setenv("DJINN_RING_TURNOVER_ALLOWED_MODELS", "different-model")
    if missing == "revision":
        model.config._commit_hash = "main"
    if missing == "guard":
        with pytest.raises(RuntimeError, match="OFFLOOP_PROFILE_REQUIRED"):
            await executor.execute_with_lazy_outputs(model, {})
    else:
        async with serialization.gpu_execution_guard():
            with pytest.raises(RuntimeError, match="OFFLOOP_PROFILE_REQUIRED"):
                await executor.execute_with_lazy_outputs(model, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("option", ["lazy", "activation", "continuation", "projection"])
async def test_unqualified_outputs_and_whitebox_refuse_before_placement(monkeypatch, option):
    monkeypatch.setenv("DJINN_OFFLOOP_MODEL_LAUNCH", "1")
    executor = executor_fixture()
    executor._ensure_model_on_gpu = lambda _: pytest.fail("placement mutated")
    inputs = {}
    if option == "activation":
        inputs["_activation_directives"] = {}
    if option == "continuation":
        inputs["_continuation"] = {}
    if option == "projection":
        inputs["_generation_params"] = {"generation_projection": "qwen2_last_position_v1"}
    async with serialization.gpu_execution_guard():
        with pytest.raises(RuntimeError, match="OFFLOOP_INPUT_UNSUPPORTED"):
            await executor.execute_with_lazy_outputs(
                CpuModel(lambda: pytest.fail("launched")), inputs, return_lazy=option == "lazy")


@pytest.mark.asyncio
async def test_copies_contextvars_torch_state_and_explicit_device(monkeypatch):
    marker = contextvars.ContextVar("launch-test", default="absent")
    marker.set("request-state")
    devices = []

    class DeviceScope:
        def __init__(self, device):
            self.device = device

        def __enter__(self):
            devices.append(("enter", self.device, threading.get_ident()))

        def __exit__(self, *_):
            devices.append(("exit", self.device, threading.get_ident()))

    monkeypatch.setattr(torch.cuda, "device", DeviceScope)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(device=device))
    monkeypatch.setattr(torch.cuda, "stream", lambda _: contextlib.nullcontext())
    origin = threading.get_ident()

    def launch():
        result = (marker.get(), torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
                  torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu"),
                  torch.is_autocast_cache_enabled(), str(torch.get_default_device()))
        marker.set("worker-only")
        return result

    async with serialization.gpu_execution_guard():
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            result = await launch_module.run_completion_safe(launch, lambda: None, cuda_device=3)
    assert result == ("request-state", False, True, True, torch.bfloat16, False, "cpu")
    assert marker.get() == "request-state" and torch.is_grad_enabled()
    assert [item[:2] for item in devices] == [("enter", 3), ("exit", 3), ("enter", 3), ("exit", 3)]
    assert all(item[2] != origin for item in devices)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_repeated_cancel_joins_launch_and_fence_before_registration(monkeypatch, failure):
    mock_hbm(monkeypatch)
    controller = GpuReservationController(safety_margin_bytes=0)
    model = CpuModel(lambda: None)
    cache = placement_fixture(model)
    cache.models = {}
    import djinn.server.model_cache_v23 as cache_module
    monkeypatch.setattr(cache_module, "get_model_cache_v23", lambda: cache)
    launched, release_launch = threading.Event(), threading.Event()
    fence_entered, release_fence = threading.Event(), threading.Event()
    entered = []
    model_error = ValueError("partial launch")

    def launch():
        launched.set()
        assert release_launch.wait(2)
        if failure:
            raise model_error

    def synchronize():
        fence_entered.set()
        assert release_fence.wait(2)

    async def holder():
        async with serialization.gpu_execution_guard():
            with cache.placement_lease("fp", expected_model=model), controller.reservation(
                phase="decode", required_bytes=123):
                await launch_module.run_completion_safe(launch, synchronize)

    async def registration():
        from djinn.server.model_turnover import run_registration

        async def body(_request):
            entered.append("registration")
            return {"status": "error", "message": "CPU body control, no model publication"}

        await run_registration(SimpleNamespace(), {
            "model_id": "cpu-control", "revision": "a" * 40, "fingerprint": "new-fp"}, body)

    holder_task = asyncio.create_task(holder())
    await wait_thread_event(launched)
    waiter = asyncio.create_task(registration())
    for _ in range(3):
        holder_task.cancel()
        await asyncio.sleep(0)
        assert not holder_task.done() and not entered
        assert cache._placement_borrows == {1: 1}
        assert controller.stats()["active"] == 1
    release_launch.set()
    await wait_thread_event(fence_entered)
    holder_task.cancel()
    await asyncio.sleep(0)
    assert not holder_task.done() and not entered
    assert cache._placement_borrows == {1: 1}
    release_fence.set()
    with pytest.raises(asyncio.CancelledError) as caught:
        await holder_task
    assert caught.value.__cause__ is (model_error if failure else None)
    await waiter
    assert entered == ["registration"]
    assert not cache._placement_borrows and controller.stats()["active"] == 0
    assert not launch_module._quarantine


@pytest.mark.asyncio
async def test_launch_error_survives_successful_completion():
    error = ValueError("model failed after issuing work")
    joined = []

    def launch():
        raise error

    async with serialization.gpu_execution_guard():
        with pytest.raises(ValueError) as caught:
            await launch_module.run_completion_safe(launch, lambda: joined.append(True))
        assert caught.value is error and joined == [True]
    async with serialization.gpu_execution_guard():
        pass


@pytest.mark.asyncio
async def test_unknown_completion_quarantines_real_owners_and_queued_work(monkeypatch):
    mock_hbm(monkeypatch)
    controller = GpuReservationController(safety_margin_bytes=0)
    model = CpuModel(lambda: None)
    cache = placement_fixture(model)
    joined, release = threading.Event(), threading.Event()
    entered = []
    lease_refs = []
    launch_error = ValueError("original model error")
    fence_error = RuntimeError("terminal fence failed")

    def launch():
        raise launch_error

    def synchronize():
        joined.set()
        assert release.wait(2)
        raise fence_error

    async def holder():
        async with serialization.gpu_execution_guard():
            with cache.placement_lease("fp", expected_model=model) as lease, controller.reservation(
                phase="decode", required_bytes=123):
                lease_refs.append(weakref.ref(lease))
                await launch_module.run_completion_safe(launch, synchronize)

    async def entrant(phase):
        async with serialization.gpu_execution_guard(phase=phase):
            entered.append(phase)

    holder_task = asyncio.create_task(holder())
    await wait_thread_event(joined)
    waiters = [asyncio.create_task(entrant(phase)) for phase in ("register", "retire", "forward")]
    await asyncio.sleep(0.005)
    holder_task.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(launch_module.GpuCompletionUnknown) as caught:
        await holder_task
    assert caught.value.launch_error is launch_error
    assert caught.value.completion_error is fence_error
    assert isinstance(caught.value.cancellation, asyncio.CancelledError)
    results = await asyncio.gather(*waiters, return_exceptions=True)
    assert all(isinstance(result, launch_module.GpuCompletionUnknown) for result in results)
    assert not entered and not serialization.get_gpu_execution_lock().locked()
    gc.collect()
    assert lease_refs[0]() is not None and lease_refs[0]().record["model"] is model
    assert lease_refs[0]().live and cache._placement_borrows == {1: 1}
    assert controller.stats()["active"] == 1
    assert len(launch_module._quarantine) == 3
    # Actual registration and turnover wrappers must reach the same fault gate.
    from djinn.server.model_turnover import run_registration, handle_control
    import djinn.server.model_cache_v23 as cache_module
    cache.models = {}
    monkeypatch.setattr(cache_module, "get_model_cache_v23", lambda: cache)

    async def register_body(_request):
        pytest.fail("faulted registration body ran")

    with pytest.raises(launch_module.GpuCompletionUnknown):
        await run_registration(SimpleNamespace(), {
            "model_id": "cpu-control", "revision": "a" * 40, "fingerprint": "fp"}, register_body)
    turnover = await handle_control(SimpleNamespace(), {"model_cache_action": "retire", "fingerprint": "fp"})
    assert turnover["status"] == "error" and "GPU_COMPLETION_UNKNOWN" in turnover["message"]
    # Disabling serialization after the fault must not reopen even that route.
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "0")
    with pytest.raises(launch_module.GpuCompletionUnknown):
        async with serialization.gpu_execution_guard(phase="register"):
            pytest.fail("faulted worker re-entered")


@pytest.mark.asyncio
async def test_success_does_not_retain_output():
    class Output:
        pass

    async with serialization.gpu_execution_guard():
        output = await launch_module.run_completion_safe(Output, lambda: None)
    reference = weakref.ref(output)
    del output
    # Let the executor's completed Future callbacks release their own frames.
    await asyncio.sleep(0)
    gc.collect()
    assert reference() is None and not launch_module._quarantine


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["returned", "cancelled", "unknown"])
async def test_completed_outcome_hands_off_storage_without_gc(monkeypatch, terminal):
    """A delayed Future owner must not retain a known-completed result."""
    import djinn.server.owned_thread as owned_thread

    class Output:
        pass

    retained, references = [], []
    run_owned_thread = owned_thread.run_owned_thread

    def create():
        result = Output()
        references.append(weakref.ref(result))
        return result

    def synchronize():
        if terminal == "unknown":
            raise RuntimeError("unproved final fence")

    async def retain_completed_worker(worker):
        outcome, cancellation = await run_owned_thread(worker)
        retained.append(outcome)
        if terminal == "cancelled":
            cancellation = asyncio.CancelledError("deferred cancellation")
        return outcome, cancellation

    monkeypatch.setattr(owned_thread, "run_owned_thread", retain_completed_worker)
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        async with serialization.gpu_execution_guard():
            if terminal == "returned":
                result = await launch_module.run_completion_safe(create, synchronize)
                assert references[0]() is result
                del result
            else:
                error = (asyncio.CancelledError if terminal == "cancelled"
                         else launch_module.GpuCompletionUnknown)
                with pytest.raises(error):
                    await launch_module.run_completion_safe(create, synchronize)
        assert len(retained) == len(references) == 1
        if terminal == "unknown":
            assert retained[0].value is references[0]() is not None
            assert launch_module._quarantine
        else:
            assert retained[0].value is None
            assert references[0]() is None
            assert not launch_module._quarantine
    finally:
        if gc_enabled:
            gc.enable()


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["outside", "guarded", "unknown_chain", "wrong_type"])
async def test_explicit_completed_error_cleanup_requires_guard_and_known_chain(scope):
    references = []

    class Output:
        pass

    def fail():
        temporary = Output()
        references.append(weakref.ref(temporary))
        raise RuntimeError("post-join publication failure")

    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        context = (contextlib.AsyncExitStack() if scope == "outside"
                   else serialization.gpu_execution_guard())
        async with context:
            try:
                fail()
            except RuntimeError as error:
                if scope == "unknown_chain":
                    error.__cause__ = launch_module.GpuCompletionUnknown("unjoined cause")
                cleared = launch_module.release_completed_error_frames(
                    error, completion_proven=1 if scope == "wrong_type" else True)
                assert cleared is (scope == "guarded")
                assert (references[0]() is None) is cleared
    finally:
        if gc_enabled:
            gc.enable()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "launch", "fence"])
async def test_actual_executor_joins_selected_device_and_quarantines_fence_failure(monkeypatch, failure):
    # No CUDA work: explicit mocks verify the real executor/helper wiring, while
    # the separately scheduled Tiny packet must establish device correctness.
    import djinn.server.hybrid_executor as hybrid
    monkeypatch.setenv("DJINN_OFFLOOP_MODEL_LAUNCH", "1")
    monkeypatch.setattr(hybrid, "_begin_cuda_allocator_window", lambda: 0)
    monkeypatch.setattr(hybrid, "_end_cuda_allocator_window_mb", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: contextlib.nullcontext())
    origin = threading.get_ident()
    calls = []
    stream = SimpleNamespace(device=7, wait_stream=lambda _: calls.append("input-order"))
    current = SimpleNamespace(device=7, wait_event=lambda _: calls.append("origin-event-wait"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: current)
    event = SimpleNamespace(record=lambda selected: calls.append(("record", selected.device)))
    monkeypatch.setattr(torch.cuda, "Event", lambda: event)

    def synchronize(device):
        calls.append(("sync", device, threading.get_ident()))
        if failure == "fence":
            raise RuntimeError("device join failed")

    def forward():
        calls.append("launch")
        if failure == "launch":
            raise ValueError("original launch failed")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    executor = executor_fixture()
    executor.stream_compute = stream
    executor.vmu.reset_stack = lambda: calls.append(("reset", threading.get_ident()))
    async with serialization.gpu_execution_guard():
        call = executor.execute_with_lazy_outputs(
            CpuModel(forward), {"input_ids": torch.tensor([[1]])}, return_lazy=False)
        if failure:
            error = ValueError if failure == "launch" else launch_module.GpuCompletionUnknown
            with pytest.raises(error):
                await call
        else:
            result, metrics = await call
            assert result.tolist() == [[2]] and metrics.success
    sync = [item for item in calls if isinstance(item, tuple) and item[0] == "sync"]
    assert len(sync) == 1 and sync[0][1] == 7 and sync[0][2] != origin
    assert (("reset", origin) in calls) is (failure is None)
    assert bool(launch_module._quarantine) is (failure == "fence")

@pytest.mark.asyncio
async def test_projected_offloop_requires_exact_model_before_placement(monkeypatch):
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH', '1')
    monkeypatch.setenv('DJINN_OFFLOOP_QWEN2_PROJECTION', '1')
    executor = executor_fixture()
    executor._ensure_model_on_gpu = lambda _: pytest.fail('placement mutated')
    async with serialization.gpu_execution_guard():
        with pytest.raises(TypeError, match='exact Qwen2ForCausalLM'):
            await executor.execute_with_lazy_outputs(CpuModel(lambda: None), {
                '_generation_params': {'generation_projection': 'qwen2_last_position_v1'}
            }, return_lazy=False)

@pytest.mark.asyncio
async def test_projected_offloop_accepts_pinned_eval_model_only(monkeypatch):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH', '1')
    monkeypatch.setenv('DJINN_OFFLOOP_QWEN2_PROJECTION', '1')
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1)).eval()
    model.config._name_or_path = 'cpu-control'
    model.config._commit_hash = 'a' * 40
    inputs = {'_generation_params': {'generation_projection': 'qwen2_last_position_v1'}}
    async with serialization.gpu_execution_guard():
        assert launch_module.offloop_launch_requested(model, inputs, return_lazy=False)
        model.train()
        with pytest.raises(ValueError, match='eval mode'):
            launch_module.offloop_launch_requested(model, inputs, return_lazy=False)
