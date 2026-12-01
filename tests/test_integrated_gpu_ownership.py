"""CPU component regressions; these never qualify CUDA execution ordering.

Real managers, rings, Text slabs and swap pools are used. CUDA allocation is
replaced by a blocked CPU allocation only for the cancellation schedule, and
pin_memory is removed only for tiny backing-accounting fixtures.
"""
import asyncio
from collections import namedtuple
import contextvars
from contextlib import contextmanager
import copy
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from djinn.backend.runtime.ring_buffer import ModelState, WeightRingBuffer
from djinn.backend.runtime.unified_vmu import TextSegment
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.server import gpu_serialization
from djinn.server.host_swap_pool_v2 import HostSwapPool, SwapMapping
from djinn.server.hybrid_executor import HybridExecutor
from djinn.server.model_switch_coordinator import ModelSwitchCoordinator
from djinn.server.model_weight_swap_pool import ModelWeightSwapPool
from djinn.server.multi_tenant.kv_session_manager import KVSession, KVSessionManager
from djinn.server.owned_thread import run_owned_thread
from djinn.server.tensor_process_runtime import TensorProcessError, TensorProcessRuntime


async def _until(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("bounded CPU interleaving did not progress")
        await asyncio.sleep(0.002)


def test_owned_thread_joins_repeated_cancellation_and_preserves_context():
    entered, release = threading.Event(), threading.Event()
    variable = contextvars.ContextVar("owned_thread_fixture", default=None)

    async def scenario():
        variable.set("invocation")
        def work():
            entered.set()
            assert release.wait(5)
            return variable.get()
        task = asyncio.create_task(run_owned_thread(work))
        try:
            await _until(entered.is_set)
            for _ in range(3):
                task.cancel()
                await asyncio.sleep(0.005)
                assert not task.done()
            release.set()
            result, cancellation = await task
            assert result == "invocation"
            assert isinstance(cancellation, asyncio.CancelledError)
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(scenario())


def test_owned_thread_failure_is_joined_before_cancel_is_observed():
    entered, release = threading.Event(), threading.Event()
    async def scenario():
        def work():
            entered.set()
            assert release.wait(5)
            raise ValueError("worker failed after release")
        task = asyncio.create_task(run_owned_thread(work))
        try:
            await _until(entered.is_set)
            task.cancel()
            await asyncio.sleep(0.01)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError) as error:
                await task
            assert isinstance(error.value.__cause__, ValueError)
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(scenario())


def _host_pool(monkeypatch):
    def unavailable_vmu():
        raise RuntimeError("CPU component fixture")
    monkeypatch.setattr("djinn.backend.runtime.unified_vmu.get_vmu", unavailable_vmu)
    pool = HostSwapPool(pool_size_gb=1e-6)
    monkeypatch.setattr("djinn.server.host_swap_pool_v2._global_swap_pool", pool)
    return pool


@pytest.mark.parametrize("close_during_restore", [False, True])
def test_cancelled_kv_restore_owns_guard_and_host_until_commit(monkeypatch, close_during_restore):
    monkeypatch.setattr(gpu_serialization, "_lock", None)
    monkeypatch.setattr(gpu_serialization, "_owner_task", None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
    pool = _host_pool(monkeypatch)
    manager = KVSessionManager()
    session = KVSession("restore", 0, kv_cache=None, bytes_used=4,
                        is_swapped=True, had_authoritative_kv=True)
    manager._sessions["restore"] = session
    pool.swapped_sessions["restore"] = SwapMapping(
        "restore", torch.tensor([42.0]), 4, 0, time.time(), "tensor",
        managed=True, park_token=object())
    pool.stats["current_swapped_mb"] = 4 / 1024**2
    monkeypatch.setattr("djinn.server.host_swap_pool_v2.get_swap_pool", lambda: pool)
    entered, release = threading.Event(), threading.Event()
    real_empty = torch.empty_like
    def blocked_cpu_empty(value, *args, **kwargs):
        entered.set()
        assert release.wait(5)
        kwargs["device"] = "cpu"
        return real_empty(value, *args, **kwargs)
    monkeypatch.setattr("djinn.server.host_swap_pool_v2._allocate_cuda_kv_tensor",
                        lambda data, device: blocked_cpu_empty(data, device="cpu"))
    monkeypatch.setattr("djinn.server.host_swap_pool_v2._require_restore_device", lambda *_args: None)

    async def scenario():
        task = asyncio.create_task(manager.restore_kv_from_host("restore"))
        next_admitted = asyncio.Event()
        async def next_guard():
            async with gpu_serialization.gpu_execution_guard():
                next_admitted.set()
        waiter = closer = None
        try:
            await _until(entered.is_set)
            task.cancel()
            await asyncio.sleep(0.01)
            task.cancel()
            waiter = asyncio.create_task(next_guard())
            if close_during_restore:
                closer = asyncio.create_task(manager.close_session("restore"))
            await asyncio.sleep(0.02)
            assert not task.done() and not next_admitted.is_set()
            assert not closer or not closer.done()
            assert session.is_swapped and session.kv_cache is None
            # Avoid pool.is_swapped(): its lock is intentionally held by copy.
            assert "restore" in pool.swapped_sessions
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            await waiter
            assert "restore" not in pool.swapped_sessions
            if closer:
                assert await closer == 4
                assert "restore" not in manager._sessions
                assert session.kv_cache is None
                assert manager.stats["kv_bytes_pinned"] == 0
            else:
                assert not session.is_swapped
                assert session.kv_cache.item() == 42
                assert manager.stats["kv_bytes_pinned"] == 4
        finally:
            release.set()
            await asyncio.gather(*(item for item in (task, waiter, closer) if item),
                                 return_exceptions=True)
    asyncio.run(scenario())


def test_cancelled_kv_evict_waits_for_fence_before_publication(monkeypatch):
    monkeypatch.setattr(gpu_serialization, "_lock", None)
    monkeypatch.setattr(gpu_serialization, "_owner_task", None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    manager = KVSessionManager()
    source = torch.tensor([11.0])
    session = KVSession("evict", 0, kv_cache=source, bytes_used=4)
    manager._sessions["evict"] = session
    manager.stats["kv_bytes_pinned"] = 4
    entered, release = threading.Event(), threading.Event()
    mappings = {}
    def swap(sid, value, device, ttl_seconds=None, deadline_probe=None, *, managed=False, park_token=None, refusal=None, chunk_hook=None):
        assert managed and park_token is not None
        mappings[sid] = value.clone()
        entered.set()
        assert release.wait(5)  # Models the copy+fence completion boundary.
        return 4
    monkeypatch.setattr("djinn.server.host_swap_pool_v2.get_swap_pool",
                        lambda: SimpleNamespace(
                            allocate_and_swap=swap,
                            commit_managed_park=lambda sid, size, token, publish, park_id=None: publish(),
                            discard_managed_park=lambda sid, token: None))
    async def scenario():
        task = asyncio.create_task(manager.evict_kv_to_host("evict"))
        try:
            await _until(entered.is_set)
            task.cancel()
            await asyncio.sleep(0.02)
            assert not task.done()
            assert gpu_serialization.get_gpu_execution_lock().locked()
            assert session.kv_cache is source and not session.is_swapped
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert session.kv_cache is None and session.is_swapped
            assert mappings["evict"].item() == 11
            assert manager.stats["kv_bytes_pinned"] == 0
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(scenario())


def test_kv_update_after_eviction_supersedes_old_host_version(monkeypatch):
    monkeypatch.setattr(gpu_serialization, "_lock", None)
    monkeypatch.setattr(gpu_serialization, "_owner_task", None)
    pool = _host_pool(monkeypatch)
    manager = KVSessionManager()
    session = KVSession("step", 0, kv_cache=None, bytes_used=4,
                        is_swapped=True, had_authoritative_kv=True)
    manager._sessions["step"] = session
    pool.swapped_sessions["step"] = SwapMapping(
        "step", torch.tensor([3.0]), 4, 0, time.time(), "tensor")
    monkeypatch.setattr("djinn.server.host_swap_pool_v2.get_swap_pool", lambda: pool)
    monkeypatch.setattr(manager, "_move_structure_to_device", lambda value, _device: value)
    async def scenario():
        assert await manager.update_kv("step", torch.tensor([42.0])) is session
        assert session.kv_cache.item() == 42 and not session.is_swapped
        assert not pool.is_swapped("step")
        assert manager.stats["kv_bytes_pinned"] == 4
        assert await manager.restore_kv_from_host("step") == 0
        assert session.kv_cache.item() == 42
        assert await manager.close_session("step") == 4
        assert manager.stats["kv_bytes_pinned"] == 0
    asyncio.run(scenario())


def test_cancelled_kv_update_joins_before_close_and_guard_release(monkeypatch):
    monkeypatch.setattr(gpu_serialization, "_lock", None)
    monkeypatch.setattr(gpu_serialization, "_owner_task", None)
    pool = _host_pool(monkeypatch)
    manager = KVSessionManager()
    old = torch.tensor([3.0])
    session = KVSession("step", 0, kv_cache=old, bytes_used=4)
    manager._sessions["step"] = session
    manager.stats["kv_bytes_pinned"] = 4
    monkeypatch.setattr("djinn.server.host_swap_pool_v2.get_swap_pool", lambda: pool)
    entered, release = threading.Event(), threading.Event()
    def transfer(value, device):
        entered.set()
        assert release.wait(5)
        return value.clone()
    monkeypatch.setattr(manager, "_move_structure_to_device", transfer)
    async def scenario():
        task = asyncio.create_task(manager.update_kv("step", torch.tensor([42.0, 43.0])))
        closer = None
        try:
            await _until(entered.is_set)
            task.cancel()
            closer = asyncio.create_task(manager.close_session("step"))
            await asyncio.sleep(0.02)
            task.cancel()
            assert not task.done() and not closer.done()
            assert gpu_serialization.get_gpu_execution_lock().locked()
            assert session.kv_cache is old
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await closer == 8
            assert manager.stats["kv_bytes_pinned"] == 0
            assert "step" not in manager._sessions
        finally:
            release.set()
            await asyncio.gather(*(item for item in (task, closer) if item),
                                 return_exceptions=True)
    asyncio.run(scenario())


def test_failed_dynamic_cache_move_cannot_publish_original_wrong_device(monkeypatch):
    from transformers.cache_utils import DynamicCache
    manager = KVSessionManager()
    cache = DynamicCache()
    cache.update(torch.ones(1, 1, 2, 2), torch.zeros(1, 1, 2, 2), 0)
    def failed_to(*args, **kwargs):
        raise RuntimeError("injected cache move failure")
    monkeypatch.setattr(torch.Tensor, "to", failed_to)
    with pytest.raises(RuntimeError, match="cache move failure"):
        manager._move_structure_to_device(cache, torch.device("cuda:0"))


def test_cancelled_initial_kv_creation_joins_before_publication_and_close(monkeypatch):
    monkeypatch.setattr(gpu_serialization, "_lock", None)
    monkeypatch.setattr(gpu_serialization, "_owner_task", None)
    pool = _host_pool(monkeypatch)
    manager = KVSessionManager()
    monkeypatch.setattr("djinn.server.host_swap_pool_v2.get_swap_pool", lambda: pool)
    entered, release = threading.Event(), threading.Event()
    def transfer(value, device):
        entered.set()
        assert release.wait(5)
        return value.clone()
    monkeypatch.setattr(manager, "_move_structure_to_device", transfer)
    async def scenario():
        task = asyncio.create_task(manager.get_or_create("initial", 0, torch.tensor([42.0])))
        closer = None
        try:
            await _until(entered.is_set)
            task.cancel()
            closer = asyncio.create_task(manager.close_session("initial"))
            await asyncio.sleep(0.02)
            assert not task.done() and not closer.done()
            assert gpu_serialization.get_gpu_execution_lock().locked()
            assert "initial" not in manager._sessions
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await closer == 4
            assert manager.stats["sessions_created"] == 1
            assert manager.stats["kv_bytes_pinned"] == 0
            assert "initial" not in manager._sessions
        finally:
            release.set()
            await asyncio.gather(*(item for item in (task, closer) if item),
                                 return_exceptions=True)
    asyncio.run(scenario())


def test_host_reconstruction_failure_keeps_authoritative_mapping(monkeypatch):
    pool = _host_pool(monkeypatch)
    pool.swapped_sessions["cache"] = SwapMapping(
        "cache", ((torch.tensor([1.0]), torch.tensor([2.0])),), 8, 0,
        time.time(), "dynamic_cache")
    real_empty = torch.empty_like
    def cpu_empty(value, *args, **kwargs):
        kwargs["device"] = "cpu"
        return real_empty(value, *args, **kwargs)
    def bad_reconstruction(_value):
        raise ValueError("fixture reconstruction failure")
    monkeypatch.setattr("djinn.server.host_swap_pool_v2._allocate_cuda_kv_tensor",
                        lambda data, device: cpu_empty(data, device="cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr("djinn.server.host_swap_pool_v2._legacy_to_dynamic_cache", bad_reconstruction)
    assert pool.restore_and_copy("cache") is None
    assert "cache" in pool.swapped_sessions
    assert pool.get_swapped_size_bytes("cache") == 8


def _bound_linear(ring, name, value):
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(value)
    reg = ring.register_model(name, model.state_dict())
    manager = RingBufferHookManager(model, ring, name)
    manager.install_hooks()
    return model, reg, manager


@pytest.mark.parametrize("operation", ["evict", "defragment", "restore", "clear"])
def test_legacy_ring_relocation_refuses_bound_views_before_mutation(operation):
    ring = WeightRingBuffer(1024, "cpu")
    a, ar, am = _bound_linear(ring, "a", 1)
    b, br, bm = _bound_linear(ring, "b", 2)
    bm.remove_hooks()  # Detaching hooks alone never relinquishes tensor views.
    if operation == "restore":
        br.state = ModelState.SWAPPED  # Flags cannot certify that aliases retired.
    before = ring.buffer.clone()
    offsets = (ar.buffer_start_offset, br.buffer_start_offset)
    with pytest.raises(RuntimeError, match="RING_RELOCATION_LIVE_BINDINGS"):
        if operation == "evict":
            ring.evict_model("b")
        elif operation == "restore":
            ring.restore_model("b", {"weight": torch.tensor([[2.0]])})
        elif operation == "clear":
            ring.clear()
        else:
            with ring.lock:
                ring._defragment()
    assert torch.equal(ring.buffer, before)
    assert (ar.buffer_start_offset, br.buffer_start_offset) == offsets
    assert b(torch.ones(1, 1)).item() == 2
    assert a(torch.ones(1, 1)).item() == 1
    assert am is not None


def test_unbound_ring_restore_still_moves_values():
    ring = WeightRingBuffer(1024, "cpu")
    ring.register_model("a", {"weight": torch.tensor([1.0])})
    ring.register_model("b", {"weight": torch.tensor([2.0])})
    ring.evict_model("a")
    ring.evict_model("b")
    ring.restore_model("b", {"weight": torch.tensor([2.0])})
    assert ring.is_model_resident("b")
    assert ring.get_layer_view("b", "weight").item() == 2


def test_new_ring_binding_refuses_evicted_registration_after_bytes_reused():
    ring = WeightRingBuffer(128, "cpu")
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    source_pointer = model.weight.data_ptr()
    reg = ring.register_model("a", model.state_dict())
    ring.register_model("b", {"weight": torch.tensor([[2.0]])})
    ring.evict_model("a")
    ring.evict_model("b")
    ring.restore_model("b", {"weight": torch.tensor([[2.0]])})
    assert ring.registrations["b"].buffer_start_offset == reg.buffer_start_offset
    manager = RingBufferHookManager(model, ring, "a")
    with pytest.raises(RuntimeError, match="RING_BINDING_NOT_RESIDENT"):
        manager.install_hooks()
    assert model.weight.data_ptr() == source_pointer
    assert model(torch.ones(1, 1)).item() == 1
    assert not getattr(ring, "_bound_hook_managers", {}).get("a")
    assert reg.state == ModelState.SWAPPED


def test_ring_binding_refuses_registration_generation_replaced_before_lock(monkeypatch):
    ring = WeightRingBuffer(128, "cpu")
    model = torch.nn.Linear(1, 1, bias=False)
    reg = ring.register_model("a", model.state_dict())
    manager = RingBufferHookManager(model, ring, "a")
    original_lock = ring.lock
    @contextmanager
    def replace_at_lock():
        with original_lock:
            ring.registrations["a"] = copy.copy(reg)
            yield
    monkeypatch.setattr(ring, "lock", replace_at_lock())
    with pytest.raises(RuntimeError, match="RING_BINDING_STALE"):
        manager.install_hooks()
    assert not getattr(ring, "_bound_hook_managers", {}).get("a")


def test_text_alignment_accounts_cross_model_and_tensor_padding():
    text = TextSegment(64, torch.device("cpu"))
    text.load_model_weights("byte", {"byte": torch.tensor([1], dtype=torch.uint8)})
    x = torch.tensor([3.0])
    state = {"x": x, "count": torch.tensor(7, dtype=torch.int64), "tie": x,
             "flag": torch.tensor(True), "half": torch.tensor([2.0], dtype=torch.float16)}
    assert text.load_model_weights("mixed", state)
    metadata = text.loaded_models["mixed"]
    assert metadata["base_offset"] == 8
    assert metadata["total_bytes"] == 20
    assert metadata["allocated_bytes"] == 27
    assert text.current_offset == 28
    for name, expected in state.items():
        actual = metadata["param_views"][name]
        assert torch.equal(actual, expected)
        assert actual.data_ptr() % actual.element_size() == 0
    assert metadata["param_views"]["x"].data_ptr() == metadata["param_views"]["tie"].data_ptr()


def test_text_distinct_transposed_views_are_not_deduplicated():
    text = TextSegment(128, torch.device("cpu"))
    x = torch.arange(4.0).view(2, 2)
    text.load_model_weights("m", {"x": x, "xt": x.T})
    views = text.loaded_models["m"]["param_views"]
    assert views["x"].data_ptr() != views["xt"].data_ptr()
    assert torch.equal(views["xt"], x.T)


def test_text_capacity_rejection_includes_alignment_before_copy(monkeypatch):
    text = TextSegment(12, torch.device("cpu"))
    before = text.buffer.clone()
    def forbidden_copy(*args, **kwargs):
        raise AssertionError("prevalidation must precede any copy")
    monkeypatch.setattr(torch.Tensor, "copy_", forbidden_copy)
    with pytest.raises(RuntimeError, match="alignment"):
        text.load_model_weights("m", {"x": torch.tensor([1.0]), "n": torch.tensor(1)})
    assert text.current_offset == 0 and not text.loaded_models
    assert torch.equal(text.buffer, before)


def test_text_failed_copy_does_not_publish_or_consume_bump(monkeypatch):
    text = TextSegment(64, torch.device("cpu"))
    original = torch.Tensor.copy_
    calls = []
    def fail_second(dst, src, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("injected second copy failure")
        return original(dst, src, *args, **kwargs)
    with monkeypatch.context() as local:
        local.setattr(torch.Tensor, "copy_", fail_second)
        with pytest.raises(RuntimeError, match="second copy"):
            text.load_model_weights("bad", {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])})
    assert text.current_offset == text.allocated_size == 0
    assert not text.loaded_models and not text.usage_count and not text.model_weights
    assert text.load_model_weights("good", {"a": torch.tensor([9.0])})
    assert text.loaded_models["good"]["param_views"]["a"].item() == 9


def _pageable_pin_allocations(monkeypatch, pool):
    real_empty = torch.empty
    charges = []
    def cpu_empty(*args, **kwargs):
        if kwargs.pop("pin_memory", False):
            charges.append(pool._pending_backing_bytes)
        return real_empty(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", cpu_empty)
    return charges


def test_swap_budget_reclaims_completed_cache_and_clear_releases_backing(monkeypatch):
    pool = ModelWeightSwapPool(pool_size_gb=16 / 1024**3)
    charges = _pageable_pin_allocations(monkeypatch, pool)
    ring = WeightRingBuffer(1024, "cpu")
    for name, value in [("a", 1), ("b", 2)]:
        ring.register_model(name, {"x": torch.full((16,), value, dtype=torch.uint8)})
    assert pool.evict_model_direct("a", ring) == 16
    ring.evict_model("a")
    assert pool.restore_model_direct("a", ring, torch.device("cpu")) == 16
    assert pool.get_stats()["owned_backing_bytes"] == 16
    assert pool.get_stats()["current_swapped_mb"] == 0
    assert pool.evict_model_direct("b", ring) == 16
    assert charges == [16, 16]
    assert list(pool._model_pinned_buffers) == ["b"]
    assert pool.get_stats()["owned_backing_bytes"] == 16
    assert pool.get_stats()["pending_backing_bytes"] == 0
    assert pool.remove_model("b")
    assert pool.get_stats()["owned_backing_bytes"] == 0
    assert pool.preallocate_pinned_buffer("c", 16)
    pool.clear()
    assert pool.get_stats()["owned_backing_bytes"] == 0


def test_swap_budget_keeps_active_mapping_and_rejects_before_allocating(monkeypatch):
    pool = ModelWeightSwapPool(pool_size_gb=16 / 1024**3)
    charges = _pageable_pin_allocations(monkeypatch, pool)
    ring = WeightRingBuffer(1024, "cpu")
    for name in ("a", "b"):
        ring.register_model(name, {"x": torch.zeros(16, dtype=torch.uint8)})
    assert pool.evict_model_direct("a", ring) == 16
    assert pool.evict_model_direct("b", ring) == 0
    assert pool.has_model("a") and not pool.has_model("b")
    assert charges == [16]
    assert pool.get_stats()["owned_backing_bytes"] == 16


def test_swap_allocation_failure_releases_pending_charge(monkeypatch):
    pool = ModelWeightSwapPool(pool_size_gb=16 / 1024**3)
    def fail_empty(*args, **kwargs):
        assert pool._pending_backing_bytes == 16
        raise MemoryError("CPU allocation refused")
    monkeypatch.setattr(torch, "empty", fail_empty)
    assert not pool.preallocate_pinned_buffer("a", 16)
    assert pool.get_stats()["owned_backing_bytes"] == 0
    assert pool.get_stats()["pending_backing_bytes"] == 0


def test_swap_remove_joins_event_before_dropping_owned_backing(monkeypatch):
    pool = ModelWeightSwapPool(pool_size_gb=16 / 1024**3)
    _pageable_pin_allocations(monkeypatch, pool)
    ring = WeightRingBuffer(1024, "cpu")
    ring.register_model("a", {"x": torch.zeros(16, dtype=torch.uint8)})
    assert pool.evict_model_direct("a", ring) == 16
    observed = []
    class Completion:
        def synchronize(self):
            observed.append(("a" in pool.swapped_models, "a" in pool._model_pinned_buffers))
    pool.swapped_models["a"].completion_event = Completion()
    pool.clear()
    assert observed == [(True, True)]
    assert pool.get_stats()["owned_backing_bytes"] == 0


def test_tensor_swap_owns_small_views_and_accounts_unique_backing(monkeypatch):
    pool = ModelWeightSwapPool(pool_size_gb=8 / 1024**3)
    source = torch.arange(1024.0)
    assert pool.evict_model_to_host("a", {"x": source[0:1], "y": source[1:2]}) == 8
    source.add_(100)
    assert pool.get_stats()["owned_backing_bytes"] == 8
    assert pool.swapped_models["a"].cpu_weights["x"].item() == 0
    assert pool.evict_model_to_host("b", {"z": torch.tensor([1.0])}) == 0
    restored = pool.restore_model_from_host("a", torch.device("cpu"))
    assert restored["y"].item() == 1
    assert pool.get_stats()["owned_backing_bytes"] == 0
    strided = torch.arange(4.0)[::2]
    def forbidden_contiguous(*args, **kwargs):
        raise AssertionError("CPU swap must copy strided sources directly")
    monkeypatch.setattr(torch.Tensor, "contiguous", forbidden_contiguous)
    assert pool.evict_model_to_host("strided", {"x": strided}) == 8
    assert pool.get_stats()["owned_backing_bytes"] == 8
    assert torch.equal(pool.swapped_models["strided"].cpu_weights["x"], strided)


def test_direct_swap_refuses_bound_model_before_host_allocation(monkeypatch):
    pool = ModelWeightSwapPool(pool_size_gb=16 / 1024**3)
    charges = _pageable_pin_allocations(monkeypatch, pool)
    ring = WeightRingBuffer(1024, "cpu")
    model, reg, owner = _bound_linear(ring, "a", 3)
    assert pool.evict_model_direct("a", ring) == 0
    assert not charges and not pool.swapped_models
    assert reg.state == ModelState.RESIDENT
    assert model(torch.ones(1, 1)).item() == 3 and owner is not None


def test_model_switch_waiter_cancellation_does_not_poison_shared_result():
    async def scenario():
        resident = set()
        entered, release = asyncio.Event(), asyncio.Event()
        ring = SimpleNamespace(is_model_resident=lambda name: name in resident,
                               can_fit_model=lambda nbytes: True)
        pool = SimpleNamespace(has_model=lambda name: True, get_model_size=lambda name: 4)
        coordinator = ModelSwitchCoordinator(ring, pool, None)
        calls = []
        async def restore(name):
            calls.append(name)
            entered.set()
            await release.wait()
            resident.add(name)
            return True
        coordinator._restore_model = restore
        async def access(_name):
            return None
        coordinator.record_model_access = access
        owner = asyncio.create_task(coordinator.ensure_model_resident("a"))
        await entered.wait()
        abandoned = asyncio.create_task(coordinator.ensure_model_resident("a"))
        survivor = asyncio.create_task(coordinator.ensure_model_resident("a"))
        await _until(lambda: coordinator.stats["coalesced_requests"] == 2)
        abandoned.cancel()
        with pytest.raises(asyncio.CancelledError):
            await abandoned
        assert not coordinator._pending_switches["a"].cancelled()
        assert not owner.done() and not survivor.done()
        release.set()
        assert await owner and await survivor
        assert calls == ["a"] and not coordinator._pending_switches
    asyncio.run(scenario())


def test_cpu_result_tree_owns_independent_snapshots_and_preserves_types():
    from transformers.modeling_outputs import CausalLMOutputWithPast
    Pair = namedtuple("Pair", "tensor label")
    source = torch.arange(12.0).reshape(3, 4).T
    kv = ((torch.tensor([1.0]), torch.tensor([2.0])),)
    output = {"model": CausalLMOutputWithPast(logits=source, past_key_values=kv),
              "nested": [Pair(source, "ok"), (source.to(torch.int64), None)]}
    result = HybridExecutor._materialize_to_cpu(None, output)
    original = source.clone()
    source.add_(99)
    assert isinstance(result["model"], CausalLMOutputWithPast)
    assert result["model"].past_key_values is kv
    assert isinstance(result["nested"][0], Pair)
    assert isinstance(result["nested"][1], tuple)
    assert torch.equal(result["model"].logits, original)
    assert torch.equal(result["nested"][0].tensor, original)
    assert result["nested"][1][0].dtype == torch.int64
    result["nested"][0].tensor.zero_()
    assert torch.equal(result["model"].logits, original)


def _guard_runtime(limit):
    runtime = TensorProcessRuntime.__new__(TensorProcessRuntime)
    runtime.device = torch.device("cpu")
    runtime.max_guard_snapshot_bytes = limit
    return runtime


def test_tensor_process_guard_charges_full_alias_backing_once_and_keeps_defense():
    from djinn.server.compiler_selective_capsule import _r_bytes_match, _restore_r_bytes
    backing = torch.arange(8.0)
    staged = {"r": backing[2:3], "alias": backing[4:5]}
    capsule = SimpleNamespace(_r_names=("r", "alias"), _name_to_group={"r": 0, "alias": 0})
    snapshots, nbytes = _guard_runtime(32)._guard_snapshot(staged, capsule)
    assert nbytes == 32 and list(snapshots) == ["r"]
    assert snapshots["r"].numel() == 32
    backing[7] = 999  # Outside either logical view, still inside guarded backing.
    assert not _r_bytes_match(staged, snapshots, capsule._r_names, capsule._name_to_group)
    _restore_r_bytes(staged, snapshots, capsule._r_names, capsule._name_to_group)
    assert torch.equal(backing, torch.arange(8.0))


def test_tensor_process_guard_refuses_before_full_snapshot_allocation(monkeypatch):
    backing = torch.arange(8.0)
    staged = {"r": backing[2:3]}
    capsule = SimpleNamespace(_r_names=("r",), _name_to_group={"r": 0})
    def forbidden_snapshot(*args, **kwargs):
        raise AssertionError("quota must be checked before cloning R")
    monkeypatch.setattr("djinn.server.tensor_process_runtime._snapshot_r_bytes", forbidden_snapshot)
    with pytest.raises(TensorProcessError) as error:
        _guard_runtime(31)._guard_snapshot(staged, capsule)
    assert error.value.code == "GUARD_SNAPSHOT_QUOTA"
    assert torch.equal(backing, torch.arange(8.0))


def test_weight_registry_bias_reverse_api_and_tied_module_owners():
    from djinn.backend.runtime.weight_registry import WeightNameRegistry
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    model[1].weight = model[0].weight
    registry = WeightNameRegistry(model)
    assert registry.module_to_param("0", "bias") == "0.bias"
    assert registry.param_to_modules("0.bias") == ["0"]
    assert registry.param_to_modules("0.weight") == ["0", "1"]
    assert registry.param_to_modules("1.weight") == ["0", "1"]
    assert registry.param_to_modules("missing") == []


def test_weight_registry_distinguishes_transposed_and_empty_parameters():
    from djinn.backend.runtime.weight_registry import WeightNameRegistry
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.Linear(2, 2, bias=False))
    model[1].weight = torch.nn.Parameter(model[0].weight.T)
    registry = WeightNameRegistry(model)
    assert not registry.tied_weights
    model[0].weight = torch.nn.Parameter(torch.empty(0, 0))
    model[1].weight = torch.nn.Parameter(torch.empty(0, 0))
    assert not WeightNameRegistry(model).tied_weights


def test_legacy_prefetch_sub_element_threshold_delivers_complete_noncontiguous_layer(monkeypatch):
    from djinn.backend.runtime.weight_streamer import PrefetchJob, WeightStreamer
    ring = WeightRingBuffer(256, "cpu")
    ring.register_model("m", {"weight": torch.zeros(2, 2)})
    streamer = WeightStreamer.__new__(WeightStreamer)
    streamer.ring_buffer = ring
    streamer.prefetch_stream = None
    streamer.chunk_size_bytes = 1
    weights = torch.arange(4.0).reshape(2, 2).T
    def forbidden_flatten(*args, **kwargs):
        raise AssertionError("legacy complete transfer must not flatten a disposable copy")
    monkeypatch.setattr(torch.Tensor, "flatten", forbidden_flatten)
    streamer._execute_prefetch_chunked(PrefetchJob("m", 0, "weight", weights))
    assert torch.equal(ring.get_layer_view("m", "weight"), weights)
