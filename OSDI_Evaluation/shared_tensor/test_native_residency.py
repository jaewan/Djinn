import pytest
import torch

from OSDI_Evaluation.shared_tensor.native_residency import NativeResidency
from OSDI_Evaluation.shared_tensor.run import placement_bytes


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA control requires a visible GPU")
    return request.param


def test_shared_park_restore_and_last_owner_cleanup(device):
    store = NativeResidency(device, 4096)
    for owner in (0, 1):
        store.add(owner, torch.full((4, 4), float(owner)), torch.eye(4))
    first = store.park(0)
    assert first["moved_bytes"] == 64 and first["blocked_shared"]
    assert store.snapshot()["resident_bytes"] == 128
    second = store.park(1)
    assert second["moved_bytes"] == 128
    assert store.snapshot()["resident_bytes"] == 0
    assert store.snapshot()["parked_bytes"] == 192
    if device.startswith("cuda"):
        assert store.snapshot()["pinned_host_bytes"] == 192
        assert all(b.host.is_pinned() for b in store.backings.values())
    x, w = store.values(0)
    assert torch.equal(x.cpu(), torch.zeros(4, 4))
    assert torch.equal(w.cpu(), torch.eye(4))
    assert store.snapshot()["parked_bytes"] == 64
    x.add_(3)
    del x, w
    store.close(0)
    x, w = store.values(1)
    assert torch.equal(x.cpu(), torch.ones(4, 4))
    assert torch.equal(w.cpu(), torch.eye(4))
    del x, w
    store.close(1)
    assert store.snapshot()["physical_bytes"] == 0


def test_repeated_cycles_preserve_updates_and_release_host(device):
    store = NativeResidency(device, 128)
    store.add(0, torch.zeros(4, 4), torch.eye(4))
    for turn in range(6):
        x, w = store.values(0)
        x.add_(1)
        assert torch.equal(x.cpu(), torch.full((4, 4), float(turn + 1)))
        del x, w
        store.park(0)
        assert store.snapshot()["parked_bytes"] == 128
    if device.startswith("cuda"):
        assert store.snapshot()["d2h_bytes"] == 6 * 128
        assert store.snapshot()["h2d_bytes"] == 5 * 128
    store.close(0)
    assert store.snapshot()["physical_bytes"] == 0


def test_host_refusal_preserves_authoritative_values(device):
    store = NativeResidency(device, 64)
    store.add(0, torch.ones(4, 4), torch.eye(4))
    with pytest.raises(MemoryError, match="host quota"):
        store.park(0)
    assert store.snapshot()["physical_bytes"] == 128
    x, w = store.values(0)
    assert torch.equal(x.cpu(), torch.ones(4, 4))
    assert torch.equal(w.cpu(), torch.eye(4))
    store.close(0)


def test_placement_expectations_distinguish_shared_and_process_backing():
    config = dict(size=512, clients=4, idle_clients=2, private_weights=False)
    assert placement_bytes(config, "djinn") == (3 * 1024**2, 2 * 1024**2)
    assert placement_bytes(config, "independent") == (4 * 1024**2, 4 * 1024**2)
    config["idle_clients"] = 4
    assert placement_bytes(config, "central") == (0, 5 * 1024**2)
    config["private_weights"] = True
    assert placement_bytes(config, "djinn") == (0, 8 * 1024**2)


def test_response_reservation_is_bounded_and_released():
    store = NativeResidency("cpu", 64 * 1024)
    with store.response_reservation(4096) as charge:
        snapshot = store.snapshot()
        assert charge > 2 * 4096
        assert snapshot["transient_host_bytes"] == charge
        assert snapshot["host_accounted_bytes"] == charge
    assert store.snapshot()["transient_host_bytes"] == 0
    assert store.snapshot()["peak_transient_host_bytes"] == charge
    with pytest.raises(MemoryError, match="response host quota"):
        with store.response_reservation(64 * 1024):
            pass


def test_attach_shared_adds_owner_without_copying_weight(device):
    store = NativeResidency(device, 4096)
    weight = torch.eye(4)
    store.add("publisher", torch.zeros(4, 4), weight)
    before = store.snapshot()["physical_bytes"]
    store.attach_shared("consumer", torch.ones(4, 4))
    assert store.snapshot()["physical_bytes"] == before + 64
    assert store.backings["shared"].owners == {"publisher", "consumer"}
    _, attached = store.values("consumer")
    assert torch.equal(attached.cpu(), weight)
    store.close("publisher")
    assert "shared" in store.backings
    store.close("consumer")
    assert not store.backings


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA allocation accounting")
def test_park_releases_actual_gpu_allocation():
    torch.cuda.init()
    before = torch.cuda.memory_allocated()
    store = NativeResidency("cuda:0", 4 * 1024**2)
    store.add(0, torch.zeros(512, 512), torch.eye(512))
    assert torch.cuda.memory_allocated() - before == 2 * 1024**2
    store.park(0)
    assert torch.cuda.memory_allocated() == before
    assert store.snapshot()["pinned_host_bytes"] == 2 * 1024**2
    store.close(0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA cache accounting")
def test_independent_pressure_policy_returns_allocator_cache():
    store = NativeResidency("cuda:0", 4 * 1024**2, trim_on_park=True)
    store.add(0, torch.zeros(512, 512), torch.eye(512))
    reserved = torch.cuda.memory_reserved()
    store.park(0)
    assert torch.cuda.memory_reserved() < reserved
    assert store.snapshot()["parked_bytes"] == 2 * 1024**2
    store.close(0)
