"""Bounded device evidence; not a throughput or useful-application benchmark."""
import copy

import pytest
import torch

from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_streamer import WeightStreamer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.server.activation_hooks import ActivationSession
from djinn.server.persistent_state_store import PersistentStateStore

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("transposed", [False, True])
def test_implicit_cuda_device_snapshot_does_not_alias_input(transposed):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    store = PersistentStateStore(device="cuda")  # index is intentionally absent
    source = torch.arange(16., device="cuda").reshape(4, 4)
    if transposed:
        source = source.t()
    expected = source.cpu().clone()
    store.persist(state_id="a", session_id="s", tensor=source)
    source.zero_()
    assert torch.equal(store.read(state_id="a", session_id="s"), expected)
    assert store.release_session("s") == 1


def test_park_releases_live_device_allocation_after_borrow():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    store = PersistentStateStore(device="cuda:0", host_capacity_bytes=32 * 1024**2)
    source = torch.ones(4 * 1024**2, dtype=torch.float32)  # 16 MiB, CPU oracle
    store.persist(state_id="a", session_id="s", tensor=source)
    with store.borrow_for_execution(state_id="a", session_id="s") as borrowed:
        assert store.park_session("s")["moved_bytes"] == 0
        assert torch.equal(borrowed.cpu(), source)
    del borrowed  # Do not retain a reference outside the declared borrow.
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    result = store.park_session("s")
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()
    assert result["moved_bytes"] == source.numel() * source.element_size()
    assert before - after >= result["moved_bytes"]
    assert store.stats()["pinned_parked_bytes"] == result["moved_bytes"]
    with store.borrow_for_execution(state_id="a", session_id="s") as restored:
        assert torch.equal(restored.cpu(), source)
    del restored
    assert store.release_session("s") == 1
    assert store.stats()["entries"] == 0
    assert store.stats()["host_reserved_bytes"] == 0


def test_streamed_capture_park_restore_patch_on_gpu_matches_independent_hook():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(7209)
    model = torch.nn.Sequential(*[torch.nn.Linear(4, 4) for _ in range(8)]).eval()
    reference = copy.deepcopy(model).cuda()
    ring = WeightRingBuffer(320, "cuda:0", streaming_slots=2, slot_sizing="exact")
    reg = ring.register_model("m", model.state_dict())
    assert reg.streamed_bytes > 0
    streamer = WeightStreamer(ring, device=torch.device("cuda:0"))
    hooks = RingBufferHookManager(model, ring, "m", streamer=streamer)
    hooks.install_hooks()
    store = PersistentStateStore(device="cuda:0")
    clean = torch.arange(16., device="cuda").reshape(1, 4, 4) / 8
    corrupt = -clean - 1
    saved = {}
    capture = reference[5].register_forward_hook(
        lambda m, args, output: saved.__setitem__("activation", output.detach().clone()))
    with torch.no_grad():
        expected_clean = reference(clean)
    capture.remove()
    def independent_patch(m, args, output):
        value = output.clone()
        value[:, 2, :] = saved["activation"][:, 2, :]
        return value
    patch_handle = reference[5].register_forward_hook(independent_patch)
    with torch.no_grad():
        expected_patch = reference(corrupt)
    patch_handle.remove()
    with torch.no_grad():
        expected_plain = reference(corrupt)
    assert not torch.equal(expected_patch, expected_plain)
    try:
        with torch.no_grad(), ActivationSession(model, {"capture": [
            {"module": "5", "state_id": "a", "session_id": "s"}]}, store=store):
            assert torch.equal(model(clean), expected_clean)
        assert store.park_session("s")["failed_states"] == 0
        with torch.no_grad():
            assert torch.equal(model(corrupt), expected_plain)
        assert store.stats()["parked_states"] == 1
        with torch.no_grad(), ActivationSession(model, {"patch": [
            {"module": "5", "state_id": "a", "session_id": "s", "positions": [2]}]}, store=store):
            assert torch.equal(model(corrupt), expected_patch)
        assert store.stats()["parked_states"] == 0
        assert store.release_session("s") == 1
        with torch.no_grad():
            assert torch.equal(model(corrupt), expected_plain)
    finally:
        hooks.remove_hooks()
