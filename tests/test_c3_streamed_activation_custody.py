"""Composition diagnostic, not an application or capacity result.

Actual ring hooks and actual activation custody operate on the same modules.
An independent resident module supplies the numerical patch oracle. CPU parking
tests lifecycle composition only; it does not establish physical GPU reclamation.
"""
import copy

import pytest
import torch

from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.backend.runtime.weight_streamer import WeightStreamer
from djinn.server.activation_hooks import ActivationSession
from djinn.server.persistent_state_store import PersistentStateStore, StateOwnershipViolation, StateNotFound


class Layers(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([
            torch.nn.Linear(4, 4, device='cpu', dtype=torch.float32) for _ in range(8)])

    def forward(self, x):
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return x


@pytest.fixture(autouse=True)
def preserve_cpu_rng(monkeypatch):
    def forbid_cuda_seed(*args, **kwargs):
        pytest.fail('CPU composition test must not reseed CUDA generators')
    monkeypatch.setattr(torch.cuda, 'manual_seed_all', forbid_cuda_seed)
    with torch.random.fork_rng(devices=[]):
        yield


def test_stream_capture_park_interleave_restore_patch_and_release():
    torch.random.default_generator.manual_seed(7209)
    model = Layers().eval()
    reference = copy.deepcopy(model)
    ring = WeightRingBuffer(320, 'cpu', streaming_slots=2, slot_sizing='exact')
    reg = ring.register_model('shared-checkpoint', model.state_dict())
    assert reg.streamed_bytes > 0
    assert not next(b for b in reg.blocks if b.block_name == 'layers.5').is_resident
    streamer = WeightStreamer(ring, device=torch.device('cpu'))
    hooks = RingBufferHookManager(model, ring, 'shared-checkpoint', streamer=streamer)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=4096)
    clean = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4) / 8
    corrupt = -clean - 1
    saved = {}
    h = reference.layers[5].register_forward_hook(
        lambda _m, _a, out: saved.__setitem__('activation', out.detach().clone()))
    with torch.no_grad():
        clean_expected = reference(clean)
    h.remove()

    def independent_patch(_module, _args, out):
        replaced = out.clone()
        replaced[:, 2, :] = saved['activation'][:, 2, :]
        return replaced

    h = reference.layers[5].register_forward_hook(independent_patch)
    with torch.no_grad():
        patched_expected = reference(corrupt)
    h.remove()
    with torch.no_grad():
        corrupt_expected = reference(corrupt)
    assert not torch.equal(patched_expected, corrupt_expected), 'degenerate intervention'
    hooks.install_hooks()
    capture = {'capture': [{'module': 'layers.5', 'state_id': 'activation-a', 'session_id': 'a'}]}
    patch = {'patch': [{'module': 'layers.5', 'state_id': 'activation-a',
                       'session_id': 'a', 'positions': [2]}]}
    try:
        with torch.no_grad(), ActivationSession(model, capture, store=store):
            assert torch.equal(model(clean), clean_expected)
        assert torch.equal(store.read(state_id='activation-a', session_id='a'), saved['activation'])
        store.park_session('a')
        assert store.stats()['parked_states'] == 1
        assert store.stats()['resident_states'] == 0
        held_bytes = saved['activation'].numel() * saved['activation'].element_size()
        assert store.stats()['host_reserved_bytes'] == held_bytes
        # Another request uses the same weights while A's private state is parked.
        with torch.no_grad():
            assert torch.equal(model(corrupt), corrupt_expected)
        assert store.stats()['parked_states'] == 1
        with pytest.raises(StateOwnershipViolation):
            with store.borrow_for_execution(state_id='activation-a', session_id='b'):
                pytest.fail('foreign borrow succeeded')
        with torch.no_grad(), ActivationSession(model, patch, store=store):
            assert torch.equal(model(corrupt), patched_expected)
        assert store.stats()['resident_states'] == 1
        assert store.stats()['host_reserved_bytes'] == 0
        assert streamer.stats['total_bytes_prefetched'] > 0
        assert store.release_session('a') == 1
        assert store.stats()['entries'] == 0
        with pytest.raises(StateNotFound):
            with store.borrow_for_execution(state_id='activation-a', session_id='a'):
                pytest.fail('released state borrowed')
        # The intervention must not survive its request.
        with torch.no_grad():
            assert torch.equal(model(corrupt), corrupt_expected)
    finally:
        hooks.remove_hooks()
