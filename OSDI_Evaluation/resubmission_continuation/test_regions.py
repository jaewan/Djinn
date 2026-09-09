import pytest
import torch
from regions import exercise
from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.backend.runtime.weight_streamer import WeightStreamer, RingPrefetchError


@pytest.mark.parametrize('kind', ['gpt2', 'llama', 'opt'])
@pytest.mark.parametrize('slots', [1, 2, 3])
def test_region_copies_outputs_and_immutable_state(kind, slots):
    with torch.random.fork_rng(devices=[]):
        rows, _ = exercise(kind, slots)
    assert len(rows) == 9
    assert all(all(r['checks'].values()) for r in rows), rows


def test_region_rejects_full_prefix_and_incomplete_execution():
    model = torch.nn.Sequential(*(torch.nn.Linear(4, 4) for _ in range(8))).eval()
    ring = WeightRingBuffer(512, 'cpu', streaming_slots=2, slot_sizing='exact')
    reg = ring.register_model('m', model.state_dict())
    streamer = WeightStreamer(ring, device=torch.device('cpu'))
    manager = RingBufferHookManager(model, ring, 'm', streamer=streamer)
    manager.install_hooks()
    with pytest.raises(RingPrefetchError, match='unexpected full forward'):
        with manager.execution_region([5, 6, 7], kind='suffix'):
            model(torch.ones(1, 4))
    with pytest.raises(RingPrefetchError, match='did not complete'):
        with manager.execution_region([5, 6, 7], kind='suffix'):
            model[5](torch.ones(1, 4))
    assert manager._region is None
    with manager.execution_region([7, 5], kind='suffix'):
        model[5](model[7](torch.ones(1, 4)))
    manager.remove_hooks()


def test_disabled_prefetch_is_correct_but_all_demand_loads_are_charged():
    with torch.random.fork_rng(devices=[]):
        rows, _ = exercise('opt', 2, prefetch=False)
    assert all(all(r['checks'].values()) for r in rows)
