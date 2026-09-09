import copy
import numpy as np
import pytest
import torch
from comparison_backend import Service, UPDATES
from fixtures import tiny_model
from reference import full_reference


@pytest.mark.parametrize('kind', ['gpt2', 'opt'])
@pytest.mark.parametrize('recompute', [False, True])
def test_complete_comparator_episode_and_closed_state(kind, recompute):
    with torch.random.fork_rng(devices=[]): model = tiny_model(kind, 7)
    native = copy.deepcopy(model)
    service = Service(model, 'fixed')
    recipient, donor = [[1, 4, 9, 2, 8, 3, 10]], [[1, 4, 9, 6, 8, 3, 10]]
    ids, clean = torch.tensor(recipient), torch.tensor(donor)
    extra = {'attention_mask': torch.ones_like(ids)}
    if kind != 'opt': extra['position_ids'] = torch.arange(ids.shape[1]).unsqueeze(0)
    _, hidden = full_reference(native, clean, 1, inputs=extra)
    result = service.episode(dict(owner='A', cut=1, clean_ids=donor[0], corrupt_ids=recipient[0], recompute=recompute))
    for update in UPDATES:
        reply = result['replies'][update]
        actual = torch.from_numpy(np.frombuffer(reply['logits'], dtype=np.float32).copy()).reshape(reply['shape'])
        expected, _ = full_reference(native, ids, 1, donor=hidden[:, -1:, :], update=update, inputs=extra)
        assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)
        assert reply['visits'] == ([0, 1, 2] if recompute else [2])
    assert not service.worker.states and not service.donors and not service.inputs
    assert all(not any(result['replies'][k].values()) for k in ('closed', 'B_closed'))
    assert set(result['worker_ms']) == {'donor', 'capture', 'park_initial', 'B', 'close_A', 'close_B'} | set(UPDATES) | {'park_' + u for u in UPDATES} | {'compute_' + u for u in UPDATES}


def test_comparator_refuses_stale_handle_before_execution():
    with torch.random.fork_rng(devices=[]): service = Service(tiny_model('opt', 7), 'fixed')
    with pytest.raises(KeyError): service.execute(dict(kind='resume', owner='A', handle='missing', update='identity'))


@pytest.mark.parametrize('slots', [1, 2, 3])
def test_shared_ring_comparator_uses_independent_suffix(slots):
    from djinn.backend.runtime.ring_buffer import WeightRingBuffer
    from djinn.backend.runtime.weight_streamer import WeightStreamer
    from djinn.backend.runtime.weight_hooks import RingBufferHookManager
    with torch.random.fork_rng(devices=[]): model = tiny_model('opt', 19)
    native = copy.deepcopy(model)
    probe = WeightRingBuffer(1, 'cpu', streaming_slots=slots, slot_sizing='exact')
    state = model.state_dict(); blocks = probe._partition_into_blocks(state, list(state))
    maximum = max(probe._align_up(b.total_bytes) for b in blocks)
    ring = WeightRingBuffer(maximum * slots, 'cpu', streaming_slots=slots, slot_sizing='exact')
    ring.register_model('m', state)
    manager = RingBufferHookManager(model, ring, 'm', streamer=WeightStreamer(ring, device=torch.device('cpu')))
    manager.install_hooks(); service = Service(model, 'fixed', manager)
    service.names = ['model.decoder.embed_tokens', 'model.decoder.embed_positions', 'model.decoder.project_in',
        'model.decoder.layers.0', 'model.decoder.layers.1', 'model.decoder.layers.2',
        'model.decoder.final_layer_norm', 'model.decoder.project_out', 'lm_head']
    recipient, donor = [1, 4, 9, 2, 8, 3, 10], [1, 4, 9, 6, 8, 3, 10]
    ids, clean = torch.tensor([recipient]), torch.tensor([donor]); extra = {'attention_mask': torch.ones_like(ids)}
    try:
        for cut in (0, 2, 1):
            _, hidden = full_reference(native, clean, cut, inputs=extra)
            for recompute in (False, True):
                result = service.episode(dict(owner='A', cut=cut, clean_ids=donor, corrupt_ids=recipient, recompute=recompute))
                for update in UPDATES:
                    reply = result['replies'][update]
                    actual = torch.from_numpy(np.frombuffer(reply['logits'], dtype=np.float32).copy()).reshape(reply['shape'])
                    expected, _ = full_reference(native, ids, cut, donor=hidden[:, -1:, :], update=update, inputs=extra)
                    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)
                    assert reply['weight_bytes'] > 0
                assert not service.worker.states and not service.donors
    finally: manager.remove_hooks()
