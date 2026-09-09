import pytest
import torch
from baseline import tree_copy
from comparison_backend import Service
from fixtures import tiny_model
from precision_suffix import independent_full_replay
from analysis_endpoint import resume_two


@pytest.mark.parametrize('kind', ['gpt2', 'opt'])
@pytest.mark.parametrize('cut', [0, 1, 2])
def test_two_copies_match_native_replay_and_do_not_mutate_checkpoint(kind, cut):
    torch.set_num_threads(1)
    model = tiny_model(kind, 0); service = Service(model, 'tiny')
    ids = torch.tensor([[1, 3, 5, 7]])
    extra = {'attention_mask': torch.ones_like(ids)}
    if kind == 'gpt2': extra['position_ids'] = torch.tensor([[0, 1, 2, 3]])
    _, handle = service.worker.capture('A', ids, cut, **extra)
    state = tree_copy(service.worker._get('A', handle).state)
    donor = state['hidden'][:, -1:, :].clone() + 0.05
    actual = resume_two(service, 'A', handle, donor)
    expected = independent_full_replay(model, ids, extra, cut, state, donor, (1, 2), torch.float32)
    assert torch.equal(actual, expected)
    assert torch.equal(service.worker._get('A', handle).state['hidden'], state['hidden'])
    assert not torch.equal(actual[0], actual[1])
    with pytest.raises(PermissionError): resume_two(service, 'B', handle, donor)
    service.worker.close('A')
    with pytest.raises(KeyError): resume_two(service, 'A', handle, donor)
