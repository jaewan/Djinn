import copy
import pytest
import torch
from baseline import tensors
from comparison_backend import Service
from comparison_batch import batch_context, resume_batch, full_batch_reference
from fixtures import tiny_model
from reference import full_reference


@pytest.mark.parametrize('kind', ['gpt2', 'opt'])
@pytest.mark.parametrize('cut', [0, 1, 2])
def test_actual_batch_matches_independent_full_and_preserves_recipient(kind, cut):
    torch.set_num_threads(1)
    model = tiny_model(kind, 7); native = copy.deepcopy(model)
    service = Service(model, 'fixed')
    recipient = torch.tensor([[1, 4, 9, 2, 8, 3, 10]])
    clean = torch.tensor([[1, 4, 9, 6, 8, 3, 10]])
    extra = {'attention_mask': torch.ones_like(recipient)}
    if kind == 'gpt2': extra['position_ids'] = torch.arange(recipient.shape[1]).unsqueeze(0)
    _, donor_hidden = full_reference(native, clean, cut, inputs=extra)
    donor = donor_hidden[:, -1:, :]
    _, handle = service.worker.capture('A', recipient, cut, **extra)
    service.worker.park('A', handle)
    original = [x.clone() for x in tensors(service.worker._get('A', handle).state)]
    visits, hooks = [], []
    for index, block in enumerate(service.worker.blocks):
        hooks.append(block.register_forward_pre_hook(lambda _m, a, i=index: visits.append((i, a[0].shape[0]))))
    try: output = resume_batch(service, 'A', handle, donor)
    finally:
        for hook in hooks: hook.remove()
    expected = full_batch_reference(native, recipient, cut, donor, extra)
    assert torch.allclose(output, expected, atol=1e-6, rtol=1e-5)
    _, checkpoint = full_reference(native, recipient, cut, inputs=extra)
    replay = full_batch_reference(native, recipient, cut, donor, extra, replay_hidden=checkpoint)
    assert torch.allclose(output, replay, atol=1e-6, rtol=1e-5)
    assert visits == [(i, 3) for i in range(cut + 1, 3)]
    assert all(torch.equal(a, b) for a, b in zip(original, tensors(service.worker._get('A', handle).state)))
    assert not torch.allclose(output[0], output[1], atol=1e-6, rtol=1e-5)
    assert not torch.allclose(output[2], output[1], atol=1e-6, rtol=1e-5)
    with pytest.raises(PermissionError): resume_batch(service, 'B', handle, donor)
    with pytest.raises(ValueError): resume_batch(service, 'A', handle, donor[:, :, :-1])
    service.worker.close('A')
    with pytest.raises(KeyError): resume_batch(service, 'A', handle, donor)


@pytest.mark.parametrize('shape', [(1, 8), (2, 1, 8, 8), (1, 2, 8, 8)])
def test_unknown_batch_context_refused(shape):
    with pytest.raises(ValueError): batch_context(torch.zeros(shape), 3)


def test_mask_expansion_is_independent_storage_and_values_preserved():
    x = torch.arange(16).view(1, 1, 4, 4)
    y = batch_context(x, 3)
    assert y.shape == (3, 1, 4, 4) and all(torch.equal(row, x[0]) for row in y)
    y[0].zero_()
    assert torch.equal(y[1], x[0]) and x.sum() > 0
