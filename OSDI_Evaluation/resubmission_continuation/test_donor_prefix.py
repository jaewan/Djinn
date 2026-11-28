"""Handle-only donor: independent full-forward correctness and custody."""
from contextlib import ExitStack

import pytest
import torch

from fixtures import tiny_model
from reference import full_reference
from djinn.server.continuation_contract import ContinuationError, SCHEMA
from djinn.server.continuation_executor import ContinuationExecutor
from djinn.server.persistent_state_store import PersistentStateStore


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def call(executor, model, inputs=None, owner='A', **request):
    with torch.no_grad():
        return executor.execute(model, inputs or {}, owner=owner, fingerprint='model',
                                request={'schema': SCHEMA, **request})


@pytest.mark.parametrize('mode', ['0', '1'])
@pytest.mark.parametrize('cut', [0, 1, 2])
@pytest.mark.parametrize('length', [1, 7])
@pytest.mark.parametrize('kind', ['gpt2', 'llama', 'opt'])
def test_handle_only_matches_full_capture_and_interventions(monkeypatch, mode, cut, length, kind):
    monkeypatch.setenv('DJINN_DONOR_PREFIX_ENABLED', mode)
    model = tiny_model(kind, 13)
    blocks = (model.transformer.h if kind == 'gpt2' else
              model.model.layers if kind == 'llama' else model.model.decoder.layers)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    donor_ids = torch.arange(1, length + 1).unsqueeze(0)
    recipient_ids = torch.arange(11, 11 + length).unsqueeze(0)
    _, expected_hidden = full_reference(model, donor_ids, cut)
    visits = []
    with ExitStack() as hooks:
        for i, block in enumerate(blocks):
            hooks.callback(block.register_forward_hook(lambda _m, _a, _o, i=i: visits.append(i)).remove)
        hooks.callback(model.lm_head.register_forward_hook(lambda *_: visits.append('head')).remove)
        result, donor = call(executor, model, {'input_ids': donor_ids}, op='capture',
                             cut=cut, role='donor', output='handle_only')
    assert result is None
    assert visits == (list(range(cut + 1)) if mode == '1' else [0, 1, 2, 'head'])
    assert donor['execution_region']['kind'] == ('prefix' if mode == '1' else 'full')
    if mode == '1':
        assert donor['execution_region']['source'] == kind + ':transformers-4.44.2-eager'
    record = executor._records[donor['handle']['id']]
    entry = store._entries[record.tree['hidden'].state_id]
    actual = entry.device_tensor if entry.device_tensor is not None else entry.host_tensor
    torch.testing.assert_close(actual, expected_hidden[:, -1:, :], atol=0, rtol=0)
    assert record.publication_complete
    original, recipient = call(executor, model, {'input_ids': recipient_ids}, op='capture',
                               cut=cut, role='recipient')
    assert original.logits.shape[1] == length
    for update in ('donor_all_channels', 'donor_first_half_channels'):
        expected, _ = full_reference(model, recipient_ids, cut, update=update,
                                     donor=expected_hidden[:, -1:, :])
        resumed, _ = call(executor, model, op='resume', handle=recipient['handle'],
                          update=update, donor=donor['handle'])
        torch.testing.assert_close(resumed['logits'], expected, atol=1e-6, rtol=1e-5)
    with pytest.raises(ContinuationError, match='foreign'):
        call(executor, model, owner='B', op='resume', handle=recipient['handle'], update='identity')
    executor.release_session_metadata('A')
    store.release_session('A')
    assert not store._entries and not executor._records


def test_existing_donor_contract_keeps_full_logits():
    model = tiny_model('gpt2', 13)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    ids = torch.tensor([[2, 4, 6]])
    result, meta = call(executor, model, {'input_ids': ids}, op='capture', cut=0, role='donor')
    with torch.no_grad():
        expected = model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(result.logits, expected)
    assert meta['execution_region']['kind'] == 'full'


@pytest.mark.parametrize('issue', ['role', 'output', 'mask', 'positions', 'scaled_llama',
                                   'invalid_setting', 'wrapper_hook', 'training', 'long'])
def test_unsupported_capture_refuses_without_state(monkeypatch, issue):
    model = tiny_model('llama' if issue == 'scaled_llama' else 'gpt2', 13)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    inputs = {'input_ids': torch.tensor([[1, 2, 3]])}
    request = dict(op='capture', cut=0, role='donor', output='handle_only')
    hook = None
    if issue == 'role': request['role'] = 'recipient'
    if issue == 'output': request['output'] = 'everything'
    if issue == 'mask': inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
    if issue == 'positions': inputs['position_ids'] = torch.tensor([[0, 1, 2]])
    if issue == 'scaled_llama': model.config.rope_scaling = {'type': 'linear', 'factor': 2.0}
    if issue == 'invalid_setting': monkeypatch.setenv('DJINN_DONOR_PREFIX_ENABLED', 'maybe')
    if issue == 'wrapper_hook': hook = model.register_forward_hook(lambda *_: None)
    if issue == 'training': model.train()
    if issue == 'long': inputs['input_ids'] = torch.ones((1, 33), dtype=torch.long)
    try:
        with pytest.raises(ContinuationError):
            call(executor, model, inputs, **request)
        assert not store._entries and not executor._records
    finally:
        if hook is not None: hook.remove()


@pytest.mark.parametrize('failure', ['persist', 'publication'])
@pytest.mark.parametrize('kind', ['gpt2', 'llama', 'opt'])
def test_prefix_failure_unwinds_owned_state(monkeypatch, failure, kind):
    model = tiny_model(kind, 13)
    blocks = (model.transformer.h if kind == 'gpt2' else
              model.model.layers if kind == 'llama' else model.model.decoder.layers)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    def fail(**_kwargs):
        raise RuntimeError('injected failure')
    monkeypatch.setattr(store, 'persist' if failure == 'persist' else 'prepare_completed_publication', fail)
    with pytest.raises(RuntimeError, match='injected'):
        call(executor, model, {'input_ids': torch.tensor([[1, 2]])}, op='capture',
             cut=1, role='donor', output='handle_only')
    assert not store._entries and not executor._records
    assert all(not block._forward_hooks for block in blocks)


@pytest.mark.parametrize('kind', ['gpt2', 'llama', 'opt'])
@pytest.mark.parametrize('issue', ['outer_hook', 'inner_hook', 'changed_forward', 'global_hook',
                                   'output_hidden_states', 'attention_mask'])
def test_every_recipe_refuses_unsupported_effects_before_state(kind, issue, monkeypatch):
    model = tiny_model(kind, 13)
    inner = (model.transformer if kind == 'gpt2' else model.model if kind == 'llama'
             else model.model.decoder)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    inputs = {'input_ids': torch.tensor([[1, 2, 3]])}
    hook = None
    if issue == 'outer_hook': hook = model.register_forward_hook(lambda *_: None)
    if issue == 'inner_hook': hook = inner.register_forward_pre_hook(lambda *_: None)
    if issue == 'changed_forward': monkeypatch.setattr(inner, 'forward', lambda *a, **k: None)
    if issue == 'global_hook':
        hook = torch.nn.modules.module.register_module_forward_hook(lambda *_: None)
    if issue == 'output_hidden_states': model.config.output_hidden_states = True
    if issue == 'attention_mask': inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
    try:
        with pytest.raises(ContinuationError):
            call(executor, model, inputs, op='capture', cut=0, role='donor', output='handle_only')
        assert not store._entries and not executor._records
    finally:
        if hook is not None: hook.remove()
