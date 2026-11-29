"""Adversarial checks for the private cooperative forward stop."""
import pytest
import torch

from fixtures import tiny_model
from djinn.server.continuation_contract import ContinuationError, SCHEMA
from djinn.server.continuation_executor import ContinuationExecutor, SuffixAdapter, _PrefixBoundaryReached
from djinn.server.persistent_state_store import PersistentStateStore


@pytest.mark.parametrize('kind', ['gpt2', 'llama', 'opt'])
@pytest.mark.parametrize('failure', ['wrong_signal', 'missing_boundary'])
def test_wrong_or_missing_boundary_never_publishes(monkeypatch, kind, failure):
    model = tiny_model(kind, 13)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    if failure == 'wrong_signal':
        def no_boundary(*_args, **_kwargs):
            raise _PrefixBoundaryReached(object())
        expected = _PrefixBoundaryReached
    else:
        def no_boundary(*_args, **_kwargs):
            return None
        expected = ContinuationError
    monkeypatch.setattr(SuffixAdapter, 'donor_prefix', no_boundary)
    with pytest.raises(expected):
        executor.execute(model, {'input_ids': torch.tensor([[1, 2, 3]])}, owner='owner',
            fingerprint='model', request={'schema': SCHEMA, 'op': 'capture', 'cut': 0,
                                          'role': 'donor', 'output': 'handle_only'})
    assert not store._entries and not executor._records


@pytest.mark.parametrize('kind', ['gpt2', 'llama', 'opt'])
def test_failure_after_capture_before_stop_completion_reclaims_state(monkeypatch, kind):
    model = tiny_model(kind, 13)
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    original = SuffixAdapter.donor_prefix

    def fail_after_capture(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except _PrefixBoundaryReached as stop:
            raise RuntimeError('failure after checkpoint staging') from stop

    monkeypatch.setattr(SuffixAdapter, 'donor_prefix', fail_after_capture)
    with pytest.raises(RuntimeError, match='failure after checkpoint staging'):
        executor.execute(model, {'input_ids': torch.tensor([[1, 2, 3]])}, owner='owner',
            fingerprint='model', request={'schema': SCHEMA, 'op': 'capture', 'cut': 0,
                                          'role': 'donor', 'output': 'handle_only'})
    assert not store._entries and not executor._records
    blocks = (model.transformer.h if kind == 'gpt2' else model.model.layers if kind == 'llama'
              else model.model.decoder.layers)
    assert all(not block._forward_hooks for block in blocks)
