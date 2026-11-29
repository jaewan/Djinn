"""A captured continuation must not survive a live configuration change."""
import pytest
import torch

from fixtures import tiny_model
from djinn.server.continuation_contract import ContinuationError, SCHEMA
from djinn.server.continuation_executor import ContinuationExecutor
from djinn.server.persistent_state_store import PersistentStateStore


@pytest.mark.parametrize('kind', ['gpt2', 'llama', 'opt'])
def test_nested_config_change_invalidates_existing_checkpoint(kind):
    model = tiny_model(kind, 13)
    model.config.djinn_test_nested = {'values': [1, 2]}
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2)
    executor = ContinuationExecutor(store)
    common = dict(owner='owner', fingerprint='model')
    with torch.no_grad():
        _, capture = executor.execute(model, {'input_ids': torch.tensor([[2, 4, 6]])},
            request={'schema': SCHEMA, 'op': 'capture', 'cut': 0, 'role': 'recipient'}, **common)
        resume = {'schema': SCHEMA, 'op': 'resume', 'handle': capture['handle'], 'update': 'identity'}
        model.config.djinn_test_nested['values'][1] = 99
        with pytest.raises(ContinuationError, match='model, adapter, context or role mismatch'):
            executor.execute(model, {}, request=resume, **common)
        model.config.djinn_test_nested['values'][1] = 2
        result, _ = executor.execute(model, {}, request=resume, **common)
    assert result['logits'].shape[:2] == (1, 3)
    executor.release_session_metadata('owner')
    store.release_session('owner')
