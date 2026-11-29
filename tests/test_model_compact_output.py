"""Eligible eager logits use compact owned storage; all other paths fall back."""
import asyncio

import pytest
import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget, HostMemoryRejected
from djinn.server.hybrid_executor import HybridExecutor
from tests.test_generation_projection_plumbing import executor, tiny


def test_real_eager_executor_compacts_owned_row_before_materialization(monkeypatch):
    import djinn.backend.runtime.host_memory as host_memory
    budget = HostMemoryBudget(1 << 20)
    monkeypatch.setattr(host_memory, 'get_host_memory_budget', lambda: budget)
    model = tiny()
    instance = executor(monkeypatch)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    with torch.inference_mode():
        native = model(tokens).logits
    output, metrics = asyncio.run(instance.execute_with_lazy_outputs(
        model, {'input_ids': tokens}, return_lazy=False, compact_last_logits=True))
    assert metrics.success and metrics._compact_original_sequence_length == 7
    assert output['logits'].shape == (1, 1, 32)
    assert torch.equal(output['logits'], native[:, -1:, :])
    assert output['logits'].untyped_storage().nbytes() == output['logits'].numel() * output['logits'].element_size()
    assert output['past_key_values'] is not None
    assert budget.snapshot()['pending_bytes'] == 0
    assert budget.snapshot()['unique_storage_bytes'] == output['logits'].untyped_storage().nbytes()
    metrics._compact_output_lease.release()
    assert budget.snapshot()['unique_storage_bytes'] == 0


def test_compact_destination_is_admitted_before_allocation(monkeypatch):
    import djinn.backend.runtime.host_memory as host_memory
    budget = HostMemoryBudget(1)
    monkeypatch.setattr(host_memory, 'get_host_memory_budget', lambda: budget)
    instance = executor(monkeypatch)
    with pytest.raises(HostMemoryRejected):
        asyncio.run(instance.execute_with_lazy_outputs(
            tiny(), {'input_ids': torch.tensor([[1, 2, 3]])},
            return_lazy=False, compact_last_logits=True))
    assert budget.snapshot()['unique_storage_bytes'] == 0
    assert budget.snapshot()['pending_bytes'] == 0


def test_ambiguous_or_noneligible_outputs_keep_existing_path():
    logits = torch.randn(1, 4, 9)
    assert HybridExecutor._compact_logits_candidate({'logits': logits, 'other': logits}) is None
    assert HybridExecutor._compact_logits_candidate({'logits': logits[:, :1, :]}) is None
    assert HybridExecutor._compact_logits_candidate({'logits': torch.randn(2, 4, 9)}) is None
    assert HybridExecutor._compact_logits_candidate({'logits': None}) is None
    assert HybridExecutor._materialize_to_cpu(None, {'logits': None}) == {'logits': None}
