"""Eligible eager logits use compact owned storage; all other paths fall back."""
import asyncio
import threading
from types import SimpleNamespace

import pytest
import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget, HostMemoryRejected
from djinn.server.hybrid_executor import HybridExecutor
from tests.test_generation_projection_plumbing import executor, tiny


def test_real_eager_executor_compacts_owned_row_before_materialization(monkeypatch):
    """With the last-position head opted out, the compact row is bit-identical to the full
    result's last row (the slicing contract)."""
    monkeypatch.setenv('DJINN_LAST_POSITION_HEAD', '0')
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


def test_last_position_head_avoids_full_logits_when_enabled(monkeypatch):
    """statetenant v-* runs: a long prefill materialised full-sequence float32 logits only to keep
    the last row. With DJINN_LAST_POSITION_HEAD=1 the head runs on the last position only."""
    import djinn.backend.runtime.host_memory as host_memory
    budget = HostMemoryBudget(1 << 20)
    monkeypatch.setattr(host_memory, 'get_host_memory_budget', lambda: budget)
    monkeypatch.setenv('DJINN_LAST_POSITION_HEAD', '1')
    model = tiny()
    seen = []
    model.lm_head.register_forward_hook(lambda m, a, out: seen.append(tuple(a[0].shape)))
    instance = executor(monkeypatch)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    with torch.inference_mode():
        native = model(tokens).logits
    seen.clear()
    output, metrics = asyncio.run(instance.execute_with_lazy_outputs(
        model, {'input_ids': tokens}, return_lazy=False, compact_last_logits=True))
    assert seen and seen[0][1] == 1                       # the head saw one position, not seven
    assert metrics.success and metrics._compact_original_sequence_length == 7
    assert output['logits'].shape == (1, 1, 32)
    torch.testing.assert_close(output['logits'], native[:, -1:, :], atol=1e-5, rtol=1e-5)
    assert output['past_key_values'] is not None
    metrics._compact_output_lease.release()


def test_last_position_head_is_on_by_default_and_skips_hooked_heads(monkeypatch):
    from djinn.server.hybrid_executor import _last_position_head
    model, ids = tiny(), {'input_ids': torch.tensor([[1, 2, 3]])}
    monkeypatch.setenv('DJINN_LAST_POSITION_HEAD', '0')
    assert _last_position_head(model, ids, True, None) == (None, None)
    monkeypatch.delenv('DJINN_LAST_POSITION_HEAD', raising=False)
    hook, length = _last_position_head(model, ids, True, None)
    assert length == 3
    hook.remove()
    assert _last_position_head(model, ids, False, None) == (None, None)
    assert _last_position_head(model, {'input_ids': torch.tensor([[1]])}, True, None) == (None, None)
    hooked = {'capture': [{'module': 'lm_head', 'state_id': 'a', 'session_id': 's'}]}
    assert _last_position_head(model, ids, True, hooked) == (None, None)
    hook, length = _last_position_head(model, ids, True, None)
    assert length == 3
    hook.remove()


def test_warm_full_head_graph_cannot_move_one_row_eager_forward_onto_loop(monkeypatch):
    from djinn.server import completion_safe_launch, graph_replay

    model, instance = tiny(), executor(monkeypatch)
    instance.vmu.device = torch.device('cuda:0')
    event = SimpleNamespace(record=lambda _: None, query=lambda: True)
    monkeypatch.setattr(torch.cuda, 'Event', lambda: event)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: SimpleNamespace(wait_event=lambda _: None))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda _: None)
    monkeypatch.setenv('DJINN_GRAPH_REPLAY', '1')
    monkeypatch.setenv('DJINN_GRAPH_INLINE_LAUNCH', '1')
    monkeypatch.setenv('DJINN_LAST_POSITION_HEAD', '1')
    monkeypatch.setattr(completion_safe_launch, 'offloop_launch_requested', lambda *a, **k: True)

    async def on_worker(launch, complete, **kwargs):
        await asyncio.to_thread(launch)
        complete()

    monkeypatch.setattr(completion_safe_launch, 'run_completion_safe', on_worker)
    monkeypatch.setattr(graph_replay, 'plan', lambda *a, **k: object())
    monkeypatch.setattr(graph_replay, 'captured', lambda _: True)
    monkeypatch.setattr(graph_replay, 'ready_for_graph', lambda _: True)
    monkeypatch.setattr(graph_replay, 'run', lambda model, inputs, *args: model(**inputs))
    seen = []
    handle = model.lm_head.register_forward_hook(
        lambda _, args, out: seen.append((threading.get_ident(), args[0].shape[1])))
    try:
        for one_row in (False, True):
            _, metrics = asyncio.run(instance.execute_with_lazy_outputs(
                model, {'input_ids': torch.tensor([[1, 2, 3]]), '_activation_directives': {'patch': []}},
                return_lazy=False, compact_last_logits=True, graph_replay=True,
                graph_placement=object(), last_position_head=one_row))
            assert metrics.success
            metrics._compact_output_lease.release()
    finally:
        handle.remove()
    assert seen[0] == (threading.get_ident(), 3)
    assert seen[1][0] != threading.get_ident() and seen[1][1] == 1


def test_graph_planner_requires_a_current_resident_gpt2_placement(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    from transformers import GPT2Config, GPT2LMHeadModel
    from djinn.server import gpu_reservation, graph_replay

    model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=8, n_layer=1, n_head=2,
                                       n_positions=16, attn_implementation='sdpa')).eval()
    ids = FakeTensor(FakeTensorMode(), torch.empty((1, 4), dtype=torch.long, device='meta'),
                     torch.device('cuda:0'))
    # Only the device metadata is simulated. Planning must not allocate a CUDA graph.
    monkeypatch.setattr(GPT2LMHeadModel, 'device', property(lambda _: ids.device))
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    ledger = gpu_reservation.GpuReservationController()
    monkeypatch.setattr(gpu_reservation, 'get_gpu_reservation_controller', lambda: ledger)
    lease = SimpleNamespace(record={'model': model, 'registration': None}, validate=lambda: None)
    def plan():
        return graph_replay.plan(lease, model, {}, {'input_ids': ids},
            {'patch': [{'module': 'transformer.h.0', 'positions': [0]}]},
            compact_last_logits=True, compact_choice_ids=None)

    assert plan() is not None
    pending = ledger.begin_session_step('peer', 'prefill', 8, 8)
    assert plan() is None
    ledger.abort_session_step(pending)
    lease.record['registration'] = object()
    assert plan() is None
    lease.record['registration'] = None
    model.train()
    assert plan() is None


def test_choice_scores_are_gathered_before_host_materialization(monkeypatch):
    import djinn.backend.runtime.host_memory as host_memory
    from djinn.core.choice_read import select_choice_scores

    budget = HostMemoryBudget(1 << 20)
    monkeypatch.setattr(host_memory, 'get_host_memory_budget', lambda: budget)
    monkeypatch.setenv('DJINN_LAST_POSITION_HEAD', '0')
    model, instance = tiny(), executor(monkeypatch)
    tokens, choices = torch.tensor([[1, 2, 3, 4]]), [7, 2, 23, 1]
    with torch.inference_mode():
        expected = model(tokens).logits[0, -1, choices]
    output, metrics = asyncio.run(instance.execute_with_lazy_outputs(
        model, {'input_ids': tokens}, return_lazy=False, compact_last_logits=True,
        compact_choice_ids=choices))
    assert metrics.success and metrics._choice_scores_gathered
    assert 'logits' not in output and output['past_key_values'] is not None
    assert torch.equal(output['choice_scores'], expected)
    assert budget.snapshot()['unique_storage_bytes'] == expected.numel() * expected.element_size()
    assert metrics._logits_d2h_bytes == 0  # CPU execution performs no device copy
    assert select_choice_scores(torch.tensor([2., 2., 1., 0.]), choices)[0] == choices[0]
    with pytest.raises(ValueError, match='NaN'):
        select_choice_scores(torch.tensor([0., float('nan'), 0., 0.]), choices)
    metrics._compact_output_lease.release()


def test_full_row_remains_available_when_no_choices_are_requested(monkeypatch):
    import djinn.backend.runtime.host_memory as host_memory
    budget = HostMemoryBudget(1 << 20)
    monkeypatch.setattr(host_memory, 'get_host_memory_budget', lambda: budget)
    output, metrics = asyncio.run(executor(monkeypatch).execute_with_lazy_outputs(
        tiny(), {'input_ids': torch.tensor([[1, 2, 3]])}, return_lazy=False,
        compact_last_logits=True))
    assert not metrics._choice_scores_gathered and output['logits'].shape == (1, 1, 32)
    metrics._compact_output_lease.release()
