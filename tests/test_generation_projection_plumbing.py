"""Real wire/normalizer/executor seams for the explicit R9-U opt-in."""
import asyncio
import threading
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from djinn.core.model_execution_serializer import ModelExecutionSerializer as Wire
from djinn.server.hybrid_executor import HybridExecutor
from djinn.server.server import DjinnServer


MODE = 'qwen2_last_position_v1'


def normalized(metadata):
    blob = Wire.serialize_execute_request(
        fingerprint='test', inputs={'input_ids': torch.tensor([[1, 2]])},
        extra_metadata=metadata)
    _, _, _, extras = Wire.deserialize_execute_request(blob)
    request = {}
    object.__new__(DjinnServer)._normalize_qos_metadata(request, extras)
    return request


@pytest.mark.parametrize('mode', [MODE, 'full'])
def test_mode_survives_both_real_allowlists(mode):
    request = normalized(dict(use_generate=True, max_new_tokens=2,
                              generation_projection=mode, stop_on_eos=False))
    assert request['_generation_params']['generation_projection'] == mode
    assert request['_generation_params']['stop_on_eos'] is False


def test_absent_mode_does_not_opt_in():
    request = normalized(dict(use_generate=True, max_new_tokens=2))
    assert 'generation_projection' not in request['_generation_params']


@pytest.mark.parametrize('mode', ['typo', '', True, 1, None])
def test_bad_mode_rejected_by_real_normalizer(mode):
    with pytest.raises((TypeError, ValueError), match='(?i)projection'):
        normalized(dict(use_generate=True, max_new_tokens=2, generation_projection=mode))


def test_named_mode_requires_generation():
    with pytest.raises(ValueError, match='requires use_generate'):
        normalized(dict(generation_projection=MODE))


def tiny():
    torch.manual_seed(97)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, max_position_embeddings=128)).eval()


def executor(monkeypatch):
    """Only placement/VMU are stubbed; exercise the real execution method."""
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    instance = object.__new__(HybridExecutor)
    instance.meta_simulator = instance.phase_executor = instance.stream_compute = None
    instance.vmu = SimpleNamespace(lock=threading.Lock(), reset_stack=lambda: None,
        get_stats=lambda: dict(vmu_total_allocated_mb=0, vmu_total_capacity_mb=1,
            vmu_utilization_percent=0, persistent_allocated_mb=0))
    instance._ensure_model_on_gpu = lambda model: model
    return instance


def test_real_executor_calls_adapter_and_contract_survives_wire(monkeypatch):
    model = tiny()
    instance = executor(monkeypatch)
    result, measured = asyncio.run(instance.execute_with_lazy_outputs(model,
        {'input_ids': torch.tensor([[1, 2, 3]]), '_generation_params':
         {'max_new_tokens': 2, 'generation_projection': MODE}}, return_lazy=False))
    assert measured.success
    assert result['generation_projection']['projected_positions'] == 2
    assert result['generation_projection']['input_positions'] == 4
    assert result['logits'].shape == (1, 1, 32)
    server = object.__new__(DjinnServer)
    contract = server._build_generation_contract(result, True)
    payload = server._sanitize_result_payload(result)
    blob = Wire.serialize_execute_response(payload, metrics={'generation': contract})
    decoded = Wire.deserialize_execute_response(blob)
    # The actual serializer returns (result, metrics, status, message).
    assert decoded[1]['generation']['projection'] == result['generation_projection']
    assert decoded[1]['generation']['pending_suffix'] == result['generated_ids'][0, -1:].tolist()
    assert 'past_key_values' not in repr(decoded[1])
    with torch.no_grad():
        assert model(torch.tensor([[1, 2, 3]])).logits.shape == (1, 3, 32)


def test_default_contract_remains_without_projection_field(monkeypatch):
    instance = executor(monkeypatch)
    result, measured = asyncio.run(instance.execute_with_lazy_outputs(tiny(),
        {'input_ids': torch.tensor([[1, 2, 3]]), '_generation_params':
         {'max_new_tokens': 2}}, return_lazy=False))
    assert measured.success
    assert 'generation_projection' not in result
    contract = object.__new__(DjinnServer)._build_generation_contract(result, True)
    assert 'projection' not in contract


def test_activation_combination_refused_before_forward(monkeypatch):
    model = tiny()
    instance = executor(monkeypatch)
    calls = []
    handle = model.register_forward_pre_hook(lambda *_: calls.append(1))
    try:
        with pytest.raises(ValueError, match='activation directives'):
            asyncio.run(instance.execute_with_lazy_outputs(model,
                {'input_ids': torch.tensor([[1, 2, 3]]), '_generation_params':
                 {'max_new_tokens': 2, 'generation_projection': MODE},
                 '_activation_directives': {'captures': [{'module': 'lm_head'}]}}, return_lazy=False))
    finally:
        handle.remove()
    assert calls == []


def test_named_projection_cannot_fall_back_to_model_without_generate(monkeypatch):
    class ForwardOnly(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, input_ids):
            self.calls += 1
            return input_ids.float()

    model = ForwardOnly().eval()
    instance = executor(monkeypatch)
    with pytest.raises(TypeError, match='exact Qwen2ForCausalLM'):
        asyncio.run(instance.execute_with_lazy_outputs(model,
            {'input_ids': torch.tensor([[1, 2, 3]]), '_generation_params':
             {'max_new_tokens': 2, 'generation_projection': MODE}}, return_lazy=False))
    assert model.calls == 0
