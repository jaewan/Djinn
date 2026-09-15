"""Prospective admission includes the selected loader's generated CPU buffers."""
import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from djinn.backend.runtime import host_memory
from djinn.server.host_load_admission import checkpoint_load_reservation, load_with_host_admission


@pytest.fixture
def checkpoint(tmp_path):
    config = Qwen2Config(vocab_size=16, hidden_size=16, intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=128)
    model = Qwen2ForCausalLM(config).half()
    model.save_pretrained(tmp_path)
    return tmp_path


def load(path, *_args):
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16,
                                               low_cpu_mem_usage=True)


def test_real_qwen_nonpersistent_buffers_fit_prospective_reservation(checkpoint, monkeypatch):
    monkeypatch.setenv('DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES', '0')
    reference = load(checkpoint)
    # These buffers are constructed by the real loader, absent from state_dict.
    names = dict(reference.named_buffers())
    assert names and all(name not in reference.state_dict() for name in names)
    buffers = sum(t.untyped_storage().nbytes() for t in names.values())
    assert buffers > 0
    budget = host_memory.HostMemoryBudget(2**20)
    monkeypatch.setattr(host_memory, '_budget', budget)
    model = load_with_host_admission(load, checkpoint, floating_dtype_bytes=2)
    assert checkpoint_load_reservation(checkpoint, floating_dtype_bytes=2) >= (
        sum(t.untyped_storage().nbytes() for t in reference.parameters()) + buffers)
    assert budget.snapshot()['unique_storage_bytes'] > buffers
    for name, value in model.state_dict().items():
        assert torch.equal(value, reference.state_dict()[name])
    model._djinn_host_load_lease.release()
    assert budget.snapshot()['unique_storage_bytes'] == 0


def test_buffer_reservation_refuses_before_invoking_loader(checkpoint, monkeypatch):
    monkeypatch.setenv('DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES', '0')
    reserved = checkpoint_load_reservation(checkpoint, floating_dtype_bytes=2)
    budget = host_memory.HostMemoryBudget(reserved - 1)
    monkeypatch.setattr(host_memory, '_budget', budget)
    calls = []
    with pytest.raises(host_memory.HostMemoryRejected):
        load_with_host_admission(lambda *args: calls.append(args), checkpoint, floating_dtype_bytes=2)
    assert not calls
    assert budget.snapshot()['reserved_bytes'] == 0


def test_original_qwen_geometry_is_estimated_without_real_backing(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from transformers.models.qwen2 import modeling_qwen2
    config = Qwen2Config(hidden_size=3584, num_hidden_layers=28,
        num_attention_heads=28, num_key_value_heads=4, max_position_embeddings=32768)
    config.save_pretrained(tmp_path)
    save_file({'weight': torch.zeros(1, dtype=torch.float16)}, str(tmp_path / 'model.safetensors'))
    monkeypatch.setenv('DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES', '17')
    original = modeling_qwen2.Qwen2RotaryEmbedding
    observed = []

    def check_meta(*args, **kwargs):
        module = original(*args, **kwargs)
        observed.extend(t.device.type for t in module.buffers())
        return module

    monkeypatch.setattr(modeling_qwen2, 'Qwen2RotaryEmbedding', check_meta)
    value = checkpoint_load_reservation(tmp_path, floating_dtype_bytes=2)
    assert observed and set(observed) == {'meta'}
    # Conservative float32 cache representation, plus actual float32 inv_freq.
    assert value == 2 + 17 + 28 * (2 * 32768 * 128 * 4 + 64 * 4)


def test_unestimated_extra_storage_still_refuses(checkpoint, monkeypatch):
    monkeypatch.setenv('DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES', '0')
    reserved = checkpoint_load_reservation(checkpoint, floating_dtype_bytes=2)
    budget = host_memory.HostMemoryBudget(2**20)
    monkeypatch.setattr(host_memory, '_budget', budget)

    def unexpected(path, *_args):
        model = load(path)
        model.register_buffer('unexpected', torch.zeros(reserved + 1, dtype=torch.uint8))
        return model

    with pytest.raises(host_memory.HostMemoryRejected, match='exceeds its reservation'):
        load_with_host_admission(unexpected, checkpoint, floating_dtype_bytes=2)
    assert budget.snapshot()['reserved_bytes'] == 0
    assert budget.snapshot()['unique_storage_bytes'] == 0


@pytest.mark.parametrize('dtype', [torch.float16, torch.float64])
def test_default_dtype_does_not_underestimate_rotary_cache(checkpoint, monkeypatch, dtype):
    from djinn.server.host_load_admission import _constructed_buffer_reservation
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        observed = _constructed_buffer_reservation(checkpoint)
    finally:
        torch.set_default_dtype(old)
    width = max(4, torch.empty((), dtype=dtype).element_size())
    assert observed == 2 * (2 * 128 * 8 * width + 4 * 4)


def test_changed_constructor_inventory_refuses_before_loader(checkpoint, monkeypatch):
    from transformers.models.qwen2 import modeling_qwen2
    original = modeling_qwen2.Qwen2RotaryEmbedding

    def changed(*args, **kwargs):
        module = original(*args, **kwargs)
        module.register_buffer('new_cache', torch.empty(8, device='meta'))
        return module

    monkeypatch.setattr(modeling_qwen2, 'Qwen2RotaryEmbedding', changed)
    budget = host_memory.HostMemoryBudget(2**20)
    monkeypatch.setattr(host_memory, '_budget', budget)
    calls = []
    with pytest.raises(ValueError, match='unsupported Qwen2 buffer constructor'):
        load_with_host_admission(lambda *args: calls.append(args), checkpoint, floating_dtype_bytes=2)
    assert not calls
    assert budget.snapshot()['reserved_bytes'] == 0
