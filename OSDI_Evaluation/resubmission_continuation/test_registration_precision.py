from types import SimpleNamespace
import pytest
import torch
import transformers
from fixtures import tiny_model
from djinn.server.server import DjinnServer, ServerConfig


@pytest.mark.parametrize('precision', [None, 'float16', 'float32'])
@pytest.mark.parametrize('fallback', [False, True])
def test_fixed_worker_precision_explicit_and_default_preserved(monkeypatch, precision, fallback):
    server = object.__new__(DjinnServer)
    server.config = ServerConfig(registration_dtype=precision, registration_attention_implementation='eager')
    calls = []
    monkeypatch.setattr(transformers.AutoConfig, 'from_pretrained', lambda *a, **k: SimpleNamespace(model_type='gpt2'))
    def normal(*args, **kwargs):
        calls.append(('causal', kwargs))
        if fallback: raise ValueError('deliberate unsupported head')
        return tiny_model('gpt2', 1)
    def fail(*args, **kwargs): raise ValueError('deliberate unsupported vision')
    def generic(*args, **kwargs):
        calls.append(('generic', kwargs))
        return tiny_model('gpt2', 1)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', normal)
    monkeypatch.setattr(transformers.AutoModelForImageClassification, 'from_pretrained', fail)
    monkeypatch.setattr(transformers.AutoModel, 'from_pretrained', generic)
    model = server._load_registration_model_sync('fixture', revision='pinned')
    assert not model.training
    kwargs = calls[-1][1]
    assert kwargs['revision'] == 'pinned' and kwargs['attn_implementation'] == 'eager'
    if fallback and precision is None:
        assert 'torch_dtype' not in kwargs
    else:
        assert kwargs['torch_dtype'] == (torch.float32 if precision == 'float32' else torch.float16)


@pytest.mark.parametrize('precision', ['float8', False, ['float32']])
def test_invalid_precision_refuses_before_any_loader(monkeypatch, precision):
    server = object.__new__(DjinnServer); server.config = ServerConfig(registration_dtype=precision)
    def forbidden(*args, **kwargs): raise AssertionError('must not reach loader')
    monkeypatch.setattr(transformers.AutoConfig, 'from_pretrained', forbidden)
    with pytest.raises(ValueError, match='unsupported fixed registration precision'):
        server._load_registration_model_sync('fixture')
