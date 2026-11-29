"""Planning fingerprint memo and conditional eval() keep their decisions."""
import gc
import weakref
from types import SimpleNamespace

import torch
from torch import nn


def _model():
    return nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5), nn.Linear(4, 2))


def test_fingerprint_is_memoized_per_module_and_matches_uncached():
    from djinn.server.meta_simulator import MetaSimulator
    sim, model = MetaSimulator(), _model()
    first = sim._compute_fingerprint(model)
    assert first == sim._fingerprint_uncached(model)
    calls = []
    original = sim._fingerprint_uncached
    sim._fingerprint_uncached = lambda m: calls.append(m) or original(m)
    assert sim._compute_fingerprint(model) == first and calls == []
    other = nn.Sequential(nn.Linear(4, 4))
    assert sim._compute_fingerprint(other) != first and calls == [other]


def test_fingerprint_memo_does_not_retain_models():
    from djinn.server.meta_simulator import MetaSimulator
    sim, model = MetaSimulator(), _model()
    sim._compute_fingerprint(model)
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None and len(sim._fingerprints) == 0


def _executor(monkeypatch):
    from djinn.server import hybrid_executor as module
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    executor = object.__new__(module.HybridExecutor)
    executor.vmu = SimpleNamespace(device=torch.device('cpu'))
    return executor


def test_eval_skipped_when_model_already_in_eval_mode(monkeypatch):
    executor, model = _executor(monkeypatch), _model().eval()
    # CPU parameters would trigger the move branch; pretend they are placed.
    monkeypatch.setattr(torch.Tensor, 'device', property(lambda self: torch.device('cuda', 0)), raising=False)
    calls = []
    model.eval = lambda: calls.append(1) or model
    assert executor._ensure_model_on_gpu(model) is model and calls == []


def test_root_training_mode_still_triggers_full_eval(monkeypatch):
    executor, model = _executor(monkeypatch), _model().train()
    monkeypatch.setattr(torch.Tensor, 'device', property(lambda self: torch.device('cuda', 0)), raising=False)
    executor._ensure_model_on_gpu(model)
    assert not any(m.training for m in model.modules())


def test_full_eval_override_restores_per_call_eval(monkeypatch):
    executor, model = _executor(monkeypatch), _model().eval()
    monkeypatch.setattr(torch.Tensor, 'device', property(lambda self: torch.device('cuda', 0)), raising=False)
    monkeypatch.setenv('DJINN_EXECUTOR_FULL_EVAL', '1')
    model[1].train()  # a submodule-only change is only caught by the override
    executor._ensure_model_on_gpu(model)
    assert not model[1].training
