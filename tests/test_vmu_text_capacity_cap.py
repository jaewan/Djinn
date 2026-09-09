"""Preconstruction cap: real sizing path, unchanged live views, no GPU required."""
from types import SimpleNamespace
import pytest
import torch
from djinn.config import VmuConfig, bounded_text_capacity
from djinn.backend.runtime.unified_vmu import TextSegment, UnifiedVMU

GIB = 1024**3


@pytest.mark.parametrize('cap,expected', [(None, 20), (.5, .5), (37, 20)])
def test_cap_only_reduces_ratio_budget(cap, expected):
    assert bounded_text_capacity(20 * GIB, cap) == int(expected * GIB)


@pytest.mark.parametrize('cap', [0, -1, float('nan'), float('inf'), True, '0.5', 1e-12])
def test_invalid_cap_refused(cap):
    with pytest.raises(ValueError): bounded_text_capacity(20 * GIB, cap)


def test_env_and_real_constructor_apply_cap_before_any_backing(monkeypatch):
    import djinn.backend.runtime.unified_vmu as module
    monkeypatch.setenv('GENIE_VMU_TEXT_CAP_GB', '0.5')
    config = VmuConfig.from_env()
    assert config.text_capacity_cap_gb == .5
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(total_memory=44 * GIB))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda _: (43 * GIB, 44 * GIB))
    class StopBeforeAllocation(Exception): pass
    seen = []
    def text(capacity, device):
        seen.append(capacity)
        raise StopBeforeAllocation()
    monkeypatch.setattr(module, 'TextSegment', text)
    with pytest.raises(StopBeforeAllocation): UnifiedVMU(vmu_config=config)
    assert seen == [GIB // 2]


def test_default_remains_uncapped(monkeypatch):
    monkeypatch.delenv('GENIE_VMU_TEXT_CAP_GB', raising=False)
    assert VmuConfig.from_env().text_capacity_cap_gb is None


def test_cap_does_not_mutate_or_reuse_live_model_views():
    capacity = bounded_text_capacity(1024, 512 / GIB)
    segment = TextSegment(capacity, torch.device('cpu'))
    state = {'weight': torch.arange(32, dtype=torch.float32)}
    segment.load_model_weights('A', state)
    view = segment.get_model('A')['param_views']['weight']
    pointer = view.data_ptr()
    segment.unload_model('A')
    segment.load_model_weights('B', {'weight': torch.full((32,), 7.)})
    assert view.data_ptr() == pointer and torch.equal(view, state['weight'])
    with pytest.raises(RuntimeError): segment.load_model_weights('too_big', {'weight': torch.zeros(256)})
    assert view.data_ptr() == pointer and torch.equal(view, state['weight'])


def test_ring_derivation_respects_same_cap(monkeypatch):
    import importlib
    config_module = importlib.import_module('djinn.config')
    from djinn.server.resilient_model_handler import _device_and_text_budget_gb
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(total_memory=44 * GIB))
    monkeypatch.setattr(config_module, 'get_config', lambda: SimpleNamespace(vmu=VmuConfig(text_capacity_cap_gb=.5)))
    assert _device_and_text_budget_gb(0) == (44., .5)
