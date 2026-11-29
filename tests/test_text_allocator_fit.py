"""Exact Text fit is independent of driver headroom and workspace policy."""
import torch
import pytest

from djinn.backend.runtime.unified_vmu import TextSegment
from djinn.server.model_cache_v23 import ModelCacheV23


def segment(size):
    return TextSegment(size, torch.device('cpu'))


def test_mixed_dtype_base_alignment_and_exact_boundary():
    text = segment(16)
    text.current_offset = 1
    weights = {'byte': torch.ones(1, dtype=torch.uint8), 'wide': torch.ones(1, dtype=torch.float64)}
    assert text.model_fit('m', weights)['required_bytes'] == 23
    assert not text.model_fit('m', weights)['fits']
    text = segment(24); text.current_offset = 1
    assert text.model_fit('m', weights)['fits']
    assert text.load_model_weights('m', weights)
    assert text.current_offset == 24


def test_exact_alias_dedup_but_distinct_views_count_separately():
    base = torch.arange(8.)
    weights = {'a': base[:4], 'alias': base[:4], 'other': base[4:]}
    text = segment(32)
    fit = text.model_fit('m', weights)
    assert fit['required_bytes'] == 32 and fit['fits']
    text.load_model_weights('m', weights)
    assert text.current_offset == 32
    assert text.model_fit('m', weights)['reused']
    assert text.model_fit('m', weights)['required_bytes'] == 0
    assert not text.model_fit('different', weights)['fits']


def test_tail_reservation_and_unload_do_not_create_reusable_holes():
    text = segment(1024)
    weights = {'a': torch.ones(64)}
    text.load_model_weights('a', weights)
    text.reserve_tail(512)
    assert text.model_fit('b', weights)['fits']
    text.load_model_weights('b', weights)
    text.unload_model('a')
    assert text.current_offset == 512
    assert not text.model_fit('c', weights)['fits']


def test_racing_placement_rechecks_before_copy():
    text = segment(16)
    weights = {'a': torch.ones(4)}
    assert text.model_fit('a', weights)['fits']
    text.load_model_weights('b', weights)
    with pytest.raises(RuntimeError, match='out of memory'):
        text.load_model_weights('a', weights)
    assert set(text.loaded_models) == {'b'}


def test_poisoned_segment_never_reports_fit():
    text = segment(16)
    text._registration_fence_error = RuntimeError('fence')
    with pytest.raises(RuntimeError, match='uncompleted'):
        text.model_fit('x', {'x': torch.ones(1)})


class VMU:
    device = torch.device('cpu')
    def __init__(self, capacity):
        self.text_segment = segment(capacity)
    def load_model_to_text(self, key, state):
        return self.text_segment.load_model_weights(key, state)


def test_allocator_policy_content_reuse_at_full_capacity(monkeypatch):
    monkeypatch.setenv('DJINN_TEXT_FIT_POLICY', 'allocator')
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda *a: pytest.fail('driver query'))
    cache = ModelCacheV23(VMU(64))
    first, second = torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    second.load_state_dict(first.state_dict())
    assert cache.register_model('first', first)
    assert cache.vmu.text_segment.current_offset == 64
    assert cache.register_model('second', second)
    assert cache.vmu.text_segment.current_offset == 64
    assert first.weight.data_ptr() == second.weight.data_ptr()


def test_invalid_policy_refuses_without_mutation(monkeypatch):
    monkeypatch.setenv('DJINN_TEXT_FIT_POLICY', 'typo')
    cache = ModelCacheV23(VMU(64))
    assert not cache.register_model('first', torch.nn.Linear(4, 4, bias=False))
    assert cache.vmu.text_segment.current_offset == 0


def test_one_byte_beyond_tail_refuses_without_allocator_changes():
    text = segment(15)
    weights = {'a': torch.ones(4)}
    assert not text.model_fit('m', weights)['fits']
    with pytest.raises(RuntimeError, match='out of memory'):
        text.load_model_weights('m', weights)
    assert text.current_offset == 0 and not text.loaded_models


def test_legacy_default_retains_explicit_threshold(monkeypatch):
    monkeypatch.delenv('DJINN_TEXT_FIT_POLICY', raising=False)
    monkeypatch.setenv('GENIE_VMU_RING_THRESHOLD', '0')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr('djinn.server.resilient_model_handler._device_and_text_budget_gb', lambda gpu: (0, 0))
    cache = ModelCacheV23(VMU(64))
    monkeypatch.setattr(cache.vmu.text_segment, 'model_fit', lambda *a: pytest.fail('legacy consulted allocator policy'))
    # Threshold zero intentionally selects ring; no supplied ring capacity means
    # refusal. A silently enabled allocator policy would incorrectly register.
    assert not cache.register_model('first', torch.nn.Linear(4, 4, bias=False))
    assert cache.vmu.text_segment.current_offset == 0


def test_allocator_failure_does_not_fall_back_to_legacy(monkeypatch):
    monkeypatch.setenv('DJINN_TEXT_FIT_POLICY', 'allocator')
    cache = ModelCacheV23(VMU(64))
    def fail(*args):
        raise RuntimeError('unavailable authoritative fit')
    monkeypatch.setattr(cache.vmu.text_segment, 'model_fit', fail)
    assert not cache.register_model('first', torch.nn.Linear(4, 4, bias=False))
    assert cache.vmu.text_segment.current_offset == 0


def test_allocator_nonfit_ring_budget_uses_own_segment(monkeypatch):
    monkeypatch.setenv('DJINN_TEXT_FIT_POLICY', 'allocator')
    monkeypatch.setattr('djinn.server.resilient_model_handler._device_and_text_budget_gb',
                        lambda *a: pytest.fail('allocator ring branch queried global VMU'))
    cache = ModelCacheV23(VMU(0))
    assert not cache.register_model('first', torch.nn.Linear(4, 4, bias=False))
    assert not cache.models


def test_tail_reservation_after_fit_is_revalidated():
    text = segment(1024)
    weights = {'a': torch.ones(200)}
    assert text.model_fit('a', weights)['fits']
    text.reserve_tail(512)
    with pytest.raises(RuntimeError, match='out of memory'):
        text.load_model_weights('a', weights)
    assert text.current_offset == 0


def test_allocator_ring_refuses_different_global_slab(monkeypatch):
    from djinn.backend.runtime import unified_vmu
    monkeypatch.setenv('DJINN_TEXT_FIT_POLICY', 'allocator')
    monkeypatch.setattr(unified_vmu, '_global_vmus', {0: VMU(1024)})
    cache = ModelCacheV23(VMU(32))
    monkeypatch.setattr('djinn.server.ring_buffer_model_cache.attach_ring_streaming',
                        lambda *a, **k: pytest.fail('ring attached to foreign slab'))
    assert not cache.register_model('first', torch.nn.Linear(4, 4, bias=False))
    assert cache.vmu.text_segment.current_offset == 0


class _Tied(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(16, 8)
        self.head = torch.nn.Linear(8, 16, bias=False)
        self.head.weight = self.embed.weight


def test_unique_tensor_bytes_counts_tied_aliases_once_like_the_layout():
    from djinn.backend.runtime.unified_vmu import unique_tensor_bytes
    state = _Tied().state_dict()
    assert set(state) == {'embed.weight', 'head.weight'}
    _layout, _canonical, cursor, _align = TextSegment._plan_weight_layout(state)
    assert unique_tensor_bytes(state) == cursor == 16 * 8 * 4
    base = torch.arange(8.)
    assert unique_tensor_bytes({'a': base[:4], 'b': base[4:], 'n': 3}) == 32


def test_legacy_policy_sizes_tied_models_once(monkeypatch):
    """Legacy streamed a tied model whose deduplicated image fit under the threshold."""
    monkeypatch.delenv('DJINN_TEXT_FIT_POLICY', raising=False)
    monkeypatch.setenv('GENIE_VMU_RING_THRESHOLD', '0.8')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    image = 16 * 8 * 4                      # one copy of the tied matrix
    available = int(image / 0.8 * 1.5)      # fits once, not twice (2x > 0.8 x available)
    assert 2 * image > 0.8 * available >= image
    monkeypatch.setattr('djinn.server.resilient_model_handler.live_text_available_bytes',
                        lambda index: available)
    vmu = VMU(available)
    vmu.device = torch.device('cuda', 0)    # decision branch only; the Text double stays on CPU
    cache = ModelCacheV23(vmu)
    assert cache.register_model('tied', _Tied())
    assert vmu.text_segment.current_offset == image
