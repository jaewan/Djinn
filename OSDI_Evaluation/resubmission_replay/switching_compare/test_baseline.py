"""CPU discriminating tests; none allocates CUDA or loads checkpoint weights."""
from types import SimpleNamespace
import weakref

import pytest
import torch
from torch import nn

from OSDI_Evaluation.resubmission_replay.switching_compare import baseline as b


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 3)
        self.head = nn.Linear(3, 8, bias=False)
        self.head.weight = self.embedding.weight
        # A different Parameter object can still share a strided storage view.
        self.strided = nn.Parameter(self.embedding.weight.detach().T)
        self.register_buffer('mask', torch.arange(8), persistent=False)
        self.child = nn.Module()
        self.child.register_buffer('same_mask', self.mask, persistent=False)


def image(model=None):
    return b.HostImage(Tied() if model is None else model, pin=False)


def test_unique_storage_budget_deduplicates_ties_and_views():
    value = image()
    assert value.weight_bytes == 8 * 3 * 4
    assert value.buffer_bytes == 8 * 8
    assert len(value.host) == 2
    assert len(value.bindings) == 5
    assert value.model.embedding.weight is value.model.head.weight
    assert value.model.mask is value.model.child.same_mask


def test_persistent_buffer_is_charged_but_nonpersistent_is_auxiliary():
    model = Tied()
    model.register_buffer('persistent', torch.ones(4))
    value = image(model)
    assert value.weight_bytes == 8 * 3 * 4 + 4 * 4
    assert value.buffer_bytes == 8 * 8


def test_views_values_aliases_and_strides_survive_activation_and_retirement():
    value = image()
    expected = value.model.embedding.weight.detach().clone()
    for _ in range(2):
        copies = value.activate('cpu')
        assert sum(row['bytes'] for row in copies) == value.weight_bytes + value.buffer_bytes
        assert value.model.embedding.weight is value.model.head.weight
        assert value.model.mask is value.model.child.same_mask
        assert torch.equal(value.model.embedding.weight, expected)
        assert torch.equal(value.model.strided, expected.T)
        assert value.model.strided.stride() == expected.T.stride()
        value.inventory()
        assert value.retire() == {'weight_d2h_bytes': 0, 'buffer_d2h_bytes': 0}
        value.inventory()
    value.assert_host_unchanged()


def test_activation_copy_does_not_replace_or_alias_authoritative_host():
    value = image()
    host_storages = [raw.untyped_storage()._cdata for raw in value.host]
    value.activate('cpu')
    assert not set(host_storages) & {raw.untyped_storage()._cdata for raw in value.device_bases}
    with torch.no_grad():
        value.model.embedding.weight.add_(10)
    value.assert_host_unchanged()
    value.retire()
    assert [raw.untyped_storage()._cdata for raw in value.host] == host_storages


def test_retirement_drops_all_owned_copy_references_without_transfer(monkeypatch):
    value = image()
    value.activate('cpu')
    copies = [weakref.ref(raw) for raw in value.device_bases]
    def forbidden(*args, **kwargs):
        raise AssertionError('retirement performed a transfer')
    monkeypatch.setattr(torch.Tensor, 'to', forbidden)
    value.retire()
    assert value.device_bases == []
    assert all(ref() is None for ref in copies)
    assert all(not row['resident'] for row in [value.inventory()])


def test_stale_copy_binding_is_detected_even_if_device_type_matches():
    value = image()
    value.activate('cpu')
    old = value.model.embedding.weight.detach()
    value.retire()
    value.model.embedding.weight.data = old
    with pytest.raises(AssertionError, match='stale/foreign'):
        value.inventory()


def test_lost_tied_object_is_detected_despite_equal_values_and_storage():
    value = image()
    value.model.head.weight = nn.Parameter(value.model.embedding.weight.detach(), requires_grad=False)
    with pytest.raises(AssertionError, match='tied tensor object'):
        value.inventory()


def test_missing_named_buffer_is_detected():
    value = image()
    del value.model.child._buffers['same_mask']
    with pytest.raises(AssertionError, match='inventory changed'):
        value.inventory()


def test_mutated_authoritative_host_is_detected():
    value = image()
    value.host[0][0] ^= 1
    with pytest.raises(AssertionError, match='immutable host image'):
        value.assert_host_unchanged()


def test_illegal_lifecycle_calls_and_unpinned_cuda_refuse_without_gpu():
    value = image()
    with pytest.raises(RuntimeError, match='nonresident'):
        value.retire()
    with pytest.raises(RuntimeError, match='genuine pinned'):
        value.activate('cuda:0')
    value.activate('cpu')
    with pytest.raises(RuntimeError, match='already resident'):
        value.activate('cpu')


class Small(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(count, dtype=torch.float32))


def fixture_cache():
    images = {key: image(Small(size)) for key, size in {'A': 13, 'B': 14, 'C': 5}.items()}
    return b.RetainedLRU(images, 25 * 4, device='cpu')


def test_actual_binding_lru_has_hits_alternative_victims_and_coexistence():
    cache = fixture_cache()
    trace = ('A', 'C', 'A', 'B', 'B', 'C', 'A', 'A', 'C', 'B', 'C', 'C')
    rows = [cache.admit(key) for key in trace]
    assert [i for i, row in enumerate(rows) if row['hit']] == [2, 4, 7, 8, 10, 11]
    assert rows[3]['evicted'] == ['C', 'A']
    assert rows[6]['evicted'] == ['B']
    assert rows[9]['evicted'] == ['A']
    assert rows[1]['resident_lru_order'] == ['A', 'C']
    assert all(row['weight_d2h_bytes'] == 0 for row in rows)
    cache.close()
    assert not cache.resident
    for value in cache.images.values():
        assert not value.resident
        value.inventory()


def test_hit_does_not_copy_or_retire_and_moves_lru_position(monkeypatch):
    cache = fixture_cache()
    cache.admit('A'); cache.admit('C')
    def forbidden(*args, **kwargs):
        raise AssertionError('cache hit moved model')
    for value in cache.images.values():
        monkeypatch.setattr(value, 'activate', forbidden)
        monkeypatch.setattr(value, 'retire', forbidden)
    row = cache.admit('A')
    assert row['resident_lru_order'] == ['C', 'A']
    assert row['transfers'] == row['operations'] == []
    assert row['weight_h2d_bytes'] == 0


def test_same_budget_does_not_force_contiguous_allocation_penalty():
    images = {key: image(Small(size)) for key, size in {'A': 8, 'B': 8, 'C': 8, 'D': 12}.items()}
    cache = b.RetainedLRU(images, 112, device='cpu')
    rows = [cache.admit(key) for key in ['A', 'B', 'C', 'B', 'D']]
    assert rows[-1]['evicted'] == ['A']
    assert rows[-1]['resident_bytes'] == 112


@pytest.mark.parametrize('budget', [0, -1, True, 1])
def test_invalid_or_insufficient_weight_budget_refuses(budget):
    with pytest.raises(ValueError):
        b.RetainedLRU({'A': image()}, budget, device='cpu')


class FixedLogits(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, input_ids, past_key_values, use_cache, return_dict):
        self.calls.append(input_ids.detach().clone())
        length = input_ids.shape[1] + (0 if past_key_values is None else past_key_values[0])
        logits = torch.zeros(1, input_ids.shape[1], 7)
        logits[:, -1, 2] = 9
        return SimpleNamespace(logits=logits, past_key_values=(length,))


def test_actual_count_is_forward_count_and_pending_token_boundary():
    model = FixedLogits()
    result = b.ordinary_greedy(model, torch.tensor([[1, 3, 4]]), 50)
    assert result.ids.tolist() == [[2] * 50]
    assert len(model.calls) == 50
    assert model.calls[0].shape == (1, 3)
    assert all(value.tolist() == [[2]] for value in model.calls[1:])
    assert result.cache == (52,)
    assert result.logits.shape == (1, 1, 7)
    result.close()
    assert result.ids is result.logits is result.cache is None


def test_session_weakrefs_observe_death_without_extending_tensor_lifetime():
    result = b.GenerationSession(torch.ones(1), torch.ones(2), ((torch.ones(3), torch.ones(4)),))
    refs = b.session_tensor_references(result)
    assert len(refs) == 4
    assert all(ref() is not None for ref in refs)
    result.close()
    assert all(ref() is None for ref in refs)


def test_session_weakrefs_detect_an_external_tensor_reference():
    retained = torch.ones(3)
    result = b.GenerationSession(torch.ones(1), torch.ones(2), ((retained,),))
    refs = b.session_tensor_references(result)
    result.close()
    assert sum(ref() is not None for ref in refs) == 1


def test_unknown_cache_representation_does_not_pass_empty_cleanup_check():
    with pytest.raises(TypeError, match='unqualified'):
        b.session_tensor_references(b.GenerationSession(torch.ones(1), torch.ones(2), object()))


@pytest.mark.parametrize('count', [0, -1, True, None])
def test_nonpositive_or_boolean_output_count_refuses(count):
    with pytest.raises(ValueError):
        b.ordinary_greedy(FixedLogits(), torch.tensor([[1]]), count)


@pytest.mark.parametrize('mutation', ['token', 'short', 'float_token', 'nan', 'logit', 'shape'])
def test_nonzero_or_truncated_outputs_do_not_pass(mutation):
    ids, logits = list(range(50)), torch.arange(7).view(1, 1, 7).float()
    actual_ids, actual_logits = list(ids), logits.clone()
    if mutation == 'token': actual_ids[-1] = 51
    if mutation == 'short': actual_ids.pop()
    if mutation == 'float_token': actual_ids[0] = 0.0
    if mutation == 'nan': actual_logits[0, 0, 1] = float('nan')
    if mutation == 'logit': actual_logits[0, 0, 1] += 1e-5
    if mutation == 'shape': actual_logits = actual_logits.squeeze(0)
    with pytest.raises(AssertionError):
        b.validate_output(actual_ids, actual_logits, ids, logits)


def test_float32_normalization_is_value_conversion_not_epsilon():
    logits = torch.arange(7).view(1, 1, 7).half()
    b.validate_output(list(range(50)), logits, list(range(50)), logits.float())


def test_reference_is_independent_and_forces_eos_off(monkeypatch):
    transformers = pytest.importorskip('transformers')
    torch.manual_seed(12)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        n_layer=1, n_head=2, n_embd=8, n_positions=64, vocab_size=16,
        bos_token_id=1, eos_token_id=2, attn_implementation='eager')).eval()
    # Choose the first argmax as EOS so an ordinary default generate would stop.
    inputs = torch.tensor([[1, 4, 7]])
    first = model(inputs).logits[:, -1, :].argmax(-1).item()
    model.generation_config.eos_token_id = first
    saved_config = model.generation_config
    ordinary = b.ordinary_greedy(model, inputs, 50)
    monkeypatch.setattr(b, 'ordinary_greedy', lambda *a, **kw: pytest.fail('reference reused baseline loop'))
    ids, logits = b.independent_hf_reference(model, inputs, 50)
    assert ids.shape == (1, 50)
    assert ids[0, 0].item() == first
    assert torch.equal(ids, ordinary.ids)
    assert torch.equal(logits, ordinary.logits.float())
    assert model.generation_config is saved_config


def spec():
    return {'models': {'A': {'model_id': 'fixture', 'revision': 'a' * 40, 'input_ids': [1, 2]}},
        'dtype': 'float16', 'trace': ['A'], 'generated_tokens': 50,
        'gpu_weight_budget_bytes': 100, 'host_budget_bytes': 1000}


@pytest.mark.parametrize('key,value', [('dtype', None), ('trace', []), ('generated_tokens', 49),
    ('stop_on_eos', True), ('host_budget_bytes', True), ('gpu_weight_budget_bytes', None)])
def test_unresolved_protocol_or_wrong_work_refuses(key, value):
    value_spec = spec(); value_spec[key] = value
    with pytest.raises(ValueError): b.validate_spec(value_spec)


@pytest.mark.parametrize('key,value', [('revision', 'main'), ('input_ids', []),
    ('input_ids', [False]), ('model_id', '')])
def test_identity_or_input_defaults_refuse(key, value):
    value_spec = spec(); value_spec['models']['A'][key] = value
    with pytest.raises(ValueError): b.validate_spec(value_spec)


def test_cli_refuses_without_gpu_authority_before_initializing_cuda(tmp_path, monkeypatch):
    path = tmp_path / 'spec.json'
    import json
    path.write_text(json.dumps(spec()))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: pytest.fail('CUDA preflight before authority'))
    with pytest.raises(SystemExit):
        b.main(['run', '--spec', str(path), '--out', str(tmp_path / 'not-created')])
    assert not (tmp_path / 'not-created').exists()


def test_complete_request_acquisition_has_truthful_intervals_and_cleanup(tmp_path, monkeypatch):
    """Exercise real baseline request orchestration with CPU-only tensor copies.

    CUDA allocation/synchronization instrumentation is stubbed here; this is a
    control-flow/count/ownership test, not a GPU or performance qualification.
    """
    from OSDI_Evaluation.resubmission_replay.switching_policy.policy import validate_completed_request
    class CPUModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))
            self.generation_config = SimpleNamespace(eos_token_id=2)
            self.config = SimpleNamespace(eos_token_id=2)
        def forward(self, input_ids, past_key_values, use_cache, return_dict):
            previous = 0 if past_key_values is None else past_key_values[0][0].shape[0]
            length = previous + input_ids.shape[1]
            logits = torch.zeros(1, input_ids.shape[1], 5)
            logits[:, -1, 2] = 1
            return SimpleNamespace(logits=logits,
                past_key_values=((torch.ones(length, 2), torch.ones(length, 2)),))
    original_image, original_cache, original_tensor = b.HostImage, b.RetainedLRU, torch.tensor
    monkeypatch.setattr(b, '_load', lambda *args: CPUModel())
    monkeypatch.setattr(b, 'HostImage', lambda model, pin: original_image(model, pin=False))
    monkeypatch.setattr(b, 'RetainedLRU', lambda images, budget: original_cache(images, budget, device='cpu'))
    def tensor(*args, **kwargs):
        kwargs.pop('device', None)
        return original_tensor(*args, **kwargs)
    monkeypatch.setattr(torch, 'tensor', tensor)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *args: None)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda: None)
    monkeypatch.setattr(b, '_cuda_memory', lambda: {'cuda_allocated_bytes': None})
    value_spec = spec()
    value_spec['host_budget_bytes'] = 10 ** 12
    value_spec['trace'] = ['A', 'A']
    result = b.run_baseline(value_spec, tmp_path)
    assert result['completed'] is True
    assert len(result['requests']) == 2
    assert [row['hit'] for row in result['requests']] == [False, True]
    for row in result['requests']:
        oracle = {'model': 'A', 'revision': 'a' * 40, 'input_ids': [1, 2],
            'generated_ids': [2] * 50}
        intervals = validate_completed_request(row, oracle)
        assert 0 < intervals['response_ns'] < intervals['service_cycle_ns']
        assert row['eos_position'] == 0
        assert row['stop_reason'] == 'max_new_tokens'
        assert row['session_cleanup']['observed_tensor_objects_before_close'] == 4
        assert row['session_cleanup']['tensor_objects_still_alive_after_close'] == 0
    assert result['final']['resident_models'] == []
    assert result['final']['inventories']['A']['device_copy_storage'] == []
