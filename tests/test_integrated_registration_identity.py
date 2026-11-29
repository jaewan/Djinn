"""Production registration-handler identity and ownership boundary regressions."""
import asyncio
import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from djinn.backend.runtime.unified_vmu import TextSegment
from djinn.core.weight_serializer import serialize_weights_binary
from djinn.server.model_cache_v23 import ModelCacheV23
from djinn.server.server import DjinnServer


class LocalVMU:
    def __init__(self):
        self.device = torch.device('cpu')
        self.text_segment = TextSegment(1 << 20, self.device)
    def load_model_to_text(self, key, state):
        return self.text_segment.load_model_weights(key, state)
    def unload_model_from_text(self, key):
        return self.text_segment.unload_model(key)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = torch.nn.BatchNorm1d(2)
        self.eval()
    def forward(self, value):
        return self.bn(value)


@pytest.fixture
def registration_server(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.delenv('DJINN_ENABLE_RING_TURNOVER', raising=False)
    cache = ModelCacheV23(LocalVMU())
    monkeypatch.setattr('djinn.server.model_cache_v23.get_model_cache_v23', lambda: cache)
    server = object.__new__(DjinnServer)
    server._registration_locks = {}
    server._registration_executor = ThreadPoolExecutor(max_workers=2)
    server.config = SimpleNamespace(registration_dtype='float32', registration_attention_implementation='eager')
    server._model_handler = None
    server.executor = SimpleNamespace()
    from djinn.server.architecture_registry import HybridArchitectureRegistry
    registry = HybridArchitectureRegistry()
    monkeypatch.setattr('djinn.server.server.get_architecture_registry', lambda: registry)
    server._fixture_registry = registry
    yield server, cache
    server._registration_executor.shutdown(wait=True)
    cache.clear()


def binary_request(model, *, fingerprint='binary'):
    state = model.state_dict()
    model_class = f'{type(model).__module__}.{type(model).__name__}'
    return {
        'fingerprint': fingerprint, 'model_id': 'local-tiny', 'model_class': model_class,
        'descriptor': {'framework': 'pytorch', 'model_class': model_class},
        'weight_ids': list(state), 'weights_binary': serialize_weights_binary(state),
        'architecture_data': json.dumps({'type': 'fixture', 'class_name': 'Tiny'}).encode(),
    }


def install_tiny_reconstructor(server, *, corrupt=False):
    """Install a trusted tiny builder; production private loading stays real."""
    calls = []
    def reconstruct(descriptor):
        calls.append('binary')
        model = Tiny()
        if corrupt:
            def corrupt_after_load(module, keys):
                module.bn.running_mean.add_(1)
            model.register_load_state_dict_post_hook(corrupt_after_load)
        return model
    server._fixture_registry.registered_builders['pytorch.*'] = reconstruct
    return calls


def test_service_publication_cannot_adopt_a_competing_unbound_model(registration_server, monkeypatch):
    """A real direct caller wins between service preparation and admission."""
    server, cache = registration_server
    incumbent = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.ReLU()).eval()
    offered = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.Identity()).eval()
    with torch.no_grad():
        incumbent[0].weight.copy_(torch.eye(2))
        offered[0].weight.copy_(torch.eye(2))
    identity = {'architecture': 'Linear then Identity', 'revision': 'a' * 40}
    register = cache.register_model
    entered, finished = threading.Event(), threading.Event()
    other_results = []

    def wait_for_direct_caller(*args, **kwargs):
        entered.set()
        assert finished.wait(5)
        return register(*args, **kwargs)

    def direct_caller():
        try:
            assert entered.wait(5)
            other_results.append(register('race', incumbent))
        finally:
            finished.set()

    monkeypatch.setattr(cache, 'register_model', wait_for_direct_caller)
    thread = threading.Thread(target=direct_caller)
    thread.start()
    try:
        accepted = server._publish_verified_registration(cache, 'race', offered, None, identity)
    finally:
        thread.join(5)
    assert not thread.is_alive() and other_results == [True]
    assert accepted is False
    assert cache.get_model('race') is incumbent
    assert cache.validate_cached_registration('race', registration_identity=identity) is False
    assert 'race' not in cache._registration_identities
    assert incumbent(torch.tensor([[-1., 2.]])).tolist() == [[0., 2.]]
    assert offered(torch.tensor([[-1., 2.]])).tolist() == [[-1., 2.]]


def test_service_identity_publishes_atomically_and_reuses_only_bound_identity(registration_server):
    server, cache = registration_server
    first, second = Tiny(), Tiny()
    identity = {'architecture': 'Tiny', 'revision': 'a' * 40}
    assert server._publish_verified_registration(cache, 'atomic', first, None, identity)
    assert cache.validate_cached_registration('atomic', registration_identity=identity) is True
    assert server._publish_verified_registration(cache, 'atomic', second, None, identity)
    assert cache.get_model('atomic') is first
    assert not server._publish_verified_registration(
        cache, 'atomic', Tiny(), None, {**identity, 'architecture': 'Different'})
    # Direct concrete-state retries retain their content-only API contract.
    assert cache.register_model('atomic', Tiny())


@pytest.mark.parametrize('identity', [None, {}, {'bad': float('nan')}, {'bad': object()}])
def test_invalid_service_identity_refuses_before_placement(registration_server, monkeypatch, identity):
    server, cache = registration_server
    def forbidden(*args, **kwargs):
        pytest.fail('invalid identity reached placement')
    monkeypatch.setattr(cache.vmu, 'load_model_to_text', forbidden)
    with pytest.raises((ValueError, TypeError)):
        server._publish_verified_registration(cache, 'invalid', Tiny(), None, identity)
    assert not cache.models and not cache._digests and not cache._registration_identities


@pytest.mark.asyncio
async def test_production_binary_same_content_reuses_validated_identity(registration_server):
    server, cache = registration_server
    calls = install_tiny_reconstructor(server)
    request = binary_request(Tiny())
    assert (await server._handle_register_model_binary(request))['status'] == 'success'
    original = cache.get_model('binary')
    response = await server._handle_register_model_binary(copy.deepcopy(request))
    assert response['status'] == 'success' and response['message'] == 'already_registered'
    assert cache.get_model('binary') is original and calls == ['binary']


@pytest.mark.parametrize('member', ['bn.weight', 'bn.running_mean'])
@pytest.mark.asyncio
async def test_production_binary_conflicting_parameter_or_buffer_refused(registration_server, member):
    server, cache = registration_server
    calls = install_tiny_reconstructor(server)
    model = Tiny()
    assert (await server._handle_register_model_binary(binary_request(model)))['status'] == 'success'
    expected = cache.get_model('binary')(torch.ones(1, 2)).detach().clone()
    with torch.no_grad():
        model.state_dict()[member].add_(5)
    response = await server._handle_register_model_binary(binary_request(model))
    assert response['code'] == 'MODEL_IDENTITY_CONFLICT'
    assert calls == ['binary']
    torch.testing.assert_close(cache.get_model('binary')(torch.ones(1, 2)), expected)


@pytest.mark.asyncio
async def test_binary_same_weights_changed_architecture_is_refused(registration_server):
    server, _cache = registration_server
    install_tiny_reconstructor(server)
    request = binary_request(Tiny())
    assert (await server._handle_register_model_binary(request))['status'] == 'success'
    request['architecture_data'] = b'{"type":"different"}'
    assert (await server._handle_register_model_binary(request))['code'] == 'MODEL_IDENTITY_CONFLICT'


@pytest.mark.asyncio
async def test_binary_reconstruction_cannot_publish_changed_offered_state(registration_server):
    server, cache = registration_server
    install_tiny_reconstructor(server, corrupt=True)
    response = await server._handle_register_model_binary(binary_request(Tiny()))
    assert response['status'] == 'error' and cache.get_model('binary') is None
    assert 'differs from offered' in response['message']
    assert server._model_handler is None and not server._fixture_registry.architecture_cache


@pytest.mark.asyncio
async def test_concrete_hf_binary_never_reloads_pretrained_weights(registration_server, monkeypatch):
    server, cache = registration_server
    def forbidden(*args):
        pytest.fail('offered concrete weights were replaced with pretrained values')
    monkeypatch.setattr(server, '_load_huggingface_model_sync', forbidden)
    request = binary_request(Tiny())
    request['model_class'] = request['descriptor']['model_class'] = 'transformers.AutoModelForCausalLM'
    request['descriptor']['framework'] = 'transformers'
    response = await server._handle_register_model_binary(request)
    assert response['code'] == 'UNSUPPORTED_CONCRETE_HF_REGISTRATION'
    assert cache.get_model('binary') is None


def ghost_request(*, model_id='fixture/no-download', revision='a' * 40, config=None):
    config = config or {'model_type': 'llama'}
    model_class = 'transformers.AutoModelForCausalLM'
    return {
        'fingerprint': 'ghost', 'model_id': model_id, 'model_class': model_class,
        'config': config, 'revision': revision, 'ghost': True, 'weight_ids': [],
        'descriptor': {'framework': 'transformers', 'model_class': model_class,
                       'config': copy.deepcopy(config), 'ghost': True},
    }


def install_pinned_loader(server, monkeypatch, *, commit=None):
    calls = []
    def load(model_id, revision, token):
        calls.append((model_id, revision))
        model = Tiny()
        model.config = SimpleNamespace(_commit_hash=commit or revision)
        return model
    monkeypatch.setattr(server, '_load_registration_model_sync', load)
    return calls


@pytest.mark.asyncio
async def test_pinned_ghost_retry_uses_bound_descriptor_without_reload(registration_server, monkeypatch):
    server, cache = registration_server
    calls = install_pinned_loader(server, monkeypatch)
    request = ghost_request()
    first = await server._handle_register_model(request)
    assert first['status'] == 'success'
    request['_request_id'] = 'new-transport-request'
    response = await server._handle_register_model(request)
    assert response['message'] == 'already_registered'
    assert len(calls) == 1 and cache.get_model('ghost') is not None


@pytest.mark.parametrize('field', ['revision', 'model_id', 'model_class', 'config'])
@pytest.mark.asyncio
async def test_pinned_ghost_descriptor_conflict_precedes_cached_success(registration_server, monkeypatch, field):
    server, _cache = registration_server
    calls = install_pinned_loader(server, monkeypatch)
    request = ghost_request()
    assert (await server._handle_register_model(request))['status'] == 'success'
    changed = copy.deepcopy(request)
    if field == 'revision': changed[field] = 'b' * 40
    if field == 'model_id': changed[field] = 'fixture/different'
    if field == 'model_class':
        changed[field] = changed['descriptor'][field] = 'transformers.AutoModel'
    if field == 'config':
        changed[field] = changed['descriptor'][field] = {'model_type': 'gpt2'}
    assert (await server._handle_register_model(changed))['code'] == 'MODEL_IDENTITY_CONFLICT'
    assert len(calls) == 1


@pytest.mark.parametrize('revision', [None, 'main', 'release-v1', 'a' * 39])
@pytest.mark.asyncio
async def test_mutable_hub_descriptor_refused_even_on_cache_hit(registration_server, monkeypatch, revision):
    server, _cache = registration_server
    calls = install_pinned_loader(server, monkeypatch)
    assert (await server._handle_register_model(ghost_request()))['status'] == 'success'
    response = await server._handle_register_model(ghost_request(revision=revision))
    assert response['code'] == 'UNPINNED_MODEL_REVISION' and len(calls) == 1


@pytest.mark.asyncio
async def test_loaded_hub_revision_must_match_requested_pin(registration_server, monkeypatch):
    server, cache = registration_server
    install_pinned_loader(server, monkeypatch, commit='b' * 40)
    response = await server._handle_register_model(ghost_request())
    assert response['status'] == 'error' and cache.get_model('ghost') is None


@pytest.mark.parametrize('kind', ['binary', 'ghost'])
@pytest.mark.asyncio
async def test_failed_identity_validation_precedes_publication(registration_server, monkeypatch, kind):
    server, cache = registration_server
    if kind == 'binary':
        install_tiny_reconstructor(server)
        request, handler = binary_request(Tiny()), server._handle_register_model_binary
    else:
        install_pinned_loader(server, monkeypatch)
        request, handler = ghost_request(), server._handle_register_model
    def refuse(*args):
        raise ValueError('injected bind failure')
    monkeypatch.setattr(cache, '_registration_identity_digest', refuse)
    assert (await handler(request))['status'] == 'error'
    assert cache.get_model(kind) is None and not cache._text_keys
    assert server._model_handler is None


@pytest.mark.asyncio
async def test_real_local_fixture_first_load_and_mutation_revalidation(registration_server, tmp_path, monkeypatch):
    from transformers import GPT2Config, GPT2LMHeadModel
    server, cache = registration_server
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    config = GPT2Config(vocab_size=16, n_positions=8, n_embd=8, n_layer=1, n_head=2)
    original = GPT2LMHeadModel(config).eval()
    original.save_pretrained(tmp_path)
    request = ghost_request(model_id=str(tmp_path), revision=None, config=config.to_dict())
    assert (await server._handle_register_model(request))['status'] == 'success'
    tokens = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        expected = original(tokens).logits
        torch.testing.assert_close(cache.get_model('ghost')(tokens).logits, expected)
    assert (await server._handle_register_model(request))['status'] == 'success'
    with torch.no_grad():
        original.transformer.wte.weight.add_(1)
    original.save_pretrained(tmp_path)
    assert (await server._handle_register_model(request))['code'] == 'MODEL_IDENTITY_CONFLICT'
    with torch.no_grad():
        torch.testing.assert_close(cache.get_model('ghost')(tokens).logits, expected)


@pytest.mark.parametrize('turnover', [False, True])
@pytest.mark.asyncio
async def test_cancelled_registration_joins_loader_before_unlock(registration_server, monkeypatch, turnover):
    from djinn.server import gpu_serialization
    server, cache = registration_server
    if turnover:
        monkeypatch.setenv('DJINN_ENABLE_RING_TURNOVER', '1')
        monkeypatch.setenv('DJINN_RING_TURNOVER_ALLOWED_MODELS', 'fixture/no-download')
        monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
        monkeypatch.setattr(gpu_serialization, '_lock', asyncio.Lock())
        monkeypatch.setattr(gpu_serialization, '_owner_task', None)
    started, finish = threading.Event(), threading.Event()
    def load(model_id, revision, token):
        started.set()
        assert finish.wait(2)
        model = Tiny()
        model.config = SimpleNamespace(_commit_hash=revision)
        return model
    monkeypatch.setattr(server, '_load_registration_model_sync', load)
    task = asyncio.create_task(server._handle_register_model(ghost_request()))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel()
        await asyncio.sleep(.02)
        assert not task.done() and server._registration_locks['ghost'].locked()
        task.cancel()  # Repeated cancellation also cannot abandon ownership.
        await asyncio.sleep(.02)
        if turnover:
            assert gpu_serialization.get_gpu_execution_lock().locked()
        assert cache.get_model('ghost') is None
    finally:
        finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not server._registration_locks['ghost'].locked() and cache.get_model('ghost') is None
    if turnover:
        assert not gpu_serialization.get_gpu_execution_lock().locked()
