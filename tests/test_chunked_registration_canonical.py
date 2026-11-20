"""Chunk uploads are producers for the same verified model catalog as binary RPCs."""
import asyncio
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
        self.weight = torch.nn.Parameter(torch.eye(2))
        self.register_buffer('offset', torch.tensor([1., 2.]))

    def forward(self, value):
        return value @ self.weight + self.offset


@pytest.fixture
def registration(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.delenv('DJINN_ENABLE_RING_TURNOVER', raising=False)
    cache = ModelCacheV23(LocalVMU())
    monkeypatch.setattr('djinn.server.model_cache_v23.get_model_cache_v23', lambda: cache)
    server = object.__new__(DjinnServer)
    server._registration_locks = {}
    server._registration_executor = ThreadPoolExecutor(max_workers=2)
    server.config = SimpleNamespace(registration_dtype='float32')
    server._model_handler = None
    server.executor = SimpleNamespace()
    from djinn.server.architecture_registry import HybridArchitectureRegistry
    registry = HybridArchitectureRegistry()
    registry.registered_builders['pytorch.*'] = lambda descriptor: Tiny()
    monkeypatch.setattr('djinn.server.server.get_architecture_registry', lambda: registry)
    server._fixture_registry = registry
    yield server, cache
    server._registration_executor.shutdown(wait=True)
    cache.clear()


def header(*, fingerprint='chunked', total_chunks=2):
    model_class = f'{Tiny.__module__}.Tiny'
    return dict(fingerprint=fingerprint, total_chunks=total_chunks,
                model_id='local-tiny', model_class=model_class,
                descriptor=dict(framework='pytorch', model_class=model_class),
                weight_ids=['weight', 'offset'],
                architecture_data=json.dumps(dict(type='fixture', class_name='Tiny')).encode())


async def upload(server, model=None, request=None):
    model = model or Tiny()
    request = request or header()
    assert (await server._handle_register_model_chunked(request))['status'] == 'success'
    for index, (name, value) in enumerate(model.state_dict().items()):
        response = await server._handle_register_model_chunk(dict(
            fingerprint=request['fingerprint'], total_chunks=request['total_chunks'],
            chunk_id=index, chunk_data_binary=serialize_weights_binary({name: value})))
        assert response['status'] == 'success'
    await asyncio.gather(*server._chunked_registrations[request['fingerprint']]['deserialization_tasks'].values())
    return request


@pytest.mark.asyncio
async def test_chunked_model_reaches_canonical_lookup_execution_and_retirement(registration):
    server, cache = registration
    # A legacy handler may already exist on the same worker. Successful chunk
    # registration must still publish where normal execution looks up models.
    from djinn.server.memory_aware_model_cache import MemoryAwareModelCache
    from djinn.server.resilient_model_handler import ResilientModelHandler
    from djinn.server.model_security import ModelSecurityValidator
    legacy = MemoryAwareModelCache(device='cpu', max_memory_gb=.01)
    legacy.architecture_registry = server._fixture_registry
    handler = object.__new__(ResilientModelHandler)
    handler.model_cache, handler.security_validator = legacy, ModelSecurityValidator()
    server._model_handler = handler
    request = await upload(server)
    response = await server._handle_register_model_finalize({'fingerprint': 'chunked'})
    assert response['status'] == 'success', response
    model = cache.get_model('chunked')
    assert model is not None
    assert not legacy.models
    identity = server._registration_identity(request, kind='concrete')
    assert cache.validate_cached_registration('chunked', registration_identity=identity)
    with cache.placement_lease('chunked', expected_model=model), torch.no_grad():
        torch.testing.assert_close(model(torch.ones(1, 2)), torch.tensor([[2., 3.]]))
    assert 'chunked' not in server._chunked_registrations
    assert cache.unregister_model('chunked')
    assert cache.get_model('chunked') is None and not cache._text_keys


@pytest.mark.asyncio
async def test_failed_reconstruction_preserves_uploaded_chunks(registration, monkeypatch):
    server, cache = registration
    await upload(server)
    state = server._chunked_registrations['chunked']
    def refuse(*args, **kwargs):
        raise ValueError('injected reconstruction refusal')
    monkeypatch.setattr(server, '_reconstruct_registration_model_sync', refuse)
    response = await server._handle_register_model_finalize({'fingerprint': 'chunked'})
    assert response['status'] == 'error'
    assert server._chunked_registrations['chunked'] is state
    assert cache.get_model('chunked') is None


@pytest.mark.parametrize('failure', ['returned_refusal', 'exception'])
@pytest.mark.asyncio
async def test_publication_failure_keeps_exact_upload_for_explicit_retry(registration, monkeypatch, failure):
    server, cache = registration
    await upload(server)
    state = server._chunked_registrations['chunked']
    register = cache.register_model
    def refuse(*args, **kwargs):
        if failure == 'exception':
            raise RuntimeError('injected placement failure before publication')
        return False
    monkeypatch.setattr(cache, 'register_model', refuse)
    response = await server._handle_register_model_finalize({'fingerprint': 'chunked'})
    assert response['status'] == 'error'
    assert server._chunked_registrations['chunked'] is state
    assert cache.get_model('chunked') is None
    monkeypatch.setattr(cache, 'register_model', register)
    assert (await server._handle_register_model_finalize({'fingerprint': 'chunked'}))['status'] == 'success'
    assert cache.get_model('chunked') is not None
    assert 'chunked' not in server._chunked_registrations


@pytest.mark.asyncio
async def test_binary_and_chunked_producers_share_content_and_descriptor_identity(registration):
    server, cache = registration
    request = await upload(server)
    first = await server._handle_register_model_finalize({'fingerprint': 'chunked'})
    assert first['status'] == 'success'
    original = cache.get_model('chunked')
    binary = {key: value for key, value in request.items() if key != 'total_chunks'}
    binary['weights_binary'] = serialize_weights_binary(Tiny().state_dict())
    response = await server._handle_register_model_binary(binary)
    assert response['message'] == 'already_registered'
    assert response['placement_identity'] == first['placement_identity']
    assert cache.get_model('chunked') is original
    changed = Tiny()
    changed.offset.add_(10)
    await upload(server, changed, request)
    response = await server._handle_register_model_finalize({'fingerprint': 'chunked'})
    assert response['code'] == 'MODEL_IDENTITY_CONFLICT'
    assert 'chunked' in server._chunked_registrations
    assert cache.get_model('chunked') is original
    torch.testing.assert_close(original.offset, torch.tensor([1., 2.]))


@pytest.mark.asyncio
async def test_chunked_concrete_hf_refuses_without_replacing_offered_weights(registration, monkeypatch):
    server, cache = registration
    request = header()
    request['model_class'] = request['descriptor']['model_class'] = 'transformers.AutoModelForCausalLM'
    request['descriptor']['framework'] = 'transformers'
    def forbidden(*args, **kwargs):
        pytest.fail('chunked concrete state must not trigger a pretrained download')
    monkeypatch.setattr('transformers.AutoConfig.from_pretrained', forbidden)
    await upload(server, request=request)
    response = await server._handle_register_model_finalize({'fingerprint': 'chunked'})
    assert response['code'] == 'UNSUPPORTED_CONCRETE_HF_REGISTRATION'
    assert cache.get_model('chunked') is None and 'chunked' in server._chunked_registrations


@pytest.mark.asyncio
async def test_finalization_never_reserializes_the_assembled_state(registration, monkeypatch):
    server, cache = registration
    await upload(server)
    def forbidden(*args, **kwargs):
        pytest.fail('finalize created a second combined binary payload')
    monkeypatch.setattr('djinn.core.weight_serializer.serialize_weights_binary', forbidden)
    assert (await server._handle_register_model_finalize({'fingerprint': 'chunked'}))['status'] == 'success'
    assert cache.get_model('chunked') is not None


@pytest.mark.parametrize('malformation', ['missing_chunk', 'duplicate_name', 'missing_buffer'])
@pytest.mark.asyncio
async def test_ambiguous_or_partial_state_never_publishes(registration, malformation):
    server, cache = registration
    request = header(total_chunks=1 if malformation == 'missing_buffer' else 2)
    assert (await server._handle_register_model_chunked(request))['status'] == 'success'
    chunks = [{'weight': torch.eye(2)}]
    if malformation == 'duplicate_name':
        chunks.append({'weight': torch.zeros(2, 2), 'offset': torch.tensor([1., 2.])})
    for index, chunk in enumerate(chunks):
        assert (await server._handle_register_model_chunk(dict(
            fingerprint='chunked', total_chunks=request['total_chunks'], chunk_id=index,
            chunk_data_binary=serialize_weights_binary(chunk))))['status'] == 'success'
    response = await server._handle_register_model_finalize({'fingerprint': 'chunked'})
    assert response['status'] == 'error'
    assert cache.get_model('chunked') is None and 'chunked' in server._chunked_registrations


@pytest.mark.asyncio
async def test_header_and_finalize_cannot_rebind_staged_metadata(registration):
    server, cache = registration
    request = await upload(server)
    request['descriptor']['model_class'] = 'changed.after.header'
    response = await server._handle_register_model_finalize(
        {'fingerprint': 'chunked', 'model_class': 'changed.at.finalize'})
    assert response['status'] == 'error' and cache.get_model('chunked') is None
    response = await server._handle_register_model_finalize({'fingerprint': 'chunked'})
    assert response['status'] == 'success'
    assert cache.get_model('chunked') is not None


@pytest.mark.asyncio
async def test_architecture_chunk_preserves_binary_registration_identity(registration):
    server, cache = registration
    request = header()
    architecture = request.pop('architecture_data')
    await upload(server, request=request)
    response = await server._handle_register_model_chunk(dict(
        fingerprint='chunked', total_chunks=2, chunk_id=-1, architecture_data=architecture))
    assert response['status'] == 'success'
    response = await server._handle_register_model_finalize({'fingerprint': 'chunked'})
    assert response['status'] == 'success'
    identity = server._registration_identity(dict(request, architecture_data=architecture), kind='concrete')
    assert cache.validate_cached_registration('chunked', registration_identity=identity)


@pytest.mark.asyncio
async def test_finalize_joins_pending_chunks_before_complete_state_check(registration, monkeypatch):
    server, cache = registration
    from djinn.core import weight_deserializer
    deserialize = weight_deserializer.deserialize_weights_binary
    started, finish = threading.Event(), threading.Event()
    def delayed(payload):
        started.set()
        assert finish.wait(3)
        return deserialize(payload)
    monkeypatch.setattr(weight_deserializer, 'deserialize_weights_binary', delayed)
    request = header(total_chunks=1)
    assert (await server._handle_register_model_chunked(request))['status'] == 'success'
    assert (await server._handle_register_model_chunk(dict(
        fingerprint='chunked', total_chunks=1, chunk_id=0,
        chunk_data_binary=serialize_weights_binary(Tiny().state_dict()))))['status'] == 'success'
    finalize = asyncio.create_task(server._handle_register_model_finalize({'fingerprint': 'chunked'}))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        await asyncio.sleep(.01)
        assert not finalize.done() and cache.get_model('chunked') is None
    finally:
        finish.set()
    assert (await finalize)['status'] == 'success'
    assert cache.get_model('chunked') is not None


@pytest.mark.asyncio
async def test_cancelled_finalization_joins_private_reconstruction_before_retry(registration, monkeypatch):
    server, cache = registration
    await upload(server)
    reconstruct = server._reconstruct_registration_model_sync
    started, finish = threading.Event(), threading.Event()
    def delayed(*args):
        started.set()
        assert finish.wait(3)
        return reconstruct(*args)
    monkeypatch.setattr(server, '_reconstruct_registration_model_sync', delayed)
    finalize = asyncio.create_task(server._handle_register_model_finalize({'fingerprint': 'chunked'}))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        finalize.cancel()
        await asyncio.sleep(.01)
        finalize.cancel()
        await asyncio.sleep(.01)
        assert not finalize.done()
        assert server._registration_locks['chunked'].locked()
        assert server._chunked_registrations['chunked']['finalizing']
        assert cache.get_model('chunked') is None
    finally:
        finish.set()
    with pytest.raises(asyncio.CancelledError):
        await finalize
    assert not server._registration_locks['chunked'].locked()
    assert not server._chunked_registrations['chunked']['finalizing']
    assert cache.get_model('chunked') is None
    monkeypatch.setattr(server, '_reconstruct_registration_model_sync', reconstruct)
    assert (await server._handle_register_model_finalize({'fingerprint': 'chunked'}))['status'] == 'success'


@pytest.mark.asyncio
async def test_failed_load_hook_cannot_change_the_identity_of_retained_upload(registration):
    server, cache = registration
    await upload(server)
    def corrupting_builder(descriptor):
        model = Tiny()
        def corrupt(module, keys):
            module.offset.add_(9)
        model.register_load_state_dict_post_hook(corrupt)
        return model
    server._fixture_registry.registered_builders['pytorch.*'] = corrupting_builder
    first = await server._handle_register_model_finalize({'fingerprint': 'chunked'})
    assert first['status'] == 'error' and 'differs from offered' in first['message']
    server._fixture_registry.registered_builders['pytorch.*'] = lambda descriptor: Tiny()
    second = await server._handle_register_model_finalize({'fingerprint': 'chunked'})
    assert second['status'] == 'error' and 'staged chunk state changed' in second['message']
    assert cache.get_model('chunked') is None and 'chunked' in server._chunked_registrations


@pytest.mark.asyncio
async def test_stock_linear_binary_registration_uses_no_custom_builder(registration):
    server, cache = registration
    model = torch.nn.Linear(2, 2, bias=False).eval()
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    config = dict(in_features=2, out_features=2, bias=False)
    request = dict(type='REGISTER_MODEL', fingerprint='stock-linear',
        model_id='smoke/linear', model_class='torch.nn.Linear', config=config,
        descriptor=dict(framework='torch', model_class='torch.nn.Linear', config=config),
        weight_ids=['weight'], weights_binary=serialize_weights_binary(model.state_dict()),
        architecture_data=json.dumps(dict(type='structure', class_module='torch.nn', class_name='Linear')).encode())
    response = await server._handle_register_model_binary(request)
    assert response['status'] == 'success', response
    assert isinstance(cache.get_model('stock-linear'), torch.nn.Linear)
    with torch.no_grad():
        torch.testing.assert_close(cache.get_model('stock-linear')(torch.tensor([[1., 2.]])),
                                   torch.tensor([[1., 2.]]))
