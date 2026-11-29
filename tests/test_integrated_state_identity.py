"""Boundary regressions for the integrated state/identity audit repairs."""
import asyncio
import copy
import gc
import json
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch

from djinn.backend.runtime.unified_vmu import TextSegment
from djinn.core.cache_query import CacheQueryClient
from djinn.core.fingerprint_policy import FingerprintPolicy
from djinn.core.model_registry import ModelRegistry
from djinn.core.enhanced_model_manager import EnhancedModelManager
from djinn.server.model_cache_v23 import ModelCacheV23
from djinn.server.persistent_state_store import PersistentStateStore, StateNotFound, StateTransitionCollision
from djinn.server.session_manager import SessionManager
from djinn.errors import StaleEpochError


class LocalVMU:
    def __init__(self):
        self.device = torch.device('cpu')
        self.text_segment = TextSegment(1 << 20, self.device)
    def load_model_to_text(self, key, state):
        return self.text_segment.load_model_weights(key, state)
    def unload_model_from_text(self, key):
        return self.text_segment.unload_model(key)


@pytest.fixture
def sessions():
    manager = SessionManager(vmu=None, monitor_interval_secs=60)
    yield manager
    manager.cleanup_all()
    manager.close()


def test_fingerprint_includes_persistent_buffers_and_observes_mutation(monkeypatch):
    a, b = torch.nn.BatchNorm1d(2).eval(), torch.nn.BatchNorm1d(2).eval()
    b.running_mean.fill_(5)
    policy = FingerprintPolicy()
    calls = []
    original = policy._compute_full_weights_hash
    monkeypatch.setattr(policy, '_compute_full_weights_hash', lambda m: (calls.append(m), original(m))[1])
    first = policy.compute_fingerprint(a)[0]
    assert policy.compute_fingerprint(a)[0] == first
    assert len(calls) == 1, 'unchanged forward identity must not rehash tensor bytes'
    assert policy.compute_fingerprint(b)[0] != first
    a.running_mean.fill_(5)
    assert policy.compute_fingerprint(a)[0] == policy.compute_fingerprint(b)[0]
    assert len(calls) == 3


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
def test_full_fingerprint_supports_exact_dtype_and_noncontiguous_state(dtype):
    a = torch.nn.Module()
    a.register_parameter('matrix', torch.nn.Parameter(torch.arange(12, dtype=dtype).reshape(3, 4).T))
    a.register_buffer('scalar', torch.tensor(1, dtype=dtype))
    b = torch.nn.Module()
    b.register_parameter('matrix', torch.nn.Parameter(a.matrix.detach().contiguous()))
    b.register_buffer('scalar', a.scalar.clone())
    policy = FingerprintPolicy()
    assert policy.compute_fingerprint(a)[0] == policy.compute_fingerprint(b)[0]
    b.scalar.add_(1)
    assert policy.compute_fingerprint(a)[0] != policy.compute_fingerprint(b)[0]


def test_concrete_public_name_and_version_tag_do_not_hide_values():
    a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        b.weight.add_(1)
    policy = FingerprintPolicy()
    assert policy.compute_fingerprint(a, model_id='org/model', version_tag='v1')[0] != policy.compute_fingerprint(b, model_id='org/model', version_tag='v1')[0]


def test_ghost_identity_stays_pinned_without_weight_access():
    with torch.device('meta'):
        model = torch.nn.Linear(2, 2)
    model._djinn_ghost_metadata = {'ghost': True, 'revision': 'a' * 40}
    fp, metadata = FingerprintPolicy().compute_fingerprint(model, model_id='org/model')
    assert fp and metadata['revision'] == 'a' * 40 and metadata['model_kind'] == 'public_hf'


def test_fingerprint_cache_does_not_keep_dead_model_ids():
    policy = FingerprintPolicy()
    model = torch.nn.Linear(2, 2)
    policy.compute_fingerprint(model)
    reference = weakref.ref(model)
    del model
    gc.collect()
    assert reference() is None and len(policy._fingerprint_cache) == 0


@pytest.mark.parametrize('mode,threshold', [('full', '.8'), ('sample', '.8'), ('full', '1e-12')])
def test_cache_conflicts_refused_before_placement(monkeypatch, mode, threshold):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    cache = ModelCacheV23(LocalVMU())
    a, b = torch.nn.Module(), torch.nn.Module()
    a.register_buffer('bytes', torch.zeros(131072, dtype=torch.uint8))
    b.register_buffer('bytes', a.bytes.clone())
    b.bytes[-1] = 9  # Always beyond the historical sampled chunk endpoint.
    monkeypatch.setenv('GENIE_VMU_RING_THRESHOLD', '.8')
    monkeypatch.setenv('DJINN_TEXT_SEGMENT_DIGEST', mode)
    assert cache.register_model('same', a)
    monkeypatch.setenv('GENIE_VMU_RING_THRESHOLD', threshold)
    assert not cache.register_model('same', b)
    assert cache.get_model('same').bytes[-1].item() == 0


def test_checked_registration_retry_and_immutable_descriptor(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    cache = ModelCacheV23(LocalVMU())
    model = torch.nn.Linear(2, 2)
    identity = {'model_id': 'org/model', 'revision': 'a' * 40}
    assert cache.register_model('x', model, registration_identity=identity)
    assert cache.validate_cached_registration('x', state_dict=model.state_dict()) is True
    cache.bind_registration_identity('x', identity)
    assert cache.validate_cached_registration('x', registration_identity=identity) is True
    with pytest.raises(ValueError):
        cache.bind_registration_identity('x', {**identity, 'revision': 'b' * 40})
    cache.unregister_model('x')
    assert cache.validate_cached_registration('x', registration_identity=identity) is None


def test_published_unbound_registration_cannot_adopt_a_service_descriptor(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    cache = ModelCacheV23(LocalVMU())
    model = torch.nn.Linear(2, 2)
    identity = {'model_id': 'org/model', 'revision': 'a' * 40}
    assert cache.register_model('x', model)
    with pytest.raises(ValueError, match='unbound registration'):
        cache.bind_registration_identity('x', identity)
    assert not cache.register_model('x', copy.deepcopy(model), registration_identity=identity)
    assert cache.get_model('x') is model
    assert cache.validate_cached_registration('x', state_dict=model.state_dict()) is True


def test_persist_replacement_keeps_borrow_owner_until_close():
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024)
    original = store.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    started, closed = threading.Event(), threading.Event()
    def closer():
        started.set()
        store.release(state_id='x', session_id='s')
        closed.set()
    with store.borrow_for_execution(state_id='x', session_id='s') as old:
        replacement = store.persist(state_id='x', session_id='s', tensor=torch.tensor([2.]))
        assert replacement is original and replacement.active_borrows == 1
        assert old.item() == 1 and store.read(state_id='x', session_id='s').item() == 2
        thread = threading.Thread(target=closer)
        thread.start()
        assert started.wait(1)
        assert not closed.wait(.03)
    thread.join(1)
    assert not thread.is_alive() and closed.is_set() and store.inventory() == []


def test_import_refuses_close_during_staging(sessions, monkeypatch):
    source = PersistentStateStore(device='cpu')
    source.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    bundle = source.export_session('s', 1)
    target = PersistentStateStore(device='cpu', session_manager=sessions)
    started, resume = threading.Event(), threading.Event()
    original = target._copy_to_device
    def staged(value):
        result = original(value)
        started.set()
        assert resume.wait(2)
        return result
    monkeypatch.setattr(target, '_copy_to_device', staged)
    errors = []
    def importer():
        try:
            target.import_session(bundle)
        except RuntimeError as exc:
            errors.append(str(exc))
    thread = threading.Thread(target=importer)
    thread.start()
    try:
        assert started.wait(1)
        sessions.kill_session('s')
    finally:
        resume.set()
        thread.join(2)
    assert not thread.is_alive() and errors
    assert target.inventory() == [] and not target._import_receipts


def test_close_cannot_interleave_reference_registration_and_import(sessions, monkeypatch):
    source = PersistentStateStore(device='cpu')
    source.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    bundle = source.export_session('s', 1)
    target = PersistentStateStore(device='cpu', session_manager=sessions)
    started, resume, closed = threading.Event(), threading.Event(), threading.Event()
    original = sessions.register_ref
    def register(*args, **kwargs):
        result = original(*args, **kwargs)
        started.set()
        assert resume.wait(2)
        return result
    monkeypatch.setattr(sessions, 'register_ref', register)
    results = []
    thread = threading.Thread(target=lambda: results.append(target.import_session(bundle)))
    thread.start()
    assert started.wait(1)
    closer = threading.Thread(target=lambda: (sessions.kill_session('s'), closed.set()))
    closer.start()
    try:
        assert not closed.wait(.03)
    finally:
        resume.set()
        thread.join(2)
        closer.join(2)
    assert not thread.is_alive() and not closer.is_alive()
    assert results[0]['status'] == 'success' and closed.is_set() and target.inventory() == []


@pytest.mark.parametrize('operation', ['persist', 'import'])
def test_staged_publication_cannot_cross_same_epoch_session_reuse(sessions, monkeypatch, operation):
    source = PersistentStateStore(device='cpu')
    source.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    bundle = source.export_session('s', 1)
    store = PersistentStateStore(device='cpu', session_manager=sessions)
    sessions.create_session(session_id='s')
    sessions.accept_epoch('s', 1)
    old_lease = sessions.sessions['s']
    started, resume = threading.Event(), threading.Event()
    original = store._copy_to_device
    def stage(value):
        tensor = original(value)
        started.set()
        assert resume.wait(2)
        return tensor
    monkeypatch.setattr(store, '_copy_to_device', stage)
    errors = []
    def publish():
        try:
            if operation == 'persist':
                store.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
            else:
                store.import_session(bundle)
        except RuntimeError as exc:
            errors.append(str(exc))
    thread = threading.Thread(target=publish)
    thread.start()
    try:
        assert started.wait(1)
        sessions.kill_session('s')
        sessions.create_session(session_id='s')
        assert sessions.sessions['s'] is not old_lease
        assert sessions.sessions['s'].epoch == 1
    finally:
        resume.set()
        thread.join(2)
    assert not thread.is_alive() and errors and 'incarnation' in errors[0]
    assert store.inventory() == [] and not sessions.sessions['s'].refs


def test_import_admission_failure_rolls_back_refs_and_receipt_charge(sessions, monkeypatch):
    source = PersistentStateStore(device='cpu')
    for name in ('a', 'b'):
        source.persist(state_id=name, session_id='s', tensor=torch.tensor([1.]))
    bundle = source.export_session('s', 1)
    target = PersistentStateStore(device='cpu', session_manager=sessions)
    original = sessions.register_ref
    def register(session_id, state_id, **kwargs):
        return False if state_id == 'b' else original(session_id, state_id, **kwargs)
    monkeypatch.setattr(sessions, 'register_ref', register)
    with pytest.raises(RuntimeError, match='expired during import'):
        target.import_session(bundle)
    assert target.inventory() == [] and not sessions.sessions['s'].refs
    assert target.stats()['receipt_entries'] == 0 and target.stats()['receipt_bytes'] == 0


def test_export_cleanup_releases_freeze_payload_and_allows_new_epoch(sessions):
    store = PersistentStateStore(device='cpu', session_manager=sessions)
    store.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    store.export_session('s', 1)
    assert store.stats()['export_reserved_bytes'] == 4
    sessions.kill_session('s')
    assert not store._export_bundles and not store._prepared_export_sessions
    assert store.stats()['export_reserved_bytes'] == 0
    sessions.create_session(session_id='s')
    sessions.accept_epoch('s', 2)
    store.persist(state_id='new', session_id='s', tensor=torch.tensor([2.]))


def test_export_commit_reclaims_payload_but_preserves_retry():
    store = PersistentStateStore(device='cpu')
    store.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    bundle = store.export_session('s', 1)
    store.commit_export('s', 1, bundle.digest)
    assert not store._export_bundles and store.stats()['export_reserved_bytes'] == 0
    assert store.commit_export('s', 1, bundle.digest)['replayed']


def test_export_quota_refuses_before_copy_and_does_not_leave_freeze(monkeypatch):
    store = PersistentStateStore(device='cpu', max_export_bytes=11)
    store.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    with pytest.raises(MemoryError, match='quota'):
        store.export_session('s', 1)  # 3 x 4-byte transient backing admission.
    assert not store._prepared_export_sessions and store.stats()['export_reserved_bytes'] == 0
    assert store.read(state_id='x', session_id='s').item() == 1


def test_replay_quota_is_effect_free_and_committed_retry_survives():
    store = PersistentStateStore(device='cpu', max_receipt_entries=1)
    store.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    request = dict(session_id='s', updates={'x': (0, torch.tensor([2.]))},
                   transition_id='first', transition_digest='a')
    assert store.compare_and_swap_many(**request)['versions'] == {'x': 1}
    assert store.compare_and_swap_many(**request)['replayed']
    with pytest.raises(MemoryError, match='quota'):
        store.compare_and_swap_many(session_id='s', updates={'x': (1, torch.tensor([3.]))}, transition_id='next', transition_digest='b')
    assert store.read_versioned(state_id='x', session_id='s')[1] == 1
    store.release_session('s')
    assert store.stats()['receipt_entries'] == 0 and store.stats()['receipt_bytes'] == 0


def test_receipt_tensor_backing_is_charged_before_publish():
    store = PersistentStateStore(device='cpu', max_receipt_bytes=8192)
    store.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    with pytest.raises(MemoryError, match='quota'):
        store.compare_and_swap_many(session_id='s', updates={'x': (0, torch.tensor([2.]))},
            transition_id='x', transition_digest='a', receipt_metadata={'results': torch.zeros(8192, dtype=torch.uint8)})
    assert store.read(state_id='x', session_id='s').item() == 1


def test_concurrent_transition_id_collision_cannot_publish_two_disjoint_states(monkeypatch):
    store = PersistentStateStore(device='cpu')
    for name in ('a', 'b'):
        store.persist(state_id=name, session_id='s', tensor=torch.tensor([1.]))
    staged = threading.Barrier(2)
    original = store._copy_to_device
    def copy(value):
        result = original(value)
        staged.wait(timeout=2)
        return result
    monkeypatch.setattr(store, '_copy_to_device', copy)
    receipts, errors = [], []
    def update(name):
        try:
            receipts.append(store.compare_and_swap_many(
                session_id='s', updates={name: (0, torch.tensor([2.]))},
                transition_id='same-request-id', transition_digest=name))
        except StateTransitionCollision as exc:
            errors.append(str(exc))
    threads = [threading.Thread(target=update, args=(name,)) for name in ('a', 'b')]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(3)
    assert all(not thread.is_alive() for thread in threads)
    assert len(receipts) == len(errors) == 1
    assert sorted(row['version'] for row in store.inventory()) == [0, 1]
    assert store.stats()['receipt_entries'] == 1


def test_export_commit_quota_does_not_mark_state_draining():
    store = PersistentStateStore(device='cpu', max_receipt_entries=0)
    entry = store.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    bundle = store.export_session('s', 1)
    with pytest.raises(MemoryError, match='quota'):
        store.commit_export('s', 1, bundle.digest)
    assert not entry.draining
    store.abort_export('s', 1, bundle.digest)
    assert store.read(state_id='x', session_id='s').item() == 1


def test_initializing_session_is_not_admitted_on_reservation_failure():
    entered, resume = threading.Event(), threading.Event()
    class Arena:
        default_session_arena_bytes = 64
        def reserve_session_arena(self, *args):
            entered.set()
            assert resume.wait(2)
            raise MemoryError('capacity')
        def free_session_data(self, *args): pass
    manager = SessionManager(vmu=Arena(), monitor_interval_secs=60)
    errors, successes = [], []
    def creator():
        try:
            successes.append(manager.create_session(session_id='s'))
        except (RuntimeError, MemoryError) as exc:
            errors.append(type(exc).__name__)
    first = threading.Thread(target=creator)
    second = threading.Thread(target=creator)
    first.start()
    try:
        assert entered.wait(1)
        second.start()
        assert manager.get_session_info('s')['state'] == 'initializing'
        assert not manager.register_ref('s', 'x')
        assert not successes
    finally:
        resume.set()
        first.join(2)
        second.join(2)
        manager.close()
    assert not successes and sorted(errors) == ['MemoryError', 'RuntimeError']


def test_registry_never_reuses_temporary_data_wrapper_identity():
    registry = ModelRegistry()
    registry.clear()
    model = torch.nn.Linear(1, 1)
    registry.register_model(model, 'm')
    assert registry.get_identity(model.weight).is_parameter
    assert not registry.get_identity(model.weight.data).is_parameter
    for _ in range(100):
        value = torch.tensor([7], dtype=torch.int64)
        identity = registry.get_identity(value)
        assert not identity.is_parameter and identity.dtype == torch.int64
    with torch.no_grad():
        model.weight.add_(1)
    assert not registry.get_identity(model.weight).is_parameter
    registry.register_model(model, 'm')
    assert registry.get_identity(model.weight).is_parameter
    reference = weakref.ref(model.weight)
    del model
    gc.collect()
    assert reference() is None and not registry._id_cache


@pytest.mark.asyncio
async def test_cache_presence_revalidates_and_replaces_negative_truth(monkeypatch):
    client = CacheQueryClient()
    client.invalidate_cache()
    replies = iter([{'x'}, set(), {'y'}])
    calls = []
    async def query(*args):
        calls.append(args)
        return next(replies)
    monkeypatch.setattr(client, '_query_server', query)
    assert (await client.query_cached_identifiers('host:1', {'x'}, worker_generation='a')).cached_identifiers == {'x'}
    assert (await client.query_cached_identifiers('host:1', {'x'}, worker_generation='a')).missing_identifiers == {'x'}
    assert not client._cache_state['host:1']
    assert (await client.query_cached_identifiers('host:1', {'y'}, worker_generation='b')).cached_identifiers == {'y'}
    assert client._cache_state['host:1'] == {'y'} and len(calls) == 3


@pytest.mark.asyncio
async def test_late_cache_reply_cannot_restore_previous_generation(monkeypatch):
    client = CacheQueryClient()
    client.invalidate_cache()
    started, resume = asyncio.Event(), asyncio.Event()
    async def query(address, ids, timeout):
        if ids == {'old'}:
            started.set()
            await resume.wait()
        return ids
    monkeypatch.setattr(client, '_query_server', query)
    old = asyncio.create_task(client.query_cached_identifiers('host:1', {'old'}, worker_generation='a'))
    await started.wait()
    await client.query_cached_identifiers('host:1', {'new'}, worker_generation='b')
    resume.set()
    assert (await old).missing_identifiers == {'old'}
    assert client._cache_state['host:1'] == {'new'}


@pytest.mark.asyncio
async def test_failed_remote_registration_remains_retryable():
    calls = []
    async def register(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError('injected transport failure')
    manager = EnhancedModelManager(coordinator=SimpleNamespace(register_remote_model=register))
    model = torch.nn.Linear(2, 2)
    try:
        with pytest.raises(RuntimeError, match='transport'):
            await manager.register_model(model)
        assert not manager.registered_models
        fp = await manager.register_model(model)
        assert fp in manager.registered_models and len(calls) == 2
        await manager.register_model(model)
        assert len(calls) == 2
    finally:
        manager._serialization_executor.shutdown(wait=True)


def test_expired_session_cannot_enter_publication_guard(sessions):
    sessions.create_session(session_id='s')
    sessions.accept_epoch('s', 1)
    sessions.sessions['s'].last_heartbeat_monotonic -= 10000
    with pytest.raises(RuntimeError, match='not active'):
        with sessions.publication_guard('s', 1):
            pytest.fail('expired session entered publication')


def test_stale_export_commit_preserves_originals_and_rolls_back_quota(sessions):
    store = PersistentStateStore(device='cpu', session_manager=sessions)
    entry = store.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    bundle = store.export_session('s', 1)
    sessions.accept_epoch('s', 2)
    with pytest.raises(StaleEpochError):
        store.commit_export('s', 1, bundle.digest)
    assert not entry.draining and store.stats()['receipt_entries'] == 0
    store.abort_export('s', 1, bundle.digest)
    assert store.read(state_id='x', session_id='s').item() == 1


def test_pending_export_keeps_backing_charge_through_cleanup(sessions, monkeypatch):
    from djinn.server import state_transfer
    store = PersistentStateStore(device='cpu', session_manager=sessions, max_export_bytes=12)
    store.persist(state_id='x', session_id='s', tensor=torch.tensor([1.]))
    started, resume = threading.Event(), threading.Event()
    original = state_transfer.encode_bundle
    def encode(*args, **kwargs):
        started.set()
        assert resume.wait(2)
        return original(*args, **kwargs)
    monkeypatch.setattr(state_transfer, 'encode_bundle', encode)
    errors = []
    def exporter():
        try:
            store.export_session('s', 1)
        except RuntimeError as exc:
            errors.append(str(exc))
    thread = threading.Thread(target=exporter)
    thread.start()
    try:
        assert started.wait(1)
        sessions.kill_session('s')
        assert store.stats()['export_reserved_bytes'] == 12
        sessions.create_session(session_id='s')
        assert sessions.sessions['s'].epoch == 1
    finally:
        resume.set()
        thread.join(2)
    assert errors and 'incarnation' in errors[0] and not thread.is_alive()
    assert store.stats()['export_reserved_bytes'] == 0 and not store._export_bundles


def test_close_during_admission_never_publishes_active_session():
    started, resume = threading.Event(), threading.Event()
    class Arena:
        default_session_arena_bytes = 64
        allocated = set()
        def reserve_session_arena(self, name, size):
            started.set()
            assert resume.wait(2)
            self.allocated.add(name)
        def free_session_data(self, name):
            self.allocated.discard(name)
    arena = Arena()
    manager = SessionManager(vmu=arena, monitor_interval_secs=60)
    errors = []
    def creator():
        try:
            manager.create_session(session_id='s')
        except RuntimeError as exc:
            errors.append(str(exc))
    thread = threading.Thread(target=creator)
    thread.start()
    try:
        assert started.wait(1)
        assert manager.close(timeout=.02) is False
    finally:
        resume.set()
        thread.join(2)
        manager.close()
    assert not thread.is_alive() and errors and not arena.allocated
    assert manager.get_session_info('s')['state'] == 'cleaned'


@pytest.mark.asyncio
async def test_real_cache_query_round_trip_revalidates_eviction():
    replies = iter([['x'], []])
    async def peer(reader, writer):
        try:
            assert await reader.readexactly(1) == b'\x04'
            size = int.from_bytes(await reader.readexactly(8), 'big')
            request = json.loads(await reader.readexactly(size))
            assert request['identifiers'] == ['x']
            data = json.dumps({'cached_identifiers': next(replies)}).encode()
            writer.write(b'\x04' + len(data).to_bytes(8, 'big') + data)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()
    server = await asyncio.start_server(peer, '127.0.0.1', 0)
    try:
        address = f"127.0.0.1:{server.sockets[0].getsockname()[1]}"
        client = CacheQueryClient()
        assert (await client.query_cached_identifiers(address, {'x'})).cached_identifiers == {'x'}
        assert (await client.query_cached_identifiers(address, {'x'})).missing_identifiers == {'x'}
    finally:
        server.close()
        await server.wait_closed()
