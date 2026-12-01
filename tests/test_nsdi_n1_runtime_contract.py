import asyncio
import types

import pytest
import torch

from djinn.core.coordinator import CoordinatorConfig, DjinnCoordinator
from djinn.core.secure_serializer import SecureSerializer
from djinn.core.worker_registry import WorkerRegistry
from djinn.errors import (
    RemoteExecutionError,
    ResourceExhaustedError,
    StateTransferError,
    WorkerGenerationFailedError,
)
from djinn.server.persistent_state_store import (
    PersistentStateStore,
    StateOwnershipViolation,
)
from djinn.server.resource_report import ResourceReporter
from djinn.server.server import DjinnServer
from djinn.handlers.agent_handler import AgentPhaseHandler
from djinn.wire.transport.protocol import MessageType, WIRE_PROTOCOL_VERSION


def test_worker_registry_has_stable_explicit_routing_and_rejects_ambiguity():
    registry = WorkerRegistry({'worker-a': 'a:5556', 'worker-b': 'b:5556'})
    assert registry.default_worker_id == 'worker-a'
    assert registry.resolve('worker-b').address == 'b:5556'
    with pytest.raises(KeyError):
        registry.resolve('missing')
    with pytest.raises(ValueError, match='duplicate worker address'):
        WorkerRegistry({'worker-a': 'same:1', 'worker-b': 'same:1'})


@pytest.mark.asyncio
async def test_capability_handshake_negotiates_or_fails_closed():
    server = object.__new__(DjinnServer)
    server.capabilities = None

    accepted = await server._handle_get_capabilities({
        'protocol_min_version': WIRE_PROTOCOL_VERSION,
        'protocol_max_version': WIRE_PROTOCOL_VERSION,
    })
    assert accepted['status'] == 'success'
    assert accepted['protocol_version'] == WIRE_PROTOCOL_VERSION

    v5 = await server._handle_get_capabilities({
        'protocol_min_version': 5,
        'protocol_max_version': 5,
    })
    assert v5['status'] == 'success'
    assert v5['protocol_version'] == 5

    refused = await server._handle_get_capabilities({
        'protocol_min_version': WIRE_PROTOCOL_VERSION + 1,
        'protocol_max_version': WIRE_PROTOCOL_VERSION + 1,
    })
    assert refused['status'] == 'error'
    assert refused['code'] == 'INCOMPATIBLE_VERSION'


@pytest.mark.asyncio
async def test_multi_worker_client_carries_target_and_checks_report_identity(monkeypatch):
    coordinator = DjinnCoordinator(CoordinatorConfig(
        node_id='client', server_address={'worker-a': 'a:1', 'worker-b': 'b:2'}
    ))
    observed = {}

    async def send(address, message_type, payload):
        observed.update(
            address=address,
            message_type=message_type,
            request=SecureSerializer.deserialize_request(payload),
        )
        return message_type, SecureSerializer.serialize_response({
            'status': 'success', 'worker_id': 'worker-b', 'generation': 1,
            'worker_process_epoch': 'process-1',
            'schema': 'djinn.worker-resource/v1',
            'hbm': {}, 'pinned_host': {}, 'queue_depth': {},
            'resident_model_keys': [], 'private_states': [],
        })

    coordinator._send_tcp_request = send
    report = await coordinator.get_worker_resource_report('worker-b')
    assert report['generation'] == 1
    assert observed['address'] == 'b:2'
    assert observed['message_type'] == MessageType.RESOURCE_REPORT
    assert observed['request']['_worker_id'] == 'worker-b'


def test_state_transfer_is_bit_exact_content_addressed_and_replay_safe():
    source = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    target = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    source.persist(
        state_id='kv-a', session_id='session-a', name='kv',
        tensor=torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16),
    )
    source.persist(
        state_id='tool-a', session_id='session-a', name='tool',
        tensor=torch.tensor([7, 9], dtype=torch.int64),
    )

    bundle = source.export_session('session-a', 4)
    with pytest.raises(RuntimeError, match='prepared state transfer'):
        source.write(
            state_id='kv-a', session_id='session-a',
            tensor=torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16),
        )
    with pytest.raises(RuntimeError, match='prepared state transfer'):
        with source.borrow_for_execution(state_id='kv-a', session_id='session-a'):
            pass
    wire = SecureSerializer.deserialize_response(SecureSerializer.serialize_response({
        'status': 'success', 'bundle_data': bundle.payload,
    }))
    assert wire['bundle_data'] == bundle.payload
    first = target.import_session(bundle)
    replay = target.import_session(bundle)

    assert first['imported_states'] == 2
    assert replay['replayed'] is True
    assert torch.equal(
        source.read(state_id='kv-a', session_id='session-a'),
        target.read(state_id='kv-a', session_id='session-a'),
    )
    assert [item['state_id'] for item in target.inventory()] == ['kv-a', 'tool-a']
    committed = source.commit_export('session-a', 4, bundle.digest)
    replayed_commit = source.commit_export('session-a', 4, bundle.digest)
    assert committed['released_states'] == 2
    assert replayed_commit['replayed'] is True
    assert source.inventory() == []


def test_state_import_refuses_conflict_before_partial_publication():
    source = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    target = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    source.persist(
        state_id='a', session_id='session', name=None, tensor=torch.tensor([1])
    )
    source.persist(
        state_id='b', session_id='session', name=None, tensor=torch.tensor([2])
    )
    target.persist(
        state_id='b', session_id='other', name=None, tensor=torch.tensor([3])
    )
    with pytest.raises(StateOwnershipViolation):
        target.import_session(source.export_session('session', 1))
    assert [item['state_id'] for item in target.inventory()] == ['b']


def test_resource_reports_are_monotonic_and_do_not_expose_tensor_values(monkeypatch):
    import djinn.server.persistent_state_store as store_module

    store = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    store.persist(
        state_id='secret', session_id='tenant', name='private',
        tensor=torch.tensor([123456789], dtype=torch.int64),
    )
    monkeypatch.setattr(store_module, 'peek_persistent_state_store', lambda: store)
    server = types.SimpleNamespace(
        _registration_queue=None, _pending_tasks={}, prefill_queue_depth=0
    )
    reporter = ResourceReporter('worker-a')
    first, second = reporter.sample(server), reporter.sample(server)
    assert second['generation'] == first['generation'] + 1
    assert second['private_states'][0]['state_id'] == 'secret'
    assert 'tensor' not in second['private_states'][0]
    assert '123456789' not in repr(second)


@pytest.mark.asyncio
async def test_move_orders_target_commit_before_idempotent_source_release():
    coordinator = object.__new__(DjinnCoordinator)
    events = []
    bundle = {
        'schema': 'djinn.private-state/v1', 'session_id': 's', 'epoch': 3,
        'manifest': [{'state_id': 'x'}, {'state_id': 'y'}],
        'bundle_digest': 'digest', 'bundle_data': b'bytes',
    }

    async def fence(_session_id, _epoch, *, worker_id=None):
        events.append(('fence', worker_id))
        return _epoch

    async def export(**_kwargs):
        events.append(('export', _kwargs['worker_id']))
        return bundle

    async def import_(**_kwargs):
        events.append(('import', _kwargs['worker_id']))
        return {'imported_states': 2}

    async def commit(**_kwargs):
        events.append(('commit', _kwargs['worker_id'], _kwargs['bundle_digest']))
        return {'released_states': 2}

    async def abort(**_kwargs):
        events.append(('abort', _kwargs['worker_id'], _kwargs['bundle_digest']))
        return {'aborted': True}

    coordinator.fence_remote_session = fence
    coordinator.export_remote_session_state = export
    coordinator.import_remote_session_state = import_
    coordinator.commit_remote_session_export = commit
    coordinator.abort_remote_session_export = abort
    result = await coordinator.move_remote_session_state(
        source_worker_id='a', target_worker_id='b', session_id='s', epoch=3
    )
    assert events.index(('import', 'b')) < events.index(('commit', 'a', 'digest'))
    assert result['released_source_states'] == 2

    events.clear()
    copied = await coordinator.move_remote_session_state(
        source_worker_id='a', target_worker_id='b', session_id='s', epoch=3,
        release_source=False,
    )
    assert events.index(('import', 'b')) < events.index(('abort', 'a', 'digest'))
    assert copied['source_retained'] is True


@pytest.mark.asyncio
async def test_move_unfreezes_source_when_target_publication_fails():
    coordinator = object.__new__(DjinnCoordinator)
    events = []
    bundle = {
        'schema': 'djinn.private-state/v1', 'session_id': 's', 'epoch': 3,
        'manifest': [], 'bundle_digest': 'digest', 'bundle_data': b'',
    }

    async def fence(*_args, **_kwargs):
        return 3

    async def export(**_kwargs):
        return bundle

    async def import_(**_kwargs):
        raise StateTransferError('target rejected bundle')

    async def abort(**_kwargs):
        events.append(('abort', _kwargs['worker_id'], _kwargs['bundle_digest']))
        return {'aborted': True}

    coordinator.fence_remote_session = fence
    coordinator.export_remote_session_state = export
    coordinator.import_remote_session_state = import_
    coordinator.abort_remote_session_export = abort
    with pytest.raises(StateTransferError, match='target rejected'):
        await coordinator.move_remote_session_state(
            source_worker_id='a', target_worker_id='b', session_id='s', epoch=3
        )
    assert events == [('abort', 'a', 'digest')]


@pytest.mark.asyncio
async def test_phase_ack_waits_for_legacy_kv_transition(monkeypatch):
    import djinn.server.memory_metrics as metrics_module
    import djinn.server.multi_tenant.kv_session_manager as kv_module
    import djinn.server.persistent_state_store as store_module

    events = []

    class Metrics:
        def record_semantic_signal(self, _phase):
            pass

    class KV:
        async def park_kv_to_host(self, _session_id, publication_guard=None):
            from djinn.server.multi_tenant.kv_session_manager import KVPlacementResult
            events.append('evict-start')
            await __import__('asyncio').sleep(0)
            events.append('evict-complete')
            return KVPlacementResult('moved', moved_bytes=128)

        async def restore_kv_from_host(self, _session_id, publication_guard=None):
            events.append('restore-start')
            await __import__('asyncio').sleep(0)
            events.append('restore-complete')
            return 128

    store = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    monkeypatch.setattr(store_module, 'get_persistent_state_store', lambda: store)
    monkeypatch.setattr(kv_module, 'get_kv_session_manager', lambda: KV())
    monkeypatch.setattr(metrics_module, 'get_metrics', lambda: Metrics())
    handler = AgentPhaseHandler()

    parked = await handler.on_phase_signal('session', 'IO_WAIT', {})
    events.append('io-ack')
    restored = await handler.on_phase_signal('session', 'COMPUTE', {})
    events.append('compute-ack')
    assert parked['status'] == restored['status'] == 'ok'
    assert events == [
        'evict-start', 'evict-complete', 'io-ack',
        'restore-start', 'restore-complete', 'compute-ack',
    ]


@pytest.mark.asyncio
async def test_compute_restore_rejection_is_typed_and_not_acknowledged(monkeypatch):
    import djinn.server.memory_metrics as metrics_module
    import djinn.server.multi_tenant.kv_session_manager as kv_module
    import djinn.server.persistent_state_store as store_module
    from djinn.server.gpu_reservation import GpuReservationRejected

    class Metrics:
        def record_semantic_signal(self, _phase):
            pass

    class KV:
        async def restore_kv_from_host(self, _session_id, publication_guard=None):
            raise GpuReservationRejected(
                phase="restore",
                required_bytes=200,
                free_bytes=250,
                safety_margin_bytes=100,
            )

    store = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    monkeypatch.setattr(store_module, 'get_persistent_state_store', lambda: store)
    monkeypatch.setattr(kv_module, 'get_kv_session_manager', lambda: KV())
    monkeypatch.setattr(metrics_module, 'get_metrics', lambda: Metrics())

    response = await AgentPhaseHandler().on_phase_signal('session', 'COMPUTE', {})

    assert response['status'] == 'error'
    assert response['code'] == 'RESOURCE_EXHAUSTED'
    assert response['action'] == 'restore_rejected'


@pytest.mark.asyncio
async def test_persistent_restore_is_reserved_before_copy(monkeypatch):
    import djinn.server.gpu_reservation as reservation_module
    import djinn.server.memory_metrics as metrics_module
    import djinn.server.multi_tenant.kv_session_manager as kv_module
    import djinn.server.persistent_state_store as store_module
    from djinn.server.gpu_reservation import GpuReservationRejected

    class Metrics:
        def record_semantic_signal(self, _phase):
            pass

    class KV:
        async def restore_kv_from_host(self, _session_id, publication_guard=None):
            raise AssertionError('KV restore must not run after persistent rejection')

    class RejectingController:
        def reservation(self, *, phase, required_bytes):
            assert phase == 'persistent_restore'
            assert required_bytes == 8

            class Refusal:
                def __enter__(self):
                    raise GpuReservationRejected(
                        phase=phase,
                        required_bytes=required_bytes,
                        free_bytes=7,
                        safety_margin_bytes=1,
                    )

                def __exit__(self, *_args):
                    return False

            return Refusal()

    store = PersistentStateStore(device=torch.device('cpu'), session_manager=None)
    store.persist(
        state_id='state', session_id='session', tensor=torch.tensor([1.0, 2.0])
    )
    store.park_session('session')
    monkeypatch.setattr(store_module, 'get_persistent_state_store', lambda: store)
    monkeypatch.setattr(kv_module, 'get_kv_session_manager', lambda: KV())
    monkeypatch.setattr(metrics_module, 'get_metrics', lambda: Metrics())
    monkeypatch.setattr(
        reservation_module,
        'get_gpu_reservation_controller',
        lambda: RejectingController(),
    )

    response = await AgentPhaseHandler().on_phase_signal('session', 'COMPUTE', {})

    assert response['code'] == 'RESOURCE_EXHAUSTED'
    assert response['action'] == 'persistent_restore_rejected'
    assert store.get_parked_size_bytes('session') == 8


@pytest.mark.asyncio
async def test_signal_phase_preserves_resource_exhausted_type():
    coordinator = DjinnCoordinator(CoordinatorConfig(
        node_id='client', server_address='worker:5556'
    ))

    async def send(_address, message_type, _payload):
        return message_type, SecureSerializer.serialize_response({
            'status': 'error',
            'code': 'RESOURCE_EXHAUSTED',
            'reason': 'physical_hbm_reservation',
            'message': 'restore refused before allocation',
            'metrics': {'required_bytes': 200, 'free_bytes': 100},
        })

    coordinator._send_tcp_request = send

    with pytest.raises(ResourceExhaustedError) as captured:
        await coordinator.send_signal_phase('session', 'COMPUTE')

    assert captured.value.reason == 'physical_hbm_reservation'
    assert captured.value.metrics['required_bytes'] == 200


@pytest.mark.asyncio
async def test_signal_phase_preserves_worker_generation_failure_type():
    coordinator = DjinnCoordinator(CoordinatorConfig(
        node_id='client', server_address='worker:5556'
    ))

    async def send(_address, message_type, _payload):
        return MessageType.ERROR, SecureSerializer.serialize_response({
            'status': 'error',
            'code': 'WORKER_GENERATION_FAILED',
            'reason': 'worker_connection_lost',
            'message': 'generation 3 died',
            'worker_generation': 3,
            'worker_process_epoch': 'epoch-3',
            'session_survived': False,
        })

    coordinator._send_tcp_request = send

    with pytest.raises(WorkerGenerationFailedError) as captured:
        await coordinator.send_signal_phase('session', 'COMPUTE')

    assert captured.value.reason == 'worker_connection_lost'
    assert captured.value.generation == 3
    assert captured.value.process_epoch == 'epoch-3'
    assert captured.value.session_survived is False


@pytest.mark.asyncio
async def test_signal_phase_has_a_real_rpc_deadline(monkeypatch):
    coordinator = DjinnCoordinator(CoordinatorConfig(
        node_id='client', server_address='worker:5556'
    ))
    # get_config() is process-global. Restore this override at test exit so a
    # later coordinator does not inherit an artificial 10 ms RPC deadline.
    monkeypatch.setattr(
        coordinator._central_config.performance, "operation_timeout", 0.01,
    )

    async def never_returns(*_args):
        await asyncio.sleep(60)

    coordinator._send_tcp_request = never_returns
    with pytest.raises(RemoteExecutionError, match='timed out'):
        await coordinator.send_signal_phase('session', 'COMPUTE')


def test_cache_query_uses_initialized_server_state_and_validates_input(monkeypatch):
    from djinn.server.server_state import ServerState

    server = object.__new__(DjinnServer)
    state = ServerState.get_instance()
    old_cache = state.gpu_cache
    state.gpu_cache = types.SimpleNamespace(cache_new={'present': object()})
    try:
        response = asyncio.run(server._handle_cache_query({
            'identifiers': ['present', 'absent'],
        }))
        assert response == {
            'status': 'success',
            'cached_identifiers': ['present'],
        }
        invalid = asyncio.run(server._handle_cache_query({'identifiers': 'present'}))
        assert invalid['status'] == 'error'
    finally:
        state.gpu_cache = old_cache


@pytest.mark.asyncio
async def test_authoritative_session_close_is_idempotent_and_cancels_other_work(
    monkeypatch,
):
    import djinn.server.multi_tenant.kv_session_manager as kv_module
    import djinn.server.persistent_state_store as store_module
    import djinn.server.semantic_idle_detector as activity_module
    import djinn.server.server as server_module

    events = []

    class KV:
        async def close_session(self, session_id):
            events.append(('kv', session_id))
            return 8 if events.count(('kv', session_id)) == 1 else 0

    class Store:
        def release_session(self, session_id):
            events.append(('state', session_id))
            return 1 if events.count(('state', session_id)) == 1 else 0

    class Tracker:
        def unregister_session(self, session_id):
            events.append(('activity', session_id))

    class Sessions:
        def kill_session(self, session_id):
            events.append(('lease', session_id))
            return 2 if events.count(('lease', session_id)) == 1 else 0

    blocker = asyncio.Event()

    async def pending():
        await blocker.wait()

    other = asyncio.create_task(pending())
    server = object.__new__(DjinnServer)
    server._task_lock = asyncio.Lock()
    server._pending_tasks = {('session', 'other'): other}
    server._task_results = {}
    kv_owner, state_owner, activity_owner = KV(), Store(), Tracker()
    monkeypatch.setattr(kv_module, '_global_kv_session_manager', kv_owner)
    monkeypatch.setattr(store_module, '_store', state_owner)
    monkeypatch.setattr(activity_module, '_global_activity_tracker', activity_owner)
    monkeypatch.setattr(kv_module, 'get_kv_session_manager', lambda: kv_owner)
    monkeypatch.setattr(store_module, 'get_persistent_state_store', lambda: state_owner)
    monkeypatch.setattr(activity_module, 'get_activity_tracker', lambda: activity_owner)
    monkeypatch.setattr(server_module, 'get_session_manager', lambda: Sessions())

    first = await server._close_session_resources('session')
    replay = await server._close_session_resources('session')

    assert other.cancelled()
    assert first == {
        'kv_bytes': 8,
        'persistent_states': 1,
        'pending_refs': 2,
        'pending_executions_cancelled': 1,
    }
    assert replay == {
        'kv_bytes': 0,
        'persistent_states': 0,
        'pending_refs': 0,
        'pending_executions_cancelled': 0,
    }


@pytest.mark.asyncio
async def test_close_session_wire_operation_is_non_executing_and_acknowledged(monkeypatch):
    coordinator = DjinnCoordinator(CoordinatorConfig(
        node_id='client', server_address='worker:5556'
    ))
    observed = {}

    async def send(_address, message_type, payload):
        observed['message_type'] = message_type
        observed['request'] = SecureSerializer.deserialize_request(payload)
        return message_type, SecureSerializer.serialize_response({
            'status': 'success',
            'session_id': 'session',
            'closed': {'kv_bytes': 8},
        })

    coordinator._send_tcp_request = send
    response = await coordinator.close_remote_session('session', epoch=3)

    assert observed['message_type'] == MessageType.CLOSE_SESSION
    assert observed['request']['session_id'] == 'session'
    assert observed['request']['epoch'] == 3
    assert response['closed']['kv_bytes'] == 8
