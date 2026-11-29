"""Constructor-free metrics and profile-specific service composition."""
import asyncio
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from djinn.core.deployment_profile import configured_profile, configure_launch_profile
from djinn.server.diagnostics_server import DiagnosticsServer
from djinn.server.server import DjinnServer, ServerConfig
from djinn.server.server_state import ServerState
from tests.test_deployment_profile_boundaries import install_environment


def forbidden(*args, **kwargs):
    raise AssertionError("observation constructed an owner or initialized CUDA")


@pytest.fixture
def empty_owners(monkeypatch):
    import djinn.backend.runtime.unified_vmu as vmu
    import djinn.server.semantic_idle_detector as activity
    import djinn.server.host_swap_pool_v2 as swap
    import djinn.server.meta_simulator as plans
    monkeypatch.setattr(vmu, '_global_vmus', {})
    monkeypatch.setattr(activity, '_global_activity_tracker', None)
    monkeypatch.setattr(swap, '_global_swap_pool', None)
    monkeypatch.setattr(plans, '_global_simulator', None)
    for module, name in ((vmu, 'get_vmu'), (activity, 'get_activity_tracker'),
                         (swap, 'get_swap_pool'), (plans, 'get_meta_simulator')):
        monkeypatch.setattr(module, name, forbidden)
    monkeypatch.setattr('djinn.server.server.get_vmu', forbidden)
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    return vmu, activity, swap, plans


def bare_server():
    server = object.__new__(DjinnServer)
    server.node_id = 'metrics-test'
    server.qos_scheduler = None
    return server


def test_metrics_peeks_absent_owners_under_default_configuration(empty_owners):
    server = bare_server()
    for _ in range(2):
        snapshot = server._collect_vmu_metrics_snapshot()
        assert snapshot['status'] == 'uninitialized'
        assert snapshot['vmu'] == snapshot['semantic_scheduler'] == {}
        assert set(snapshot['owners'].values()) == {'uninitialized'}
        assert snapshot['summary']['text_utilization_pct'] == 0
    vmu, activity, swap, plans = empty_owners
    assert vmu.peek_vmu() is activity.peek_activity_tracker() is None
    assert swap.peek_swap_pool() is plans.peek_meta_simulator() is None
    assert vmu._global_vmus == {}


def test_metrics_does_not_import_absent_optional_owner_modules(empty_owners, monkeypatch):
    names = ('djinn.server.semantic_idle_detector', 'djinn.server.host_swap_pool_v2',
             'djinn.server.meta_simulator')
    for name in names:
        monkeypatch.delitem(sys.modules, name)
    snapshot = bare_server()._collect_vmu_metrics_snapshot()
    assert snapshot['status'] == 'uninitialized'
    assert not any(name in sys.modules for name in names)


def test_metrics_preserves_existing_owner_fields_without_getters(empty_owners, monkeypatch):
    vmu, activity, swap, plans = empty_owners
    metrics = dict(text_used_bytes=3, text_capacity_bytes=12, active_sessions=2)
    owner = SimpleNamespace(get_metrics=lambda: SimpleNamespace(to_dict=lambda: metrics))
    monkeypatch.setattr(vmu, '_global_vmus', {0: owner})
    monkeypatch.setattr(activity, '_global_activity_tracker', SimpleNamespace(get_stats=lambda: {'tracked': 2}))
    monkeypatch.setattr(swap, '_global_swap_pool', SimpleNamespace(get_stats=lambda: {'parked': 3}))
    monkeypatch.setattr(plans, '_global_simulator', SimpleNamespace(get_cache_stats=lambda: {'hits': 4}))
    snapshot = bare_server()._collect_vmu_metrics_snapshot()
    assert snapshot['status'] == 'ok' and snapshot['vmu'] is metrics
    assert snapshot['summary']['text_utilization_pct'] == 25
    assert snapshot['semantic_scheduler'] == {'activity_tracker': {'tracked': 2}, 'swap_pool': {'parked': 3}}
    assert snapshot['plan_cache'] == {'hits': 4}
    assert set(snapshot['owners'].values()) == {'initialized'}


def test_metrics_provider_failure_does_not_hide_other_owners(empty_owners, monkeypatch):
    vmu, _, swap, _ = empty_owners
    monkeypatch.setattr(vmu, '_global_vmus', {0: SimpleNamespace(get_metrics=forbidden)})
    monkeypatch.setattr(swap, '_global_swap_pool', SimpleNamespace(get_stats=lambda: {'parked': 3}))
    snapshot = bare_server()._collect_vmu_metrics_snapshot()
    assert snapshot['status'] == snapshot['owners']['vmu'] == 'error'
    assert snapshot['semantic_scheduler']['swap_pool'] == {'parked': 3}


def test_scheduler_metrics_failure_preserves_other_observations(empty_owners, monkeypatch):
    _, _, swap, _ = empty_owners
    monkeypatch.setattr(swap, '_global_swap_pool', SimpleNamespace(get_stats=lambda: {'parked': 3}))

    class FailedScheduler:
        @property
        def stats(self):
            raise RuntimeError('scheduler observer failed')

    server = bare_server()
    server.qos_scheduler = FailedScheduler()
    snapshot = server._collect_vmu_metrics_snapshot()
    assert snapshot['status'] == 'uninitialized'
    assert snapshot['owners']['scheduler'] == 'error'
    assert snapshot['semantic_scheduler']['swap_pool'] == {'parked': 3}


@pytest.mark.asyncio
async def test_both_http_metrics_routes_remain_read_only(empty_owners):
    diagnostics = DiagnosticsServer(bare_server()._collect_vmu_metrics_snapshot,
                                    host='127.0.0.1', port=0)
    await diagnostics.start()
    try:
        for route in ('/metrics/vmu', '/vmu_metrics'):
            reader, writer = await asyncio.open_connection('127.0.0.1', diagnostics.listening_port)
            writer.write(f'GET {route} HTTP/1.1\r\nHost: localhost\r\n\r\n'.encode())
            await writer.drain()
            response = await asyncio.wait_for(reader.read(), 3)
            headers, body = response.split(b'\r\n\r\n', 1)
            assert headers.startswith(b'HTTP/1.1 200 OK')
            assert json.loads(body)['status'] == 'uninitialized'
            writer.close()
            await writer.wait_closed()
    finally:
        await diagnostics.stop()


def profile(name):
    env = {}
    configure_launch_profile(name, env)
    return configured_profile(env)


@pytest.mark.parametrize('name', ['managed-tensor-v1', 'model-v1'])
def test_named_server_state_omits_compatibility_owners(monkeypatch, name):
    monkeypatch.setattr(ServerState, '_instance', None)
    monkeypatch.setattr(ServerState, '_initialize_compatibility', forbidden)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    state = ServerState.get_instance()
    state.initialize(profile=profile(name))
    assert state.device.type == 'cpu' and state.profile_name == name
    assert state.optimization_executor is state.gpu_cache is state.graph_cache is None
    with pytest.raises(ValueError, match='another deployment profile'):
        state.initialize(profile=profile('compatibility'))


@pytest.mark.asyncio
async def test_compatibility_server_reuses_one_optimizer(monkeypatch):
    monkeypatch.setattr(ServerState, '_instance', None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    calls = []
    owner = SimpleNamespace(gpu_id=0)

    def optimizer(**kwargs):
        calls.append(kwargs)
        return owner

    monkeypatch.setattr('djinn.server.optimizations.optimization_executor.OptimizationExecutor', optimizer)
    monkeypatch.setattr('djinn.server.gpu_cache.get_global_cache', lambda **kw: object())
    monkeypatch.setattr('djinn.server.graph_cache.get_graph_cache', lambda: object())
    transports = []

    class Transport:
        def __init__(self, config):
            transports.append(self)
        async def initialize(self):
            pass

    monkeypatch.setattr('djinn.server.transport.tcp_transport.TCPTransport', Transport)
    state = ServerState.get_instance()
    state.initialize(profile=profile('compatibility'))
    state.initialize(profile=profile('compatibility'))
    server = bare_server()
    server._deployment_profile = profile('compatibility')
    server.control_port, server.data_port = 5555, 5556
    server._central_config = SimpleNamespace(network=SimpleNamespace(result_port_offset=100))
    await server._start_compatibility_services(state)
    assert calls == [{'gpu_id': 0}]
    assert server.executor is state.optimization_executor is owner
    assert len(transports) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('name', ['managed-tensor-v1', 'model-v1'])
async def test_named_profile_never_starts_legacy_transfer_ingress(monkeypatch, name):
    monkeypatch.setattr('djinn.server.transport.tcp_transport.TCPTransport', forbidden)
    server = bare_server()
    server._deployment_profile = profile(name)
    await server._start_compatibility_services(None)
    assert not hasattr(server, 'transport') and not hasattr(server, 'executor')
    with pytest.raises(RuntimeError, match='PROFILE_UNSUPPORTED'):
        await server._handle_operation_request('unused', None, {})


@pytest.mark.asyncio
@pytest.mark.parametrize('name,enabled', [('managed-tensor-v1', False), ('model-v1', True), ('compatibility', True)])
async def test_registration_workers_follow_profile_and_join_on_stop(monkeypatch, name, enabled):
    env = {}
    configure_launch_profile(name, env)
    install_environment(monkeypatch, env)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    server = DjinnServer(ServerConfig())
    try:
        assert server._registration_enabled is enabled
        assert bool(server._registration_workers) is enabled
        assert (server._registration_queue is not None) is enabled
        assert (server._registration_executor is not None) is enabled
    finally:
        await server._stop_registration_backend()
    assert not server._registration_workers
    assert server._registration_queue is server._registration_executor is None
