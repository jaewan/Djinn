"""Adversarial deployment boundaries: refusal precedes decoding and ownership."""
import copy
import struct

import pytest

from djinn.core.deployment_profile import configured_profile, configure_launch_profile
from djinn.core.secure_serializer import SecureSerializer
from djinn.server.server import DjinnServer
from djinn.server.worker_supervisor import WorkerSupervisor
from djinn.wire.transport.protocol import MessageType, SubgraphReplyType
from tests.test_response_framing import Writer


def profile_environment(name, **settings):
    env = dict(settings)
    configure_launch_profile(name, env)
    return env


def test_model_placement_preset_has_model_v1_wire_routes_and_freezes_its_settings():
    env = profile_environment('model-v1-placement')
    profile = configured_profile(env)
    manifest = profile.manifest()
    assert manifest['name'] == 'model-v1' and manifest['serving_profile'] == 'model-v1-placement'
    assert manifest['placement_settings']['DJINN_PROBE_LAYER_KV'] == '1'
    assert manifest['placement_settings']['DJINN_MEMORY_WAIT_MS'] == '400'
    assert manifest['preparation_limits'] == dict(slots=4, window_bytes=4 << 30)
    profile.check_configuration(env)
    with pytest.raises(ValueError, match='configuration changed'):
        profile.check_configuration(dict(env, DJINN_PROBE_LAYER_KV='0'))
    with pytest.raises(ValueError, match='requires DJINN_MEMORY_WAIT_MS'):
        configure_launch_profile('model-v1-placement', {'DJINN_MEMORY_WAIT_MS': '0'})
    assert 'serving_profile' not in configured_profile(profile_environment('model-v1')).manifest()


def test_preparation_limits_are_configurable_positive_and_frozen():
    env = profile_environment('model-v1-placement', DJINN_PREPARATION_SLOTS='2',
                              DJINN_PREPARATION_WINDOW_BYTES='1048576')
    profile = configured_profile(env)
    assert profile.manifest()['preparation_limits'] == dict(slots=2, window_bytes=1048576)
    with pytest.raises(ValueError, match='configuration changed'):
        profile.check_configuration(dict(env, DJINN_PREPARATION_SLOTS='3'))
    with pytest.raises(ValueError, match='positive'):
        configure_launch_profile('model-v1-placement', {'DJINN_PREPARATION_WINDOW_BYTES': '0'})


def install_environment(monkeypatch, env):
    for key in (
        'DJINN_DEPLOYMENT_PROFILE', 'DJINN_REQUEST_LIFETIME_V1',
        'DJINN_REMOTE_TENSOR', 'DJINN_SERIALIZE_GPU_EXECUTION',
        'DJINN_REMOTE_REGION_EXECUTOR', 'DJINN_REMOTE_REGION_PLAN_CACHE',
        'DJINN_REMOTE_TENSOR_MAX_BYTES', 'DJINN_REMOTE_REGION_TEMPORARY_BYTES',
        'DJINN_CPU_DECODE_COHORT', 'DJINN_CUDA_DECODE_COHORT',
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)


class HeaderOnly:
    def __init__(self, opcode, *, supervisor=False):
        self.frame = bytes([opcode]) + (struct.pack('>Q', 1 << 40) if supervisor else b'')
        self.reads = []

    async def readexactly(self, size):
        self.reads.append(size)
        assert self.reads == [len(self.frame)], 'refused route attempted to read its body'
        return self.frame


def decode_refusal(writer, opcode):
    frame = bytes(writer.transport.delivered)
    if opcode == MessageType.EXECUTE_SUBGRAPH:
        assert frame[0] == SubgraphReplyType.ERROR
        assert len(frame) == 5 + int.from_bytes(frame[1:5], 'big')
        assert b'PROFILE_UNSUPPORTED' in frame[5:]
        return
    assert frame[0] == MessageType.ERROR
    assert len(frame) == 9 + int.from_bytes(frame[1:9], 'big')
    assert SecureSerializer.deserialize_response(frame[9:])['code'] == 'PROFILE_UNSUPPORTED'


DENIED_ROUTES = [
    ('managed-tensor-v1', opcode) for opcode in (
        MessageType.EXECUTE_MODEL, MessageType.REGISTER_MODEL,
        MessageType.INIT_MODEL, MessageType.CLOSE_SESSION,
        MessageType.EXECUTE_SUBGRAPH, MessageType.EXECUTE_STATE_PROGRAM,
        MessageType.TENSOR_PROCESS_ADOPT, MessageType.CACHE_QUERY,
    )
] + [('model-v1', opcode) for opcode in (
    MessageType.REMOTE_TENSOR, MessageType.REMOTE_TENSOR_RENEW,
    MessageType.EXECUTE_SUBGRAPH, MessageType.PERSIST_STATE,
)]


@pytest.mark.asyncio
@pytest.mark.parametrize('name,opcode', DENIED_ROUTES)
async def test_worker_profile_refuses_before_body_or_dispatch(monkeypatch, name, opcode):
    env = profile_environment(name)
    install_environment(monkeypatch, env)
    server = object.__new__(DjinnServer)
    server._deployment_profile = configured_profile(env)
    dispatched = []

    async def dispatch(*args):
        dispatched.append(args)
        return False

    server._handle_message_type_protocol = dispatch
    server._handle_execute_subgraph_raw = dispatch
    server._handle_cache_query_raw = dispatch
    reader, writer = HeaderOnly(opcode), Writer()
    await server._handle_connection(reader, writer)
    assert dispatched == []
    assert reader.reads == [1]
    decode_refusal(writer, opcode)
    assert not hasattr(server, '_remote_tensor_runtime')


@pytest.mark.asyncio
@pytest.mark.parametrize('name,opcode', DENIED_ROUTES)
async def test_supervisor_profile_refuses_before_reservation_or_generation(monkeypatch, name, opcode):
    env = profile_environment(name)
    install_environment(monkeypatch, env)
    supervisor = WorkerSupervisor(public_host='127.0.0.1', public_port=0, child_arguments=[])
    generations = []

    async def forbidden():
        generations.append(True)
        raise AssertionError('refused request tried to start a worker')

    monkeypatch.setattr(supervisor, 'ensure_generation', forbidden)
    reader, writer = HeaderOnly(opcode, supervisor=True), Writer()
    await supervisor._handle_connection(reader, writer)
    assert generations == []
    assert reader.reads == [9]
    assert supervisor.request_budget.used == supervisor.response_budget.used == supervisor.control_budget.used == 0
    decode_refusal(writer, opcode)


@pytest.mark.asyncio
@pytest.mark.parametrize('expected', ['compatibility', 'model-v1', '', 1, False])
async def test_wrong_open_profile_cannot_create_runtime_or_session(monkeypatch, expected):
    env = profile_environment('managed-tensor-v1')
    install_environment(monkeypatch, env)
    server = object.__new__(DjinnServer)
    server._deployment_profile = configured_profile(env)
    manager_calls = []

    def manager():
        manager_calls.append(True)
        raise AssertionError('mismatched profile attempted session authority')

    monkeypatch.setattr('djinn.server.session_manager.get_session_manager', manager)
    result = await server._handle_remote_tensor(dict(op='open', expected_profile=expected))
    assert result['code'] == 'PROFILE_MISMATCH'
    assert manager_calls == []
    assert not hasattr(server, '_remote_tensor_runtime')


def test_manifest_uses_frozen_custom_environment(monkeypatch):
    env = profile_environment('managed-tensor-v1',
        DJINN_REMOTE_TENSOR_MAX_BYTES=str(64 << 20),
        DJINN_REMOTE_REGION_EXECUTOR='fx',
        DJINN_REMOTE_REGION_TEMPORARY_BYTES=str(32 << 20))
    install_environment(monkeypatch, env)
    profile = configured_profile(env)
    before = copy.deepcopy(profile.manifest())
    monkeypatch.setenv('DJINN_REMOTE_TENSOR_MAX_BYTES', str(128 << 20))
    monkeypatch.setenv('DJINN_REMOTE_REGION_TEMPORARY_BYTES', str(64 << 20))
    assert profile.manifest() == before
    independently_configured = configured_profile(env).manifest()
    assert independently_configured['remote_tensor']['max_bytes'] == 64 << 20
    assert independently_configured['remote_tensor']['region_temporary_bytes'] == 32 << 20


@pytest.mark.parametrize('executor,cache_enabled,expected', [
    ('off', '1', False), ('fx', '0', False), ('fx', '1', True),
])
def test_manifest_observe_many_requires_executable_cache(monkeypatch, executor, cache_enabled, expected):
    env = profile_environment('managed-tensor-v1', DJINN_REMOTE_REGION_EXECUTOR=executor,
                              DJINN_REMOTE_REGION_PLAN_CACHE=cache_enabled)
    install_environment(monkeypatch, env)
    assert configured_profile(env).manifest()['remote_tensor']['observe_many'] is expected


def test_manifest_does_not_advertise_ingress_refused_chunking(monkeypatch):
    env = profile_environment('model-v1')
    install_environment(monkeypatch, env)
    routes = configured_profile(env).manifest()['routes']
    for opcode in (MessageType.REGISTER_MODEL_CHUNKED, MessageType.REGISTER_MODEL_CHUNK,
                   MessageType.REGISTER_MODEL_FINALIZE):
        assert routes[opcode.name]['disposition'] != 'enabled'


@pytest.mark.parametrize('setting,expected', [('0', 'full_forward'), ('1', 'prefix')])
def test_manifest_advertises_frozen_donor_contract(setting, expected):
    env = profile_environment('model-v1', DJINN_DONOR_PREFIX_ENABLED=setting)
    profile = configured_profile(env)
    assert profile.manifest()['continuation']['donor_execution'] == expected
    env['DJINN_DONOR_PREFIX_ENABLED'] = '1' if setting == '0' else '0'
    with pytest.raises(ValueError, match='configuration changed'):
        profile.check_configuration(env)


@pytest.mark.asyncio
async def test_frozen_model_profile_cannot_silently_switch_to_legacy(monkeypatch):
    env = profile_environment('model-v1')
    install_environment(monkeypatch, env)
    server = object.__new__(DjinnServer)
    server._deployment_profile = configured_profile(env)
    dispatched = []

    async def dispatch(*args):
        dispatched.append(args)
        return False

    server._handle_message_type_protocol = dispatch
    monkeypatch.setenv('DJINN_REQUEST_LIFETIME_V1', '0')
    reader, writer = HeaderOnly(MessageType.EXECUTE_MODEL), Writer()
    await server._handle_connection(reader, writer)
    assert dispatched == [], 'named V1 profile dispatched after authority flags changed'
    response = SecureSerializer.deserialize_response(bytes(writer.transport.delivered)[9:])
    assert response['status'] == 'error'
    assert reader.reads == [1]


def test_rejected_launch_is_atomic_for_caller_environment():
    env = {'DJINN_REQUEST_LIFETIME_V1': '0', 'UNRELATED': 'preserved'}
    before = dict(env)
    with pytest.raises(ValueError):
        configure_launch_profile('managed-tensor-v1', env)
    assert env == before


@pytest.mark.parametrize('manifest', [None, {}, {'schema': 'future', 'name': 'managed-tensor-v1'},
                                      {'schema': 'djinn.deployment-profile/1', 'name': 'compatibility'}])
def test_explicit_client_profile_rejects_missing_or_wrong_ack(monkeypatch, manifest):
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
    calls = []

    def exchange(self, operation, **fields):
        calls.append((operation, fields))
        return dict(deployment_profile=manifest)

    monkeypatch.setattr(RemoteTensorSession, '_call', exchange)
    with pytest.raises(RemoteTensorV2Error, match='deployment profile'):
        RemoteTensorSession('unused:1', expected_profile='managed-tensor-v1')
    assert len(calls) == 1
    assert calls[0][0] == 'open'
    assert calls[0][1]['expected_profile'] == 'managed-tensor-v1'


def test_unpinned_client_does_not_require_deployment_manifest(monkeypatch):
    from types import SimpleNamespace
    from djinn.core.remote_tensor_contract import SCHEMA, RENEWAL_SCHEMA, CLOSE_SCHEMA, MAX_BYTES
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
    calls, registered, removed = [], [], []
    renewer = SimpleNamespace(interval_seconds=10, rpc_timeout_seconds=4,
        register_exact=lambda key, endpoint, **kwargs: registered.append(key),
        unregister_exact=lambda key: removed.append(key))
    monkeypatch.setattr('djinn.core.session_lease.get_session_lease_renewer', lambda: renewer)

    def exchange(self, operation, **fields):
        calls.append((operation, fields))
        return dict(schema=SCHEMA, max_bytes=MAX_BYTES, region_temporary_bytes=0,
                    token='token', worker_epoch='worker', execution_device='cpu',
                    renewal_schema=RENEWAL_SCHEMA, close_schema=CLOSE_SCHEMA, lease_timeout_seconds=30)

    monkeypatch.setattr(RemoteTensorSession, '_call', exchange)
    session = RemoteTensorSession('unused:1')
    assert session.deployment_profile is None
    assert len(calls) == 1 and calls[0][0] == 'open'
    assert 'expected_profile' not in calls[0][1]
    assert len(registered) == 1
    session.close()
    assert removed == registered


@pytest.mark.asyncio
@pytest.mark.parametrize('name,opcode', [
    ('model-v1', MessageType.EXECUTE_MODEL),
    ('managed-tensor-v1', MessageType.REMOTE_TENSOR),
    ('managed-tensor-v1', MessageType.EXECUTE_SUBGRAPH),
])
async def test_supervisor_configuration_drift_is_typed_without_fencing(monkeypatch, name, opcode):
    env = profile_environment(name)
    install_environment(monkeypatch, env)
    supervisor = WorkerSupervisor(public_host='127.0.0.1', public_port=0, child_arguments=[])
    incumbent = object()
    supervisor._generation = incumbent
    dispatched, fenced = [], []

    async def dispatch():
        dispatched.append(True)
        return incumbent

    async def fence(*args, **kwargs):
        fenced.append(True)

    monkeypatch.setattr(supervisor, 'ensure_generation', dispatch)
    monkeypatch.setattr(supervisor, 'fence_generation', fence)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '0')
    reader, writer = HeaderOnly(opcode, supervisor=True), Writer()
    await supervisor._handle_connection(reader, writer)
    frame = bytes(writer.transport.delivered)
    if opcode == MessageType.EXECUTE_SUBGRAPH:
        assert frame[0] == SubgraphReplyType.ERROR
        assert len(frame) == 5 + int.from_bytes(frame[1:5], 'big')
        assert b'PROFILE_CONFIGURATION_CHANGED' in frame[5:]
    else:
        assert frame[0] == MessageType.ERROR
        assert len(frame) == 9 + int.from_bytes(frame[1:9], 'big')
        assert SecureSerializer.deserialize_response(frame[9:])['code'] == 'PROFILE_CONFIGURATION_CHANGED'
    assert not dispatched and not fenced
    assert supervisor.generation is incumbent
    assert reader.reads == [9]
    assert supervisor.request_budget.used == supervisor.response_budget.used == supervisor.control_budget.used == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('opcode', [MessageType.EXECUTE_MODEL, MessageType.EXECUTE_SUBGRAPH])
async def test_private_worker_drift_preserves_route_reply_framing(monkeypatch, opcode):
    env = profile_environment('model-v1')
    install_environment(monkeypatch, env)
    server = object.__new__(DjinnServer)
    server._deployment_profile = configured_profile(env)
    monkeypatch.setenv('DJINN_REQUEST_LIFETIME_V1', '0')
    reader, writer = HeaderOnly(opcode), Writer()
    await server._handle_connection(reader, writer)
    frame = bytes(writer.transport.delivered)
    if opcode == MessageType.EXECUTE_SUBGRAPH:
        assert frame[0] == SubgraphReplyType.ERROR
        assert len(frame) == 5 + int.from_bytes(frame[1:5], 'big')
        assert b'PROFILE_CONFIGURATION_CHANGED' in frame[5:]
    else:
        assert frame[0] == MessageType.ERROR
        assert len(frame) == 9 + int.from_bytes(frame[1:9], 'big')
        assert SecureSerializer.deserialize_response(frame[9:])['code'] == 'PROFILE_CONFIGURATION_CHANGED'
    assert reader.reads == [1]
    assert not hasattr(server, '_request_budget')


def test_require_named_profile_refuses_compatibility_at_startup():
    # ARCHITECTURE_20261130 step 1: evaluation runs set this so a missing or
    # wrong profile cannot silently fall back to the legacy request routes.
    import pytest as _pytest
    from djinn.core.deployment_profile import REQUIRE_NAMED_ENV
    with _pytest.raises(ValueError, match="refuses the compatibility profile"):
        configured_profile({REQUIRE_NAMED_ENV: "1"})
    with _pytest.raises(ValueError, match="refuses the compatibility profile"):
        configured_profile({REQUIRE_NAMED_ENV: "1", "DJINN_DEPLOYMENT_PROFILE": "compatibility"})
    named = configured_profile({REQUIRE_NAMED_ENV: "1", "DJINN_DEPLOYMENT_PROFILE": "model-v1",
                                "DJINN_REQUEST_LIFETIME_V1": "1"})
    assert named.name == "model-v1" and named.manifest()["name"] == "model-v1"
    assert configured_profile({}).name == "compatibility"     # default unchanged without the flag
