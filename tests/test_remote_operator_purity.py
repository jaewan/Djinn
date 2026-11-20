"""Schema syntax and contextual Device admission without payload allocation."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from djinn.core.operator_identity import identity_from_callable
from djinn.core.operator_semantics import bind_schema_call
from djinn.core.remote_tensor_contract import (
    ALLOWED, OPTIONAL_DEVICE_OPERATORS, REMOTE_CALL_POLICY,
    encode_tree, decode_tree, normalize_remote_operator_call, PHASE_RETAIN_SCHEMA,
)
from djinn.server.remote_region_cache import RegionMetadataCache, RegionCacheEntry, region_key
from djinn.server.remote_region_executor import build_region_executable
from djinn.server.remote_tensor_groups import _MetadataInterpreter, plan_output
from djinn.server.remote_tensor_runtime import TensorSession


def operator(name):
    function = torch.ops
    for component in name.split('.'):
        function = getattr(function, component)
    return function


def identity(function):
    return identity_from_callable(function).to_dict()


def call(name, device='omitted'):
    function = operator(name)
    args = ([4], 1) if name == 'aten.full.default' else (0, 4) if name == 'aten.arange.start' else ({'tensor': 'x'},)
    args = {'tuple': [value if isinstance(value, dict) else encode_tree(value, None) for value in args]}
    kwargs = {'dtype': {'dtype': 'float32'}}
    if device != 'omitted':
        kwargs['device'] = device
    return normalize_remote_operator_call(identity(function), args, {'dict': kwargs})


def test_exact_42_schema_census_and_default_binding():
    assert len(ALLOWED) == 42
    devices = set()
    for name in sorted(ALLOWED):
        function = operator(name)
        positional, keywords = [], {}
        for argument in function._schema.arguments:
            if str(argument.type) == 'Optional[Device]':
                devices.add(name)
            if not argument.has_default_value():
                # Syntax binding treats values as opaque; native semantic types
                # remain the meta operator's responsibility.
                if argument.kwarg_only:
                    keywords[argument.name] = None
                else:
                    positional.append(None)
        bound = bind_schema_call(function._schema, positional, keywords)
        assert set(bound) == {arg.name for arg in function._schema.arguments}
        _, args, kwargs = normalize_remote_operator_call(
            identity(function), {'tuple': positional}, {'dict': keywords})
        assert call_is_idempotent(function, args, kwargs)
    assert devices == OPTIONAL_DEVICE_OPERATORS
    assert not torch.cuda.is_initialized()


def call_is_idempotent(function, args, kwargs):
    return normalize_remote_operator_call(identity(function), args, kwargs) == (function, args, kwargs)


@pytest.mark.parametrize('args,kwargs', [
    ((1, 2, 3), {}), ((1, 2), {'self': 3}), ((1, 2), {'unknown': 3}),
    ((1,), {}), ((1, 2), {'out': 3}),
])
def test_binder_refuses_native_syntax_errors(args, kwargs):
    with pytest.raises(ValueError):
        bind_schema_call(torch.ops.aten.add.Tensor._schema, args, kwargs)


@pytest.mark.parametrize('name', sorted(OPTIONAL_DEVICE_OPERATORS))
@pytest.mark.parametrize('device', ['omitted', None, {'device': 'execution'}])
def test_device_defaults_are_canonical_and_meta_pure(name, device):
    function, args, kwargs = call(name, device)
    assert kwargs['dict']['device'] == {'device': 'execution'}
    value = torch.empty(4, device='meta')
    result = function(*decode_tree(args, lambda _: value, device='meta'),
                      **decode_tree(kwargs, lambda _: value, device='meta'))
    assert result.device.type == 'meta'
    assert result.dtype == torch.float32
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('name', sorted(OPTIONAL_DEVICE_OPERATORS))
@pytest.mark.parametrize('device', ['cpu', 'meta', 'cuda', 0, True, {'device': 'cpu'}, {'device': 0}, {'device': None}, {'device': 'execution', 'extra': 1}])
def test_device_literals_refuse_before_operator(name, device):
    with pytest.raises(ValueError):
        call(name, device)
    assert not torch.cuda.is_initialized()


def test_scalar_strings_remain_native_and_dtype_only_copy_preserved():
    _, args, _ = normalize_remote_operator_call(identity(torch.ops.aten.add.Scalar),
                                               {'tuple': [{'tensor': 'x'}, 'cpu']}, {'dict': {}})
    assert args['tuple'][1] == 'cpu'
    function, args, kwargs = normalize_remote_operator_call(identity(torch.ops.aten._to_copy.default),
        {'tuple': [{'tensor': 'x'}]}, {'dict': {'dtype': {'dtype': 'int64'}}})
    value = torch.empty(4, device='meta')
    result = function(*decode_tree(args, lambda _: value, device='meta'),
                      **decode_tree(kwargs, lambda _: value, device='meta'))
    assert result.device.type == 'meta' and result.dtype == torch.int64


@pytest.mark.parametrize('name', sorted(OPTIONAL_DEVICE_OPERATORS))
def test_cached_fx_uses_contextual_device_and_revision(name):
    function, args, kwargs = call(name)
    nodes = [dict(operator=identity(function), args=args, kwargs=kwargs, outputs=['group:y'])]
    region = dict(inputs=['x'], exports=['group:y'], guards=[], device='cpu', effect='functional')
    metadata = [SimpleNamespace(function=function, output_handles=1, output_bytes=16)]
    executable = build_region_executable(nodes, region, metadata,
        retained_output_backing_bytes=16, observation_bytes=16)
    assert executable.call_policy == REMOTE_CALL_POLICY
    result = _MetadataInterpreter(executable.module).run(torch.empty(4, device='meta'))
    assert result[0].device.type == 'meta'
    assert executable([torch.empty(4)])[0].device.type == 'cpu'
    key, charge = region_key(nodes, region)
    cache = RegionMetadataCache()
    cache.put(key, metadata, ir_bytes=charge, executable=executable)
    assert cache.get(key).executable is executable
    cache.entries[key] = (RegionCacheEntry(tuple(metadata), charge, executable, 'old-policy'), charge)
    assert cache.get(key) is None


def test_late_invalid_call_precedes_all_program_metadata_invocations():
    function, args, kwargs = call('aten.full.default')
    good = dict(operator=identity(function), args=args, kwargs=kwargs, outputs=['group:good'])
    bad = dict(good, kwargs={'dict': {'device': 'cpu'}}, outputs=['group:bad'])
    runtime = SimpleNamespace(max_bytes=1024, max_handles=256, device=torch.device('cpu'), worker_epoch='w')
    record = TensorSession(None, handles={'x': ('private:x', torch.empty(4, device='meta'))}, versions={'private:x': 0})
    request = dict(op='phase', terminal_placement='retain', phase_retain_schema=PHASE_RETAIN_SCHEMA,
                   retire_outputs=True, materialize_handle='x', materialize_bytes=16,
                   expected_versions={'private:x': 0}, nodes=[good, bad])
    invoked = []
    class Witness(TorchDispatchMode):
        def __torch_dispatch__(self, target, types, args=(), kwargs=None):
            if target is torch.ops.aten.full.default:
                invoked.append(target)
            return target(*args, **(kwargs or {}))
    with Witness(), pytest.raises(ValueError):
        plan_output(runtime, record, request)
    assert invoked == []


from tests.test_remote_tensor_rpc import worker  # noqa: E402,F401
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession  # noqa: E402
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error  # noqa: E402
from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan  # noqa: E402


@pytest.mark.parametrize('route', ['execute', 'group', 'phase', 'observe'])
def test_old_wire_raw_device_refuses_each_cold_route_before_launch(worker, route, monkeypatch):
    from djinn.frontend.core import remote_tensor_rpc as rpc
    responses = []
    exchange = rpc._exchange
    def capture(*args, **kwargs):
        response = exchange(*args, **kwargs)
        responses.append(response[0])
        return response
    monkeypatch.setattr(rpc, '_exchange', capture)
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(4.))
        function = torch.ops.aten.full.default
        node = dict(operator=identity(function), args={'tuple': [{'list': [4]}, 1.]},
                    kwargs={'dict': {'device': 'cpu'}}, outputs=['group:y'])
        fields = dict(node) if route == 'execute' else dict(nodes=[node], expected_versions=dict(session._versions))
        fields.pop('outputs', None)
        if route == 'phase':
            fields.update(materialize_handle=x.handle_id, materialize_bytes=16,
                          terminal_placement='park', retire_outputs=False)
        with pytest.raises(RemoteTensorV2Error, match='Device'):
            session._call(route, **fields)
        outcome = responses[-1]
        assert outcome['commit_state'] == 'uncommitted'
        assert outcome['completion_state'] == 'not_launched'
        assert outcome['placement_state'] == 'unchanged'
        if route == 'execute':
            assert outcome['request_consumed'] is False
            assert session._ambiguous
        assert worker.runtime.executions == 0
        # Early syntax admission may refuse without consuming the request. The
        # client conservatively fences that legacy wire attempt; server backing
        # must remain untouched regardless of sequence consumption policy.
        with worker.runtime.lock:
            assert worker.runtime.sessions[session.session_id].versions == session._versions
            assert torch.equal(worker.runtime.sessions[session.session_id].handles[x.handle_id][1],
                               torch.arange(4.))
    assert session.session_id not in worker.runtime.sessions
    assert worker.runtime.stats()['resident_tensor_bytes'] == 0


def test_public_eager_device_literal_refuses_before_send_and_preserves_sequence(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(4.))
        sequence, sent = session._sequence, session.bytes_sent
        with pytest.raises(RemoteTensorV2Error, match='Device'):
            session.execute(torch.ops.aten.ones_like.default, (x,), {'device': 'cpu'})
        assert session._sequence == sequence and session.bytes_sent == sent
        assert not session._ambiguous
        assert worker.runtime.executions == 0
        assert torch.equal(x.materialize(), torch.arange(4.))


def test_contextual_defaults_across_eager_group_phase_observe_and_many(worker):
    worker.runtime.region_executor = 'fx'
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(4.))
        assert torch.equal(torch.ones_like(x).materialize(), torch.ones(4))
        assert x.to(dtype=torch.int64).materialize().dtype == torch.int64
        with session.group():
            grouped = torch.ones_like(x)
        assert torch.equal(grouped.materialize(), torch.ones(4))
        with session.phase(x, terminal_placement='retain') as phase:
            torch.ones_like(x)
        assert torch.equal(phase.materialized, torch.arange(4.))
        def program(value):
            # Both factories omit Device. Capture must still produce only meta
            # tensors, while cold and cached worker execution use its device.
            return value + torch.full([4], 2.) + torch.arange(0, 4, dtype=torch.float32)
        plan = RemoteTensorPlan.capture(session, program, x)
        expected = torch.arange(4.) * 2 + 2
        assert torch.equal(plan.observe(session, x), expected)
        assert torch.equal(plan.observe(session, x), expected)
        outputs = plan.observe_many(session, [(x,), (x,)])
        assert all(torch.equal(value, expected) for value in outputs)


@pytest.mark.parametrize('name', ['aten.ones_like.default', 'aten._to_copy.default'])
def test_tensor_derived_device_defaults_refuse_wrong_tier_execution_input(name):
    from djinn.server.remote_tensor_runtime import RemoteTensorRuntime
    function, args, kwargs = call(name)
    record = SimpleNamespace(handles={'x': ('private:x', torch.empty(4, device='meta'))}, versions={})
    runtime = SimpleNamespace(device=torch.device('cpu'))
    with pytest.raises(ValueError, match='execution device'):
        RemoteTensorRuntime._prepare(runtime, record,
            dict(op='execute', operator=identity(function), args=args, kwargs=kwargs))
