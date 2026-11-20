"""Dependency-only implicit restore, with whole-session explicit restore."""
from types import SimpleNamespace
import threading
import pytest
import torch

from djinn.core.operator_identity import identity_from_callable
from djinn.core.remote_tensor_contract import encode_tree
from djinn.server.remote_tensor_residency import RemoteTensorResidency


@pytest.fixture
def placement():
    runtime = SimpleNamespace(device='cpu', max_bytes=4096, max_handles=32, host_capacity_bytes=16384,
                              lock=threading.RLock(), sessions={}, shared={})
    resident = RemoteTensorResidency(runtime)
    value = torch.arange(16.).reshape(4,4)
    record = SimpleNamespace(handles={'x':('sx',value),'view':('sx',value[1:].t()),
                                      'y':('sy',torch.ones(4))},
                             versions={'sx':0,'sy':0}, idle=False)
    runtime.sessions['s'] = record
    resident.parked = {'sx','sy'}
    return resident, record


def node(args, outputs=None, kwargs=None):
    request = dict(operator=identity_from_callable(torch.ops.aten.add.Tensor).to_dict(),
                   args={'tuple':[{'tensor':args[0]}, {'tensor':args[1]}]},
                   kwargs={'dict':kwargs or {}})
    if outputs is not None:
        request['outputs'] = outputs
    return request


def test_view_resolves_backing_and_out_keyword_dependency(placement):
    resident, record = placement
    assert resident.dependency_storages(record,dict(op='materialize',handle='view')) == {'sx'}
    req = node(['view','x'],kwargs={'out':{'tensor':'y'}})
    req['operator'] = identity_from_callable(torch.ops.aten.add.out).to_dict()
    assert resident.dependency_storages(record,dict(req,op='execute')) == {'sx','sy'}


def test_group_collects_external_inputs_not_intermediate_names(placement):
    resident, record = placement
    request=dict(op='group',expected_versions=record.versions.copy(),nodes=[
        node(['view','x'],['group:a']), node(['group:a','x'],['group:b'])])
    assert resident.dependency_storages(record,request) == {'sx'}
    calls=[]
    resident.restore=lambda sid: calls.append(sid)
    resident.prepare(record,request)
    assert calls == ['sx']


@pytest.mark.parametrize('failure', ['forward','foreign','stale','duplicate','malformed'])
def test_invalid_group_refuses_before_any_restore(placement,failure):
    resident, record = placement
    request=dict(op='group',expected_versions=record.versions.copy(),nodes=[
        node(['view','x'],['group:a']),node(['group:a','x'],['group:b'])])
    if failure=='forward': request['nodes'][0]=node(['group:b','x'],['group:a'])
    if failure=='foreign': request['nodes'][1]=node(['foreign','x'],['group:b'])
    if failure=='stale': request['expected_versions']={'sx':1,'sy':0}
    if failure=='duplicate': request['nodes'][1]['outputs']=['group:a']
    if failure=='malformed': request['nodes'][1]['args']={'bogus':[]}
    calls=[]
    resident.restore=lambda sid: calls.append(sid)
    with pytest.raises((ValueError,KeyError)):
        resident.prepare(record,request)
    assert calls == [] and not record.idle


def test_explicit_restore_keeps_whole_session_semantics(placement):
    resident, record = placement
    calls=[]
    resident.restore=lambda sid: calls.append(sid)
    resident.prepare(record,dict(op='restore'))
    assert calls == ['sx','sy']


def test_upload_does_not_restore_existing_unrelated_state(placement):
    from djinn.core.remote_tensor_contract import validate_remote_upload
    resident, record = placement
    raw=torch.ones(4).numpy().tobytes()
    request=dict(op='upload',shape=[4],data=raw,immutable=False)
    assert resident.dependency_storages(record,request)==set()
    request['immutable']=True
    *_, key = validate_remote_upload(request, 1024)
    resident.parked.add(key)
    assert resident.dependency_storages(record,request)=={key}
    assert resident.needs_restore(record,request)
    request['shape']=[5]
    with pytest.raises(ValueError,match='upload'):
        resident.dependency_storages(record,request)


from tests.test_remote_tensor_rpc import worker
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession


@pytest.mark.parametrize('operation', ['materialize', 'execute', 'group'])
def test_wire_implicit_restore_leaves_unreferenced_backing_parked(worker, operation):
    with RemoteTensorSession(worker.address) as session:
        native = torch.arange(12.0).reshape(3, 4)
        x = session.tensor(native)
        alias = x.t()
        y = session.tensor(torch.ones(64))
        session.park()
        if operation == 'materialize':
            assert torch.equal(alias.materialize(), native.t())
        elif operation == 'execute':
            alias.add_(2)
            assert torch.equal(x.materialize(), native + 2)
        else:
            with session.group():
                alias.add_(2)
                result = alias.clone()
            assert torch.equal(result.materialize(), (native + 2).t())
        residency = worker.runtime.residency
        assert x.storage_id not in residency.parked
        assert y.storage_id in residency.parked
        record = worker.runtime.sessions[session.session_id]
        assert all(value.device.type == 'meta' for sid, value in record.handles.values()
                   if sid == y.storage_id)
        assert session.stats()['host_reserved_bytes'] == 256
        session.restore()
        assert not residency.parked
        assert torch.equal(y.materialize(), torch.ones(64))


def test_late_native_refusal_preserves_completed_selective_restore(worker):
    from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(2, 3))
        incompatible = session.tensor(torch.ones(4, 2))
        unrelated = session.tensor(torch.ones(8))
        session.park()
        with pytest.raises(RemoteTensorV2Error):
            torch.mm(x, incompatible)
        parked = worker.runtime.residency.parked
        assert x.storage_id not in parked and incompatible.storage_id not in parked
        assert unrelated.storage_id in parked
        assert x.remote_view.version == incompatible.remote_view.version == 0
        assert torch.equal(x.materialize(), torch.ones(2, 3))
        assert session.stats()['host_reserved_bytes'] == 32
