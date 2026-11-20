"""Architecture probe over real framed CPU RPC; no production endpoint changes."""
from dataclasses import replace
import os
import pytest
import torch
from tests import test_remote_tensor_rpc as rpc_tests
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from OSDI_Evaluation.architecture_hypotheses.managed_region_probe import Outputs,RegionFailure,run_region


@pytest.fixture
def worker(monkeypatch):
    if os.environ.get('DJINN_REGION_PROBE_CUDA')=='1':
        original=rpc_tests.RemoteTensorRuntime
        monkeypatch.setattr(rpc_tests,'RemoteTensorRuntime',lambda manager,device:original(manager,'cuda:0'))
    yield from rpc_tests.worker.__wrapped__(monkeypatch)


def test_escape_alias_snapshot_and_physical_retirement(worker,monkeypatch):
    with RemoteTensorSession(worker.address) as s:
        x=s.tensor(torch.arange(1024.))
        leaked=[];published=[];calls=[]
        original=s._call
        def observe(op,**fields):
            calls.append(op);response=original(op,**fields)
            if op=='group':published.append(worker.runtime.stats())
            return response
        monkeypatch.setattr(s,'_call',observe)
        def program(x):
            base=x+1;temporary=base*2;alias=base[1:3];score=temporary.sum()
            leaked.extend([base,temporary,score])
            return Outputs(retain={'alias':alias},observe=score)
        result=run_region(s,program,x)
        assert calls==['group','materialize','release']
        assert published[0]['unique_tensor_bytes']==12292
        assert worker.runtime.stats()['unique_tensor_bytes']==8192
        assert s.stats()['handles']==2
        assert result.observe.item()==1049600
        for value in leaked:
            with pytest.raises(RemoteTensorV2Error):_ = value.remote_view
        alias=result.retain['alias']
        s.release(x)
        s.park()
        assert torch.equal(alias.materialize(),torch.tensor([2.,3.]))
        assert worker.runtime.stats()['unique_tensor_bytes']==4096
        alias.add_(10)
        assert result.observe.item()==1049600
        s.release(alias)
        assert worker.runtime.stats()['unique_tensor_bytes']==0


def test_repeated_lifetimes_bound_backing_not_only_handles(worker):
    with RemoteTensorSession(worker.address) as s:
        x=s.tensor(torch.ones(8))
        def program(x):
            tmp=x+2
            return Outputs(observe=(tmp*3).sum())
        for _ in range(20):
            assert run_region(s,program,x).observe.item()==72
            assert s.stats()['handles']==1
            assert worker.runtime.stats()['unique_tensor_bytes']==32


def test_alias_of_existing_input_is_not_retired(worker):
    with RemoteTensorSession(worker.address) as s:
        x=s.tensor(torch.ones(4));alias=x[:2]
        def program(x):
            x.add_(2)
            return Outputs(retain=x,observe=x.sum())
        result=run_region(s,program,x)
        assert result.retain is x and result.observe.item()==12
        assert torch.equal(alias.materialize(),torch.full((2,),3.))
        assert s.stats()['handles']==2


def test_shared_owner_and_private_result(worker):
    a=RemoteTensorSession(worker.address);b=RemoteTensorSession(worker.address)
    try:
        w,cap=a.publish_immutable(torch.ones(8));other=b.attach_shared(cap)
        result=run_region(b,lambda x:Outputs(retain=x+2),other)
        a.close()
        assert torch.equal(other.materialize(),torch.ones(8))
        assert torch.equal(result.retain.materialize(),torch.full((8,),3.))
    finally:a.close();b.close()
    assert worker.runtime.stats()['unique_tensor_bytes']==0


def test_known_late_failure_preserves_input_and_no_outputs(worker,monkeypatch):
    with RemoteTensorSession(worker.address) as s:
        x=s.tensor(torch.ones(4));original=worker.runtime._prepare;count=0
        def failing(record,request):
            nonlocal count
            prepared=original(record,request);count+=1
            if count==2:
                def operation():
                    prepared.operation();raise RuntimeError('late architecture probe failure')
                return replace(prepared,operation=operation)
            return prepared
        monkeypatch.setattr(worker.runtime,'_prepare',failing)
        def program(x):
            x.add_(2)
            return Outputs(retain=x*3)
        with pytest.raises(RegionFailure) as caught:run_region(s,program,x)
        assert caught.value.execution_committed is False and not caught.value.ambiguous
        assert caught.value.stage=='group' and 'late architecture' in str(caught.value.__cause__)
        monkeypatch.setattr(worker.runtime,'_prepare',original)
        assert torch.equal(x.materialize(),torch.ones(4))
        assert worker.runtime.stats()['unique_tensor_bytes']==16


def test_peak_admission_cannot_use_only_selected_result(worker):
    with RemoteTensorSession(worker.address) as s:
        x=s.tensor(torch.ones(4));worker.runtime.max_bytes=40
        def program(x):
            x.add_(1)  # Original16 + shadow16 fit; another output16 does not.
            return Outputs(observe=x.clone().sum())
        with pytest.raises(RegionFailure) as caught:run_region(s,program,x)
        assert caught.value.execution_committed is False
        assert caught.value.stage=='group' and 'quota' in str(caught.value.__cause__)
        assert torch.equal(x.materialize(),torch.ones(4))
        assert worker.runtime.stats()['unique_tensor_bytes']==16


def test_lost_group_receipt_no_cleanup_or_replay(worker,monkeypatch):
    from djinn.core.secure_serializer import SecureSerializer
    s=RemoteTensorSession(worker.address);x=s.tensor(torch.ones(4));calls=[]
    original_call=s._call;original_decode=SecureSerializer.deserialize_response
    def call(op,**fields):calls.append(op);return original_call(op,**fields)
    def corrupt(payload):
        response=original_decode(payload)
        if response.get('group_committed'):return dict(status='error',message='lost commit classification')
        return response
    monkeypatch.setattr(s,'_call',call);monkeypatch.setattr(SecureSerializer,'deserialize_response',corrupt)
    def program(x):
        x.add_(1);return Outputs(observe=x.sum())
    with pytest.raises(RegionFailure) as caught:run_region(s,program,x)
    assert caught.value.execution_committed is None and caught.value.ambiguous
    assert calls==['group']
    assert torch.equal(worker.runtime.sessions[s.session_id].handles[x.handle_id][1].cpu(),torch.full((4,),2.))
    s.close()
    assert worker.runtime.stats()['unique_tensor_bytes']==0


def test_lost_observation_receipt_reports_prior_commit(worker,monkeypatch):
    from djinn.core.secure_serializer import SecureSerializer
    s=RemoteTensorSession(worker.address);x=s.tensor(torch.ones(4));calls=[]
    original_call=s._call;original_decode=SecureSerializer.deserialize_response
    def call(op,**fields):calls.append(op);return original_call(op,**fields)
    def corrupt(payload):
        response=original_decode(payload)
        if 'data' in response and 'shape' in response:
            return dict(status='error',message='lost output classification')
        return response
    monkeypatch.setattr(s,'_call',call);monkeypatch.setattr(SecureSerializer,'deserialize_response',corrupt)
    def program(x):
        x.add_(1);return Outputs(observe=x.sum())
    with pytest.raises(RegionFailure) as caught:run_region(s,program,x)
    assert caught.value.execution_committed is True and caught.value.ambiguous
    assert caught.value.stage=='observe' and calls==['group','materialize']
    assert torch.equal(worker.runtime.sessions[s.session_id].handles[x.handle_id][1].cpu(),torch.full((4,),2.))
    s.close()


def test_lost_retirement_receipt_leaves_no_replay_authority(worker,monkeypatch):
    from djinn.core.secure_serializer import SecureSerializer
    s=RemoteTensorSession(worker.address);x=s.tensor(torch.ones(4));calls=[]
    original_call=s._call;original_decode=SecureSerializer.deserialize_response
    def call(op,**fields):calls.append(op);return original_call(op,**fields)
    def corrupt(payload):
        response=original_decode(payload)
        if 'released' in response:return dict(status='error',message='lost release classification')
        return response
    monkeypatch.setattr(s,'_call',call);monkeypatch.setattr(SecureSerializer,'deserialize_response',corrupt)
    with pytest.raises(RegionFailure) as caught:run_region(s,lambda x:Outputs(observe=(x+1).sum()),x)
    assert caught.value.execution_committed is True and caught.value.ambiguous
    assert caught.value.stage=='retire' and calls==['group','materialize','release']
    # Worker release completed, but client cannot infer this from its bad reply.
    assert len(worker.runtime.sessions[s.session_id].handles)==1
    with pytest.raises(RemoteTensorV2Error,match='ambiguous'):x.materialize()
    s.close()
    assert worker.runtime.stats()['unique_tensor_bytes']==0


def test_serialized_supported_region_binds_existing_owned_handles(worker,tmp_path):
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.utils import _pytree
    from OSDI_Evaluation.architecture_hypotheses.probe_cuda_regions import save_graph,load_graph
    def program(x):
        temporary=x+1
        return dict(retain=temporary.view(2,4),observe=temporary.sum())
    native_input=torch.arange(8.)
    graph=make_fx(program,tracing_mode='fake')(native_input)
    if not hasattr(graph,'_in_spec'):
        graph._in_spec=_pytree.tree_structure((native_input,))
        graph._out_spec=_pytree.tree_structure(program(native_input))
        # With no pytree codegen, output is already a dict rather than flat leaves.
        for node in graph.graph.nodes:
            if node.op=='output':node.args=(tuple(_pytree.tree_leaves(node.args[0])),)
    path=tmp_path/'region.json'
    save_graph(graph,path,torch,_pytree)
    region=load_graph(path,torch,_pytree)
    with RemoteTensorSession(worker.address) as s:
        x=s.tensor(native_input)
        result=run_region(s,lambda value:Outputs(**region(value)),x)
        assert torch.equal(result.retain.materialize(),program(native_input)['retain'])
        assert result.observe.item()==36
        assert s.stats()['handles']==2
        assert worker.runtime.stats()['unique_tensor_bytes']==64


def test_stale_declared_output_aborts_before_mutation_dispatch(worker):
    with RemoteTensorSession(worker.address) as s:
        x=s.tensor(torch.ones(4));stale=s.tensor(torch.zeros(4));s.release(stale)
        before=s.stats()['executions']
        def program(x):
            x.add_(1)
            return Outputs(retain=stale)
        with pytest.raises(RegionFailure) as caught:run_region(s,program,x)
        assert caught.value.stage=='capture' and caught.value.execution_committed is False
        assert 'live region reference' in str(caught.value.__cause__)
        assert s.stats()['executions']==before
        assert torch.equal(x.materialize(),torch.ones(4))
