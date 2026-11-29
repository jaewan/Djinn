"""Regressions for the 2026-09-10 critical frontend audit, using real APIs."""
from __future__ import annotations
import asyncio
import threading

import pytest
import torch
import djinn
from djinn.frontend.core.lazy_tensor import LazyTensor
from djinn.frontend.core.legacy_contract import UnsupportedLegacyTensorError
from djinn.frontend.core.graph_builder import get_global_builder
from djinn.frontend.core.capture import capture
from djinn.frontend.graph.subgraph_cache import SubgraphCache
from djinn.frontend.graph.smart_subgraph_builder import SmartSubgraphBuilder, FragmentationConfig
from djinn.server.executor import SimpleExecutor
from djinn.server.graph_cache import GraphCache, RWLock


def lt(op, inputs, shape, dtype=torch.float32, kwargs=None):
    return LazyTensor(op, inputs, kwargs or {}, shape=torch.Size(shape), dtype=dtype, device='cpu')


def leaf(value):
    return lt('aten::clone', [value], value.shape, value.dtype)


def test_graph_cache_never_reuses_bound_inputs_or_kwargs():
    cache = SubgraphCache()
    builder = SmartSubgraphBuilder(FragmentationConfig(prefer_local_compute=False))
    first = lt('aten::add.Tensor', [torch.tensor([1.]), torch.tensor([2.])], [1])
    second = lt('aten::add.Tensor', [torch.tensor([10.,20.]), torch.tensor([20.,30.])], [2], kwargs={'alpha':2})
    g1 = cache.get_or_build(first,builder)
    g2 = cache.get_or_build(second,builder)
    assert g1 is not g2 and g2.output_tensor is second
    assert g2.operations[0].kwargs == {'alpha':2}
    assert SimpleExecutor().execute_subgraph(g2.output_tensor).tolist() == [50.,80.]
    assert cache.get_stats()['entries'] == 0


def test_simple_executor_preserves_promotion_and_values():
    a = torch.tensor([1.],dtype=torch.float32)
    b = torch.tensor([16777217.],dtype=torch.float64)
    # Deliberately inaccurate frontend dtype may not coerce the native result.
    value = lt('aten::add.Tensor',[a,b],[1],torch.float32)
    out = SimpleExecutor().execute_subgraph(value)
    assert out.dtype == torch.float64
    assert torch.equal(out, a+b)
    nested = lt('aten::mul.Tensor',[value,torch.tensor([2.],dtype=torch.float64)],[1],torch.float32)
    assert torch.equal(SimpleExecutor().execute_subgraph(nested),(a+b)*2)


def test_simple_executor_preserves_native_error():
    a=torch.ones(2,2); b=a.double()
    with pytest.raises(RuntimeError) as native:
        torch.mm(a,b)
    with pytest.raises(type(native.value)) as actual:
        SimpleExecutor().execute_subgraph(lt('aten::mm',[a,b],[2,2]))
    assert type(actual.value) is type(native.value)
    assert str(actual.value) == str(native.value)


@pytest.mark.parametrize('call', [lambda x:x.add_(2), lambda x:torch.add(x,x,out=x),
                                 lambda x:torch.ops.aten.add_.Tensor(x,2),
                                 lambda x:x.__setitem__(0,2)])
def test_mutation_is_refused_before_any_effect(call):
    source=torch.arange(4.)
    x=leaf(source)
    with pytest.raises(UnsupportedLegacyTensorError,match='mutation/alias'):
        call(x)
    assert torch.equal(SimpleExecutor().execute_subgraph(x),source)
    assert source.tolist()==[0.,1.,2.,3.]


@pytest.mark.parametrize('view', [lambda x:x.transpose(0,1), lambda x:x[:,1:],
                                  lambda x:x[:1,:].expand(3,3)])
def test_view_layout_metadata_matches_native(view):
    native=torch.arange(6.).reshape(2,3)
    actual=view(leaf(native)); wanted=view(native)
    assert actual.shape==wanted.shape
    assert actual.stride()==wanted.stride()
    assert actual.storage_offset()==wanted.storage_offset()
    assert actual.is_contiguous()==wanted.is_contiguous()


def test_unsupported_layout_refuses_instead_of_fabricating():
    value=lt('aten::nonzero',[torch.ones(2)],[2,1],torch.int64)
    with pytest.raises(UnsupportedLegacyTensorError,match='exact layout'):
        value.stride()


def test_autograd_is_explicitly_outside_legacy_contract():
    with pytest.raises(UnsupportedLegacyTensorError,match='autograd'):
        LazyTensor.ones(2,requires_grad=True)
    with pytest.raises(UnsupportedLegacyTensorError,match='grad-enabled'):
        leaf(torch.ones(2,requires_grad=True))
    with torch.no_grad():
        x=leaf(torch.ones(2,requires_grad=True))
    assert not x.requires_grad


def test_sibling_tasks_do_not_share_graph_roots():
    parent=get_global_builder()
    async def run():
        first_ready=asyncio.Event(); second_ready=asyncio.Event()
        async def first():
            x=leaf(torch.tensor([1.]))
            first_ready.set(); await second_ready.wait()
            assert get_global_builder().root_tensor is x
            return get_global_builder()
        async def second():
            await first_ready.wait()
            x=leaf(torch.tensor([2.]))
            second_ready.set()
            assert get_global_builder().root_tensor is x
            return get_global_builder()
        a,b=await asyncio.gather(first(),second())
        assert a is not b and a is not parent and b is not parent
    asyncio.run(run())


def test_nested_capture_owns_and_restores_builder(monkeypatch):
    # Isolate initialization only, never the capture/builder under test.
    monkeypatch.setattr('djinn.backend.runtime.initialization._ensure_async_init',lambda:None)
    with capture() as outer:
        x=leaf(torch.ones(2)); outer_builder=get_global_builder()
        with capture() as inner:
            y=leaf(torch.zeros(2)); inner_builder=get_global_builder()
            assert inner_builder is not outer_builder
        assert get_global_builder() is outer_builder
        assert outer_builder.root_tensor is x
    assert inner.captured_root is y and outer.captured_root is x


def test_writer_finishes_after_last_reader():
    lock=RWLock(); lock.acquire_read()
    entered=threading.Event(); acquired=threading.Event()
    def write():
        entered.set(); lock.acquire_write()
        try: acquired.set()
        finally: lock.release_write()
    thread=threading.Thread(target=write,daemon=True); thread.start()
    assert entered.wait(1)
    assert not acquired.wait(.03)
    lock.release_read(); thread.join(1)
    assert acquired.is_set() and not thread.is_alive()


def test_graph_capture_api_refuses_bound_plan_reuse():
    with pytest.raises(NotImplementedError,match='bound input/model'):
        GraphCache().get_or_capture(torch.nn.Identity(),torch.ones(2))


def test_local_materialization_uses_working_executor(monkeypatch):
    from djinn.server.optimizations.materialization_optimizer import MaterializationOptimizer, optimize_materialization_for_executor
    def forbidden(*args,**kwargs):
        raise AssertionError('local materialization attempted dead optimizer')
    monkeypatch.setattr(MaterializationOptimizer,'__init__',forbidden)
    x=leaf(torch.tensor([2.,3.]))
    result=lt('aten::mul.Tensor',[x,x],[2])._materialize_local()
    assert result.tolist()==[4.,9.]
    executor=SimpleExecutor(); original=executor._execute_recursive
    with pytest.raises(NotImplementedError): optimize_materialization_for_executor(executor)
    assert executor._execute_recursive == original


@pytest.mark.parametrize('options',[{}, {'use_cache':False,'use_blocks':False}])
def test_execute_model_invokes_once_preserves_hooks_inputs_and_error(options,monkeypatch):
    x=torch.arange(4.)
    def transfer_forbidden(*args,**kwargs):
        raise AssertionError('execute_model attempted a hidden device/dtype transfer')
    monkeypatch.setattr(torch.Tensor,'to',transfer_forbidden)
    monkeypatch.setattr(torch.Tensor,'cuda',transfer_forbidden)
    monkeypatch.setattr(torch.Tensor,'cpu',transfer_forbidden)
    class Once(torch.nn.Module):
        def __init__(self):super().__init__();self.calls=0
        def forward(self,value):
            assert value is x
            self.calls+=1
            return value+torch.ones(value.shape)
    model=Once(); events=[]; model.register_forward_hook(lambda *a:events.append('hook'))
    actual=djinn.execute_model(model,x,**options)
    assert torch.equal(actual,x+1) and model.calls==1 and events==['hook']
    assert x.device.type=='cpu'
    class Fails(Once):
        def forward(self,x):self.calls+=1;raise ValueError('native sentinel')
    model=Fails()
    with pytest.raises(ValueError,match='native sentinel'):djinn.execute_model(model,x,**options)
    assert model.calls==1


@pytest.mark.parametrize('options',[{'use_cache':True},{'use_blocks':True},{'use_cache':True,'use_blocks':True}])
def test_execute_model_refuses_unimplemented_flags_before_invocation(options):
    class Never(torch.nn.Module):
        def forward(self,x):raise AssertionError('must refuse before model call')
    with pytest.raises(NotImplementedError,match='cached graphs or block compilation'):
        djinn.execute_model(Never(),torch.ones(2),**options)


def test_configured_remote_does_not_fall_back_to_plain_model(monkeypatch):
    from djinn.backend.runtime.initialization import _runtime_state
    monkeypatch.setattr(_runtime_state,'server_address','uncontacted.example:1')
    class Never(torch.nn.Module):
        def forward(self,x):raise AssertionError('must not run locally')
    with pytest.raises(djinn.RemoteExecutionError,match='configured remote'):
        djinn.execute_model(Never(),torch.ones(2))


def test_execute_model_preserves_remote_wrapper_forward(monkeypatch):
    from djinn.frontend.core.model_loader_interceptor import DjinnModelWrapper
    from djinn.backend.runtime.initialization import _runtime_state
    monkeypatch.setattr(_runtime_state,'server_address','uncontacted.example:1')
    calls=[]
    class Wrapper(DjinnModelWrapper):
        def forward(self,x):calls.append(x);return 'remote sentinel'
    wrapped=Wrapper(torch.nn.Identity(),'test-only')
    x=torch.ones(2)
    assert djinn.execute_model(wrapped,x)=='remote sentinel'
    assert len(calls)==1 and calls[0] is x


def test_legacy_detach_is_distinct_and_retains_layout():
    value=leaf(torch.arange(6.).reshape(2,3)).transpose(0,1)
    detached=value.detach()
    assert detached is not value
    assert detached.stride()==value.stride()
    assert detached.storage_offset()==value.storage_offset()
    assert torch.equal(SimpleExecutor().execute_subgraph(detached),
                       SimpleExecutor().execute_subgraph(value))


@pytest.mark.parametrize('with_metadata', [False, True])
def test_optimizer_reports_grouping_without_fusion_or_registry_credit(with_metadata):
    from djinn.core.types import ExecutionPhase
    from djinn.server.subgraph_executor import SubgraphExecutor
    from djinn.server.performance_monitor import PerformanceMonitor
    from djinn.server.optimizations.fusion_compiler import SRGFusionCompiler
    from djinn.server.optimizations.optimization_executor import OptimizationExecutor

    operations = [
        {'op_id':10,'operation':'aten::add.Tensor','inputs':[1,2],'kwargs':{}},
        {'op_id':11,'operation':'aten::mul.Tensor','inputs':[10,2],'kwargs':{}},
        {'op_id':12,'operation':'aten::sub.Tensor','inputs':[11,1],'kwargs':{}},
    ]
    request = {'operations':operations,'output_id':12}
    if with_metadata:
        # Grouping by phase would place op 12 before its dependency, op 11.
        # These diagnostic blocks must never replace the actual operation order.
        request['semantic_metadata'] = {
            10:{'execution_phase':ExecutionPhase.LLM_PREFILL},
            11:{'execution_phase':ExecutionPhase.VISION_ENCODING},
            12:{'execution_phase':ExecutionPhase.LLM_PREFILL},
        }
    a=torch.tensor([1.,3.]); b=torch.tensor([2.,4.])
    inputs={'1':a,'2':b}; observed=[]

    class ObservedExecutor(SubgraphExecutor):
        def execute(self,subgraph_request,input_data,timeout=300.0):
            assert subgraph_request is request and input_data is inputs
            assert input_data['1'] is a and input_data['2'] is b
            return super().execute(subgraph_request,input_data,timeout)
        def _execute_operation(self,op_spec,*args,**kwargs):
            observed.append(op_spec['op_id'])
            return super()._execute_operation(op_spec,*args,**kwargs)

    class UnusedRegistry:
        async def check_and_register(self,**kwargs):
            raise AssertionError('no handle integration exists; lookup cannot save transfer')

    # Restrict the existing executor to CPU without initializing the GPU-only
    # optimization constructor. The real execute/dispatch path remains intact.
    executor=OptimizationExecutor.__new__(OptimizationExecutor)
    executor.executor=ObservedExecutor()
    executor.executor.device=torch.device('cpu')
    executor.registry=UnusedRegistry()
    executor.compiler=SRGFusionCompiler()
    executor.tensorrt_compiler=None; executor.tensorrt_cache={}
    executor.monitor=PerformanceMonitor()
    output,stats=asyncio.run(executor.execute(request,inputs,model_id='tiny-test'))
    assert torch.equal(output,(a+b)*b-a)
    assert observed==[10,11,12]
    assert stats.grouping_performed is with_metadata
    assert not stats.fusion_applied and not stats.registry_hit and not stats.tensorrt_used
    assert stats.registry_lookup_ms==0 and stats.fusion_grouping_ms>=0
    hit,returned=asyncio.run(executor._check_registry('tiny-test',inputs,0))
    assert not hit and returned is inputs
    metrics=executor.get_metrics()
    assert metrics['registry']['bytes_saved_total']==0
    assert metrics['registry']['total_hits']==metrics['registry']['total_misses']==0
    assert metrics['end_to_end']['requests_with_fusion']==0
    assert metrics['end_to_end']['baseline_latency']['samples']==1
    assert metrics['end_to_end']['optimized_latency']['samples']==0
    assert metrics['end_to_end']['speedup_p50'] is None


@pytest.mark.parametrize('baseline,optimized', [([],[]),([4.],[]),([],[2.]),([4.],[0.])])
def test_monitor_does_not_invent_speedup_without_a_valid_comparison(baseline,optimized):
    from djinn.server.performance_monitor import PerformanceMonitor
    monitor=PerformanceMonitor()
    for sample in baseline: monitor.record_end_to_end_request(sample,False)
    for sample in optimized: monitor.record_end_to_end_request(sample,True)
    assert monitor.get_end_to_end_metrics()['speedup_p50'] is None


def test_monitor_reports_ratio_only_for_observed_populations():
    from djinn.server.performance_monitor import PerformanceMonitor
    monitor=PerformanceMonitor()
    monitor.record_end_to_end_request(4.,False)
    monitor.record_end_to_end_request(2.,True)
    assert monitor.get_end_to_end_metrics()['speedup_p50']==2.
