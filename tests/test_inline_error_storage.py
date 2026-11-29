"""Inline forward errors must join CUDA before terminal traceback release."""
import asyncio
import gc
import threading
import weakref
from types import SimpleNamespace
import pytest
import torch
import djinn.server.completion_safe_launch as completion
import djinn.server.gpu_serialization as serialization

@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH','0')
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION','1')
    monkeypatch.setattr(serialization,'_lock',None)
    monkeypatch.setattr(serialization,'_owner_task',None)
    monkeypatch.setattr(completion,'_completion_fault',None)
    monkeypatch.setattr(completion,'_quarantine',[])
    enabled=gc.isenabled();gc.disable()
    yield
    if enabled:gc.enable()
    gc.collect()

@pytest.mark.asyncio
@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual inline CUDA forward')
async def test_actual_inline_executor_drops_failed_forward_storage_without_gc():
    from djinn.server.hybrid_executor import HybridExecutor
    refs=[]
    class Model(torch.nn.Module):
        def forward(self, input_ids):
            temporary=torch.ones(1024,device='cuda');refs.append(weakref.ref(temporary))
            raise RuntimeError('injected inline forward failure')
    model=Model().eval()
    executor=HybridExecutor.__new__(HybridExecutor)
    executor.meta_simulator=executor.phase_executor=None
    executor.stream_compute=torch.cuda.Stream()
    executor.vmu=SimpleNamespace(lock=threading.RLock(),reset_stack=lambda:None)
    executor._ensure_model_on_gpu=lambda model:model
    executor._move_inputs_to_gpu=lambda inputs:inputs
    async def request():
        try:
            async with serialization.gpu_execution_guard():
                await executor.execute_with_lazy_outputs(model,{'input_ids':torch.ones(1,device='cuda')},'test',return_lazy=False)
        except RuntimeError as error:
            assert str(error)=='injected inline forward failure'
            completion.release_completed_error_frames(error)
    await request();await asyncio.sleep(0)
    assert refs and refs[0]() is None,'inline failure retained storage until cyclic GC'

@pytest.mark.asyncio
async def test_inline_failure_cannot_release_storage_before_fence_finishes():
    entered=threading.Event();release=threading.Event();refs=[];errors=[]
    def fail():
        temporary=torch.ones(32);refs.append(weakref.ref(temporary))
        raise RuntimeError('failed inline')
    def fence():entered.set();assert release.wait(2)
    async def request():
        async with serialization.gpu_execution_guard():
            try:fail()
            except RuntimeError as error:
                errors.append(error)
                await completion.join_inline_launch_error(error,fence)
                assert completion.release_completed_error_frames(error)
    task=asyncio.create_task(request())
    try:
        async with asyncio.timeout(2):
            while not entered.is_set():await asyncio.sleep(.001)
        assert refs[0]() is not None
        assert not completion.release_completed_error_frames(errors[0])
    finally:
        release.set();await task
    assert refs[0]() is None

@pytest.mark.asyncio
async def test_inline_failed_fence_quarantines_original_traceback_owners():
    refs=[]
    def fail():
        temporary=torch.ones(32);refs.append(weakref.ref(temporary))
        raise RuntimeError('failed inline')
    def fence():raise RuntimeError('unknown device completion')
    async with serialization.gpu_execution_guard():
        try:fail()
        except RuntimeError as error:
            with pytest.raises(completion.GpuCompletionUnknown):
                await completion.join_inline_launch_error(error,fence)
            assert not completion.release_completed_error_frames(error)
    gc.collect();assert refs[0]() is not None
