"""Completed launch failures must release temporaries without cyclic GC."""
import asyncio
import gc
import weakref
import pytest
import torch
import djinn.server.completion_safe_launch as completion
import djinn.server.gpu_serialization as serialization

@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(serialization,'_lock',None)
    monkeypatch.setattr(serialization,'_owner_task',None)
    monkeypatch.setattr(completion,'_completion_fault',None)
    monkeypatch.setattr(completion,'_quarantine',[])
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION','1')
    enabled=gc.isenabled();gc.disable()
    yield
    if enabled:gc.enable()
    gc.collect()

def dispose(error):
    fn=getattr(completion,'release_completed_error_frames',None)
    return fn(error) if fn else False

@pytest.mark.asyncio
@pytest.mark.parametrize('device',['cpu','cuda'])
async def test_completed_failure_releases_partial_output_without_gc(device):
    if device=='cuda' and not torch.cuda.is_available(): pytest.skip('CUDA required')
    refs=[]
    def launch():
        temporary=torch.ones(1024,device=device)
        refs.append(weakref.ref(temporary))
        raise RuntimeError('ordinary forward failure')
    async def request():
        try:
            async with serialization.gpu_execution_guard():
                await completion.run_completion_safe(launch,
                    (lambda:torch.cuda.synchronize()) if device=='cuda' else (lambda:None),
                    cuda_device=0 if device=='cuda' else None)
        except RuntimeError as error:
            assert str(error)=='ordinary forward failure'
            dispose(error)  # same terminal translation boundary as server
    await request()
    await asyncio.sleep(0)
    assert refs[0]() is None,'completed failure retains tensor until cyclic GC'

@pytest.mark.asyncio
async def test_unknown_completion_keeps_owners_quarantined():
    refs=[]
    def launch():
        temporary=torch.ones(1024);refs.append(weakref.ref(temporary))
        raise RuntimeError('launch failed')
    def fence():raise RuntimeError('completion unknown')
    try:
        async with serialization.gpu_execution_guard():
            await completion.run_completion_safe(launch,fence)
    except completion.GpuCompletionUnknown as error:
        assert not dispose(error)
    gc.collect()
    assert refs[0]() is not None

def test_unqualified_error_is_not_cleared():
    try:raise RuntimeError('no terminal proof')
    except RuntimeError as error:
        tb=error.__traceback__
        assert not dispose(error)
        assert error.__traceback__ is tb

@pytest.mark.asyncio
async def test_metadata_rejection_preserves_original_exception():
    class ApplicationError(RuntimeError):
        def __setattr__(self,name,value):
            if name=='_djinn_completed_launch_proof':raise AttributeError('no metadata')
            return super().__setattr__(name,value)
    expected=ApplicationError('original')
    def launch():raise expected
    async with serialization.gpu_execution_guard():
        with pytest.raises(ApplicationError) as captured:
            await completion.run_completion_safe(launch,lambda:None)
    assert captured.value is expected
    assert not dispose(expected)

@pytest.mark.asyncio
async def test_terminal_cleanup_consumes_its_authority():
    def launch():raise RuntimeError('completed')
    async with serialization.gpu_execution_guard():
        try:await completion.run_completion_safe(launch,lambda:None)
        except RuntimeError as error:
            assert dispose(error)
            assert not dispose(error)
