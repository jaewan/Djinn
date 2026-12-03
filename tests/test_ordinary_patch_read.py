"""Exact ordinary patch reads retain store ownership through the CUDA hook."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import threading

import pytest
import torch

from djinn.server import activation_hooks as hooks
from djinn.server import completion_safe_launch as completion
from djinn.server.persistent_state_store import (
    PersistentStateStore, Residency, StateOwnershipViolation, StateVersionConflict,
)

def patch(version=0, sid="alice"):
    return dict(module="0", session_id=sid, state_id="donor", expected_version=version, positions=[1])

def test_only_ordinary_exact_read_qualifies(monkeypatch):
    request = {"_activation_directives":{"patch":[patch()]}}
    monkeypatch.delenv("DJINN_TRANSIENT_PATCH_READ", raising=False)
    assert not hooks.ordinary_patch_read_enabled(request)
    monkeypatch.setenv("DJINN_TRANSIENT_PATCH_READ","1")
    assert hooks.ordinary_patch_read_enabled(request)
    assert not hooks.ordinary_patch_read_enabled(dict(request, _stage_options={"parked_probe":{"mode":"joined"}}))
    for directives in ({"patch":[{"value":"x"}]}, {"patch":[patch(), {"state_id":"old"}]},
                       {"capture":[patch()], "patch":[patch()]}, {}):
        assert not hooks.ordinary_patch_read_enabled({"_activation_directives":directives})

def test_exact_version_and_owner_checked_before_borrow():
    store = PersistentStateStore(device="cpu",host_capacity_bytes=4096)
    entry = store.persist(state_id="donor",session_id="alice",tensor=torch.ones(1,1,2))
    store.park_session("alice")
    model = torch.nn.Sequential(torch.nn.Identity())
    for directive, error in ((patch(1),StateVersionConflict), (patch(sid="bob"),StateOwnershipViolation)):
        with pytest.raises(error), hooks.ActivationSession(model,{"patch":[directive]},store=store,
                                                          preserve_patch_placement=True):
            model(torch.zeros(1,2,2))
        assert entry.residency is Residency.PARKED and entry.borrows == 0

cuda_test = pytest.mark.skipif(os.environ.get("DJINN_TEST_COHORT_DEVICE") != "cuda",
                               reason="charged real-CUDA qualification")

def fixture():
    store = PersistentStateStore(device="cuda:0",host_capacity_bytes=4096)
    value = torch.arange(24.,device="cuda:0").reshape(1,3,8)
    entry = store.persist(state_id="donor",session_id="alice",tensor=value + 100)
    assert store.park_session("alice")["moved_states"] == 1
    model = torch.nn.Sequential(torch.nn.Identity())
    def read():
        with hooks.ActivationSession(model,{"patch":[patch()]},store=store,preserve_patch_placement=True):
            return model(value)
    return store,entry,value,read

@cuda_test
def test_host_and_resident_repeated_reads_and_scratch(monkeypatch):
    store,entry,value,read = fixture()
    host = entry.host_tensor
    admitted=[]
    original=hooks.device_allocation_preflight
    @contextmanager
    def inspect(device,nbytes,**kwargs):
        admitted.append(nbytes)
        with original(device,nbytes,**kwargs):
            yield
    monkeypatch.setattr(hooks,"device_allocation_preflight",inspect)
    for _ in range(2):
        result=read()
        assert torch.equal(result[:,1],value[:,1]+100)
        assert torch.equal(result[:,[0,2]],value[:,[0,2]])
        assert entry.host_tensor is host and entry.device_tensor is None and not entry.active_borrows
    assert admitted == [2*value.nbytes + 32]*2
    assert store.restore_session("alice")["moved_states"] == 1
    device = entry.device_tensor
    monkeypatch.setattr(hooks,"_staged_patch",lambda *a: pytest.fail("resident donor staged"))
    assert torch.equal(read()[:,1],value[:,1]+100)
    assert entry.device_tensor is device and admitted[-1] == value.nbytes + 32
    store.release_session("alice")
    assert not store.stats()["host_reserved_bytes"]

@cuda_test
def test_cancel_after_copy_and_close_waits_for_fence(monkeypatch):
    store,entry,value,read=fixture()
    original=hooks._staged_patch
    issued,closing=threading.Event(),threading.Event()
    events=[]
    @contextmanager
    def cancel(host,activation):
        stream=torch.cuda.current_stream(activation.device)
        torch.cuda._sleep(450_000_000)
        with original(host,activation):
            pending=torch.cuda.Event()
            pending.record(stream)
            events.append(pending)
            assert not pending.query()
            issued.set()
            assert closing.wait(5)
            raise asyncio.CancelledError()
            yield
    monkeypatch.setattr(hooks,"_staged_patch",cancel)
    def close():
        assert issued.wait(5)
        assert entry.active_borrows == 1 and store.stats()["host_reserved_bytes"] == value.nbytes
        closing.set()
        assert store.release_session("alice")==1
        assert events[0].query()
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(close)
        with pytest.raises(asyncio.CancelledError):
            read()
        future.result(timeout=5)
    assert not entry.active_borrows and not store.stats()["host_reserved_bytes"]

@cuda_test
def test_failed_terminal_fence_quarantines_host_scratch_and_borrow(monkeypatch):
    store,entry,value,read=fixture()
    # Isolate process-fault state. Prove actual completion before retiring test-only owners.
    with monkeypatch.context() as m:
        m.setattr(completion,"_quarantine",[])
        m.setattr(completion,"_completion_fault",None)
        def fail(stream):
            raise RuntimeError("injected terminal fence failure")
        m.setattr(torch.cuda.Stream,"synchronize",fail)
        with pytest.raises(completion.GpuCompletionUnknown):
            read()
        with pytest.raises(completion.GpuCompletionUnknown):
            completion.assert_gpu_completion_known()
        assert entry.active_borrows == 1 and store.stats()["host_reserved_bytes"] == value.nbytes
        retained=list(completion._quarantine)
        buffers=retained[0][0]
        assert buffers[0] is entry.host_tensor and len(buffers)==5
        assert [t.nbytes for t in buffers]==[value.nbytes]*4+[32]
        torch.cuda.synchronize()
        for owner in retained:
            if hasattr(owner,"close"):
                owner.close()
    assert entry.active_borrows==0
    store.release_session("alice")
