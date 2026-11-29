"""Evaluation cap is installed before allocation and retains reset-window peaks."""
from types import SimpleNamespace

import pytest

from OSDI_Evaluation.resubmission_replay.dormancy.allocator_budget import AllocatorBudget, install_from_environment


class FakeCUDA:
    def __init__(self):
        self.current = self.reserved = self.peak = self.peak_reserved = 0
        self.fractions = []
    def get_device_properties(self, device): return SimpleNamespace(total_memory=48*1024**3)
    def memory_allocated(self, device): return self.current
    def memory_reserved(self, device): return self.reserved
    def max_memory_allocated(self, device): return self.peak
    def max_memory_reserved(self, device): return self.peak_reserved
    def set_per_process_memory_fraction(self, fraction, device): self.fractions.append((fraction, device))
    def reset_peak_memory_stats(self, device=None):
        self.peak, self.peak_reserved = self.current, self.reserved


def test_budget_records_startup_and_all_reset_windows(tmp_path, monkeypatch):
    monkeypatch.setattr('atexit.register', lambda callback: None)
    cuda = FakeCUDA()
    budget = AllocatorBudget(SimpleNamespace(cuda=cuda),24,tmp_path/'budget.json')
    assert cuda.fractions == [(0.5,0)]
    cuda.peak, cuda.peak_reserved = 1234, 2048
    cuda.current, cuda.reserved = 10, 20
    cuda.reset_peak_memory_stats()
    cuda.peak, cuda.peak_reserved = 512, 4096
    value = budget.sample()
    assert value['lifetime_peak_allocated_bytes'] == 1234
    assert value['lifetime_peak_reserved_bytes'] == 4096
    assert value['allocated_bytes'] == 10
    assert value['reserved_bytes'] == 20


@pytest.mark.parametrize('value', [0,-1,float('inf'),float('nan'),49])
def test_invalid_or_excess_budget_fails_before_install(tmp_path,value):
    cuda = FakeCUDA()
    with pytest.raises(ValueError): AllocatorBudget(SimpleNamespace(cuda=cuda),value,tmp_path/'b.json')
    assert not cuda.fractions


def test_late_install_refuses_existing_allocation(tmp_path):
    cuda = FakeCUDA(); cuda.current = 1
    with pytest.raises(RuntimeError,match='precede'): AllocatorBudget(SimpleNamespace(cuda=cuda),24,tmp_path/'b.json')
    assert not cuda.fractions


def test_supervisor_path_never_imports_torch_or_installs_budget(monkeypatch):
    import builtins
    original = builtins.__import__
    def checked(name,*args,**kwargs):
        if name == 'torch': raise AssertionError('supervisor must not touch CUDA')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',checked)
    monkeypatch.setenv('DJINN_EVAL_ALLOCATOR_BUDGET_GIB','24')
    monkeypatch.setenv('DJINN_EVAL_ALLOCATOR_BUDGET_PATH','unused.json')
    assert install_from_environment(worker_child=False) is None


@pytest.mark.asyncio
async def test_resource_report_keeps_existing_fields_and_adds_budget(tmp_path, monkeypatch):
    monkeypatch.setattr('atexit.register', lambda callback: None)
    class Server:
        async def _handle_resource_report(self, request): return {'status':'success','hbm':{'allocated_bytes':17}}
    budget=AllocatorBudget(SimpleNamespace(cuda=FakeCUDA()),24,tmp_path/'b.json')
    budget.install_resource_report(Server)
    result=await Server()._handle_resource_report({})
    assert result['hbm'] == {'allocated_bytes':17}
    assert result['evaluation_allocator_budget']['budget_bytes'] == 24*1024**3
