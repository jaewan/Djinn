import threading
from unittest.mock import patch

import pytest
import torch

from OSDI_Evaluation.actor_substitution.gpu_lifecycle import references
from OSDI_Evaluation.actor_substitution.gpu_observer import Observer, Copies
from OSDI_Evaluation.actor_substitution.actor_endpoint import ActorHandler


def test_scaled_h1_oracle_preserves_half_row_geometry_and_snapshot():
    base = torch.arange(1024,dtype=torch.float32).reshape(4,-1)
    reference = references(base)
    assert torch.equal(reference['s'],base.t())
    assert reference['u_after_x'].shape == (256,2)
    assert torch.equal(reference['v_after_u'][:,1:3],base.t()[:,1:3]+4)
    assert torch.equal(reference['v_after_u'][:,[0,3]],base.t()[:,[0,3]]+2)


def test_copy_observer_counts_real_copies_not_views():
    observer=Observer()
    source=torch.arange(16,dtype=torch.float32)
    with Copies(observer):
        view=source.view(4,4).t()
        copied=view.clone()
        copied.copy_(view)
    assert observer.snapshot()['explicit_aten_copy_bytes']=={'cpu_to_cpu':128}


def test_actor_shutdown_is_submitted_after_acknowledgement():
    order=[]
    class Connection:
        def settimeout(self,value): pass
    class Server:
        timeout_seconds=1
        def dispatch(self,request,payload): return None
        def shutdown(self): order.append('shutdown')
    def send(*args,**kwargs): order.append('ack')
    class ImmediateThread:
        def __init__(self,target,**kwargs): self.target=target
        def start(self): self.target()
    with patch('OSDI_Evaluation.actor_substitution.actor_endpoint.receive_frame',return_value=({'op':'shutdown'},b'')), patch('OSDI_Evaluation.actor_substitution.actor_endpoint.send_frame',send), patch('OSDI_Evaluation.actor_substitution.actor_endpoint.threading.Thread',ImmediateThread):
        ActorHandler(Connection(),('localhost',1),Server())
    assert order==['ack','shutdown']


def test_paired_screen_rejects_incomplete_and_nonfinite_pairs():
    from OSDI_Evaluation.actor_substitution.gpu_reduce import paired_screen
    for bad in ([1]*4,[1,1,1,1,float('nan')],[1,1,1,1,0]):
        with pytest.raises(ValueError): paired_screen(bad)
    assert paired_screen([1]*5)['screen']=='practical_parity'
    assert paired_screen([.5]*5)['screen']=='actor_better'
    assert paired_screen([2]*5)['screen']=='actor_worse'


def test_resource_gate_rejects_original_eager_text_allocation():
    from OSDI_Evaluation.actor_substitution.gpu_campaign import validate_resource_samples
    from OSDI_Evaluation.actor_substitution.contract import EvidenceFailure
    limits=dict(gpu_available_cap_bytes=2*1024**3,endpoint_rss_cap_bytes=4*1024**3)
    sample=dict(peak_cuda_allocated_bytes=22791860224,process_max_rss_bytes=735436800)
    with pytest.raises(EvidenceFailure,match='CUDA allocation'):
        validate_resource_samples([sample],limits,'managed')
    sample['peak_cuda_allocated_bytes']=4096
    validate_resource_samples([sample],limits,'managed')
    sample['process_max_rss_bytes']=5*1024**3
    with pytest.raises(EvidenceFailure,match='RSS'):
        validate_resource_samples([sample],limits,'managed')
