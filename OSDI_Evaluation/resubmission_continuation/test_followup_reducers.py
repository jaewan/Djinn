import copy
import torch
from analysis_audit import row_checks
from precision_audit import effect, numeric_checks


def test_numerical_precision_is_not_task_acceptance():
    x=torch.zeros(3,1,2,dtype=torch.float16)
    x[1,0,0]=1; x[2,0,1]=2
    values={p:{a:x.to(getattr(torch,p)).clone() for a in ('serial','batch_two','batch_three')} for p in ('float16','float32')}
    assert all(numeric_checks(values,x,x).values())
    assert effect(x,{'a_id':0,'b_id':1})==[1.,-2.]
    # Characterization may reveal a changed FP32 effect. Format/original-FP16
    # gates alone must not be mistaken for an FP32 numerical accuracy oracle.
    values['float32']['serial'][1,0,0] = -1
    assert all(numeric_checks(values,x,x).values())
    assert effect(values['float32']['serial'],{'a_id':0,'b_id':1})==[-1.,-2.]
    values['float32']['serial'] = values['float32']['serial'].half()
    assert not all(numeric_checks(values,x,x).values())


def test_analysis_reducer_detects_output_cleanup_trace_and_bytes():
    values={'donor':torch.ones(1,2,3,dtype=torch.float16),'identity':torch.ones(1,2,3,dtype=torch.float16),
            'patches':torch.ones(2,2,3,dtype=torch.float16),'native_replay':torch.ones(2,2,3,dtype=torch.float16)}
    target={k:v.clone() for k,v in values.items() if k!='native_replay'}
    row={'cut':1,'elapsed_ms':1.0,'resources':{'cuda_peak_allocated':100,'VmHWM':100},
         'observation':{'closed':{'checkpoints':0},'weight_bytes':20,'visits':[[0,1],[1,1],[2,1]]*2+[[2,2]]}}
    kw=dict(layers=3,mode='qualify',algorithm='batch_two',weight_bytes=20)
    assert all(row_checks(row,values,target,**kw).values())
    for mutation in ('output','close','trace','bytes','replay'):
        r=copy.deepcopy(row);v=dict(values)
        if mutation=='output':v['patches']=v['patches']+1
        elif mutation=='close':r['observation']['closed']['checkpoints']=1
        elif mutation=='trace':r['observation']['visits']=[]
        elif mutation=='bytes':r['observation']['weight_bytes']=19
        else:v['native_replay']=v['native_replay']+1
        assert not all(row_checks(r,v,target,**kw).values())
