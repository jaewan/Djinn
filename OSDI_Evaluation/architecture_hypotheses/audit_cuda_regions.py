"""Read-only numerical/provenance audit for the CUDA-target feasibility probe."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import torch
from torch.utils import _pytree


def values(outputs):
    pairs=[('capture','native'),('changed','native_changed'),
           ('intervention','expected'),('basic_controls','expected_controls')]
    count=0
    for actual,expected in pairs:
        aa,sa=_pytree.tree_flatten(outputs[actual]);bb,sb=_pytree.tree_flatten(outputs[expected])
        assert sa==sb
        for a,b in zip(aa,bb):
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            assert a.dtype==b.dtype and torch.equal(a,b)
            count+=1
    assert outputs['capture'][0].shape==outputs['intervention'].shape==(1,50257)
    assert list(outputs['capture'][1])==list(range(12))
    assert all(x.shape==(1,768) for x in outputs['capture'][1].values())
    assert not torch.equal(outputs['capture'][0],outputs['changed'][0])
    assert len(outputs['basic_controls'])==6
    return count


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    capture=a.root/'capture_v9';worker=a.root/'a40_v2'
    for directory in [capture,worker]:
        manifest=json.loads((directory/'MANIFEST.json').read_text())
        assert set(manifest)=={p.name for p in directory.iterdir() if p.is_file() and p.name!='MANIFEST.json'}
        for name,h in manifest.items():assert hashlib.sha256((directory/name).read_bytes()).hexdigest()==h
    c=json.loads((capture/'result.json').read_text());w=json.loads((worker/'result.json').read_text())
    guard=json.loads((a.root/'a40_v2.status.json').read_text())
    assert c['passed'] and w['passed'] and c['pid']==w['client_pid']!=w['pid']
    assert c['cuda_visible']=='' and not c['cuda_initialized'] and not c['fallback_kernels']
    assert set(c['device_literals'])=={'cuda:0'}
    assert guard['returncode']==0 and guard['failure'] is None and not guard['final_gpu_census']
    assert guard['exclusive_host'] and guard['group_cleanup']['cleanup_complete']
    assert str(capture) in guard['command'] and str(worker) in guard['command']
    assert set(c['refused_controls'])=={'advanced_index','negative_step','channels_last'}
    for name,h in w['graph_hashes'].items():
        assert hashlib.sha256((capture/name).read_bytes()).hexdigest()==h
        graph=json.loads((capture/name).read_text())
        assert all(n['op'] in {'placeholder','call_function','output'} for n in graph['nodes'])
    data=torch.load(worker/'outputs.pt',map_location='cpu',weights_only=True)
    checked=values(data);rejected=[]
    for name in ['changed_intervention','missing_capture','identical_changed_input']:
        broken=copy.deepcopy(data)
        if name=='changed_intervention':broken['intervention'][0,0]+=1
        elif name=='missing_capture':del broken['capture'][1][0]
        else:broken['changed']=copy.deepcopy(broken['capture'])
        try:values(broken)
        except AssertionError:rejected.append(name)
        else:raise AssertionError('accepted mutation')
    print(json.dumps(dict(passed=True,exact_tensor_comparisons=checked,rejected=rejected,
        source_and_graph_hashes_verified=True,client_cuda_uninitialized=True,
        scope='numerics and artifact provenance; CUDA alias/lifetime checks are producer observations'),indent=2))


if __name__=='__main__':main()
