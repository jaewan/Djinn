from contextlib import ExitStack
import unittest
import torch
from fixtures import tiny_model
from head_nnsight_backend import Service
from head_patching_reference import capture,full_replay
from wavefront_nnsight import resume


class Tests(unittest.TestCase):
    def test_service_full_map_growing_and_fixed_defaults(self):
        torch.set_num_threads(1)
        model=tiny_model('gpt2',60910); a=torch.tensor([[4,6,8,10]]); b=torch.tensor([[4,7,8,10]])
        _,_,donors=capture(model,a); _,prefixes,_=capture(model,b)
        patches=[[[l,h]] for l in reversed(range(3)) for h in reversed(range(4))]
        truth=full_replay(model,b,prefixes,donors,patches,score_ids=[3,7])
        service=Service(model,state_placement='device')
        _,d=service.capture('A',a[0].tolist(),'donor',[0,1,2],[3,7])
        _,r=service.capture('A',b[0].tolist(),'recipient',[0,1,2],[3,7])
        before={key:{l:t.clone() for l,t in state['values'].items()} for key,state in service.states.items()}
        actual=service.resume('A',r,d,patches,[3,7],schedule='growing')
        torch.testing.assert_close(actual,truth,rtol=0,atol=1e-6)
        fixed=service.resume('A',r,d,patches,[3,7],schedule='fixed')
        default=service.resume('A',r,d,patches,[3,7])
        self.assertTrue(torch.equal(fixed,default))
        for key,state in service.states.items():
            for l,t in state['values'].items(): self.assertTrue(torch.equal(t,before[key][l]))
        for patchsets in (patches[:-1],patches+[patches[0]],[[]],[[[0,0],[1,0]]]):
            with self.assertRaises(ValueError): service.resume('A',r,d,patchsets,[3,7],schedule='growing')
        self.assertEqual(service.close('A')['records'],0)

    def test_actual_nnsight_can_express_same_growing_batch(self):
        torch.set_num_threads(1)
        model=tiny_model('gpt2',60910); a=torch.tensor([[4,6,8,10]]); b=torch.tensor([[4,7,8,10]])
        _,_,donors=capture(model,a); _,prefixes,_=capture(model,b)
        patches=[[[2,1]],[[0,2],[2,3]],[[1,0]],[[0,1]]]
        expected=full_replay(model,b,prefixes,donors,patches,score_ids=[3,7])
        s=Service(model,state_placement='device')
        _,d=s.capture('A',a[0].tolist(),'donor',[0,1,2],[3,7])
        _,r=s.capture('A',b[0].tolist(),'recipient',[0,1,2],[3,7])
        visits=[]
        with ExitStack() as hooks:
            for l,block in enumerate(model.transformer.h):
                hooks.callback(block.attn.c_attn.register_forward_pre_hook(lambda _m,args,l=l:visits.append([l,args[0].shape[0]])).remove)
            actual=resume(s,'A',r,d,patches,[3,7])
        torch.testing.assert_close(actual,expected,rtol=0,atol=1e-6)
        self.assertEqual(visits,[[0,2],[1,3],[2,4]])
        self.assertEqual(s.close('A')['records'],0)


if __name__=='__main__': unittest.main(verbosity=2)
