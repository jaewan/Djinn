from contextlib import ExitStack
import unittest

import torch

from fixtures import tiny_model
from head_patching_reference import capture,full_replay
from wavefront_probe import replay,starts_for


class Tests(unittest.TestCase):
    def test_ragged_order_joint_patches_and_originals(self):
        torch.set_num_threads(1)
        model=tiny_model('gpt2',60910); a=torch.tensor([[4,6,8,10]]); b=torch.tensor([[4,7,8,10]])
        _,_,donors=capture(model,a); _,prefixes,_=capture(model,b)
        originals={i:t.clone() for i,t in prefixes.items()}
        patches=[[[2,1]],[[0,2],[2,3]],[[1,0]],[[0,1]]]
        expected=full_replay(model,b,prefixes,donors,patches,score_ids=[3,7])
        for mode in ('fixed','wavefront'):
            visits=[]
            with ExitStack() as hooks:
                for l,block in enumerate(model.transformer.h):
                    hooks.callback(block.attn.c_attn.register_forward_pre_hook(lambda _m,args,l=l:visits.append([l,args[0].shape[0]])).remove)
                actual=replay(model,b,prefixes,donors,patches,[3,7],mode)
            torch.testing.assert_close(actual,expected,rtol=0,atol=1e-6)
            self.assertEqual(visits,[[0,4],[1,4],[2,4]] if mode=='fixed' else [[0,2],[1,3],[2,4]])
        self.assertTrue(all(torch.equal(t,originals[k]) for k,t in prefixes.items()))

    def test_unsupported_and_duplicate_sites_refuse(self):
        for patches in ([],[[]],[[[1,0]]],[[[0,0],[0,0]]],[[[0,8]]]):
            with self.assertRaises(ValueError): starts_for(patches,3,4)


if __name__=='__main__': unittest.main(verbosity=2)
