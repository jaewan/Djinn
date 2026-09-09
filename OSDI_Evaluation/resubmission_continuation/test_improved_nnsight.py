"""CPU-only real NNsight checks in the already installed isolated environment."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
import torch
import accelerate.hooks as hooks
import improved_nnsight_backend as improved
from fixtures import tiny_model
from nnsight_backend import UPDATES
from nnsight_qualification import native


class ImprovedTests(unittest.TestCase):
    def test_real_outputs_policy_and_observation(self):
        torch.set_num_threads(1)
        for kind in ('gpt2','opt'):
            for cut in (0,1,2):
                for observe in (False,True):
                    with self.subTest(kind=kind,cut=cut,observe=observe):
                        model=tiny_model(kind,7); ref=copy.deepcopy(model)
                        service=improved.Service(model,observe=observe)
                        clean,ids=[1,4,9,6,8,3,10],[1,4,9,2,8,3,10]
                        original=hooks.set_module_tensor_to_device
                        with patch.object(improved,'materialization_policy',wraps=improved.materialization_policy) as policy:
                            result=service.episode(dict(owner='A',cut=cut,clean_ids=clean,corrupt_ids=ids))
                        self.assertEqual(policy.call_count,6)
                        self.assertTrue(all(c.kwargs['clear_cache'] is False and c.kwargs['observe'] is observe for c in policy.call_args_list))
                        self.assertIs(hooks.set_module_tensor_to_device,original)
                        _,state=native(ref,torch.tensor([clean]),cut)
                        for i,update in enumerate(UPDATES):
                            row=result['replies'][update]
                            value=torch.from_numpy(np.frombuffer(row['logits'],dtype=np.float32).copy()).reshape(row['shape'])
                            target,_=native(ref,torch.tensor([ids]),cut,state['hidden'][:,-1:,:],i)
                            self.assertTrue(torch.equal(value,target))
                            self.assertEqual(row['visits'],list(range(cut+1,3)))
                            self.assertEqual(row['offload_policy'],'pinned_no_clear')
                            if observe: self.assertEqual(row['offload_observation']['cache_clear_calls'],0)
                            else: self.assertIsNone(row['offload_observation'])
                        self.assertFalse(service.states or service.donors)

    def test_restore_on_error_and_owner_isolation(self):
        service=improved.Service(tiny_model('opt',7),observe=True)
        args=dict(kind='capture',owner='A',cut=1,ids=[1,4,9,2,8,3,10])
        handle=service.execute(args)['handle']; original=hooks.set_module_tensor_to_device
        for owner in ('B','closed'):
            with self.assertRaises(KeyError):
                service.execute(dict(kind='resume',owner=owner,handle=handle,update='identity'))
            self.assertIs(hooks.set_module_tensor_to_device,original)
        service.execute(dict(kind='close',owner='A'))
        with self.assertRaises(KeyError): service.execute(dict(kind='park',owner='A',handle=handle))


if __name__=='__main__': unittest.main(verbosity=2)
