"""Actual isolated NN environment, original and factored composition controls."""
import unittest
from unittest.mock import patch
import torch
from fixtures import tiny_model
from c3_factored import OwnerRecords, compose
from head_nnsight_backend import Service as OriginalHeads
from nnsight_backend import Service as OriginalResidual
from head_patching_reference import capture, full_replay


class Tests(unittest.TestCase):
    def test_namespace_collision_and_close_preserves_other_owner(self):
        store=OwnerRecords(); a=store.table('residual'); b=store.table('heads')
        a['A', 'same']='residual'; b['A', 'same']='heads'; b['B', 'same']='other'
        self.assertEqual(a['A', 'same'], 'residual'); self.assertEqual(b['A', 'same'], 'heads')
        store.close('A')
        self.assertEqual(list(b), [('B','same')]); self.assertEqual(len(a),0)

    def test_factored_both_producers_match_original_and_independent_head_reference(self):
        torch.set_num_threads(1)
        clean,corrupt=[1,2,3,4,5,6,7],[1,2,3,9,5,6,7]
        patches=[[[1,0]],[[2,1]]]; scores=[3,7]
        records,residual,heads=compose(tiny_model('gpt2',17))
        original_residual=OriginalResidual(tiny_model('gpt2',17))
        original_heads=OriginalHeads(tiny_model('gpt2',17))
        model=tiny_model('gpt2',17)
        _,_,donors=capture(model,torch.tensor([clean]))
        _,prefixes,_=capture(model,torch.tensor([corrupt]))
        oracle=full_replay(model,torch.tensor([corrupt]),prefixes,donors,patches,score_ids=scores)
        request=dict(kind='donor',owner='old',ids=clean,cut=1)
        self.assertEqual(residual.execute(request)['logits'],original_residual.execute(request)['logits'])
        request=dict(kind='capture',owner='old',ids=corrupt,cut=1)
        actual=residual.execute(request); old=original_residual.execute(request)
        self.assertEqual(actual['logits'],old['logits'])
        _,donor=heads.capture('heads',clean,'donor',[1,2],scores)
        _,recipient=heads.capture('heads',corrupt,'recipient',[1],scores)
        _,old_d=original_heads.capture('heads',clean,'donor',[1,2],scores)
        _,old_r=original_heads.capture('heads',corrupt,'recipient',[1],scores)
        self.assertEqual(records.inventory()['namespaces'],['heads','residual','residual_donor'])
        with patch.object(records,'get',wraps=records.get) as lookup:
            r=residual.execute(dict(kind='resume',owner='old',handle=actual['handle'],update='identity'))
            old_output=original_residual.execute(dict(kind='resume',owner='old',handle=old['handle'],update='identity'))
            self.assertEqual(r['logits'],old_output['logits'])
            residual.execute(dict(kind='close',owner='old'))
            self.assertEqual(records.inventory()['owners'],['heads'])
            originals={key:{i:v.clone() for i,v in row['values'].items()} for key,row in heads.states.items()}
            for _ in range(2):
                result=heads.resume('heads',recipient,donor,patches,scores)
                expected=original_heads.resume('heads',old_r,old_d,patches,scores)
                torch.testing.assert_close(result,expected,atol=0,rtol=0)
                torch.testing.assert_close(result,oracle,atol=1e-6,rtol=1e-5)
            self.assertTrue({'residual','residual_donor','heads'} <= {call.args[0] for call in lookup.call_args_list})
        for key,values in originals.items():
            for i,value in values.items():self.assertTrue(torch.equal(value,heads.states[key]['values'][i]))
        with self.assertRaises(KeyError):heads.resume('foreign',recipient,donor,patches,scores)
        heads.close('heads'); self.assertEqual(records.inventory()['records'],0)
        with self.assertRaises(KeyError):heads.resume('heads',recipient,donor,patches,scores)


if __name__=='__main__':unittest.main(verbosity=2)
