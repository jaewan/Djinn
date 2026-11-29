import json
from pathlib import Path
import shutil
import tempfile
import unittest
from OSDI_Evaluation.resubmission_replay.capacity_a40.reduce import compare


class ReducerTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.a=self.root/'a';self.b=self.root/'b'
        self.ga=self.root/'ga';self.gb=self.root/'gb'
        for p in [self.a,self.b,self.ga,self.gb]:p.mkdir()
        for p,g,n in [(self.a,self.ga,1),(self.b,self.gb,2)]:
            self.put(p,'scope.json',dict(tokens=2,model='fixture',revision='fixed',torch='x',transformers='y',accelerate='z'))
            self.put(p,'result.json',dict(status='EXECUTED',generated_ids=[0,1],parameter_dtypes=['torch.float16']))
            self.put(g,'guard.json',dict(status='PASS',owned_gpu_remaining=[]))
            self.put(p,'inputs.json',dict(input_ids=[1,2]))
            self.put(p,'checkpoint.json',dict(weight='hash'))
            self.put(p,'placement.json',{str(n):'0','rest':'cpu'})
            torch.save(torch.tensor([[2.,1.],[1.,2.]]),p/'raw_logits.pt')

    def put(self,p,n,x):(p/n).write_text(json.dumps(x))
    def result(self):return compare(self.a,self.b,self.ga,self.gb)
    def test_positive(self):self.assertEqual(self.result()['status'],'CONSISTENT')
    def test_bad_output(self):
        self.put(self.b,'result.json',dict(status='EXECUTED',generated_ids=[1,1],parameter_dtypes=['torch.float16']))
        self.assertEqual(self.result()['status'],'NOT_ESTABLISHED')
    def test_bad_guard(self):
        self.put(self.gb,'guard.json',dict(status='FAILED',owned_gpu_remaining=[]))
        self.assertEqual(self.result()['status'],'NOT_ESTABLISHED')
    def test_bad_checkpoint(self):
        self.put(self.b,'checkpoint.json',dict(weight='other'))
        self.assertEqual(self.result()['status'],'NOT_ESTABLISHED')
    def test_same_placement(self):
        shutil.copyfile(self.a/'placement.json',self.b/'placement.json')
        self.assertEqual(self.result()['status'],'NOT_ESTABLISHED')
    def test_no_offload(self):
        self.put(self.b,'placement.json',{'all':'0'})
        self.assertEqual(self.result()['status'],'NOT_ESTABLISHED')
    def test_changed_logits_same_argmax(self):
        import torch
        torch.save(torch.tensor([[3.,1.],[1.,2.]]),self.b/'raw_logits.pt')
        self.assertEqual(self.result()['status'],'NOT_ESTABLISHED')


if __name__=='__main__':unittest.main()
