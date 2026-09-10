import hashlib,json,tempfile,time,unittest
from pathlib import Path
from OSDI_Evaluation.resubmission_replay.capacity_a40.checkpoint import verify as reuse


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name);self.snapshot=root/'snapshot';self.snapshot.mkdir()
        payload=b'weights';digest=hashlib.sha256(payload).hexdigest()
        self.blob=root/digest;self.blob.write_bytes(payload)
        (self.snapshot/'model.safetensors').symlink_to(self.blob)
        (self.snapshot/'config.json').write_text('{}')
        self.receipt=root/'receipt.json'
        time.sleep(.002)
        self.receipt.write_text(json.dumps({p.name:dict(bytes=p.stat().st_size,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in self.snapshot.iterdir()}))
    def test_positive(self):self.assertEqual(len(reuse(self.snapshot,self.receipt)),2)
    def test_changed_weight(self):
        time.sleep(.002);self.blob.write_bytes(b'changed')
        with self.assertRaises(ValueError):reuse(self.snapshot,self.receipt)
    def test_extra_file(self):
        (self.snapshot/'extra.json').write_text('{}')
        with self.assertRaises(ValueError):reuse(self.snapshot,self.receipt)
    def test_changed_metadata(self):
        (self.snapshot/'config.json').write_text('[]')
        with self.assertRaises(ValueError):reuse(self.snapshot,self.receipt)


if __name__=='__main__':unittest.main()
