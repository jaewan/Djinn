"""Fail-closed service adaptation tests; no CUDA or sockets reserved."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from OSDI_Evaluation.resubmission_replay.original_roster import prepare,service,guard


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name)
        cls.construction=prepare.synthetic_cache(cls.root/"cache")
        cls.spec=service.scope(cls.construction)
        cls.path=cls.root/"protocol.json";prepare.write_json(cls.path,cls.spec)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_synthetic_scope_loads_and_guard_is_bounded(self):
        self.assertEqual(service.load_scope(self.path),self.spec)
        self.assertEqual(guard.validate(self.path,self.root/"fresh","public",300),self.spec)

    def test_guard_refuses_unknown_or_actual_role(self):
        with self.assertRaises(ValueError):guard.validate(self.path,self.root/"fresh","actual13b",300)
        with self.assertRaises(ValueError):guard.validate(self.path,self.root/"fresh","public",301)

    def test_no_actual_identity_can_be_substituted(self):
        row=copy.deepcopy(self.construction);row["models"]["llama7b"]["model_id"]="meta-llama/Llama-2-7b-hf"
        with self.assertRaises(ValueError):service.scope(row)

    def test_reference_requires_guard_receipt_before_gpu_import(self):
        with patch.dict("os.environ",{},clear=True):
            with self.assertRaisesRegex(RuntimeError,"guard required"):
                service.run("reference",self.root/"forbidden",self.path)
        self.assertFalse((self.root/"forbidden").exists())

    def test_scope_cannot_widen_ring_or_output_count(self):
        for field,value in (("ring_capacity_bytes",1024**3),("generated_tokens",8),("timing_comparison",True)):
            row=copy.deepcopy(self.spec);row[field]=value
            path=self.root/(field+".json");prepare.write_json(path,row)
            with self.assertRaises(ValueError):service.load_scope(path)

    def test_checkpoint_corruption_refused_without_cuda(self):
        row=copy.deepcopy(self.spec);row["models"]["phi2"]["checkpoint_manifest"]["config.json"]["sha256"]="f"*64
        path=self.root/"corrupt.json";prepare.write_json(path,row)
        with self.assertRaises(ValueError):service.load_scope(path)

    def test_profile_adaptation_restores_all_old_module_bindings(self):
        from OSDI_Evaluation.resubmission_replay.switching_compare import public
        from OSDI_Evaluation.resubmission_replay.switching_pilot import pilot
        before=(public.PORTS,public.load_protocol,pilot.scope.protocol,pilot.scope.load_protocol,pilot.scope.SCHEMA)
        with service.configured(self.root):
            self.assertEqual(public.frozen_protocol(self.root),self.spec)
            self.assertEqual(pilot.scope.protocol(),self.spec)
            self.assertEqual(public.PORTS,service.PORTS)
        after=(public.PORTS,public.load_protocol,pilot.scope.protocol,pilot.scope.load_protocol,pilot.scope.SCHEMA)
        self.assertEqual(after,before)


if __name__=="__main__":unittest.main()
