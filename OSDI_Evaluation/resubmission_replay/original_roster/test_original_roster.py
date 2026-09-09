"""CPU-only architecture preparation, including deliberately failing evidence."""
import copy
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from OSDI_Evaluation.resubmission_replay.original_roster import protocol as p
from OSDI_Evaluation.resubmission_replay.original_roster import adapters as a
from OSDI_Evaluation.resubmission_replay.original_roster import prepare


class ScopeTests(unittest.TestCase):
    def test_large_meta_refuses_runtime_imported_process(self):
        import sys
        with patch.dict(sys.modules, {"djinn": object()}):
            with self.assertRaisesRegex(RuntimeError, "fresh pre-Djinn"):
                a.construct("llama7b", tiny=False)

    def test_tiny_cannot_mark_actual_ready(self):
        q=p.tiny_scope()
        self.assertIs(p.validate_tiny_scope(q),q)
        self.assertFalse(q["actual_model_launchable"])
        q["actual_model_launchable"]=True
        with self.assertRaises(ValueError):p.validate_tiny_scope(q)

    def test_names_and_revisions_are_not_invented(self):
        rows=p.actual_scopes()
        self.assertEqual({r["model_id"] for r in rows.values()},
            {"meta-llama/Llama-2-7b-hf","mistralai/Mistral-7B-v0.1","microsoft/phi-2"})
        for row in rows.values():
            self.assertIsNone(row["revision"])
            self.assertIsNone(row["inputs"])
            self.assertEqual(row["status"],"NOT_LAUNCHABLE")

    def test_geometry_matches_declared_parameter_counts(self):
        expected={"llama7b":6738415616,"mistral7b":7241732096,"phi2":2779683840}
        for key,value in expected.items():self.assertEqual(p.geometry(key)["parameter_numel"],value)
        self.assertEqual(p.geometry("phi2")["forward_fp32_output_bytes"],26214400)

    def test_input_lengths_g50_pending_and_context(self):
        q=p.tiny_scope()
        self.assertEqual(len(q["inputs"]["forward_ids"]),128)
        self.assertEqual(len(q["inputs"]["generation_ids"]),23)
        self.assertEqual(q["generation"]["cache_tokens"],23+50-1)
        self.assertTrue(all(0<=x<128 for x in q["inputs"]["forward_ids"]))
        self.assertGreater(23,p.config_values("mistral7b",tiny=True)["sliding_window"])

    def test_actual_presence_still_does_not_qualify(self):
        inv={"roots":[{"models":[{"model_id":p.ROSTER["llama7b"]["model_id"],"snapshots":[{
            "path":"/tmp/snapshot","revision":"a"*40,"checkpoint_inputs_materialized":True}]}]}]}
        row=prepare.checkpoint_gaps({"fixture":inv})["llama7b"]
        self.assertEqual(row["status"],"NOT_LAUNCHABLE")
        self.assertFalse(row["observed_candidates"][0]["payload_identity_verified"])

    def test_70b_is_geometry_only_and_exceeds_known_local_ram(self):
        row=p.llama70b_requirements()
        self.assertEqual(row["fp16_weight_bytes"],137953296384)
        self.assertGreater(row["fp16_weight_bytes"],134741946368)
        self.assertEqual(row["status"],"NOT_LAUNCHABLE")


class ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a.cpu_only()
        cls.models={key:a.construct(key) for key in p.KEYS}

    def test_llama_inventory(self):
        a.validate_inventory("llama7b",a.inventory(self.models["llama7b"]))

    def test_mistral_inventory_and_gqa(self):
        model=self.models["mistral7b"]
        a.validate_inventory("mistral7b",a.inventory(model))
        self.assertEqual(model.model.layers[0].self_attn.k_proj.out_features,10)
        self.assertEqual(model.model.layers[0].self_attn.q_proj.out_features,40)

    def test_phi_inventory_and_partial_rotary(self):
        model=self.models["phi2"]
        a.validate_inventory("phi2",a.inventory(model))
        self.assertEqual(model.model.layers[0].self_attn.rotary_emb.dim,4)
        self.assertTrue(hasattr(model.model.layers[0].mlp,"fc1"))

    def test_missing_or_false_buffer_inventory_refused(self):
        row=a.inventory(self.models["phi2"])
        row["members"]=[m for m in row["members"] if not m["name"].endswith("sin_cached")]
        with self.assertRaisesRegex(ValueError,"rotary-buffer"):a.validate_inventory("phi2",row)

    def test_wrong_kv_shape_refused(self):
        _,obs=a.full_forward(self.models["mistral7b"],p.ids(7))
        a.validate_cache("mistral7b",obs["cache"],7)
        obs["cache"][0]["shape"][1]=4
        with self.assertRaisesRegex(ValueError,"KV geometry"):a.validate_cache("mistral7b",obs["cache"],7)

    def test_logical_shape_and_doubled_alias_accounting_refused(self):
        row=a.inventory(self.models["llama7b"])
        row["unique_weight_bytes"]*=2
        with self.assertRaisesRegex(ValueError,"unique weight"):a.validate_inventory("llama7b",row)

    def test_full_output_source_released_and_one_forward_observed(self):
        logits,info=a.full_forward(self.models["phi2"],p.ids(128))
        self.assertEqual(list(logits.shape),[1,128,128])
        self.assertEqual(info["actual_forward_count"],1)
        self.assertEqual(info["returned_source_logits_refs_alive"],0)

    def test_numeric_oracle_rejects_last_element_corruption(self):
        tensor,_=a.full_forward(self.models["llama7b"],p.ids(7))
        wrong=tensor.clone();wrong.reshape(-1)[-1]+=1
        with self.assertRaisesRegex(ValueError,"numerical oracle"):a.compare_tensor(wrong,tensor)

    def test_llama_native_and_production_g50(self):
        self.assertTrue(a.qualify_cpu("llama7b")["qualified"])

    def test_mistral_native_and_production_g50(self):
        self.assertTrue(a.qualify_cpu("mistral7b")["qualified"])

    def test_phi_native_and_production_g50(self):
        self.assertTrue(a.qualify_cpu("phi2")["qualified"])

    def test_production_rejects_padded_and_explicit_position_inputs(self):
        import torch
        from djinn.server.hybrid_executor import run_generation_loop
        model=self.models["phi2"]
        ids=torch.tensor([p.ids(7)])
        for name,value in (("attention_mask",torch.ones_like(ids)),("position_ids",torch.arange(7).reshape(1,-1))):
            with self.assertRaisesRegex(ValueError,"GENERATION_INPUT_UNSUPPORTED"):
                run_generation_loop(model,{"input_ids":ids,name:value},{"max_new_tokens":50})

    def test_retained_lru_cross_family_copy_semantics(self):
        result=a.lru_cpu_check()
        self.assertEqual(len(result["rows"]),12)
        self.assertEqual(result["final_resident"],[])
        self.assertTrue(any(row["hit"] for row in result["rows"]))
        self.assertTrue(any(row["evicted"] for row in result["rows"]))
        self.assertFalse(result["cuda_pin_qualified"])

    def test_host_image_mutation_detected(self):
        from OSDI_Evaluation.resubmission_replay.switching_compare.baseline import HostImage
        image=HostImage(copy.deepcopy(self.models["phi2"]),pin=False)
        image.host[0][0]^=1
        with self.assertRaisesRegex(AssertionError,"mutated"):image.assert_host_unchanged()

    def test_synthetic_snapshot_has_honest_identity(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            out=prepare.synthetic_cache(Path(root)/"cache")
            for key,row in out["models"].items():
                self.assertTrue(row["model_id"].startswith("djinn-fixtures/"))
                self.assertEqual(len(row["revision"]),40)
                self.assertEqual(row["loaded_commit_hash"],row["revision"])
                self.assertIn("not_upstream",row["identity_kind"])
            self.assertFalse(out["actual_model_qualified"])


if __name__=="__main__":unittest.main()
