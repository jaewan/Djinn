"""Small CPU reader controls plus explicit opt-in sealed actual-fixture replay.

Set R9AH_ROSTER_CAPTURE_ROOT to the closed na1 scratch containing captures/ and
guards/. No GPU is initialized, no capture is modified, and no acquisition code
is imported. The mutation lane bypasses seals deliberately to test the logic.
"""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

_spec = importlib.util.spec_from_file_location("r9ah_independent_family_reader", Path(__file__).with_name("reduce.py"))
r = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r)


def replace(tree, path, value):
    for key in path[:-1]: tree = tree[key]
    tree[path[-1]] = value


def plain(value):
    if isinstance(value, r.ledger.Prefix): return [dict(row) for row in value]
    if isinstance(value, dict): return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list): return [plain(v) for v in value]
    return value


class SmallReaderTests(unittest.TestCase):
    def test_explicit_family_buffer_geometry(self):
        self.assertEqual({k: sum(x["bytes"] for x in r.buffers(k).values()) for k in r.p.KEYS},
                         {"llama7b": 100, "mistral7b": 80, "phi2": 16416})
        self.assertEqual(r.p.config_values("mistral7b", tiny=True)["num_key_value_heads"], 1)
        self.assertEqual(r.p.parameter_shapes("phi2", tiny=True)["lm_head.bias"], [128])

    def test_full_values_not_argmax_or_partial(self):
        good = torch.arange(128, dtype=torch.float32).reshape(1, 1, 128)
        r.equal(good, good.clone())
        wrong = good.clone(); wrong[0, 0, 0] += .25
        candidates = [wrong, good[:, :, :-1], good.half(), good.reshape(1, 128), torch.full_like(good, float("nan"))]
        for value in candidates:
            with self.subTest(shape=list(value.shape), dtype=str(value.dtype)):
                with self.assertRaises(ValueError): r.equal(good, value)

    def test_strict_tokens_and_no_kv_aliases(self):
        r.tokens([3] * 50)
        for value in ([True] * 50, [3] * 49, [128] * 50, [-1] * 50):
            with self.subTest(tokens=value[:1]):
                with self.assertRaises(ValueError): r.tokens(value)
        for alias in ("past_key_values", "past_key_value", "pkv", "kv_cache", "kv_tensors"):
            with self.subTest(alias=alias):
                with self.assertRaises(ValueError): r.no_kv({"metrics": {alias: []}})

    def test_duplicate_json_and_output_path_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.json"
            path.write_text('{"model":1,"model":2}')
            with self.assertRaises(ValueError): r.read(path)
            with self.assertRaises(ValueError): r.load_output(tmp, "../escaping.pt")

    def test_no_production_or_gpu_execution_import(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertNotIn("djinn.server.hybrid_executor", sys.modules)
        self.assertNotIn("OSDI_Evaluation.resubmission_replay.switching_compare.baseline", sys.modules)


@unittest.skipUnless(os.environ.get("R9AH_ROSTER_CAPTURE_ROOT"), "explicit closed synthetic GPU fixture required")
class ActualCaptureReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["R9AH_ROSTER_CAPTURE_ROOT"]).resolve()
        cls.paths = {k: cls.root / "captures" / f"{k}_v1" for k in ("reference", "baseline", "public")}
        cls.guards = {k: cls.root / "guards" / f"{k}_v1.status.json" for k in cls.paths}
        spec = r.read(cls.paths["reference"] / "protocol.json")
        public = plain(r.ledger.resolver(r.read(cls.paths["public"] / "copy_ledger.json"))(r.read(cls.paths["public"] / "result.json")))
        cls.raw = {"spec": spec, "native": r.read(cls.paths["reference"] / "reference.json"),
            "baseline": r.read(cls.paths["baseline"] / "result.json"), "public": public,
            "worker": r.read(cls.paths["public"] / "worker_trace.json")}
        cls.outputs = {(role, path.name): r.load_output(root, path.name) for role, root in cls.paths.items() for path in root.glob("*.pt")}
        cls.initial_manifests = {str(path): r.digest(path / "manifest.json") for path in cls.paths.values()}

    @classmethod
    def tearDownClass(cls):
        assert all(r.digest(Path(path) / "manifest.json") == sha for path, sha in cls.initial_manifests.items())
        assert not torch.cuda.is_initialized()

    def audit(self, data=None, output_override=None):
        data = self.raw if data is None else data
        def load(role, name):
            if output_override and (role, name) in output_override: return output_override[(role, name)]
            return self.outputs[(role, name)]
        return r.audit(**data, load=load)

    def test_complete_sealed_actual_capture_positive(self):
        result = r.evaluate(**self.paths, guard_paths=self.guards)
        self.assertTrue(result["qualified"], [x for x in result["checks"] if not x["passed"]])
        self.assertEqual(len(result["checks"]), 33)
        self.assertFalse(result["original_model_qualified"])
        self.assertFalse(result["public_p128_gpu_qualified"])
        self.assertFalse(result["performance_comparison"])

    def test_actual_raw_logic_positive_and_mutations(self):
        result = self.audit()
        self.assertTrue(result["qualified"], [x for x in result["checks"] if not x["passed"]])
        data = self.raw
        fp = data["public"]["fingerprints"]["llama7b"]
        native_ids = list(data["native"]["models"]["llama7b"]["generated_ids"])
        native_ids[0] = (native_ids[0] + 1) % 128
        mutations = [
            ("native_ids", ("native", "models", "llama7b", "generated_ids"), native_ids),
            ("native_revision", ("native", "models", "phi2", "revision"), "0" * 40),
            ("native_count", ("native", "models", "mistral7b", "repeat_ids"), [1] * 49),
            ("baseline_missing", ("baseline", "requests"), data["baseline"]["requests"][:-1]),
            ("baseline_extra", ("baseline", "requests"), data["baseline"]["requests"] + data["baseline"]["requests"][-1:]),
            ("baseline_hit", ("baseline", "requests", 0, "hit"), True),
            ("baseline_budget", ("baseline", "requests", 0, "resident_bytes"), 0),
            ("baseline_offset", ("baseline", "requests", 0, "offset"), 0),
            ("baseline_transfer", ("baseline", "requests", 0, "weight_h2d_bytes"), 0),
            ("baseline_lifetime", ("baseline", "requests", 11, "session_cleanup", "cache_is_none"), False),
            ("baseline_no_weakrefs", ("baseline", "requests", 11, "session_cleanup", "observed_tensor_objects_before_close"), 0),
            ("baseline_member", ("baseline", "requests", 0, "inventories", "llama7b", "bindings"), []),
            ("baseline_storage", ("baseline", "requests", 0, "inventories", "llama7b", "bindings", 0, "storage_id"), -1),
            ("baseline_gpu_cap", ("baseline", "requests", 0, "resources", "cuda_reserved_bytes"), 5 * 1024**3),
            ("public_missing", ("public", "requests"), data["public"]["requests"][:-1]),
            ("public_extra", ("public", "requests"), data["public"]["requests"] + data["public"]["requests"][-1:]),
            ("public_hit", ("public", "requests", 0, "hit"), True),
            ("public_wrong_close_owner", ("public", "requests", 11, "close", "session_id"), "foreign"),
            ("public_wrong_request_owner", ("public", "requests", 0, "owner"), "foreign"),
            ("public_gpu_client", ("public", "client_visible_gpus"), 1),
            ("public_unknown_host", ("public", "client_memory", "rss_bytes"), None),
            ("public_generation_count", ("public", "requests", 0, "generation", "generated_token_count"), 49),
            ("public_pending_suffix", ("public", "requests", 0, "generation", "pending_suffix"), []),
            ("public_cache_count", ("public", "requests", 0, "generation", "cached_generated_tokens"), 50),
            ("public_raw_dtype", ("public", "requests", 0, "complete_decoded_response", "result", "dtype"), "torch.float16"),
            ("public_gqa_wrong", ("public", "requests", 3, "close", "closed", "kv_bytes"), 46080),
            ("public_wrong_interval", ("public", "requests", 0, "after", "models", fp, "parameters", 0, "pointer"), 0),
            ("public_wrong_instance", ("public", "requests", 0, "after", "models", fp, "instance"), -1),
            ("public_missing_buffer", ("public", "requests", 0, "after", "models", fp, "buffers"), []),
            ("public_aux_dtype", ("public", "requests", 0, "after", "models", fp, "buffers", 0, "dtype"), "torch.float16"),
            ("public_active_aux_cpu", ("public", "requests", 0, "after", "models", fp, "buffers", 0, "device"), "cpu"),
            ("public_first_load_gpu_aux", ("public", "setup", 0, "registered", "models", fp, "buffers", 0, "device"), "cuda:0"),
            ("public_copy_scalar", ("public", "requests", 0, "buffer_h2d_bytes"), 0),
            ("public_copy_count", ("public", "requests", 0, "after", "copy_count"), 0),
            ("public_forward_count", ("public", "requests", 11, "after", "forward_count"), 11),
            ("public_final_owner", ("public", "final", "sessions", "r9ab-000-llama7b", "state"), "active"),
            ("public_final_refs", ("public", "final", "sessions", "r9ab-000-llama7b", "refs"), 1),
            ("public_final_kv", ("public", "final", "kv_sessions"), ["r9ab-000-llama7b"]),
            ("worker_owner", ("worker", "forwards", 11, "owner"), "foreign"),
            ("worker_count", ("worker", "forwards"), data["worker"]["forwards"][:-1]),
            ("worker_failed", ("worker", "forwards", 0, "success"), False),
            ("worker_reloaded", ("worker", "loads"), data["worker"]["loads"] + data["worker"]["loads"][:1]),
            ("worker_lifecycle", ("worker", "lifecycle", 0, "fingerprint"), "foreign"),
            ("worker_lifecycle_extra", ("worker", "lifecycle"), data["worker"]["lifecycle"] + data["worker"]["lifecycle"][:1]),
        ]
        for name, path, value in mutations:
            with self.subTest(mutation=name):
                changed = copy.deepcopy(data)
                replace(changed, path, value)
                result = self.audit(changed)
                self.assertFalse(result["qualified"], name)
                self.assertEqual(result["policy_histories"], {})

    def test_numerical_last_element_controls_against_actual_arrays(self):
        for role, file in (("reference", self.raw["native"]["models"]["phi2"]["repeat_logits_file"]),
                           ("baseline", self.raw["baseline"]["requests"][-1]["logits_file"]),
                           ("public", self.raw["public"]["requests"][-1]["logits_file"]),
                           ("public", self.raw["public"]["requests"][-1]["complete_decoded_response"]["result"]["tensor_file"])):
            with self.subTest(role=role, file=file):
                wrong = self.outputs[(role, file)].clone(); wrong[0, 0, -1] += 1
                self.assertFalse(self.audit(output_override={(role, file): wrong})["qualified"])

    def test_guard_raw_counterexamples_do_not_rely_on_seal_failures(self):
        path = self.guards["public"]
        original = r.read(path)
        mutations = [("scope_sha256", "0" * 64), ("role", "reference"), ("returncode", 2),
            ("failure", "timeout"), ("shared_functional_only", False)]
        for field, value in mutations:
            with self.subTest(field=field):
                changed = copy.deepcopy(original); changed[field] = value
                prior_read = r.read
                with patch.object(r, "read", side_effect=lambda target: changed if Path(target) == path else prior_read(target)):
                    with self.assertRaises(ValueError): r.guard_check(path, self.paths["public"], self.raw["spec"], "public")
        for field, value in (("cleanup_complete", False), ("active_remaining", [{"pid": 1}])):
            with self.subTest(cleanup=field):
                changed = copy.deepcopy(original); changed["cleanup"][field] = value
                prior_read = r.read
                with patch.object(r, "read", side_effect=lambda target: changed if Path(target) == path else prior_read(target)):
                    with self.assertRaises(ValueError): r.guard_check(path, self.paths["public"], self.raw["spec"], "public")


if __name__ == "__main__": unittest.main()
