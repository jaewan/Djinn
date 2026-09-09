"""Actual forty-layer CPU mechanics; no13B, wire, pinning or timing claim."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from OSDI_Evaluation.resubmission_replay.whitebox_13b import acquire, adapters, protocol


def tiny_model():
    scope = protocol.tiny_protocol()
    torch.manual_seed(scope["model"]["seed"])
    m = scope["model"]
    config = LlamaConfig(vocab_size=m["vocab_size"], hidden_size=m["hidden_size"],
        intermediate_size=m["intermediate_size"], num_hidden_layers=m["layers"],
        num_attention_heads=m["num_attention_heads"], num_key_value_heads=m["num_key_value_heads"],
        pretraining_tp=1, attention_dropout=0.0, use_cache=False)
    config._attn_implementation = "eager"
    return LlamaForCausalLM(config).float().eval()


class ComponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory()
        cls.out = Path(cls.directory.name)
        cls.model, cls.scope = tiny_model(), protocol.tiny_protocol()
        cls.report = acquire.run_component(cls.scope, cls.model, cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def load(self, row, stage):
        return torch.load(self.out / row["outputs"][stage]["tensor_file"], map_location="cpu", weights_only=True)

    def test_complete_five_cut_matrix_and_full_outputs(self):
        self.assertTrue(self.report["completed"], self.report.get("traceback"))
        self.assertEqual([r["case_id"] for r in self.report["rows"]], protocol.expected_cases(self.scope))
        for row in self.report["rows"]:
            with self.subTest(cut=row["cut_count"]):
                self.assertEqual(set(row["outputs"]), set(acquire.OUTPUT_STAGES))
                native, donor = self.load(row, "native_identity_1"), self.load(row, "native_donor_1")
                self.assertTrue(torch.equal(native, self.load(row, "native_identity_2")))
                self.assertTrue(torch.equal(donor, self.load(row, "native_donor_2")))
                self.assertFalse(torch.allclose(native, donor, atol=1e-6, rtol=1e-5))
                for stage in acquire.OUTPUT_STAGES:
                    value = self.load(row, stage)
                    self.assertEqual(tuple(value.shape), (1, 7, 128))
                    self.assertEqual(value.dtype, torch.float32)
                    self.assertTrue(bool(torch.isfinite(value).all()))
                    target = self.load(row, "native_donor_capture") if stage.endswith("donor_capture") else donor if stage in ("native_donor_1", "native_donor_2", "production_donor", "retained_donor") else native
                    self.assertTrue(torch.allclose(value, target, atol=1e-6, rtol=1e-5), stage)
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_suffix_visits_and_no_early_stop_claim(self):
        for row in self.report["rows"]:
            for stage, output in row["outputs"].items():
                full = stage.startswith("native") or stage.endswith("capture")
                expected = [f"block:{i}" for i in range(0 if full else row["cut_count"], 40)] + ["final_norm", "lm_head"]
                self.assertEqual(output["visits"], expected, (row["case_id"], stage))
                self.assertFalse(output["grad_enabled"])
                self.assertLessEqual(output["start_ns"], output["output_ready_ns"])
                self.assertLessEqual(output["output_ready_ns"], output["cpu_materialized_ns"])
                self.assertLessEqual(output["cpu_materialized_ns"], output["evidence_durable_ns"])

    def test_immutable_backing_real_refusals_and_nonvacuous_cleanup(self):
        for row in self.report["rows"]:
            for arm in ("production", "retained"):
                snapshots = row["states"][arm]
                def content(snapshot, field="members"):
                    return {member["name"]: (member["shape"], member["dtype"], member["content_sha256"]) for member in snapshot[field]}
                initial = content(snapshots["captured"])
                self.assertTrue(initial)
                for stage in ("parked", "restored", "identity", "donor", "identity_after"):
                    self.assertEqual(content(snapshots[stage]), initial)
                if arm == "retained":
                    self.assertEqual(snapshots["captured"]["authoritative_host_members"], [])
                    for stage in ("parked", "restored", "identity", "donor", "identity_after"):
                        self.assertEqual(content(snapshots[stage], "authoritative_host_members"), initial)
                operations = [e["operation"] for e in row["lifecycle"] if e["arm"] == arm]
                self.assertEqual(operations, ["capture", "donor_capture", "park", "restore", "identity", "donor", "identity_after", "close"])
            self.assertGreater(row["cleanup"]["observed_tensor_refs"], 0)
            for field in ("live_tensor_refs", "store_entries", "records", "retained_states", "retained_host_images"):
                self.assertEqual(row["cleanup"][field], 0)
            self.assertEqual([c["name"] for c in row["controls"]], ["foreign_owner", "missing_backing", "stale_handle"])
            for control in row["controls"]:
                self.assertTrue(control["error"])
                self.assertTrue(control["exception_type"])
                self.assertFalse(control["output_produced"])
                self.assertEqual(control["visits"], [])

    def test_production_only_missing_norm_mutation_changes_output_and_visits(self):
        from djinn.server.continuation_executor import SuffixAdapter
        original = SuffixAdapter.suffix
        def omitted(adapter, *args, **kwargs):
            norm = adapter.model.model.norm
            adapter.model.model.norm = torch.nn.Identity()
            try: return original(adapter, *args, **kwargs)
            finally: adapter.model.model.norm = norm
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(SuffixAdapter, "suffix", omitted):
            row = acquire._run_cut(self.scope, self.model, Path(directory), 39)
            def load(stage): return torch.load(Path(directory) / row["outputs"][stage]["tensor_file"], weights_only=True)
            self.assertNotIn("final_norm", row["outputs"]["production_identity"]["visits"])
            self.assertFalse(torch.allclose(load("production_identity"), load("native_identity_1"), atol=1e-6, rtol=1e-5))
            self.assertTrue(torch.allclose(load("retained_identity"), load("native_identity_1"), atol=1e-6, rtol=1e-5))

    def test_failure_preserves_partial_outputs_and_cleanup(self):
        from djinn.server.continuation_executor import SuffixAdapter
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(SuffixAdapter, "suffix", side_effect=RuntimeError("injected suffix failure")):
            out = Path(directory)
            result = acquire.run_component(self.scope, self.model, out)
            self.assertFalse(result["completed"])
            failed = json.loads((out / "cut-01.failed.json").read_text())
            self.assertIn("injected suffix", failed["error"])
            self.assertTrue((out / "cut-01_native_identity_1.pt").is_file())
            self.assertEqual(failed["cleanup"]["store_entries"], 0)
            self.assertEqual(failed["cleanup"]["retained_states"], 0)

    def test_retained_resume_borrows_context_after_explicit_restore(self):
        worker = adapters.RetainedLlama(self.model, "test-model")
        ids = torch.tensor([self.scope["inputs"]["recipient_ids"]])
        _, handle = worker.capture("A", ids, 9)
        worker.park_owner("A"); worker.restore_owner("A")
        context = worker.states[handle].state["context"]
        before = {i: id(value) for i, value in context.items()}
        with mock.patch.object(adapters, "tree_copy", side_effect=AssertionError("extra tree copy")):
            logits = worker.resume("A", handle)
        self.assertEqual(before, {i: id(value) for i, value in context.items()})
        self.assertEqual(tuple(logits.shape), (1, 7, 128))
        with self.assertRaises(PermissionError): worker.resume("B", handle)
        worker.close("A")
        self.assertFalse(worker.states or worker.host_images)

    def test_host_only_mutation_is_observed_independently_of_restored_state(self):
        worker = adapters.RetainedLlama(self.model, "test-model")
        ids = torch.tensor([self.scope["inputs"]["recipient_ids"]])
        handle = worker.capture("A", ids, 9)[1]
        try:
            worker.park_owner("A")
            worker.restore_owner("A")
            current = worker.states[handle].state["hidden"]
            authoritative = worker.host_images[handle]["hidden"]
            self.assertNotEqual(current.untyped_storage()._cdata, authoritative.untyped_storage()._cdata)
            before = worker.snapshot("A")
            authoritative[0, 0, 0] += 1.0
            after = worker.snapshot("A")
            def digests(snapshot, field):
                return {member["name"]: member["content_sha256"] for member in snapshot[field]}
            self.assertEqual(digests(before, "members"), digests(after, "members"))
            self.assertNotEqual(digests(before, "authoritative_host_members"), digests(after, "authoritative_host_members"))
            self.assertNotEqual(digests(after, "members")["recipient.hidden"],
                digests(after, "authoritative_host_members")["recipient.hidden"])
        finally:
            worker.close("A")

    def test_timed_stats_scope_excludes_authoritative_copies_without_hashing(self):
        worker = adapters.RetainedLlama(self.model, "test-model")
        ids = torch.tensor([self.scope["inputs"]["recipient_ids"]])
        worker.capture("A", ids, 9)
        try:
            worker.park_owner("A")
            worker.restore_owner("A")
            with mock.patch.object(adapters, "content_sha256", side_effect=AssertionError("hash inside timed stats")):
                stats = worker.stats("A")
            self.assertEqual(stats["accounting_scope"], "current_state_only_excludes_separate_authoritative_host_images")
            self.assertGreater(worker.snapshot("A")["all_owned_unique_host_bytes"], stats["host_bytes"])
        finally:
            closed = worker.close("A")
        self.assertEqual(closed["host_bytes"], 0)
        self.assertEqual(closed["accounting_scope"], "current_state_only_excludes_separate_authoritative_host_images")

    def test_fresh_results_and_actual_scope_refusal(self):
        with self.assertRaises(RuntimeError): acquire.run_component(self.scope, self.model, self.out)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError): acquire.run_component(protocol.actual_protocol(), self.model, Path(directory))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(acquire.main(["dry-run"]), 0)
        value = json.loads(output.getvalue())
        self.assertEqual(value["status"], "NOT_LAUNCHABLE")
        self.assertFalse(value["model_values_loaded"] or value["gpu_executed"])
        with contextlib.redirect_stdout(io.StringIO()): self.assertEqual(acquire.main(["actual"]), 2)


if __name__ == "__main__":
    unittest.main()
