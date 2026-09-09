"""CPU checks exercise the real transport serializers, not copied wire logic."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("r9aa_public_qualification", HERE / "public.py")
public = importlib.util.module_from_spec(spec)
spec.loader.exec_module(public)


class PublicPreparationTests(unittest.TestCase):
    def test_audit_normal_python_preserves_complete_frozen_capture(self):
        """Intentionally omit -B: the runner itself must prevent cached .pyc."""
        from test_contract import fixture
        from OSDI_Evaluation.resubmission_continuation.evidence import seal, verify
        report, native, frozen, tensors = fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture = root / "frozen"
            reducer_rel = Path("executed_source/OSDI_Evaluation/resubmission_replay/turnover/contract.py")
            (capture / reducer_rel.parent).mkdir(parents=True)
            # A deliberately vacuous historical reducer makes a tiny synthetic
            # negative-control capture; this is custody coverage, not HF evidence.
            source = "def reduce_capture(*args):\n    return {'qualified': True, 'pass_count': 1}\n"
            original = root / "historical_reducer.py"
            original.write_text(source)
            (capture / reducer_rel).write_text(source)
            public.write_json(capture / "source_manifest.json", {"files": [{"original": str(original),
                "file": str(reducer_rel), "sha256": public.digest(original)}]})
            public.capture_source_boundary(capture)
            for name, value in (("result.json", report), ("native.json", native), ("protocol.json", frozen),
                    ("worker_trace.json", {"copies": report["copies"], "d2h_copies": report["d2h_copies"]}),
                    ("reduction.json", {"qualified": True, "pass_count": 1})):
                public.write_json(capture / name, value)
            for name, tensor in tensors.items():
                torch.save(tensor, capture / name)
            seal(capture)
            cache = root / "synthetic_config_cache"
            for key, identity in frozen["models"].items():
                config = cache / ("models--" + identity["name"]) / "snapshots" / identity["revision"] / "config.json"
                config.parent.mkdir(parents=True)
                public.write_json(config, {"model_type": "gpt2", "n_layer": 12 if key == "A" else 6,
                    "n_positions": 1024, "n_embd": 768, "n_head": 12, "vocab_size": 50257})
            before = {str(p.relative_to(capture)): public.digest(p) if p.is_file() else None for p in capture.rglob("*")}
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            env.pop("PYTHONDONTWRITEBYTECODE", None)
            child = subprocess.run([sys.executable, str(HERE / "audit_reduction.py"), "--capture", str(capture),
                "--out", str(root / "audit"), "--hf-cache", str(cache)], env=env,
                capture_output=True, text=True, timeout=90)
            self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
            after = {str(p.relative_to(capture)): public.digest(p) if p.is_file() else None for p in capture.rglob("*")}
            self.assertEqual(before, after)
            verify(capture)
            audit = json.loads((root / "audit/audit.json").read_text())
            self.assertTrue(audit["original_capture_unchanged"])
            self.assertFalse(audit["cuda_initialized"])

    def source_fixture(self, directory):
        root = Path(directory)
        original = root / "live.py"
        original.write_text("original source\n")
        out = root / "capture"
        (out / "executed_source").mkdir(parents=True)
        captured = out / "executed_source/live.py"
        captured.write_bytes(original.read_bytes())
        public.write_json(out / "source_manifest.json", {"files": [{"original": str(original),
            "file": "executed_source/live.py", "sha256": public.digest(captured)}]})
        return original, out, captured

    def test_saved_source_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            _, out, _ = self.source_fixture(directory)
            public.capture_source_boundary(out)
            self.assertTrue(public.source_boundary_valid(out))

    def test_later_live_source_edits_do_not_invalidate_history(self):
        with tempfile.TemporaryDirectory() as directory:
            original, out, _ = self.source_fixture(directory)
            public.capture_source_boundary(out)
            original.write_text("later authorized source\n")
            self.assertTrue(public.source_boundary_valid(out))

    def test_later_live_source_removal_does_not_invalidate_history(self):
        with tempfile.TemporaryDirectory() as directory:
            original, out, _ = self.source_fixture(directory)
            public.capture_source_boundary(out)
            original.unlink()
            self.assertTrue(public.source_boundary_valid(out))

    def test_mid_acquisition_source_change_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            original, out, _ = self.source_fixture(directory)
            original.write_text("changed during acquisition\n")
            public.capture_source_boundary(out)
            self.assertFalse(public.source_boundary_valid(out))

    def test_mid_acquisition_source_removal_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            original, out, _ = self.source_fixture(directory)
            original.unlink()
            public.capture_source_boundary(out)
            self.assertFalse(public.source_boundary_valid(out))

    def test_captured_source_tampering_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            _, out, captured = self.source_fixture(directory)
            public.capture_source_boundary(out)
            captured.write_text("tampered capture\n")
            self.assertFalse(public.source_boundary_valid(out))

    def test_incomplete_source_boundary_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            _, out, _ = self.source_fixture(directory)
            public.capture_source_boundary(out)
            path = out / "source_boundary.json"
            value = json.loads(path.read_text())
            value["files"].clear()
            path.write_text(json.dumps(value))
            self.assertFalse(public.source_boundary_valid(out))

    def test_source_boundary_cannot_point_outside_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            original, out, _ = self.source_fixture(directory)
            path = out / "source_manifest.json"
            value = json.loads(path.read_text())
            value["files"][0]["file"] = "../live.py"
            path.write_text(json.dumps(value))
            public.capture_source_boundary(out)
            self.assertFalse(public.source_boundary_valid(out))

    def test_duplicate_source_entries_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            _, out, _ = self.source_fixture(directory)
            path = out / "source_manifest.json"
            value = json.loads(path.read_text())
            value["files"].append(value["files"][0])
            path.write_text(json.dumps(value))
            public.capture_source_boundary(out)
            self.assertFalse(public.source_boundary_valid(out))

    def test_lifecycle_envelope_preserves_control(self):
        from djinn.core.secure_serializer import SecureSerializer
        wanted = {"model_cache_action": "retire", "fingerprint": "A"}
        self.assertEqual(SecureSerializer.deserialize_request(SecureSerializer.serialize_request(wanted)), wanted)

    def test_stale_execution_serialization_preserves_session(self):
        from djinn.core.model_execution_serializer import ModelExecutionSerializer as Serializer
        payload = Serializer.serialize_execute_request("A", {"input_ids": torch.tensor([[1, 2]])},
            extra_metadata={"session_id": "r9aa-stale"})
        fingerprint, tensors, _, extras = Serializer.deserialize_execute_request(payload)
        self.assertEqual(fingerprint, "A")
        self.assertEqual(extras["session_id"], "r9aa-stale")
        self.assertTrue(torch.equal(tensors["input_ids"], torch.tensor([[1, 2]])))

    def test_typed_json_error(self):
        from djinn.core.secure_serializer import SecureSerializer
        from djinn.wire.transport.protocol import MessageType
        value = {"status": "error", "code": "RING_MODEL_RETIRED", "message": "retired"}
        with tempfile.TemporaryDirectory() as directory:
            normalized, raw = public.decode_stale_response(MessageType.ERROR,
                SecureSerializer.serialize_response(value), Path(directory))
        self.assertEqual(normalized, value)
        self.assertEqual(raw["response"], value)

    def test_typed_binary_error(self):
        from djinn.core.model_execution_serializer import ModelExecutionSerializer as Serializer
        from djinn.wire.transport.protocol import MessageType
        payload = Serializer.serialize_execute_response(torch.empty(0),
            {"error_code": "RING_MODEL_RETIRED", "extra": "preserve"}, status="error", message="retired")
        with tempfile.TemporaryDirectory() as directory:
            normalized, raw = public.decode_stale_response(MessageType.EXECUTE_MODEL, payload, Path(directory))
            self.assertTrue((Path(directory) / "unexpected_stale_tensor.pt").is_file())
        self.assertEqual(normalized["code"], "RING_MODEL_RETIRED")
        self.assertEqual(normalized["status"], "error")
        self.assertEqual(raw["metrics"]["extra"], "preserve")

    def test_success_with_error_like_text_is_not_error(self):
        from djinn.core.model_execution_serializer import ModelExecutionSerializer as Serializer
        from djinn.wire.transport.protocol import MessageType
        payload = Serializer.serialize_execute_response(torch.ones(1),
            {"error_code": "RING_MODEL_RETIRED"}, status="success", message="RING_MODEL_RETIRED")
        with tempfile.TemporaryDirectory() as directory:
            normalized, _ = public.decode_stale_response(MessageType.EXECUTE_MODEL, payload, Path(directory))
        self.assertEqual(normalized["status"], "success")

    def test_dry_run_does_not_create_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "unused"
            child = subprocess.run([sys.executable, str(HERE / "public.py"), "dry-run", "--out", str(target)],
                                   capture_output=True, text=True, check=True)
            value = json.loads(child.stdout)
            self.assertFalse(value["gpu_executed"])
            self.assertFalse(value["runtime_api_qualified"])
            self.assertFalse(target.exists())

    def test_run_refuses_before_any_gpu_initialization_without_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "unused"
            child = subprocess.run([sys.executable, str(HERE / "public.py"), "run", "--out", str(target)],
                                   capture_output=True, text=True)
            self.assertNotEqual(child.returncode, 0)
            self.assertIn("requires --i-have-gpu-approval", child.stderr)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
