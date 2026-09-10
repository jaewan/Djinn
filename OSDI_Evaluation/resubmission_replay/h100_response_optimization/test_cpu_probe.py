"""Bounded fixtures for component controls; these are not 250 MiB measurements."""
import ast
import json
from pathlib import Path
import shutil

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.h100_response_optimization import cpu_probe as probe


@pytest.fixture
def original_repo(tmp_path):
    """Make only the old method body; its globals still come from the real module."""
    root = tmp_path / "original"
    root.mkdir()
    original = probe._without_receipt_guards(probe._method_ast(probe.support.REPO / probe.SOURCE_NAMES[0]))
    source = ast.unparse(ast.Module(body=[ast.ClassDef(name="DjinnCoordinator", bases=[],
        keywords=[], body=[original], decorator_list=[])], type_ignores=[])) + "\n"
    path = root / probe.SOURCE_NAMES[0]
    path.parent.mkdir(parents=True)
    path.write_text(source)
    for name in probe.SOURCE_NAMES[1:]:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(probe.support.REPO / name, target)
    return root


def _minimal_snapshot(out, extra=()):
    """Keep the fixture independent of unrelated concurrently edited sources."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    path = Path(probe.__file__)
    probe.support.write_json(out / "source_manifest.json", {"files": [
        {"original": str(path), "sha256": probe.evidence.digest(path)}
    ]})


@pytest.mark.parametrize("variant", probe.VARIANTS)
def test_small_real_loopback_preserves_frames_owning_outputs_and_cleanup(
    monkeypatch, tmp_path, original_repo, variant
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("DJINN_TRAFFIC_RECEIPTS_PATH", raising=False)
    shape = (1, 8, 32)
    monkeypatch.setattr(probe, "SHAPE", shape)
    monkeypatch.setattr(probe, "TENSOR_BYTES", 1024)
    monkeypatch.setattr(probe, "fixture", lambda: _small_fixture(shape))
    # Function defaults are intentionally fixed to the full production geometry;
    # adapt only this bounded test call, without exposing a CLI geometry switch.
    validate = probe.validate_output
    monkeypatch.setattr(probe, "validate_output", lambda value, expected, body:
                        validate(value, expected, body, shape=shape))
    monkeypatch.setattr(probe.support, "snapshot", _minimal_snapshot)
    out = tmp_path / ("capture_" + variant)

    assert probe.acquire(variant, out, original_repo) == 0

    report = json.loads((out / "report.json").read_text())
    assert report["completed"] and report["source_unchanged"]
    assert report["sender_exit_code"] == 0
    assert report["shape"] == list(shape)
    assert report["tensor_bytes"] == 1024
    assert report["real_loopback_socket"] and report["modeled_sender"]
    assert not report["real_model_execution"] and not report["receipt_recording_enabled"]
    assert report["method"]["production_class_patched"] is False
    assert [row["name"] for row in report["rounds"]] == ["warmup", "observed"]
    for row in report["rounds"]:
        assert row["frame_equality"]["exact_equal"]
        assert row["output"]["complete_equal"]
        assert row["output"]["independent_owning_decode"]
        assert row["sender"]["client_timing_finished_before_evidence"]
        assert row["sender"]["transport"]["bytes"] == row["sender"]["frame_bytes"] + 9
        assert row["resources_after"]["cuda_initialized"] is False
        output = torch.load(out / row["output_file"], weights_only=True, map_location="cpu")
        assert torch.equal(output, _small_fixture(shape))
        digest_events = [event for event in row["events"] if event["name"] == "frame_payload_sha256"]
        assert len(digest_events) == (2 if variant == "original" else 0)
        assert row["timing_finished_ns"] <= row["validation_and_persistence_finished_ns"]
    probe.evidence.verify(out)


def _small_fixture(shape):
    # Independent NumPy-free expression of the synthetic input formula.
    values = [(index % 65521 - 32760) / 128 for index in range(256)]
    return torch.tensor(values, dtype=torch.float32).reshape(shape)


def test_old_method_loader_does_not_patch_class_and_rejects_extra_change(original_repo):
    from djinn.core.coordinator import DjinnCoordinator
    current = DjinnCoordinator._send_tcp_request
    old, identity = probe.coordinator_method("original", original_repo)
    assert DjinnCoordinator._send_tcp_request is current
    assert old is not current
    assert identity["only_two_receipt_guards_differ"]
    path = original_repo / probe.SOURCE_NAMES[0]
    source = path.read_text()
    assert "1024 * 1024 * 1024" in source
    path.write_text(source.replace("1024 * 1024 * 1024", "2 * 1024 * 1024 * 1024", 1))
    with pytest.raises(ValueError, match="differs beyond"):
        probe.coordinator_method("original", original_repo)


def test_validation_failure_seals_capture_restores_observers_and_reaps_own_sender(
    monkeypatch, tmp_path, original_repo
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("DJINN_TRAFFIC_RECEIPTS_PATH", raising=False)
    shape = (1, 8, 32)
    monkeypatch.setattr(probe, "SHAPE", shape)
    monkeypatch.setattr(probe, "TENSOR_BYTES", 1024)
    monkeypatch.setattr(probe, "fixture", lambda: _small_fixture(shape))
    monkeypatch.setattr(probe.support, "snapshot", _minimal_snapshot)

    def reject(value, expected, body):
        raise ValueError("injected full-output validation failure")

    monkeypatch.setattr(probe, "validate_output", reject)
    out = tmp_path / "failed_capture"

    assert probe.acquire("digest_only", out, original_repo) == 1

    report = json.loads((out / "report.json").read_text())
    assert not report["completed"]
    assert report["failure"] == {"type": "ValueError", "message": "injected full-output validation failure"}
    assert report["own_sender_terminated_after_failure"]
    assert report["sender_exit_code"] == -15
    trace = json.loads((out / "client_trace.json").read_text())
    assert len(trace["restoration"]) == 5
    assert all(row["exact_original_restored"] and not row["foreign_change"] for row in trace["restoration"])
    assert (out / "warmup_sender_frame.bin").is_file()
    probe.evidence.verify(out)


def test_complete_byte_comparison_rejects_mutation_and_missing_tail(tmp_path):
    path = tmp_path / "frame.bin"
    path.write_bytes(b"abcdef")
    assert probe.exact_file_bytes(path, b"abcdef")["compared_bytes"] == 6
    with pytest.raises(ValueError, match="differs"):
        probe.exact_file_bytes(path, b"abcdeg")
    with pytest.raises(ValueError, match="differs"):
        probe.exact_file_bytes(path, b"abc")
    with pytest.raises(ValueError, match="length differs"):
        probe.exact_file_bytes(path, b"abcdefg")


def test_output_validator_rejects_wrong_full_values_and_geometry():
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    expected = _small_fixture((1, 8, 32))
    body = ModelExecutionSerializer.serialize_execute_response(expected, probe.METRICS, status="success")
    value, _, _, _ = ModelExecutionSerializer.deserialize_execute_response(body)
    value.reshape(-1)[-1] += 1
    with pytest.raises(ValueError, match="values differ"):
        probe.validate_output(value, expected, body, shape=(1, 8, 32))
    with pytest.raises(ValueError, match="geometry or values differ"):
        probe.validate_output(expected.reshape(-1), expected, body, shape=(1, 8, 32))


def test_writer_counters_delegate_views_and_enforce_fixed_bound():
    class Writer:
        transport = None
        seen = None

        def __init__(self):
            self.transport = self

        def get_write_buffer_size(self):
            return 0

        def write(self, data):
            self.seen = data

    underlying = Writer()
    writer = probe.ObservedWriter(underlying)
    body = memoryview(b"immutable body")
    writer.write(body)
    assert underlying.seen is body
    assert writer.report()["bytes"] == len(body)
    writer.writes = probe.MAX_WRITES
    with pytest.raises(RuntimeError, match="fixed bound"):
        writer.write(body)


def test_rejects_enabled_receipts_before_any_capture(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("DJINN_TRAFFIC_RECEIPTS_PATH", str(tmp_path / "receipt.jsonl"))
    out = tmp_path / "capture"
    with pytest.raises(RuntimeError, match="disabled accounting"):
        probe.acquire("original", out, tmp_path)
    assert not out.exists()
