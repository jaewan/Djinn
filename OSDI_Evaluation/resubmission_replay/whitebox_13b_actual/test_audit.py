"""CPU audit custody tests with real seals and synthetic reduction outcomes."""
import shutil

import pytest

from OSDI_Evaluation.resubmission_continuation.evidence import seal, verify
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import audit, protocol, reduce, support


def packet(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(audit.sys, "dont_write_bytecode", True)
    roots = [tmp_path / "native", tmp_path / "public"]
    scope = protocol.small_scope(shared=False, cuts=protocol.CUTS)
    for root, name in zip(roots, ("result.json", "report.json")):
        root.mkdir()
        support.write_json(root / name, {"scope": scope})
        support.write_json(root / "source_manifest.json", {"files": []})
        seal(root)
    guards = [tmp_path / "native.status.json", tmp_path / "public.status.json"]
    for guard in guards:
        support.write_json(guard, {"fixture_only": True})
        guard.with_name(guard.name.removesuffix(".status.json") + ".census.jsonl").write_text("{}\n")

    def snapshot(out, extra):
        out.mkdir()
        entries = []
        for index, original in enumerate(extra):
            target = out / f"source-{index}"
            shutil.copyfile(original, target)
            entries.append({"original": str(original), "file": target.name,
                            "sha256": protocol.digest(original), "bytes": original.stat().st_size})
        support.write_json(out / "source_manifest.json", {"files": entries})
    monkeypatch.setattr(support, "snapshot", snapshot)
    return (*roots, *guards, tmp_path / "audit")


@pytest.mark.parametrize("mode", ["accept", "reject", "exception", "capture_change", "guard_change"])
def test_sealed_native_binding_and_fail_closed_boundaries(tmp_path, monkeypatch, mode):
    args = packet(tmp_path, monkeypatch)
    native, public, native_guard, public_guard, out = args
    before = protocol.digest(native / "manifest.json")

    def evaluate(n, p, *, native_guard, public_guard):
        assert (n, p, native_guard, public_guard) == args[:4]
        if mode == "exception":
            raise ValueError("synthetic reducer failure")
        if mode == "capture_change":
            (native / "result.json").write_text('{}\n')
        if mode == "guard_change":
            native_guard.write_text('{"changed":true}\n')
        return {"accepted": mode != "reject", "full_matrix_qualified": mode != "reject",
                "capture_custody_qualified": mode != "reject", "checks": []}
    monkeypatch.setattr(reduce, "evaluate", evaluate)
    assert audit.audit(*args) == (0 if mode == "accept" else 2)
    manifest = verify(out)
    assert "completion.json" in {row["file"] for row in manifest["files"]}
    completion = support.read_json(out / "completion.json")
    assert completion["accepted"] is (mode == "accept")
    assert completion["gpu_executed"] is False
    if mode in {"accept", "reject", "guard_change"}:
        binding = support.read_json(out / "raw_summary.json")
        assert binding["native_manifest_sha256"] == before
        assert binding["scope_sha256"] == protocol.fingerprint(support.read_json(native / "result.json")["scope"])
        assert not (out / "summary.json").exists()
    if (out / "reduction.json").exists():
        assert support.read_json(out / "reduction.json")["accepted"] is (mode == "accept")
    if mode == "accept":
        (out / "raw_summary.json").write_text('{}\n')
        with pytest.raises(ValueError):
            verify(out)


def test_gpu_visible_audit_refuses_before_creating_output(tmp_path, monkeypatch):
    args = packet(tmp_path, monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="hidden CUDA"):
        audit.audit(*args)
    assert not args[-1].exists()
