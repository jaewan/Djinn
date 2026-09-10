"""CPU-only tests of the new diagnostic's strict admission delegation/binding."""
from copy import deepcopy

import pytest

from OSDI_Evaluation.resubmission_replay.h100_response_optimization import run


@pytest.fixture
def packet(tmp_path, monkeypatch):
    # The existing AG suite owns complete model/config validation. This small
    # fixture isolates the new wrapper's evidence bindings, without checkpoint
    # files, CUDA or a fabricated passing scientific reduction.
    monkeypatch.setattr(run.ag_protocol, "validate", lambda spec: spec)
    roots = {}
    for label in ("qualification", "audit", "reference", "other-qualification", "other-reference"):
        root = tmp_path / label
        root.mkdir()
        (root / "marker.txt").write_text(label)
        run.evidence.seal(root)
        roots[label] = root
    digest = lambda label: run.ag_protocol.digest(roots[label] / "manifest.json")
    spec = {"schema": "h100-response-optimization/1", "arm": "djinn", "variant": "bounded_response",
        "diagnostic_mode": "spans", "selected_cuts": [1, 39], "warmup_cuts": [10],
        "ag_spec": {"mode": "pilot", "base_scope": {"profile": "actual13b"}, "reference_identity": {
            "native_capture": str(roots["reference"]), "native_manifest_sha256": digest("reference")}},
        "qualification_capture": str(roots["qualification"]), "qualification_manifest_sha256": digest("qualification"),
        "qualification_audit": str(roots["audit"]), "qualification_audit_manifest_sha256": digest("audit"),
        "reference_capture": str(roots["reference"]), "reference_manifest_sha256": digest("reference")}
    gate = {"qualification_capture": spec["qualification_capture"],
        "qualification_manifest_sha256": spec["qualification_manifest_sha256"], "sources": [{"fixture": True}]}
    calls = []
    def accepted(ag, arm, path):
        calls.append((ag, arm, path))
        return deepcopy(gate)
    monkeypatch.setattr(run, "pilot_admission", accepted)
    return spec, gate, roots, calls


@pytest.mark.parametrize("variant", ["original", "bounded_response"])
def test_accepted_path_delegates_exact_spec_arm_and_sealed_admission(packet, variant):
    spec, _gate, roots, calls = packet
    spec["variant"] = variant
    result = run.admission(spec)
    assert calls == [(spec["ag_spec"], "djinn", roots["audit"] / "admission.json")]
    assert result == {"schema": "h100-response-optimization-admission/1", "arm": "djinn",
        "qualified_source_files": 1, "changed_execution_files": [], "clean_pilot": False,
        "independent_full_output_reduction_required": True}


def test_strict_qualification_gate_refusal_propagates_before_reference_scan(packet, monkeypatch):
    spec, _gate, _roots, calls = packet
    def refuse(ag, arm, path):
        calls.append((ag, arm, path))
        raise ValueError("strict qualification reduction/custody refused")
    monkeypatch.setattr(run, "pilot_admission", refuse)
    monkeypatch.setattr(run.evidence, "verify", lambda _root: pytest.fail("scan must follow strict admission"))
    with pytest.raises(ValueError, match="strict qualification"):
        run.admission(spec)
    assert len(calls) == 1


@pytest.mark.parametrize("change", ["capture", "manifest"])
def test_swapped_native_reference_refuses_before_strict_gate(packet, change):
    spec, _gate, roots, calls = packet
    if change == "capture":
        spec["reference_capture"] = str(roots["other-reference"])
        spec["reference_manifest_sha256"] = run.ag_protocol.digest(roots["other-reference"] / "manifest.json")
    else:
        spec["reference_manifest_sha256"] = "9"*64
    with pytest.raises(ValueError, match="native reference differs"):
        run.admission(spec)
    assert calls == []


@pytest.mark.parametrize("change", ["capture", "manifest"])
def test_strict_gate_cannot_bind_another_qualification(packet, change):
    spec, gate, roots, calls = packet
    if change == "capture": gate["qualification_capture"] = str(roots["other-qualification"])
    else: gate["qualification_manifest_sha256"] = "9"*64
    with pytest.raises(ValueError, match="another qualification capture"):
        run.admission(spec)
    assert len(calls) == 1


@pytest.mark.parametrize("field", ["qualification_manifest_sha256", "qualification_audit_manifest_sha256"])
def test_changed_qualification_or_audit_seal_refuses_before_strict_gate(packet, field):
    spec, _gate, _roots, calls = packet
    spec[field] = "9"*64
    with pytest.raises(ValueError, match="sealed qualification/reference identity changed"):
        run.admission(spec)
    assert calls == []


def test_native_capture_content_is_verified_after_strict_gate(packet):
    spec, _gate, roots, calls = packet
    (roots["reference"] / "marker.txt").write_text("changed reference capture")
    with pytest.raises(ValueError, match="artifact drift"):
        run.admission(spec)
    assert len(calls) == 1
