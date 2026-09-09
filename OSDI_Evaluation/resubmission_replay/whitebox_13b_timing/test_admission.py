"""CPU-only adversarial admission receipts, using real independent seals.

Small source fixtures stand in for large source/checkpoint inventories.  The
actual admission function, JSON reader, hashes and seal verification are never
mocked.  These tests establish refusal behavior, not GPU qualification.
"""
from copy import deepcopy
from pathlib import Path
import shutil

import pytest

from OSDI_Evaluation.resubmission_continuation.evidence import seal, verify
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import protocol, run, support


def fixture_packet(root, *, alter_gate=None, alter_report=None, alter_completion=None, alter_reduction=None):
    root.mkdir()
    source_root = root / "live_source"
    source_root.mkdir()
    capture = root / "qualification"
    capture.mkdir()
    (capture / "executed_source").mkdir()
    sources = []
    for index, name in enumerate(("producer.py", "runtime.py")):
        original = source_root / name
        support.write_json(original, {"fixture_only": True, "source_index": index})
        copied = capture / "executed_source" / name
        shutil.copyfile(original, copied)
        sources.append({"original": str(original), "file": str(copied.relative_to(capture)),
                        "sha256": protocol.digest(original), "bytes": copied.stat().st_size})
    base = protocol.af.small_scope(shared=False, cuts=protocol.CUTS)
    references = {"native_capture": str(root / "reference"), "native_manifest_sha256": "a" * 64,
                  "base_scope_sha256": "b" * 64, "audit_capture": str(root / "reference_audit"),
                  "audit_manifest_sha256": "c" * 64}
    spec = protocol.make_spec(base, references, mode="pilot")
    qualifying = deepcopy(spec)
    qualifying.update(mode="qualify", warmup_cuts=[])
    report = {"schema": "r9ag-client-report/1", "scope_sha256": support.fingerprint(qualifying),
              "spec": qualifying, "arm": "retained", "completed": True}
    if alter_report is not None:
        alter_report(report)
    support.write_json(capture / "report.json", report)
    support.write_json(capture / "source_manifest.json", {"files": sources})
    seal(capture)
    gate = {"schema": "r9ag-pilot-admission/1", "accepted": True, "arm": "retained",
            "mode": "qualify", "base_scope_sha256": support.fingerprint(spec["base_scope"]),
            "qualification_spec_sha256": support.fingerprint(qualifying),
            "qualification_capture": str(capture),
            "qualification_manifest_sha256": protocol.digest(capture / "manifest.json"),
            "sources": deepcopy(sources)}
    if alter_gate is not None:
        alter_gate(gate)
    gate_root = root / "admission"
    gate_root.mkdir()
    receipt = gate_root / "admission.json"
    support.write_json(receipt, gate)
    completion = {"accepted": True, "capture": str(capture), "arm": "retained", "mode": "qualify"}
    reduction = {"accepted": True, "capture_custody_qualified": True,
                 "checks": [{"name": "explicit_fixture_check", "passed": True}]}
    if alter_completion is not None:
        alter_completion(completion)
    if alter_reduction is not None:
        alter_reduction(reduction)
    support.write_json(gate_root / "completion.json", completion)
    support.write_json(gate_root / "reduction.json", reduction)
    seal(gate_root)
    return spec, receipt, gate, capture, sources


def test_valid_scoped_sealed_qualification_is_admitted(tmp_path):
    spec, path, gate, capture, sources = fixture_packet(tmp_path / "valid")
    before = {str(p): protocol.digest(p) for directory in (path.parent, capture)
              for p in directory.rglob("*") if p.is_file()}
    assert run.pilot_admission(spec, "retained", path) == gate
    assert len(verify(capture)["files"]) == 4
    assert len(verify(path.parent)["files"]) == 3
    assert len(sources) == 2
    assert before == {str(p): protocol.digest(p) for directory in (path.parent, capture)
                      for p in directory.rglob("*") if p.is_file()}


@pytest.mark.parametrize("change,reason", [
    (lambda gate: gate.update(sources=[]), "nonempty qualified source"),
    (lambda gate: gate.update(sources=None), "nonempty qualified source"),
    (lambda gate: gate.update(sources=gate["sources"][:1]), "complete qualified source inventory"),
    (lambda gate: gate["sources"].append(deepcopy(gate["sources"][0])), "complete qualified source inventory"),
    (lambda gate: gate["sources"][1].update(sha256="d" * 64), "complete qualified source inventory"),
    (lambda gate: gate["sources"][1].update(original="/unqualified/source.py"), "complete qualified source inventory"),
])
def test_empty_incomplete_duplicate_or_changed_source_inventory_refuses(tmp_path, change, reason):
    spec, path, _, _, _ = fixture_packet(tmp_path / "sources", alter_gate=change)
    with pytest.raises(ValueError, match=reason):
        run.pilot_admission(spec, "retained", path)


def test_live_source_change_refuses_even_while_both_captures_still_verify(tmp_path):
    spec, path, _, capture, sources = fixture_packet(tmp_path / "drift")
    original = Path(sources[0]["original"])
    with original.open("a") as stream:
        stream.write("\nchanged after qualification\n")
    verify(path.parent)
    verify(capture)
    with pytest.raises(ValueError, match="qualified source changed before pilot"):
        run.pilot_admission(spec, "retained", path)


@pytest.mark.parametrize("key,value", [
    ("schema", "old-admission/1"), ("accepted", False), ("accepted", 1),
    ("arm", "recompute"), ("mode", "pilot"),
    ("base_scope_sha256", "e" * 64), ("qualification_spec_sha256", "f" * 64),
])
def test_wrong_gate_arm_mode_contract_or_acceptance_refuses(tmp_path, key, value):
    spec, path, _, _, _ = fixture_packet(tmp_path / "wrong-gate", alter_gate=lambda gate: gate.update({key: value}))
    with pytest.raises(ValueError, match="does not accept this arm/config"):
        run.pilot_admission(spec, "retained", path)


def test_wrong_requested_arm_and_changed_pilot_scope_refuse(tmp_path):
    spec, path, _, _, _ = fixture_packet(tmp_path / "wrong-request")
    with pytest.raises(ValueError, match="does not accept this arm/config"):
        run.pilot_admission(spec, "recompute", path)
    changed = deepcopy(spec)
    changed["base_scope"]["model"]["hidden_size"] += 1
    with pytest.raises(ValueError, match="does not accept this arm/config"):
        run.pilot_admission(changed, "retained", path)
    changed = deepcopy(spec)
    changed["endpoint"]["kv_returned"] = True
    with pytest.raises(ValueError, match="does not accept this arm/config"):
        run.pilot_admission(changed, "retained", path)


def test_modified_or_unsealed_gate_refuses_before_admission(tmp_path):
    spec, path, _, _, _ = fixture_packet(tmp_path / "modified-gate")
    with path.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="artifact drift"):
        run.pilot_admission(spec, "retained", path)
    spec, path, gate, _, _ = fixture_packet(tmp_path / "extra-unsealed-gate")
    extra = path.parent / "not_in_seal.json"
    support.write_json(extra, gate)
    with pytest.raises(ValueError, match="complete capture"):
        run.pilot_admission(spec, "retained", extra)


def test_receipt_path_must_itself_be_a_sealed_entry(tmp_path):
    spec, path, _, _, _ = fixture_packet(tmp_path / "manifest-is-not-gate")
    with pytest.raises(ValueError, match="admission receipt not sealed"):
        run.pilot_admission(spec, "retained", path.parent / "manifest.json")


def test_wrong_qualification_manifest_and_changed_capture_refuse(tmp_path):
    spec, path, _, _, _ = fixture_packet(tmp_path / "wrong-manifest",
        alter_gate=lambda gate: gate.update(qualification_manifest_sha256="0" * 64))
    with pytest.raises(ValueError, match="qualified acquisition identity changed"):
        run.pilot_admission(spec, "retained", path)
    spec, path, _, capture, _ = fixture_packet(tmp_path / "capture-drift")
    with (capture / "report.json").open("a") as stream:
        stream.write("\n")
    # The manifest file itself is unchanged, so this exercises complete seal
    # verification, not merely the gate's manifest-file digest comparison.
    with pytest.raises(ValueError, match="artifact drift"):
        run.pilot_admission(spec, "retained", path)


@pytest.mark.parametrize("change", [
    lambda report: report.update(arm="djinn"),
    lambda report: report.update(completed=False),
    lambda report: report.update(scope_sha256="0" * 64),
])
def test_sealed_qualification_report_must_match_gate(tmp_path, change):
    spec, path, _, _, _ = fixture_packet(tmp_path / "wrong-report", alter_report=change)
    with pytest.raises(ValueError, match="qualified capture differs from admission"):
        run.pilot_admission(spec, "retained", path)


@pytest.mark.parametrize("completion,reduction,reason", [
    ({"accepted": False}, {}, "completion/full independent custody"),
    ({}, {"accepted": False}, "completion/full independent custody"),
    ({}, {"capture_custody_qualified": False}, "completion/full independent custody"),
    ({}, {"checks": []}, "completion/full independent custody"),
    ({}, {"checks": [{"name": "failed", "passed": False}]}, "completion/full independent custody"),
    ({}, {"checks": [{"name": "not-a-bool", "passed": 1}]}, "completion/full independent custody"),
    ({"capture": "/wrong/capture"}, {}, "completion/capture identity"),
    ({"arm": "djinn"}, {}, "completion/capture identity"),
    ({"mode": "pilot"}, {}, "completion/capture identity"),
])
def test_sealed_audit_must_be_complete_accepted_and_bound(tmp_path, completion, reduction, reason):
    spec, path, _, _, _ = fixture_packet(tmp_path / "audit",
        alter_completion=lambda value: value.update(completion), alter_reduction=lambda value: value.update(reduction))
    with pytest.raises(ValueError, match=reason):
        run.pilot_admission(spec, "retained", path)
