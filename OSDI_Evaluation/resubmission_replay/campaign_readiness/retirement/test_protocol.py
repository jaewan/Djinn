"""CPU-only scope controls. Synthetic receipts do not qualify GPU execution."""
import copy
import json
from pathlib import Path

import pytest

from OSDI_Evaluation.resubmission_replay.campaign_readiness.switching.test_protocol import scope_fixture as old_fixture
from OSDI_Evaluation.resubmission_continuation.evidence import seal, write_json
from . import protocol as p


def scope_fixture(tmp_path, mode="copy_back"):
    control = old_fixture(tmp_path)
    links = {}
    for stage, count in (("control12", 42), ("full200pilot", 418)):
        old = {**p.switching.fixed_fields(stage), "models": control["models"],
               "asset_receipt_sha256": control["asset_receipt_sha256"],
               "accepted_qualification": control["accepted_qualification"]}
        links[stage] = dict(directory=str(tmp_path / stage), stage=stage,
            manifest_sha256="a"*64, reduction_sha256="b"*64,
            scope_sha256=p.fingerprint(old), qualified_checks=count)
    return p.make_scope(control, links, mode)


def pair(tmp_path):
    first = scope_fixture(tmp_path)
    second = copy.deepcopy(first)
    second["retirement_mode"] = "reuse_image"
    return {"copy_back": first, "reuse_image": second}


def test_mode_only_difference_exact_trace_and_byte_predictions(tmp_path):
    modes = pair(tmp_path)
    left, right = modes.values()
    assert {k for k in left if left[k] != right[k]} == {"retirement_mode"}
    assert p.comparison_fingerprint(left) == p.comparison_fingerprint(right)
    assert len(left["trace"]) == 12
    assert left["trace"] == list(p.switching.actual.TRACE)
    for mode, spec in modes.items():
        prediction = p.predictions(spec)
        assert prediction["public"]["predicted_not_observed"] is True
        assert (prediction["public"]["hits"], prediction["public"]["misses"], prediction["public"]["evictions"]) == (6,6,4)
        assert prediction["public"]["loaded_weight_payload_bytes"] == 67039326208
        assert prediction["public"]["candidate_trace_weight_d2h_bytes"] == 46996494336
        assert prediction["public"]["trace_weight_d2h_bytes"] == (46996494336 if mode == "copy_back" else 0)
        assert prediction["public"]["unique_parameter_image_bytes"] == 33519663104
        assert prediction["baseline"]["trace_weight_d2h_bytes"] == 0


@pytest.mark.parametrize("fault", ["mode", "mode_bool", "extra", "default", "nested_bool", "aux",
    "images", "trace", "deadline", "resource", "source", "input", "missing_link", "link_count", "link_hash", "link_path"])
def test_scope_mutations_refused(tmp_path, fault):
    spec = scope_fixture(tmp_path)
    if fault == "mode": spec["retirement_mode"] = "disabled"
    elif fault == "mode_bool": spec["retirement_mode"] = True
    elif fault == "extra": spec["skip_safety"] = True
    elif fault == "default": spec["diagnostic_contract"]["default_runtime_path_changed"] = True
    elif fault == "nested_bool": spec["diagnostic_contract"]["hidden_warmup"] = 0
    elif fault == "aux": spec["image_policy"]["auxiliary"] = "reuse_setup"
    elif fault == "images": spec["image_policy"]["unique_parameter_image_bytes"] -= 1
    elif fault == "trace": spec["trace"].reverse()
    elif fault == "deadline": spec["deadline_s"] = float("inf")
    elif fault == "resource": spec["host_budget_bytes"] = None
    elif fault == "source": spec["accepted_qualification"]["source_head"] = "a" * 40
    elif fault == "input": spec["models"]["phi2"]["input_ids"][0] += 1
    elif fault == "missing_link": del spec["accepted_controls"]["control12"]
    elif fault == "link_count": spec["accepted_controls"]["full200pilot"]["qualified_checks"] = 42
    elif fault == "link_hash": spec["accepted_controls"]["control12"]["scope_sha256"] = "c"*64
    elif fault == "link_path": spec["accepted_controls"]["control12"]["directory"] = "relative"
    with pytest.raises((ValueError, KeyError)):
        p.validate_scope(spec)


def test_mode_does_not_relabel_prior_scope(tmp_path):
    spec = scope_fixture(tmp_path, "reuse_image")
    prior = p.prior_scope(spec)
    assert prior["schema"] == p.switching.SCHEMA and "retirement_mode" not in prior
    assert p.switching.validate_scope(prior) == prior
    assert p.fingerprint(prior) == spec["accepted_controls"]["control12"]["scope_sha256"]


def test_exact_experiment_order_and_explicit_paths(tmp_path):
    modes = pair(tmp_path)
    experiment = p.make_experiment(tmp_path / "capture", modes)
    assert p.validate_experiment(experiment) == experiment
    assert [r["name"] for r in experiment["entries"]] == list(p.ORDER)
    assert [r["role"] for r in experiment["entries"]] == ["reference", "baseline"] + ["public"]*4
    assert [r["mode"] for r in experiment["entries"]] == ["copy_back", "copy_back", "copy_back", "reuse_image", "reuse_image", "copy_back"]
    assert len({r["out"] for r in experiment["entries"]}) == 6


@pytest.mark.parametrize("fault", ["reorder", "extra", "missing", "scope", "mode", "role", "out", "guard", "identity"])
def test_experiment_mutations_refused(tmp_path, fault):
    experiment = p.make_experiment(tmp_path / "capture", pair(tmp_path))
    if fault == "reorder": experiment["entries"].reverse()
    elif fault == "extra": experiment["ignored"] = True
    elif fault == "missing": experiment["entries"].pop()
    elif fault == "scope": experiment["scopes"]["reuse_image"]["path"] = str(tmp_path / "different.json")
    elif fault == "mode": experiment["entries"][2]["mode"] = "reuse_image"
    elif fault == "role": experiment["entries"][2]["role"] = "worker"
    elif fault == "out": experiment["entries"][2]["out"] = experiment["entries"][3]["out"]
    elif fault == "guard": experiment["entries"][2]["guard"] = "relative"
    elif fault == "identity": experiment["comparison_sha256"] = "missing"
    with pytest.raises(ValueError):
        p.validate_experiment(experiment)


def sealed_prior(tmp_path):
    spec = p.prior_scope(scope_fixture(tmp_path))
    reference = tmp_path / "old" / "reference"
    reference.mkdir(parents=True)
    write_json(reference / "protocol.json", spec)
    write_json(reference / "source_manifest.json", {"head": p.ACCEPTED_PRODUCER})
    (reference / "output.bin").write_bytes(b"synthetic CPU fixture, not a GPU oracle")
    seal(reference)
    reduction = tmp_path / "old" / "reduction"
    reduction.mkdir()
    checks = [dict(name="sealed_same_scope_source_device_inputs", status="PASS", passed=True,
                   detail=dict(scope_sha256=p.fingerprint(spec)))]
    checks += [dict(name=f"test_{i}", status="PASS", passed=True) for i in range(41)]
    write_json(reduction / "reduction.json", dict(schema="r9aj-actual-switching-reduction/1", qualified=True, checks=checks))
    write_json(reduction / "inputs.json", {str(reference / "manifest.json"): p.file_sha(reference / "manifest.json")})
    seal(reduction)
    return spec, reference, reduction


def test_prior_receipt_checks_raw_availability_and_scope(tmp_path):
    spec, reference, reduction = sealed_prior(tmp_path)
    row = p.qualification_record(reduction, spec)
    assert row["qualified_checks"] == 42 and row["scope_sha256"] == p.fingerprint(spec)
    (reference / "output.bin").write_bytes(b"mutated")
    with pytest.raises((ValueError, AssertionError, RuntimeError)):
        p.qualification_record(reduction, spec)


def test_prior_pass_count_without_scope_is_not_qualification(tmp_path):
    spec, reference, reduction = sealed_prior(tmp_path)
    altered = copy.deepcopy(spec)
    altered["models"]["phi2"]["input_ids"][0] += 1
    with pytest.raises((ValueError, KeyError)):
        p.qualification_record(reduction, altered)


def test_missing_evidence_and_duplicate_json_refuse(tmp_path, monkeypatch):
    spec = scope_fixture(tmp_path)
    monkeypatch.setattr(p.switching, "validate_scope", lambda *a, **k: None)
    with pytest.raises((ValueError, FileNotFoundError)):
        p.validate_scope(spec, files=True)
    bad = tmp_path / "duplicate.json"
    bad.write_text('{"retirement_mode":"copy_back","retirement_mode":"reuse_image"}')
    with pytest.raises(ValueError):
        p.load_scope(bad, verify_payloads=False)
