"""CPU protocol controls; fake receipts do not qualify GPU acquisition."""
import copy
import json

import pytest

from OSDI_Evaluation.resubmission_replay.actual_roster.test_protocol import receipt_fixture
from . import protocol as p


def scope_fixture(tmp_path, stage="control12"):
    receipt = receipt_fixture(tmp_path)
    prior = p.actual.make_scope(receipt)
    q = {"directory": str(tmp_path / "qualified"), "manifest_sha256": "a" * 64,
         "reduction_sha256": "b" * 64, "scope_sha256": p.fingerprint(prior),
         "source_head": p.ACCEPTED_SOURCE, "qualified_checks": 36,
         "standing": "accepted_R9AI_actual_G50; not_this_pilot"}
    return p.make_scope(receipt, prior, q, stage=stage)


def test_exact_trace_and_independent_actual_policy_predictions(tmp_path):
    spec = scope_fixture(tmp_path, "full200pilot")
    assert len(spec["trace"]) == 200
    assert spec["trace_recipe"]["counts"] == {"llama7b": 125, "mistral7b": 44, "phi2": 31}
    assert spec["trace_recipe"]["seed"] == 20260909
    assert p.trace_digest(spec["trace"]) == "11fef590161fd07816d44d896e25ae4b0619387f855622e5b2fb929ba7f05b3c"
    old = p.recipe.protocol()["trace"]
    assert spec["trace"] == [dict(A="llama7b", B="mistral7b", C="phi2")[key] for key in old]
    predictions = p.predictions(spec)
    for row in predictions.values():
        assert (row["hits"], row["misses"], row["evictions"]) == (116, 84, 83)
        assert row["loaded_weight_payload_bytes"] == 1005916807168
    assert predictions["public"]["trace_weight_d2h_bytes"] == 991433342976
    assert predictions["baseline"]["trace_weight_d2h_bytes"] == 0


def test_control_is_exact_twelve_and_prior_scope_untouched(tmp_path):
    spec = scope_fixture(tmp_path)
    assert spec["trace"] == list(p.actual.TRACE) and spec["pilot_requests"] == 12
    assert len(p.expected_owners(spec["trace"])) == 12
    assert spec["native_reuse"].startswith("disabled")
    assert p.actual.validate_scope(p.accepted_scope(spec))["stage"] == "roster"
    assert spec["models"]["llama7b"]["g50_logits_shape"] == [1, 1, 32000]
    assert spec["models"]["phi2"]["g50_logits_shape"] == [1, 1, 51200]


@pytest.mark.parametrize("mutation", ["length", "order", "counts", "digest", "seed", "rank", "budget", "dtype",
    "revision", "input", "logits", "unknown_resource", "deadline", "diagnostic", "qualification", "extra"])
def test_changed_scopes_fail_closed(tmp_path, mutation):
    spec = scope_fixture(tmp_path, "full200pilot")
    if mutation == "length": spec["trace"].pop()
    elif mutation == "order":
        other = next(i for i, key in enumerate(spec["trace"]) if key != spec["trace"][0])
        spec["trace"][0], spec["trace"][other] = spec["trace"][other], spec["trace"][0]
    elif mutation == "counts": spec["trace_recipe"]["counts"]["phi2"] += 1
    elif mutation == "digest": spec["trace_recipe"]["trace_sha256"] = "0" * 64
    elif mutation == "seed": spec["trace_recipe"]["seed"] += 1
    elif mutation == "rank": spec["trace_recipe"]["rank_order"].reverse()
    elif mutation == "budget": spec["ring_capacity_bytes"] += 16
    elif mutation == "dtype": spec["dtype"] = "bfloat16"
    elif mutation == "revision": spec["models"]["phi2"]["revision"] = "c" * 40
    elif mutation == "input": spec["models"]["llama7b"]["input_ids"][0] += 1
    elif mutation == "logits": spec["models"]["phi2"]["g50_logits_shape"][2] = 128
    elif mutation == "unknown_resource": spec["host_budget_bytes"] = None
    elif mutation == "deadline": spec["public_client_timeout_s"] = float("inf")
    elif mutation == "diagnostic": spec["worker_environment"]["R9AB_OVERHEAD_DIAGNOSTIC"] = "1"
    elif mutation == "qualification": spec["accepted_qualification"]["qualified_checks"] = 35
    elif mutation == "extra": spec["ignore_errors"] = True
    with pytest.raises((ValueError, KeyError)):
        p.validate_scope(spec)


def test_payload_validation_requires_sealed_qualification(tmp_path, monkeypatch):
    spec = scope_fixture(tmp_path)
    monkeypatch.setattr(p.actual, "verify_model_files", lambda row: None)
    with pytest.raises((ValueError, FileNotFoundError)):
        p.validate_scope(spec, files=True)


def test_json_duplicate_keys_refuse(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"trace": [], "trace": []}')
    with pytest.raises(ValueError, match="duplicate"):
        p.read(path)


def test_compatible_model_mutation_still_breaks_prior_binding(tmp_path):
    spec = scope_fixture(tmp_path)
    spec["models"]["phi2"]["input_ids"][0] += 1
    spec["models"]["phi2"]["forward_input_ids"][0] += 1
    with pytest.raises(ValueError, match="qualification binding"):
        p.validate_scope(spec)
