"""Frozen scope tests; no tensor imports or actual-model qualification."""
import copy

import pytest

from OSDI_Evaluation.resubmission_replay.whitebox_13b import protocol as p


def filled_actual():
    scope = p.actual_protocol()
    scope["model"].update(revision="a"*40, snapshot="/fixture/models--meta-llama--Llama-2-13b-hf/snapshots/"+"a"*40)
    scope["inputs"].update(recipient_ids=[1]*2048, donor_ids=[1]*2047+[2],
        attention_mask=[1]*2048, position_ids=list(range(2048)),
        construction={"kind": "explicit_token_ids", "description": "Prospective explicit IDs, not recovered historical inputs"},
        tokenizer_identity={"model_id": p.ACTUAL_MODEL_ID, "revision": "a"*40,
            "files_sha256": {"tokenizer.json": "b"*64}})
    scope["resources"].update(host_state_capacity_bytes=64*p.MIB,
        worker_host_limit_bytes=64*p.GIB, client_host_limit_bytes=4*p.GIB,
        device_limit_bytes=44*p.GIB, device_headroom_bytes=4*p.GIB,
        evidence_limit_bytes=32*p.GIB, text_capacity_bytes=27*p.GIB,
        data_capacity_bytes=2*p.GIB, stack_capacity_bytes=2*p.GIB,
        ring_capacity_bytes=0, placement="resident", execution_profile="exclusive_functional")
    return scope


def test_actual_and_tiny_never_conflate_geometry_or_qualification():
    actual, tiny = p.actual_protocol(), p.tiny_protocol()
    assert p.validate_protocol(actual) is actual
    assert p.validate_protocol(tiny) is tiny
    assert actual["model"]["revision"] is None and actual["inputs"]["recipient_ids"] is None
    assert actual["submitted_revision"] is tiny["submitted_revision"] is None
    assert actual["actual_model_qualified"] is tiny["actual_model_qualified"] is False
    assert actual["expected_output_shape"] == [1, 2048, 32000]
    assert tiny["expected_output_shape"] == [1, 7, 128]
    assert actual["model"]["layers"] == tiny["model"]["layers"] == 40
    assert tiny["model"]["seed"] == 7 and tiny["model"]["revision"] is None
    assert p.expected_cases(actual) == p.expected_cases(tiny) == ["cut-01", "cut-10", "cut-20", "cut-30", "cut-39"]
    assert actual["cuts_zero_based"] == [0, 9, 19, 29, 38]


def test_actual_byte_arithmetic_includes_fp32_full_outputs_and_all_75():
    result = p.geometry(p.actual_protocol())
    assert result["parameter_numel"] == 13_015_864_320
    assert result["parameter_bytes"] == 26_031_728_640
    assert result["hidden_bytes"] == 20_971_520
    assert result["minimum_checkpoint_hidden_bytes"] == 20_981_760
    assert result["full_output_bytes"] == 262_144_000 == 250*p.MIB
    assert result["saved_output_count"] == 75
    assert result["minimum_saved_output_bytes"] == 19_660_800_000
    assert "not checkpoint identity" in result["basis"]


def test_tiny_copy_and_canonical_fingerprint_are_independent():
    a, b = p.tiny_protocol(), p.tiny_protocol()
    assert p.fingerprint(a) == p.fingerprint(dict(reversed(list(b.items()))))
    c = p.validate_tiny(a)
    c["inputs"]["recipient_ids"][0] = 99
    assert a == b and c != a
    assert p.fingerprint(c) != p.fingerprint(a)
    with pytest.raises(ValueError, match="tiny-only"):
        p.validate_tiny(p.actual_protocol())


@pytest.mark.parametrize("field,value", [
    ("schema", "whitebox13b-scope/2"), ("submitted_revision", "a"*40),
    ("cut_counts", [1, 10, 20, 30, 40]), ("cut_counts", [True, 10, 20, 30, 39]),
    ("cuts_zero_based", [1, 10, 20, 30, 39]), ("expected_output_shape", [1, 1, 32000]),
    ("expected_saved_output_count", 50), ("sequence_length", 1031),
    ("actual_model_qualified", True), ("performance_comparison", True),
    ("capture_semantics", "early_stop"), ("endpoint", "last_logits_only"),
])
def test_frozen_top_level_mutations_refused(field, value):
    scope = p.actual_protocol()
    scope[field] = value
    with pytest.raises(ValueError):
        p.validate_protocol(scope)


@pytest.mark.parametrize("group,field,value", [
    ("model", "layers", 3), ("model", "hidden_size", 32),
    ("model", "pretraining_tp", 2), ("model", "seed", 7),
    ("execution", "parameter_dtype", "float32"), ("execution", "output_dtype", "float16"),
    ("execution", "grad_enabled", True), ("execution", "attention", "sdpa"),
    ("execution", "use_cache", True), ("execution", "eval", False),
    ("numerical", "atol", 1e-3), ("numerical", "require_intervention_effect", False),
])
def test_frozen_nested_mutations_refused(group, field, value):
    scope = p.actual_protocol()
    scope[group][field] = value
    with pytest.raises(ValueError):
        p.validate_protocol(scope)


@pytest.mark.parametrize("revision", ["main", "a"*16, "A"*40, True, 17])
def test_mutable_or_malformed_revision_refused(revision):
    scope = p.actual_protocol()
    scope["model"]["revision"] = revision
    with pytest.raises(ValueError, match="immutable"):
        p.validate_protocol(scope)


@pytest.mark.parametrize("field,value", [
    ("recipient_ids", [1]*1031), ("recipient_ids", [1]*2047+[32000]),
    ("recipient_ids", [1]*2047+[-1]), ("recipient_ids", [1]*2047+[True]),
    ("donor_ids", [1]*2048), ("attention_mask", [1]*2047+[0]),
    ("position_ids", list(range(1, 2049))), ("donor_ids", None),
])
def test_explicit_input_mutations_refused(field, value):
    scope = filled_actual()
    scope["inputs"][field] = value
    with pytest.raises(ValueError):
        p.validate_protocol(scope)


def test_selected_actual_values_remain_unqualified_declarations():
    scope = filled_actual()
    assert p.validate_protocol(scope) is scope
    assert not p.resource_blockers(scope)
    assert scope["actual_model_qualified"] is False
    assert scope["submitted_revision"] is None
    assert len(p.resource_blockers(p.actual_protocol())) == 12


@pytest.mark.parametrize("field,value", [
    ("device_limit_bytes", True), ("worker_host_limit_bytes", -1),
    ("host_state_capacity_bytes", 2.0), ("placement", "streamed"),
    ("execution_profile", "shared_performance"),
])
def test_resource_type_and_profile_mutations_refused(field, value):
    scope = filled_actual()
    scope["resources"][field] = value
    with pytest.raises(ValueError):
        p.validate_protocol(scope)


@pytest.mark.parametrize("field,value", [
    ("host_state_capacity_bytes", 1), ("host_state_capacity_bytes", 20_971_520),
    ("worker_host_limit_bytes", p.GIB),
    ("client_host_limit_bytes", p.MIB), ("evidence_limit_bytes", 50*250*p.MIB),
    ("text_capacity_bytes", p.GIB), ("device_limit_bytes", p.GIB),
    ("device_headroom_bytes", 0), ("ring_capacity_bytes", p.GIB),
    ("host_state_capacity_bytes", 65*p.GIB),
])
def test_necessary_resource_floor_failures_are_blockers(field, value):
    scope = filled_actual()
    scope["resources"][field] = value
    assert p.resource_blockers(scope)


def test_unknown_fields_and_tiny_drift_refused():
    for scope in (p.actual_protocol(), p.tiny_protocol()):
        scope["measured_gpu_available"] = True
        with pytest.raises(ValueError):
            p.validate_protocol(scope)
    scope = p.tiny_protocol()
    scope["inputs"]["donor_ids"][-1] += 1
    with pytest.raises(ValueError):
        p.validate_protocol(scope)


@pytest.mark.parametrize("mutation", ["model", "revision", "hash", "empty"])
def test_tokenizer_identity_cannot_be_inferred(mutation):
    scope = filled_actual()
    identity = scope["inputs"]["tokenizer_identity"]
    if mutation == "model":
        identity["model_id"] = "some/other-model"
    elif mutation == "revision":
        identity["revision"] = "c"*40
    elif mutation == "hash":
        identity["files_sha256"]["tokenizer.json"] = "not-a-hash"
    else:
        identity["files_sha256"] = {}
    with pytest.raises(ValueError):
        p.validate_protocol(scope)
