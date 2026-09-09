"""Local correctness tests for the H-SEB storage/effect oracle."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from experiments.seb.storage_effect_oracle import (
    TraceInvariantError,
    classify_compatibility,
    classify_program_guard_only,
    publish_effect_batch,
    trace_program,
    validate_trace,
)


ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


P = _load("seb_oracle_programs", ROOT / "experiments/lt/programs.py")
I = _load("seb_oracle_inputs", ROOT / "experiments/lt/inputs.py")


def _p2_trace(namespace: str, *, base=None, version=0):
    data = I.make()
    base = data["p2_base"].clone() if base is None else base
    delta = data["p2_delta"].clone()
    return trace_program(
        P.p2_view_mutation,
        (base, delta, I.P2_K),
        named_tensor_inputs={"base": base, "delta": delta},
        logical_storage_ids={"base": f"{namespace}:base", "delta": f"{namespace}:delta"},
        expected_versions={f"{namespace}:base": version, f"{namespace}:delta": 0},
    )


def test_p1_is_read_only_over_authoritative_inputs():
    data = I.make()
    keys = ("x", "y", "w1", "w2")
    roots = {key: data[key].clone() for key in keys}
    trace = trace_program(
        P.p1_forward_loss,
        tuple(roots[key] for key in keys),
        named_tensor_inputs=roots,
        expected_versions={f"input:{key}": 0 for key in keys},
    )
    assert not trace.unknown_reasons
    assert not (set(trace.writes) & {f"input:{key}" for key in keys})
    assert not trace.changed_storages


def test_p2_write_targets_base_storage_and_retains_returned_alias_recipe():
    trace = _p2_trace("lane0")
    assert not trace.unknown_reasons
    assert "lane0:base" in trace.writes
    assert trace.changed_storages == ("lane0:base",)
    outputs = trace.output_views
    assert [view.storage_id for view in outputs] == ["lane0:base"] * 3
    assert outputs[1].stride == (1, 5)
    assert outputs[2].storage_offset == 1
    base, view, subview = trace.output
    assert view.untyped_storage()._cdata == base.untyped_storage()._cdata
    assert subview.untyped_storage()._cdata == base.untyped_storage()._cdata
    validate_trace(
        trace,
        required_output_storage={
            "output.0": "lane0:base",
            "output.1": "lane0:base",
            "output.2": "lane0:base",
        },
    )


def test_p3_detects_independent_authoritative_weight_writes():
    data = I.make()
    keys = ("x", "y", "w1", "w2")
    roots = {key: data[key].clone() for key in keys}
    trace = trace_program(
        P.p3_training_step,
        (*[roots[key] for key in keys], I.LEARNING_RATE),
        named_tensor_inputs=roots,
        expected_versions={f"input:{key}": 0 for key in keys},
    )
    assert not trace.unknown_reasons
    assert {"input:w1", "input:w2"} <= set(trace.writes)
    assert {"input:w1", "input:w2"} <= set(trace.changed_storages)
    loss, w1, w2 = trace.output
    assert w1.untyped_storage()._cdata == roots["w1"].untyped_storage()._cdata
    assert w2.untyped_storage()._cdata == roots["w2"].untyped_storage()._cdata
    assert torch.isfinite(loss)


def test_private_p3_requests_do_not_conflict_on_trace_local_temporaries():
    data = I.make()

    def one(namespace):
        keys = ("x", "y", "w1", "w2")
        roots = {key: data[key].clone() for key in keys}
        ids = {key: f"{namespace}:{key}" for key in keys}
        return trace_program(
            P.p3_training_step,
            (*[roots[key] for key in keys], I.LEARNING_RATE),
            named_tensor_inputs=roots,
            logical_storage_ids=ids,
            expected_versions={value: 0 for value in ids.values()},
        )

    left, right = one("left"), one("right")
    versions = {**left.expected_versions, **right.expected_versions}
    assert classify_compatibility(left, right, current_versions=versions).code == (
        "COMPATIBLE_DISJOINT_WRITES"
    )


def test_distinct_p2_storages_are_compatible_but_shared_storage_conflicts():
    left = _p2_trace("left")
    right = _p2_trace("right")
    versions = {**left.expected_versions, **right.expected_versions}
    assert classify_compatibility(left, right, current_versions=versions).code == (
        "COMPATIBLE_DISJOINT_WRITES"
    )

    data = I.make()
    shared_a = _p2_trace("shared", base=data["p2_base"].clone())
    # A second execution starts from a distinct Python tensor but declares the
    # same authoritative storage/version, exactly the cross-request conflict the
    # logical ledger must catch rather than relying on process pointers.
    shared_b = _p2_trace("shared", base=data["p2_base"].clone())
    decision = classify_compatibility(
        shared_a, shared_b, current_versions=shared_a.expected_versions
    )
    assert decision.code == "CONFLICT_WRITE_WRITE"
    assert classify_program_guard_only(shared_a, shared_b).code == (
        "COMPATIBLE_PROGRAM_GUARD_ONLY"
    )


def test_stale_version_and_opaque_program_fail_closed():
    left = _p2_trace("left", version=0)
    right = _p2_trace("right", version=0)
    versions = {**left.expected_versions, **right.expected_versions}
    versions["right:base"] = 1
    assert classify_compatibility(left, right, current_versions=versions).code == (
        "STALE_VERSION"
    )

    called = []

    def opaque(x):
        called.append("effect")
        return x + 1

    tensor = torch.ones(2)
    unknown = trace_program(
        opaque,
        (tensor,),
        named_tensor_inputs={"x": tensor},
        expected_versions={"input:x": 0},
        registered=False,
    )
    assert unknown.is_unknown
    assert called == []
    assert classify_compatibility(left, unknown, current_versions=versions).code == (
        "UNKNOWN_EFFECT"
    )


def test_publication_is_disjoint_versioned_and_abort_all_on_execution_error():
    left, right = _p2_trace("left"), _p2_trace("right")
    versions = {**left.expected_versions, **right.expected_versions}
    published = publish_effect_batch(
        [("request-left", left), ("request-right", right)],
        current_versions=versions,
        execution_succeeded=True,
    )
    assert published.status == "PUBLISHED"
    assert published.versions["left:base"] == 1
    assert published.versions["right:base"] == 1
    assert set(published.receipts) == {"request-left", "request-right"}
    assert (
        published.receipts["request-left"]["request_digest"]
        != published.receipts["request-right"]["request_digest"]
    )

    aborted = publish_effect_batch(
        [("request-left", left), ("request-right", right)],
        current_versions=versions,
        execution_succeeded=False,
    )
    assert aborted.status == "ABORTED_EXECUTION"
    assert aborted.versions == versions
    assert aborted.receipts == {}


def test_trace_validator_catches_missing_write_and_wrong_alias():
    from dataclasses import replace

    trace = _p2_trace("lane0")
    with_missing_write = replace(trace, writes=())
    try:
        validate_trace(with_missing_write)
    except TraceInvariantError as exc:
        assert "absent from write effect" in str(exc)
    else:
        raise AssertionError("missing P2 write effect passed validation")

    wrong = replace(trace.output_views[1], storage_id="invented:fresh")
    with_wrong_alias = replace(
        trace,
        output_views=(trace.output_views[0], wrong, trace.output_views[2]),
    )
    try:
        validate_trace(
            with_wrong_alias,
            required_output_storage={"output.1": "lane0:base"},
        )
    except TraceInvariantError as exc:
        assert "expected 'lane0:base'" in str(exc)
    else:
        raise AssertionError("wrong returned alias passed validation")
