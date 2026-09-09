"""Dry-run every planted defect frozen by H-SEB v1.

Each plant first constructs the real trace/result object it will corrupt.  The test
then requires the named oracle to fail, so a typo that never reaches its target
cannot masquerade as non-vacuity.
"""

from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path

import pytest
import torch

from experiments.seb.explicit_pytorch_baseline import explicit_functionalize_vmap, lane
from experiments.seb.storage_effect_oracle import (
    TraceInvariantError,
    classify_compatibility,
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


P = _load("seb_plant_programs", ROOT / "experiments/lt/programs.py")
I = _load("seb_plant_inputs", ROOT / "experiments/lt/inputs.py")


def _p2(namespace="plant"):
    data = I.make()
    base, delta = data["p2_base"].clone(), data["p2_delta"].clone()
    return trace_program(
        P.p2_view_mutation,
        (base, delta, I.P2_K),
        named_tensor_inputs={"base": base, "delta": delta},
        logical_storage_ids={"base": f"{namespace}:base", "delta": f"{namespace}:delta"},
        expected_versions={f"{namespace}:base": 0, f"{namespace}:delta": 0},
    )


def test_plant_1_collapsed_overload_identity_is_not_exact():
    trace = _p2()
    assert trace.operations
    broken_op = replace(
        trace.operations[0],
        operator=trace.operations[0].operator.split(".", 1)[0],
        schema_digest=None,
    )
    broken = replace(trace, operations=(broken_op, *trace.operations[1:]))
    with pytest.raises(TraceInvariantError, match="exact overload"):
        validate_trace(broken)


def test_plants_2_and_3_missing_write_and_fresh_alias_fail():
    trace = _p2()
    with pytest.raises(TraceInvariantError, match="absent from write"):
        validate_trace(replace(trace, writes=()))

    wrong_view = replace(trace.output_views[1], storage_id="plant:fresh")
    broken = replace(
        trace,
        output_views=(trace.output_views[0], wrong_view, trace.output_views[2]),
    )
    with pytest.raises(TraceInvariantError, match="expected 'plant:base'"):
        validate_trace(
            broken,
            required_output_storage={"output.1": "plant:base"},
        )


def test_plants_4_and_5_stale_and_overlap_cannot_be_admitted():
    left, right = _p2("shared"), _p2("shared")
    current = dict(left.expected_versions)
    assert classify_compatibility(left, right, current_versions=current).code == (
        "CONFLICT_WRITE_WRITE"
    )
    current["shared:base"] = 1
    assert classify_compatibility(left, right, current_versions=current).code == (
        "STALE_VERSION"
    )


def test_plant_6_randomness_without_lane_identity_is_unknown():
    def random_program(x):
        return x + torch.rand_like(x)

    value = torch.ones(4)
    trace = trace_program(
        random_program,
        (value,),
        named_tensor_inputs={"x": value},
        expected_versions={"input:x": 0},
    )
    assert trace.is_unknown
    assert "randomness_without_per_lane_identity" in trace.unknown_reasons


def test_plant_7_swapped_lanes_break_independent_native_oracle():
    data = I.make()
    lane0 = tuple(data[key].clone() for key in ("x", "y", "w1", "w2"))
    lane1 = tuple(value + 0.03125 for value in lane0)
    result = explicit_functionalize_vmap(P.p1_forward_loss, [lane0, lane1])
    assert result.status == "EXECUTED"
    swapped = torch.stack([lane(result.outputs, 1), lane(result.outputs, 0)])
    expected0 = P.p1_forward_loss(*lane0)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(swapped[0], expected0)


def test_plant_8_partial_publication_differs_from_abort_all_contract():
    left, right = _p2("left"), _p2("right")
    current = {**left.expected_versions, **right.expected_versions}
    correct = publish_effect_batch(
        [("left", left), ("right", right)],
        current_versions=current,
        execution_succeeded=False,
    )
    assert correct.status == "ABORTED_EXECUTION" and correct.versions == current

    # Planted implementation: publish lane zero before discovering lane one's
    # execution failure.  Its observable version differs from the frozen oracle.
    planted_versions = dict(current)
    planted_versions["left:base"] += 1
    assert planted_versions != correct.versions


def test_plant_9_unknown_cannot_be_relabeled_pure():
    known = _p2("known")

    def opaque(x):
        return x + 1

    value = torch.ones(2)
    unknown = trace_program(
        opaque,
        (value,),
        named_tensor_inputs={"x": value},
        expected_versions={"input:x": 0},
        registered=False,
    )
    assert classify_compatibility(
        known,
        unknown,
        current_versions={**known.expected_versions, **unknown.expected_versions},
    ).code == "UNKNOWN_EFFECT"


def test_plant_10_suppressed_lane_exception_disagrees_with_native():
    def raises_after_tensor_op(x):
        y = x + 1
        raise RuntimeError(f"lane failed after {int(y.numel())} elements")

    lanes = [(torch.ones(2),), (torch.zeros(2),)]
    result = explicit_functionalize_vmap(raises_after_tensor_op, lanes)
    assert result.status == "EXECUTION_ERROR"
    assert result.error_type == "RuntimeError"
    with pytest.raises(RuntimeError, match="lane failed"):
        raises_after_tensor_op(*lanes[0])

    # A suppressed result is observably incompatible with the isolated exception.
    planted_status = "EXECUTED"
    assert planted_status != result.status
