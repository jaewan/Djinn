"""Development checks for the explicit functionalize+vmap H-SEB baseline.

These tests pin individual transform behavior.  They do not compute the protocol's
aggregate SE/B/D verdict and are not a performance result.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from experiments.seb.explicit_pytorch_baseline import (
    ExplicitEffectDeclaration,
    explicit_functionalize_vmap,
    explicit_manual_decision,
    lane,
    scatter_and_rebind_lane,
    tensor_topology,
)
from experiments.seb.storage_effect_oracle import trace_program


ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


P = _load("seb_frozen_programs", ROOT / "experiments/lt/programs.py")
I = _load("seb_frozen_inputs", ROOT / "experiments/lt/inputs.py")


def _lanes(keys):
    base = I.make()
    other = {name: value.clone() for name, value in base.items()}
    # Fixed perturbation chosen before any aggregate result.  It prevents lane
    # swaps or accidental equality from satisfying the value oracle.
    for key in keys:
        if torch.is_tensor(other[key]):
            other[key] = other[key] + 0.03125
    return [tuple(base[key] for key in keys), tuple(other[key] for key in keys)]


def test_explicit_baseline_p1_matches_isolated_native_lanes():
    args = _lanes(("x", "y", "w1", "w2"))
    result = explicit_functionalize_vmap(P.p1_forward_loss, args)
    assert result.status == "EXECUTED"
    for index, individual in enumerate(args):
        torch.testing.assert_close(lane(result.outputs, index), P.p1_forward_loss(*individual))


def test_explicit_baseline_p2_reports_values_and_topology_separately():
    args = _lanes(("p2_base", "p2_delta"))
    args = [(base, delta, I.P2_K) for base, delta in args]
    result = explicit_functionalize_vmap(P.p2_view_mutation, args)
    assert result.status == "EXECUTED"
    assert len(tensor_topology(result.outputs)) == 3
    for index, individual in enumerate(args):
        native_inputs = (individual[0].clone(), individual[1].clone(), individual[2])
        native = P.p2_view_mutation(*native_inputs)
        actual = lane(result.outputs, index)
        for got, expected in zip(actual, native):
            torch.testing.assert_close(got, expected)


def test_explicit_baseline_p2_scatter_rebind_restores_native_alias_contract():
    args = _lanes(("p2_base", "p2_delta"))
    args = [(base, delta, I.P2_K) for base, delta in args]
    result = explicit_functionalize_vmap(P.p2_view_mutation, args)
    assert result.status == "EXECUTED"
    for index, individual in enumerate(args):
        trace_base, trace_delta = individual[0].clone(), individual[1].clone()
        trace = trace_program(
            P.p2_view_mutation,
            (trace_base, trace_delta, I.P2_K),
            named_tensor_inputs={"base": trace_base, "delta": trace_delta},
            logical_storage_ids={"base": "base", "delta": "delta"},
            expected_versions={"base": 0, "delta": 0},
        )
        actual = scatter_and_rebind_lane(
            result,
            trace,
            index,
            authoritative_arg_positions={"base": 0},
        )
        native_base, native_delta = individual[0].clone(), individual[1].clone()
        native = P.p2_view_mutation(native_base, native_delta, I.P2_K)
        for got, expected in zip(actual, native):
            torch.testing.assert_close(got, expected)
        assert tensor_topology(actual) == tensor_topology(native)


def test_explicit_baseline_p3_rejection_stays_in_the_denominator():
    args = _lanes(("x", "y", "w1", "w2"))
    args = [(*values, I.LEARNING_RATE) for values in args]
    result = explicit_functionalize_vmap(P.p3_training_step, args)
    # P3 may become supported in a later pinned PyTorch build.  In this study
    # environment it is a recorded transform-coverage result, never a reason to
    # replace boolean-index mutation in the frozen program.
    assert result.status in {"EXECUTED", "UNSUPPORTED_TRANSFORM"}
    if result.status == "UNSUPPORTED_TRANSFORM":
        assert result.error_type
        assert "vmap" in (result.error_message or "") or "dynamic shape" in (
            result.error_message or ""
        )


def test_non_tensor_guard_values_must_match():
    data = I.make()
    keys = ("x", "wi", "bi", "wm", "bm", "wo", "bo")
    lane0 = tuple(data[key] for key in keys) + (0,)
    lane1 = tuple(data[key].clone() for key in keys) + (3,)
    try:
        explicit_functionalize_vmap(P.p4_dynamic, [lane0, lane1])
    except ValueError as exc:
        assert "guard buckets" in str(exc)
    else:
        raise AssertionError("different P4 guards were silently batched")


def _declaration(program="P", guard="g", reads=(), writes=(), versions=None, **kwargs):
    return ExplicitEffectDeclaration(
        program=program,
        guard=guard,
        reads=frozenset(reads),
        writes=frozenset(writes),
        versions=dict(versions or {}),
        **kwargs,
    )


def test_independent_explicit_classifier_covers_conflict_stale_and_unknown():
    writer = _declaration(reads={"s"}, writes={"s"}, versions={"s": 0})
    reader = _declaration(reads={"s"}, versions={"s": 0})
    assert explicit_manual_decision(writer, reader, {"s": 0}) == "CONFLICT_READ_WRITE"
    assert explicit_manual_decision(writer, reader, {"s": 1}) == "STALE_VERSION"
    assert explicit_manual_decision(
        _declaration(unknown=True), _declaration(), {}
    ) == "UNKNOWN_EFFECT"
    assert explicit_manual_decision(
        _declaration(randomness_identity=None), _declaration(), {}
    ) == "UNKNOWN_RANDOMNESS"
