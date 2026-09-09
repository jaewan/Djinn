"""The mandatory oracle must make the audited defects inexpressible.

Both v2 oracle failures were possible because each adapter hand-rolled its own
comparison: Emformer skipped the shared helper entirely and set its own `passed`,
and DQN passed a root set narrower than the one it inventoried. These tests pin
the mechanism that prevents a recurrence.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from djinn_six_natural_workloads_v2 import ArmRecord, run_oracle  # noqa: E402


def _arm(roots, **kw):
    base = {"outputs": [1.0], "rng": None, "metadata": {"step": 1}}
    base.update(kw)
    return ArmRecord(roots=roots, **base)


def _rng():
    import djinn_six_natural_workloads_v2 as h

    return h.rng_snapshot()


def test_arms_sharing_an_object_are_refused():
    """The Emformer defect: one decoder used by both arms."""
    shared = torch.nn.Linear(4, 4)
    snap = _rng()
    oracle = run_oracle(
        _arm({"decoder": shared, "state": torch.zeros(4)}, rng=snap),
        _arm({"decoder": shared, "state": torch.zeros(4)}, rng=snap),
    )
    assert oracle["passed"] is False
    assert "decoder" in oracle["arm_independence"]
    assert "independently reconstructed" in oracle["arm_independence"]


def test_independently_built_arms_are_accepted():
    torch.manual_seed(0)
    a = torch.nn.Linear(4, 4)
    b = torch.nn.Linear(4, 4)
    b.load_state_dict(a.state_dict())
    snap = _rng()
    oracle = run_oracle(
        _arm({"model": a, "state": torch.zeros(4)}, rng=snap),
        _arm({"model": b, "state": torch.zeros(4)}, rng=snap),
    )
    assert oracle["passed"] is True, oracle
    assert oracle["arm_independence"] == "match"


def test_a_dropped_component_is_refused():
    """The DQN defect shape: one arm exposing fewer roots than the other."""
    snap = _rng()
    oracle = run_oracle(
        _arm({"model": torch.zeros(4), "memory": torch.zeros(2)}, rng=snap),
        _arm({"model": torch.zeros(4)}, rng=snap),
    )
    assert oracle["passed"] is False
    assert "MISMATCH" in oracle["arm_components"]


def test_unknown_components_prevent_a_pass():
    snap = _rng()
    oracle = run_oracle(
        _arm({"a": torch.zeros(2)}, rng=snap, unknown=["opaque_thing"]),
        _arm({"a": torch.zeros(2)}, rng=snap),
    )
    assert oracle["passed"] is False
    assert "opaque_thing" in oracle["completeness"]


def test_differing_state_is_refused():
    snap = _rng()
    oracle = run_oracle(
        _arm({"a": torch.zeros(2)}, rng=snap),
        _arm({"a": torch.ones(2)}, rng=snap),
    )
    assert oracle["passed"] is False
    assert oracle["final_state"].startswith("MISMATCH")


def test_differing_outputs_are_refused():
    snap = _rng()
    oracle = run_oracle(
        _arm({"a": torch.zeros(2)}, rng=snap, outputs=[1.0]),
        _arm({"a": torch.zeros(2)}, rng=snap, outputs=[2.0]),
    )
    assert oracle["passed"] is False
    assert oracle["outputs"].startswith("MISMATCH")


def test_every_axis_is_reported_and_feeds_the_verdict():
    """An adapter must not be able to pass by checking fewer axes."""
    snap = _rng()
    oracle = run_oracle(_arm({"a": torch.zeros(2)}, rng=snap), _arm({"a": torch.zeros(2)}, rng=snap))
    for axis in (
        "arm_components", "arm_independence", "completeness",
        "outputs", "final_state", "rng", "metadata", "alias",
    ):
        assert axis in oracle["axes_checked"], axis
        assert axis in oracle
    assert oracle["passed"] is True


def test_side_effects_veto_a_pass():
    snap = _rng()
    oracle = run_oracle(
        _arm({"a": torch.zeros(2)}, rng=snap),
        _arm({"a": torch.zeros(2)}, rng=snap),
        side_effects="wrote /tmp/x",
    )
    assert oracle["passed"] is False


def test_non_numeric_outputs_compare_exactly():
    """Emformer emits transcripts; forcing those through torch.tensor reported
    a false mismatch that hid whether the text agreed."""
    snap = _rng()
    same = run_oracle(
        _arm({"a": torch.zeros(2)}, rng=snap, outputs=["i have", "that"]),
        _arm({"a": torch.zeros(2)}, rng=snap, outputs=["i have", "that"]),
    )
    assert same["outputs"] == "match", same["outputs"]
    assert same["passed"] is True

    differ = run_oracle(
        _arm({"a": torch.zeros(2)}, rng=snap, outputs=["i have"]),
        _arm({"a": torch.zeros(2)}, rng=snap, outputs=["i had"]),
    )
    assert differ["outputs"].startswith("MISMATCH")


def test_output_count_mismatch_is_caught():
    snap = _rng()
    oracle = run_oracle(
        _arm({"a": torch.zeros(2)}, rng=snap, outputs=[1.0, 2.0]),
        _arm({"a": torch.zeros(2)}, rng=snap, outputs=[1.0]),
    )
    assert "counts differ" in oracle["outputs"]
