"""Reduced semantic checks for the matched-arm runner itself."""

import importlib.util
from pathlib import Path
import sys

import torch

from djinn.evaluation.real_state_protocol import SMOKE_CONFIGS
from djinn.evaluation.state_program_workloads import state_program_spec
from djinn.evaluation.state_workloads import (
    conjugate_gradient_reference_and_transactional,
    gru_reference_and_transactional,
    kalman_reference_and_transactional,
)


_PATH = Path(__file__).resolve().parents[1] / "scripts" / "djinn_real_state_workloads.py"
_SPEC = importlib.util.spec_from_file_location("djinn_real_state_workloads", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def test_runner_quarter_boundaries_are_exactly_three_declared_points():
    assert _MODULE._quarter_boundaries(128) == {31, 63, 95}
    assert _MODULE._quarter_boundaries(256) == {63, 127, 191}


def test_runner_kernels_match_existing_independent_workload_oracles_on_cpu():
    runners = {
        "gru": gru_reference_and_transactional,
        "kalman": kalman_reference_and_transactional,
        "conjugate_gradient": conjugate_gradient_reference_and_transactional,
    }
    for workload, config in SMOKE_CONFIGS.items():
        prepared = _MODULE._prepare(workload, dict(config), torch.device("cpu"))
        runner_reference, _chain = _MODULE._run_reference(prepared)
        independent_reference, _transactional = runners[workload](
            seed=2026081501, **config
        )
        assert runner_reference.keys() == independent_reference.tensors.keys()
        for name in runner_reference:
            assert torch.equal(
                runner_reference[name], independent_reference.tensors[name]
            ), (workload, name)


def test_actor_and_djinn_share_exact_transition_resident_tensor_set():
    for workload, config in SMOKE_CONFIGS.items():
        prepared = _MODULE._prepare(workload, dict(config), torch.device("cpu"))
        _spec, resident = _MODULE._transition_resident_tensors(prepared)
        assert set(resident) == set(state_program_spec(workload).state_inputs.values())
    cg = _MODULE._prepare(
        "conjugate_gradient",
        dict(SMOKE_CONFIGS["conjugate_gradient"]),
        torch.device("cpu"),
    )
    _spec, resident = _MODULE._transition_resident_tensors(cg)
    assert "target" in cg.constants
    assert "target" not in resident
