"""A40 exactness for complete declarative real-workload sequences."""

import importlib.util
from pathlib import Path
import sys

import pytest
import torch

from djinn.core.state_program import STATE_PROGRAM_SCHEMA_VERSION, state_program_digest
from djinn.evaluation.real_state_protocol import SMOKE_CONFIGS, V3_FROZEN_CONFIGS
from djinn.evaluation.state_program_workloads import (
    derived_read_only_state,
    state_program_spec,
)
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.state_program_executor import execute_state_program
from djinn.server.subgraph_executor import SubgraphExecutor


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "djinn_real_state_workloads.py"
_SPEC = importlib.util.spec_from_file_location("state_program_workload_runner", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_RUNNER = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _RUNNER
_SPEC.loader.exec_module(_RUNNER)


def test_full_cg_cpu_client_uses_canonical_a40_initial_reduction_bytes():
    _RUNNER._configure_numeric_contract()
    config = dict(V3_FROZEN_CONFIGS["conjugate_gradient"])
    cpu_prepared = _RUNNER._prepare(
        "conjugate_gradient", config, torch.device("cpu")
    )
    gpu_prepared = _RUNNER._prepare(
        "conjugate_gradient", config, torch.device("cuda:0")
    )
    assert not torch.equal(
        cpu_prepared.initial["residual_norm"],
        gpu_prepared.initial["residual_norm"].cpu(),
    )
    cpu_prepared.initial = {
        name: value.cpu() for name, value in gpu_prepared.initial.items()
    }
    assert all(
        torch.equal(cpu_prepared.initial[name], gpu_prepared.initial[name].cpu())
        for name in gpu_prepared.initial
    )


@pytest.mark.parametrize("workload", tuple(SMOKE_CONFIGS))
def test_complete_state_program_sequence_matches_independent_cuda_reference(workload):
    _RUNNER._configure_numeric_contract()
    prepared = _RUNNER._prepare(
        workload, dict(SMOKE_CONFIGS[workload]), torch.device("cuda:0")
    )
    expected, _chain = _RUNNER._run_reference(prepared)
    resident = {
        **prepared.initial,
        **prepared.constants,
        **derived_read_only_state(workload, prepared.constants),
    }
    store = PersistentStateStore(device=torch.device("cuda:0"), session_manager=None)
    entries = {
        name: store.persist(state_id=name, session_id=workload, tensor=value)
        for name, value in resident.items()
    }
    spec = state_program_spec(workload)
    executor = SubgraphExecutor(0)
    prior_chain = _RUNNER._initial_chain(prepared)

    for step, step_input in enumerate(prepared.step_inputs):
        ordinary = {
            tensor_id: step_input[name]
            for tensor_id, name in spec.ordinary_inputs.items()
        }
        request = {
            "schema_version": STATE_PROGRAM_SCHEMA_VERSION,
            "session_id": workload,
            "transition_id": f"{workload}-{step}",
            "expected_versions": {
                name: entries[name].version
                for name in spec.state_inputs.values()
            },
            "state_inputs": dict(spec.state_inputs),
            "input_tensors": ordinary,
            "operations": spec.operations,
            "state_outputs": spec.state_outputs,
            "result_outputs": {},
            "chain_step": step,
            "prior_chain_digest": prior_chain,
            "chain_input_names": {
                tensor_id: name for tensor_id, name in spec.ordinary_inputs.items()
            },
            "chain_state_names": {name: name for name in spec.state_outputs},
        }
        request["program_digest"] = state_program_digest(
            session_id=workload,
            transition_id=request["transition_id"],
            expected_versions=request["expected_versions"],
            operations=request["operations"],
            state_inputs=request["state_inputs"],
            state_outputs=request["state_outputs"],
            input_tensors=request["input_tensors"],
            result_outputs={},
            chain_step=step,
            prior_chain_digest=prior_chain,
            chain_input_names=request["chain_input_names"],
            chain_state_names=request["chain_state_names"],
        )
        receipt = execute_state_program(store=store, executor=executor, request=request)
        assert receipt["transition_chain_digest"] == _chain[step]
        prior_chain = receipt["transition_chain_digest"]

    for name, expected_tensor in expected.items():
        actual, version = store.read_versioned(state_id=name, session_id=workload)
        assert torch.equal(actual, expected_tensor), (workload, name)
        assert version == SMOKE_CONFIGS[workload]["steps"]
    for name in set(resident) - set(prepared.initial):
        assert entries[name].version == 0, (workload, name)
