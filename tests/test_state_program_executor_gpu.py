"""A40 oracle for resident compute and atomic state publication."""

from contextlib import nullcontext

import pytest
import torch

from djinn.core.state_program import STATE_PROGRAM_SCHEMA_VERSION, state_program_digest
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.state_program_executor import execute_state_program
from djinn.server.subgraph_executor import SubgraphExecutor


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_gru_state_program_keeps_parameters_read_only_and_replays_without_execution():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    generator = torch.Generator().manual_seed(2026081501)
    x = torch.randn(3, 8, generator=generator).cuda()
    hidden = torch.zeros(3, 16, device="cuda")
    weight_ih = torch.randn(48, 8, generator=generator).cuda()
    weight_hh = torch.randn(48, 16, generator=generator).cuda()
    bias_ih = torch.randn(48, generator=generator).cuda()
    bias_hh = torch.randn(48, generator=generator).cuda()
    expected = torch._VF.gru_cell(
        x, hidden, weight_ih, weight_hh, bias_ih, bias_hh
    )

    store = PersistentStateStore(device=torch.device("cuda:0"), session_manager=None)
    values = {
        "hidden": hidden,
        "weight_ih": weight_ih,
        "weight_hh": weight_hh,
        "bias_ih": bias_ih,
        "bias_hh": bias_hh,
    }
    entries = {
        name: store.persist(state_id=name, session_id="gru", tensor=value)
        for name, value in values.items()
    }
    request = {
        "schema_version": STATE_PROGRAM_SCHEMA_VERSION,
        "session_id": "gru",
        "transition_id": "gru-0",
        "expected_versions": {name: 0 for name in values},
        "state_inputs": {
            2: "hidden",
            3: "weight_ih",
            4: "weight_hh",
            5: "bias_ih",
            6: "bias_hh",
        },
        "input_tensors": {1: x.cpu()},
        "operations": [
            {
                "op_id": 7,
                "operation": "aten::gru_cell",
                "inputs": [1, 2, 3, 4, 5, 6],
                "kwargs": {},
            }
        ],
        "state_outputs": {"hidden": 7},
        "result_outputs": {},
    }
    request["program_digest"] = state_program_digest(
        session_id="gru",
        transition_id="gru-0",
        expected_versions=request["expected_versions"],
        operations=request["operations"],
        state_inputs=request["state_inputs"],
        state_outputs=request["state_outputs"],
        input_tensors=request["input_tensors"],
        result_outputs={},
    )
    executor = SubgraphExecutor(0)

    receipt = execute_state_program(
        store=store, executor=executor, request=request, publication_guard=nullcontext
    )
    replay = execute_state_program(
        store=store, executor=executor, request=request, publication_guard=nullcontext
    )
    actual, version = store.read_versioned(state_id="hidden", session_id="gru")

    assert torch.equal(actual, expected.cpu())
    assert version == 1
    assert receipt["versions"] == {"hidden": 1}
    assert replay["replayed"] is True
    assert executor.stats["subgraphs_executed"] == 1
    assert entries["hidden"].version == 1
    assert all(entries[name].version == 0 for name in values if name != "hidden")
