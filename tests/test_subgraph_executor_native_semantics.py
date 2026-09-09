"""Native-semantics and synchronization guards for the subgraph hot path."""

import pytest
import torch

from djinn.server.subgraph_executor import SubgraphExecutor


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _one_op(operation, inputs, output_id=3):
    return {
        "operations": [
            {"op_id": output_id, "operation": operation, "inputs": inputs, "kwargs": {}}
        ],
        "output_id": output_id,
        "input_tensors": {},
    }


def test_mixed_dtype_add_matches_native_pytorch_without_hidden_casts():
    executor = SubgraphExecutor(0)
    left = torch.tensor([1.5, -2.25], device="cuda:0", dtype=torch.float16)
    right = torch.tensor([0.1234567, 4.125], device="cuda:0", dtype=torch.float32)

    actual = executor.execute(_one_op("aten::add", [1, 2]), {"1": left, "2": right})
    expected = torch.add(left, right).cpu()

    assert actual.dtype == expected.dtype == torch.float32
    assert torch.equal(actual, expected)


def test_resident_input_path_has_no_process_wide_pre_execution_sync(monkeypatch):
    executor = SubgraphExecutor(0)
    value = torch.arange(32, device="cuda:0", dtype=torch.float32)

    def forbidden_sync(*_args, **_kwargs):
        raise AssertionError("resident input path performed a global CUDA synchronize")

    monkeypatch.setattr(torch.cuda, "synchronize", forbidden_sync)
    actual = executor.execute(
        _one_op("aten::mul", [1, {"type": "scalar", "value": 2.0}], output_id=2),
        {"1": value},
    )

    assert torch.equal(actual, (value * 2).cpu())


def test_multi_output_state_program_results_remain_on_device():
    executor = SubgraphExecutor(0)
    value = torch.arange(8, device="cuda:0", dtype=torch.float32)
    request = {
        "operations": [
            {
                "op_id": 2,
                "operation": "aten::add",
                "inputs": [1, {"type": "scalar", "value": 1.0}],
                "kwargs": {},
            },
            {
                "op_id": 3,
                "operation": "aten::mul",
                "inputs": [1, {"type": "scalar", "value": 2.0}],
                "kwargs": {},
            },
        ],
        "output_ids": [2, 3],
        "input_tensors": {},
    }

    actual = executor.execute(request, {"1": value}, return_device=True)

    assert actual.keys() == {2, 3}
    assert all(tensor.device.type == "cuda" for tensor in actual.values())
    assert torch.equal(actual[2], value + 1)
    assert torch.equal(actual[3], value * 2)
