"""Plants for the Ray equal-information Tensor Process substitute.

Requires CUDA + Ray. Not a paper result.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ray = pytest.importorskip("ray")


@pytest.mark.gpu
def test_ei_ray_shared_text_and_native_step():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from experiments.tp.equal_information_ray import TensorProcessRayClient

    client = TensorProcessRayClient()
    try:
        deployed = client.deploy("tiny", seed=7)
        assert deployed["R_bytes"] > 0
        tokens = None
        for index in range(4):
            adopted = client.adopt(f"ray-{index}")
            if tokens is None:
                tokens = adopted["text_storage_tokens"]
            else:
                assert adopted["text_storage_tokens"] == tokens
        inv = client.physical_inventory()
        assert inv["unique_text_tokens"] == len(set(tokens.values()))
        assert inv["N_sessions"] == 4
        assert inv["physical_state_bytes"] == inv["expected_steady_bytes"]
        inputs = torch.randn(8, 4)
        target = torch.randint(0, 2, (8,))
        out = client.execute("ray-0", (inputs,), target)
        assert out["status"] == "success"
        assert torch.is_tensor(out["loss"])
    finally:
        client.shutdown()
        if ray.is_initialized():
            ray.shutdown()
