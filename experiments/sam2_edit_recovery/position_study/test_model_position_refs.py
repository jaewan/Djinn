"""Verify that only registered model objects survive as external references."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from djinn_worker import _pack, _unpack
from model_positions import ModelPositions
from djinn.core.continuation_bundle import build_continuation, restore_continuation


def test_model_position_ref_keeps_equal_private_tensor_isolated():
    grid = torch.arange(24).reshape(1, 2, 3, 4).float()
    private = grid.clone()
    table = SimpleNamespace(scope="model-A", by_name={"3x4":grid}, names={id(grid):"3x4"})
    table.resolve = lambda scope, name: ModelPositions.resolve(table, scope, name)
    tensors, metadata = _pack({"grid":grid,"pixels":private},table)
    assert len(tensors) == 1 and next(iter(tensors.values())) is private
    bundle = build_continuation(session_id="alice", continuation_id="one", tensors=tensors,
                                metadata=metadata)
    private.zero_()
    _, restored = restore_continuation(bundle)
    state = _unpack(restored, table)
    assert state["grid"] is grid
    assert torch.equal(state["pixels"], grid)
    state["pixels"].zero_()
    assert grid.sum() > 0
    with pytest.raises(ValueError,match="unavailable"):
        _unpack(restored)
    table.scope = "another-worker"
    with pytest.raises(ValueError,match="unknown"):
        _unpack(restored,table)
    table.scope = "model-A"
    table.by_name.clear()
    with pytest.raises(ValueError,match="unknown"):
        _unpack(restored,table)
