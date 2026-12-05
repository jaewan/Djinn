"""Verify that only registered model objects survive as external references."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from djinn_worker import _pack, _unpack
from model_positions import ModelPositions, PositionSchemaError, storage_span
from djinn.core.continuation_bundle import build_continuation, restore_continuation


def bank(*grids, scope="model-A", omit=False):
    table = object.__new__(ModelPositions)
    table.scope = scope
    table.omit_cached_positions = omit
    table.by_name = {f"{x.shape[-2]}x{x.shape[-1]}": x for x in grids}
    table.names = {id(x): name for name, x in table.by_name.items()}
    table.storage_spans = tuple(storage_span(x) for x in grids)
    return table


def test_model_position_ref_keeps_equal_private_tensor_isolated():
    grid = torch.arange(24).reshape(1, 2, 3, 4).float()
    private = grid.clone()
    table = bank(grid)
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

def round_trip(state, table):
    tensors, metadata = _pack(state, table)
    bundle = build_continuation(session_id="alice", continuation_id="one",
                                tensors=tensors, metadata=metadata)
    _, saved = restore_continuation(bundle)
    return _unpack(saved, table), saved


@pytest.mark.parametrize("include_base", [True, False])
def test_strided_alias_is_refused_before_publication(include_base):
    grid = torch.arange(12).reshape(1, 1, 3, 4)
    view = grid[:, :, :, 1:3]
    state = {"view": view, "again": view, "private": grid.clone()}
    if include_base:
        state["base"] = grid
    with pytest.raises(PositionSchemaError, match="aliases"):
        _pack(state, bank(grid))
    restored, _ = round_trip(state, None)
    assert restored["view"].stride() == view.stride()
    assert restored["view"].storage_offset() == view.storage_offset()
    restored["view"].fill_(80)
    assert (restored["again"] == 80).all()
    if include_base:
        assert (restored["base"][:, :, :, 1:3] == 80).all()
    assert torch.equal(restored["private"], grid)


def pyramid():
    grids = [torch.full((1, 2, side, side), float(side)) for side in (4, 2, 1)]
    features = [g.clone() for g in grids]
    backbone = {"backbone_fpn": features, "vision_pos_enc": grids}
    return grids, {"cached_features": {0: (features[0], backbone)}}


def test_fixed_schema_round_trip_and_generation_fence():
    grids, state = pyramid()
    table = bank(*grids, omit=True)
    restored, saved = round_trip(state, table)
    old = state["cached_features"][0][1]
    new = restored["cached_features"][0][1]
    assert old["vision_pos_enc"] is grids
    assert all(a is b for a, b in zip(new["vision_pos_enc"], grids, strict=True))
    assert "model_position" not in str(saved["sam_state"])
    assert saved["sam_cached_positions_v1"] == table.scope
    forged = bank(*(g + 1 for g in grids), scope="model-B", omit=True)
    with pytest.raises(PositionSchemaError, match="generation unavailable"):
        _unpack(saved, forged)
    new["backbone_fpn"][0].zero_()
    assert torch.equal(old["backbone_fpn"][0], grids[0])
    assert restored["cached_features"][0][0].count_nonzero() == 0


def test_fixed_schema_proves_identity_and_rejects_out_of_field_aliases():
    grids, state = pyramid()
    table = bank(*grids, omit=True)
    for unexpected in (grids[0], grids[0][:, :, :, 1:]):
        with pytest.raises(PositionSchemaError, match="outside|aliases"):
            _pack(dict(state, extra=unexpected), table)
    state["cached_features"][0][1]["vision_pos_enc"] = [g.clone() for g in grids]
    with pytest.raises(PositionSchemaError, match="differ"):
        _pack(state, table)


def test_repeated_registered_reference_resolves_to_same_object():
    grid = torch.zeros(1, 1, 2, 2)
    restored, _ = round_trip([grid, grid, grid.clone()], bank(grid))
    assert restored[0] is restored[1] is grid
    assert restored[2].untyped_storage()._cdata != grid.untyped_storage()._cdata

def test_dlpack_alias_with_interior_storage_pointer_is_refused():
    grid = torch.arange(32).reshape(1, 1, 4, 8)
    alias = torch.from_dlpack(grid[:, :, 1:, :])
    assert alias.untyped_storage().data_ptr() > grid.untyped_storage().data_ptr()
    with pytest.raises(PositionSchemaError, match="aliases"):
        _pack({"private": alias}, bank(grid))
