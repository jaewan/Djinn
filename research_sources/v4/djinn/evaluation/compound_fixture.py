"""Canonical storage-aliasing fixture for the Ultimate Djinn comparison.

The fixture is intentionally application-neutral and integer-only.  Its five
logical tensors are views of one storage, including a transpose, a strided
slice, and non-zero storage offsets.  The two transitions mutate different
overlapping views, so flattening named tensors into independent values changes
the result and is detected by an ordinary value comparison.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

import torch

from djinn.core.continuation_bundle import (
    ContinuationBundle,
    build_continuation,
    restore_continuation,
)


P1 = "compound/p1-window-add/v1"
P2 = "compound/p2-stride-scale-diagonal-add/v1"


def aliased_tensors(*, rows: int = 8, columns: int = 10) -> dict[str, torch.Tensor]:
    """Return five load-bearing views over one private ``int64`` storage."""
    if rows < 4 or columns < 4:
        raise ValueError("the compound fixture requires at least a 4x4 matrix")
    whole = torch.arange(rows * columns, dtype=torch.int64).reshape(rows, columns)
    return {
        "whole": whole,
        "transpose": whole.T,
        "window": whole[1:-1, 1:-1],
        "even_columns": whole[:, ::2],
        "diagonal": whole.diagonal(),
    }


def build_aliased_fixture(
    *,
    session_id: str = "compound-session",
    continuation_id: str = "compound-continuation",
    rows: int = 8,
    columns: int = 10,
) -> ContinuationBundle:
    return build_continuation(
        session_id=session_id,
        continuation_id=continuation_id,
        tensors=aliased_tensors(rows=rows, columns=columns),
        metadata={"phase": "seed", "step": 0},
        version=0,
    )


def p1_window_add(*, tensors, metadata, inputs):
    """P1: mutate an offset sub-view, making the change visible to all aliases."""
    delta = int(inputs["delta"])
    tensors["window"].add_(delta)
    next_metadata = dict(metadata)
    next_metadata.update(phase="p1", step=int(next_metadata["step"]) + 1)
    return {
        "tensors": tensors,
        "metadata": next_metadata,
        "outputs": {"probe": int(tensors["transpose"][1, 1].item())},
    }


def p2_stride_scale_diagonal_add(*, tensors, metadata, inputs):
    """P2: mutate a strided view and then an overlapping diagonal view."""
    scale = int(inputs["scale"])
    bias = int(inputs["bias"])
    tensors["even_columns"].mul_(scale)
    tensors["diagonal"].add_(bias)
    next_metadata = dict(metadata)
    next_metadata.update(phase="p2", step=int(next_metadata["step"]) + 1)
    return {
        "tensors": tensors,
        "metadata": next_metadata,
        "outputs": {"probe": int(tensors["whole"].sum().item())},
    }


TRANSITIONS: Mapping[str, Callable[..., Mapping[str, Any]]] = {
    P1: p1_window_add,
    P2: p2_stride_scale_diagonal_add,
}


def advance_native(
    bundle: ContinuationBundle,
    *,
    transition: str,
    inputs: Mapping[str, int],
) -> tuple[ContinuationBundle, dict[str, int]]:
    """Execute one transition with ordinary local PyTorch as the native oracle."""
    implementation = TRANSITIONS[transition]
    tensors, metadata = restore_continuation(bundle, device="cpu")
    result = implementation(tensors=tensors, metadata=metadata, inputs=dict(inputs))
    next_bundle = build_continuation(
        session_id=bundle.session_id,
        continuation_id=bundle.continuation_id,
        tensors=result["tensors"],
        metadata=result["metadata"],
        version=bundle.version + 1,
        produced_by=transition,
    )
    return next_bundle, dict(result["outputs"])


def layout_signature(bundle: ContinuationBundle) -> dict[str, tuple[Any, ...]]:
    """Stable topology signature independent of physical pointer values."""
    return {
        entry["name"]: (
            entry["storage_id"],
            tuple(entry["shape"]),
            tuple(entry["stride"]),
            int(entry["storage_offset"]),
            entry["dtype"],
        )
        for entry in bundle.tensors
    }


def assert_exact_bundle(actual: ContinuationBundle, expected: ContinuationBundle) -> None:
    """Assert exact values, metadata, version, and logical storage topology."""
    assert actual.session_id == expected.session_id
    assert actual.continuation_id == expected.continuation_id
    assert actual.version == expected.version
    assert actual.produced_by == expected.produced_by
    assert actual.metadata == expected.metadata
    assert layout_signature(actual) == layout_signature(expected)
    assert actual.storages == expected.storages
    actual_tensors, actual_metadata = restore_continuation(actual, device="cpu")
    expected_tensors, expected_metadata = restore_continuation(expected, device="cpu")
    assert actual_metadata == expected_metadata
    assert set(actual_tensors) == set(expected_tensors)
    for name in actual_tensors:
        assert torch.equal(actual_tensors[name], expected_tensors[name]), name
