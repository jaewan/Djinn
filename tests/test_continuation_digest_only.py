"""Equivalence and non-vacuity plants for digest-only storage publication."""

from __future__ import annotations

import pytest
import torch

from djinn.core.continuation_bundle import (
    build_continuation,
    digest_tensor_storages,
)


def _bundle_index(tensors):
    bundle = build_continuation(
        session_id="digest-test", continuation_id="digest-test", tensors=tensors,
    )
    digest_by_storage = {
        str(entry["storage_id"]): str(entry["sha256"])
        for entry in bundle.storages
    }
    return (
        {
            str(view["name"]): digest_by_storage[str(view["storage_id"])]
            for view in bundle.tensors
        },
        {str(view["name"]): str(view["storage_id"]) for view in bundle.tensors},
        bundle.charged_bytes,
    )


@pytest.fixture(params=["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def device(request):
    return torch.device(request.param)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.uint8])
def test_digest_only_matches_continuation_for_contiguous_storage(device, dtype):
    value = torch.arange(24, dtype=dtype, device=device).reshape(4, 6)
    assert digest_tensor_storages({"value": value}) == _bundle_index({"value": value})


def test_digest_only_preserves_alias_partition_stride_and_offset(device):
    base = torch.arange(60.0, device=device).reshape(6, 10)
    tensors = {
        "base": base,
        "transpose": base.t(),
        "offset": base[2:, 3:8],
    }
    digests, groups, unique_bytes = digest_tensor_storages(tensors)
    assert (digests, groups, unique_bytes) == _bundle_index(tensors)
    assert len(set(groups.values())) == 1
    assert len(set(digests.values())) == 1
    assert unique_bytes == base.untyped_storage().nbytes()


def test_equal_valued_distinct_storages_are_not_collapsed(device):
    left = torch.arange(16.0, device=device)
    right = left.clone()
    digests, groups, unique_bytes = digest_tensor_storages({"left": left, "right": right})
    assert digests["left"] == digests["right"]
    assert groups["left"] != groups["right"]
    assert unique_bytes == 2 * left.untyped_storage().nbytes()


def test_distinct_zero_byte_storages_are_not_collapsed(device):
    left = torch.empty(0, device=device)
    right = torch.empty(0, device=device)
    digests, groups, unique_bytes = digest_tensor_storages({"left": left, "right": right})
    assert digests["left"] == digests["right"]
    assert groups["left"] != groups["right"]
    assert unique_bytes == 0


def test_digest_covers_bytes_outside_the_named_view(device):
    base = torch.arange(32, dtype=torch.uint8, device=device)
    narrow = base[8:16]
    before, groups_before, unique_bytes = digest_tensor_storages({"narrow": narrow})
    base[0] ^= 1  # outside narrow's logical elements, inside its backing storage
    after, groups_after, _ = digest_tensor_storages({"narrow": narrow})
    assert before != after
    assert groups_before == groups_after
    assert unique_bytes == 32


def test_one_byte_change_changes_only_its_storage_digest(device):
    left = torch.arange(16, dtype=torch.uint8, device=device)
    right = torch.arange(16, dtype=torch.uint8, device=device)
    before, groups_before, _ = digest_tensor_storages({"left": left, "right": right})
    left[7] ^= 1
    after, groups_after, _ = digest_tensor_storages({"left": left, "right": right})
    assert before["left"] != after["left"]
    assert before["right"] == after["right"]
    assert groups_before == groups_after
