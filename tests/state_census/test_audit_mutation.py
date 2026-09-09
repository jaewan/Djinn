import pytest
import torch

from state_census.audit import (
    ChunkDigestSnapshot,
    compare_chunk_snapshots,
    hash_full_storage_chunks,
)


def test_chunk_comparison_covers_full_storage_reached_through_view() -> None:
    base = torch.zeros(40_000, dtype=torch.float32)
    view = base[100:200]
    before = hash_full_storage_chunks(
        view, boundary_id="before", storage_id="storage-1"
    )

    base[0] = 1
    base[16_384] = 1
    base[32_768] = 1
    after = hash_full_storage_chunks(
        view, boundary_id="after", storage_id="storage-1"
    )
    record = compare_chunk_snapshots(
        "app", "lineage", "run", before, after, audit_manifest_digest="0" * 64
    )

    assert record.changed_chunk_indices == (0, 1, 2)
    assert record.dirty_transfer_upper_bytes == base.untyped_storage().nbytes()


def test_unchanged_storage_has_zero_dirty_upper_bound() -> None:
    tensor = torch.arange(64)
    before = hash_full_storage_chunks(
        tensor, boundary_id="before", storage_id="storage-1", chunk_bytes=16
    )
    after = hash_full_storage_chunks(
        tensor, boundary_id="after", storage_id="storage-1", chunk_bytes=16
    )
    record = compare_chunk_snapshots(
        "app", "lineage", "run", before, after, audit_manifest_digest="0" * 64
    )

    assert record.changed_chunk_indices == ()
    assert record.dirty_transfer_upper_bytes == 0


def test_transfer_batching_preserves_fixed_chunk_boundaries() -> None:
    tensor = torch.arange(257, dtype=torch.uint8)
    default = hash_full_storage_chunks(
        tensor,
        boundary_id="boundary",
        storage_id="storage-1",
        chunk_bytes=16,
    )
    tiny_batches = hash_full_storage_chunks(
        tensor,
        boundary_id="boundary",
        storage_id="storage-1",
        chunk_bytes=16,
        transfer_batch_bytes=32,
    )

    assert default.digests == tiny_batches.digests
    assert "digests=" not in repr(default)


def test_snapshot_rejects_partial_or_malformed_digest_coverage() -> None:
    with pytest.raises(ValueError, match="complete storage extent"):
        ChunkDigestSnapshot("boundary", "storage", 17, 16, ("0" * 64,))
    with pytest.raises(ValueError, match="SHA-256"):
        ChunkDigestSnapshot("boundary", "storage", 16, 16, ("not-a-digest",))
