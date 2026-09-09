"""Fixed-chunk physical-storage comparison for the deep audit."""

from dataclasses import dataclass, field
import hashlib
from typing import Tuple

import torch

from .protocol import MutationRecord


@dataclass(frozen=True)
class ChunkDigestSnapshot:
    boundary_id: str
    storage_id: str
    storage_bytes: int
    chunk_bytes: int
    digests: Tuple[str, ...] = field(repr=False)

    def __post_init__(self) -> None:
        for name in ("boundary_id", "storage_id"):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError("{} must be a non-empty string".format(name))
        if type(self.storage_bytes) is not int or self.storage_bytes < 0:
            raise ValueError("storage_bytes must be a non-negative integer")
        if type(self.chunk_bytes) is not int or self.chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be a positive integer")
        expected_chunks = (
            self.storage_bytes + self.chunk_bytes - 1
        ) // self.chunk_bytes
        if type(self.digests) is not tuple or len(self.digests) != expected_chunks:
            raise ValueError("digests must cover the complete storage extent")
        if any(
            type(digest) is not str
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            for digest in self.digests
        ):
            raise ValueError("digests must contain lowercase SHA-256 values")


def hash_full_storage_chunks(
    tensor: torch.Tensor,
    *,
    boundary_id: str,
    storage_id: str,
    chunk_bytes: int = 64 * 1024,
    transfer_batch_bytes: int = 16 * 1024 * 1024,
) -> ChunkDigestSnapshot:
    """Hash every physical byte of one supported strided CPU/CUDA storage."""

    if tensor.layout is not torch.strided:
        raise ValueError("only strided tensors are supported")
    if tensor.device.type not in ("cpu", "cuda"):
        raise ValueError("only CPU and CUDA storage is supported")
    if type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be a positive integer")
    if type(transfer_batch_bytes) is not int or transfer_batch_bytes < chunk_bytes:
        raise ValueError("transfer_batch_bytes must be at least chunk_bytes")
    if tensor.device.type == "cuda":
        torch.cuda.synchronize(tensor.device)
    storage = tensor.untyped_storage()
    nbytes = int(storage.nbytes())
    byte_view = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage, 0, (nbytes,), (1,)
    )
    digests = []
    batch_bytes = max(
        chunk_bytes,
        (transfer_batch_bytes // chunk_bytes) * chunk_bytes,
    )
    for batch_offset in range(0, nbytes, batch_bytes):
        batch = byte_view[
            batch_offset : min(batch_offset + batch_bytes, nbytes)
        ]
        payload = batch.detach().cpu().numpy().tobytes(order="C")
        for offset in range(0, len(payload), chunk_bytes):
            digests.append(
                hashlib.sha256(payload[offset : offset + chunk_bytes]).hexdigest()
            )
    return ChunkDigestSnapshot(
        boundary_id=boundary_id,
        storage_id=storage_id,
        storage_bytes=nbytes,
        chunk_bytes=chunk_bytes,
        digests=tuple(digests),
    )


def compare_chunk_snapshots(
    application_id: str,
    lineage_id: str,
    run_id: str,
    before: ChunkDigestSnapshot,
    after: ChunkDigestSnapshot,
    *,
    audit_manifest_digest: str,
) -> MutationRecord:
    """Compare continuous storage snapshots without exposing content digests."""

    if before.storage_id != after.storage_id:
        raise ValueError("storage identity changed between chunk snapshots")
    if before.storage_bytes != after.storage_bytes or before.chunk_bytes != after.chunk_bytes:
        raise ValueError("storage extent or chunk policy changed between snapshots")
    if len(before.digests) != len(after.digests):
        raise ValueError("chunk digest counts differ")
    changed = tuple(
        index
        for index, (left, right) in enumerate(zip(before.digests, after.digests))
        if left != right
    )
    return MutationRecord(
        application_id=application_id,
        lineage_id=lineage_id,
        run_id=run_id,
        boundary_before=before.boundary_id,
        boundary_after=after.boundary_id,
        storage_id=before.storage_id,
        storage_bytes=before.storage_bytes,
        chunk_bytes=before.chunk_bytes,
        chunk_count=len(before.digests),
        changed_chunk_indices=changed,
        comparison_valid=True,
        evidence="full_physical_storage_chunk_comparison",
        audit_manifest_digest=audit_manifest_digest,
    )
