"""Admission-only canonical witnesses for independently allocated KV state."""
from __future__ import annotations

import hashlib
from typing import Sequence

import torch


class StateIdentityError(ValueError):
    pass


def _tensor_bytes(value: torch.Tensor) -> bytes:
    # D2H is intentional here and forbidden from transition/measurement code.
    return value.detach().cpu().contiguous().numpy().tobytes()


def _digest_rows(
    records: Sequence[torch.Tensor], *, dtype: torch.dtype,
    tail_shape: tuple[int, ...], capacity: int, head: int, length: int,
    representation: str, block_records: int,
) -> str:
    hasher = hashlib.sha256()
    for value in (
        "djinn-v4-kv-allocation-witness-v1", representation, str(dtype),
        repr(tail_shape), str(capacity), str(head), str(length),
        str(block_records),
    ):
        hasher.update(value.encode("utf-8")); hasher.update(b"\0")
    for record in records:
        payload = _tensor_bytes(record)
        hasher.update(len(payload).to_bytes(8, "big")); hasher.update(payload)
    return hasher.hexdigest()


def ring_allocation_witness_digest(
    storage: torch.Tensor, *, head: int, length: int,
    block_records: int = 1,
) -> str:
    if storage.ndim < 1:
        raise StateIdentityError("RING witness requires record storage")
    capacity = int(storage.shape[0])
    if not (0 <= head < capacity and 0 <= length <= capacity):
        raise StateIdentityError("RING witness metadata is out of range")
    start = (head - length) % capacity
    records = tuple(storage[(start + index) % capacity] for index in range(length))
    return _digest_rows(
        records, dtype=storage.dtype, tail_shape=tuple(storage.shape[1:]),
        capacity=capacity, head=head, length=length,
        representation="ring", block_records=block_records,
    )


def paged_allocation_witness_digest(
    pages: torch.Tensor, block_table: Sequence[int] | torch.Tensor, *,
    capacity: int, head: int, length: int, block_records: int,
) -> str:
    if pages.ndim < 2 or int(pages.shape[1]) != block_records:
        raise StateIdentityError("PAGED witness requires fixed-size pages")
    if not (0 <= head < capacity and 0 <= length <= capacity):
        raise StateIdentityError("PAGED witness metadata is out of range")
    table = tuple(
        int(value) for value in (
            block_table.detach().cpu().flatten().tolist()
            if isinstance(block_table, torch.Tensor) else block_table
        )
    )
    logical_blocks = (capacity + block_records - 1) // block_records
    if len(table) < logical_blocks:
        raise StateIdentityError("PAGED witness table is incomplete")
    start = (head - length) % capacity
    records = []
    for index in range(length):
        position = (start + index) % capacity
        page = table[position // block_records]
        if not (0 <= page < int(pages.shape[0])):
            raise StateIdentityError("PAGED witness table references an invalid page")
        records.append(pages[page, position % block_records])
    return _digest_rows(
        records, dtype=pages.dtype, tail_shape=tuple(pages.shape[2:]),
        capacity=capacity, head=head, length=length,
        representation="paged-cow", block_records=block_records,
    )


__all__ = [
    "StateIdentityError", "paged_allocation_witness_digest",
    "ring_allocation_witness_digest",
]
