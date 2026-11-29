"""Portable, content-addressed bundles for explicit private session state."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from typing import Iterable, Optional

import torch

from djinn.core.dtype_registry import tensor_from_bytes, tensor_to_bytes

STATE_TRANSFER_SCHEMA = "djinn.private-state/v2"


@dataclass(frozen=True)
class TransferState:
    state_id: str
    name: Optional[str]
    tensor: torch.Tensor
    version: int = 0


@dataclass(frozen=True)
class StateTransferBundle:
    schema: str
    session_id: str
    epoch: int
    manifest: tuple[dict, ...]
    payload: bytes
    digest: str


def encode_bundle(session_id: str, epoch: int, states: Iterable[TransferState]) -> StateTransferBundle:
    manifest = []
    payload = bytearray()
    for item in sorted(states, key=lambda value: value.state_id):
        raw = tensor_to_bytes(item.tensor)
        manifest.append({
            "state_id": item.state_id,
            "name": item.name,
            "shape": list(item.tensor.shape),
            "dtype": str(item.tensor.dtype),
            "offset": len(payload),
            "length": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "version": item.version,
        })
        payload.extend(raw)
        # The caller's export reservation covers snapshots, the growing
        # bytearray, and one encoded/materialized payload. Do not keep the
        # final per-tensor bytes alive during final payload materialization.
        del raw
    canonical = _canonical_header(session_id, epoch, manifest)
    digest = hashlib.sha256(canonical)
    digest.update(payload)
    return StateTransferBundle(
        STATE_TRANSFER_SCHEMA, session_id, epoch, tuple(manifest), bytes(payload), digest.hexdigest()
    )


def decode_bundle(*, session_id: str, epoch: int, manifest: list, payload: bytes, digest: str) -> tuple[TransferState, ...]:
    if not isinstance(payload, bytes):
        raise ValueError("state-transfer payload must be bytes")
    expected = hashlib.sha256(_canonical_header(session_id, epoch, manifest) + payload).hexdigest()
    if not isinstance(digest, str) or not hmac.compare_digest(expected, digest):
        raise ValueError("state-transfer bundle digest mismatch")
    decoded = []
    seen = set()
    cursor = 0
    for entry in manifest:
        state_id = entry.get("state_id")
        if not isinstance(state_id, str) or not state_id or state_id in seen:
            raise ValueError("state-transfer manifest contains an invalid or duplicate state ID")
        seen.add(state_id)
        offset, length = entry.get("offset"), entry.get("length")
        if not isinstance(offset, int) or not isinstance(length, int) or offset < 0 or length < 0:
            raise ValueError("state-transfer manifest contains an invalid byte range")
        if offset != cursor:
            raise ValueError("state-transfer manifest byte ranges must be canonical and contiguous")
        version = entry.get("version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"state-transfer manifest has invalid version for {state_id}")
        raw = payload[offset:offset + length]
        if len(raw) != length or hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
            raise ValueError(f"state-transfer bytes failed validation for {state_id}")
        decoded.append(TransferState(
            state_id=state_id,
            name=entry.get("name"),
            tensor=tensor_from_bytes(raw, entry.get("shape"), entry.get("dtype")),
            version=version,
        ))
        cursor += length
    if cursor != len(payload):
        raise ValueError("state-transfer payload contains unreferenced trailing bytes")
    return tuple(decoded)


def _canonical_header(session_id: str, epoch: int, manifest: list) -> bytes:
    return json.dumps(
        {"schema": STATE_TRANSFER_SCHEMA, "session_id": session_id, "epoch": epoch, "states": manifest},
        sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")
