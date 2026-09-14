"""Opt-in application-frame accounting for sealed experiments.

This records bytes passed to Djinn's application transport framing.  It is not a
packet capture and must never be labelled as NIC bytes: TCP/IP headers,
retransmissions, TLS records, and kernel copies are outside this boundary.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable


_LOCK = threading.Lock()


def traffic_receipts_enabled() -> bool:
    return bool(os.environ.get("DJINN_TRAFFIC_RECEIPTS_PATH"))


def frame_payload_sha256(*chunks: bytes) -> str:
    """Digest an ordered set of serialized payload chunks without ambiguity."""
    digest = hashlib.sha256()
    for chunk in chunks:
        if not isinstance(chunk, bytes):
            raise TypeError("frame digest chunks must be bytes")
        digest.update(len(chunk).to_bytes(8, "big"))
        digest.update(chunk)
    return digest.hexdigest()


def tensor_payload_bytes(value: Any, _seen: set[int] | None = None) -> int:
    """Count logical tensor payload once per object in an application message."""
    try:
        import torch
    except ImportError:  # pragma: no cover - Djinn always depends on torch
        return 0
    if _seen is None:
        _seen = set()
    if torch.is_tensor(value):
        identity = id(value)
        if identity in _seen:
            return 0
        _seen.add(identity)
        return int(value.numel()) * int(value.element_size())
    if isinstance(value, dict):
        return sum(tensor_payload_bytes(item, _seen) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_payload_bytes(item, _seen) for item in value)
    return 0


def classify_message(message_type: int, *, direction: str) -> str:
    """Use stable categories required by the state-evidence protocol."""
    from djinn.wire.transport.protocol import MessageType

    if message_type in {
        int(MessageType.PERSIST_STATE),
        int(MessageType.READ_STATE),
        int(MessageType.WRITE_STATE),
        int(MessageType.RELEASE_STATE),
        int(MessageType.COMPARE_AND_SWAP_STATE),
        int(MessageType.EXECUTE_STATE_PROGRAM),
    }:
        return "state_management"
    if message_type == int(MessageType.EXECUTE_SUBGRAPH) and direction == "server_to_client":
        return "returned_result"
    return "control"


def record_application_frame(
    *,
    endpoint: str,
    direction: str,
    message_type: int,
    serialized_frame_bytes: int,
    logical_tensor_payload_bytes: int,
    request_id: str | None = None,
    attempt_id: str | None = None,
    category: str | None = None,
    status: str = "attempted",
    frame_sha256: str | None = None,
) -> None:
    """Append one canonical receipt when the experiment supplied a path."""
    path_text = os.environ.get("DJINN_TRAFFIC_RECEIPTS_PATH")
    if not path_text:
        return
    if direction not in {"client_to_server", "server_to_client"}:
        raise ValueError(f"invalid traffic direction {direction!r}")
    if serialized_frame_bytes < 0 or logical_tensor_payload_bytes < 0:
        raise ValueError("traffic byte counts must be non-negative")
    if frame_sha256 is not None and (
        len(frame_sha256) != 64
        or any(character not in "0123456789abcdef" for character in frame_sha256)
    ):
        raise ValueError("frame_sha256 must be a lowercase SHA-256 hex digest")
    resolved_category = category or classify_message(
        int(message_type), direction=direction
    )
    # Logical payload describes application tensor fields that crossed this
    # boundary, not tensors exposed by decoding or resolved from worker-local
    # references. Control frames therefore have zero logical tensor payload on
    # both endpoints while retaining their exact serialized frame bytes.
    normalized_logical_payload = (
        0 if resolved_category == "control" else int(logical_tensor_payload_bytes)
    )
    record = {
        "schema_version": 1,
        "timestamp_monotonic_ns": time.monotonic_ns(),
        "endpoint": endpoint,
        "direction": direction,
        "message_type": int(message_type),
        "category": resolved_category,
        "logical_tensor_payload_bytes": normalized_logical_payload,
        "serialized_frame_bytes": int(serialized_frame_bytes),
        "request_id": request_id,
        "attempt_id": attempt_id or request_id,
        "status": status,
        "frame_sha256": frame_sha256,
    }
    path = Path(path_text)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
