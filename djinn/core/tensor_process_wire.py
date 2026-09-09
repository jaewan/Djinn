"""Client-safe Tensor Process identity envelope and request digest.

This module must not import ``djinn.server``. Coordinators and workers both
recompute ``request_digest`` from the same fields; a mismatch refuses.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import torch


TENSOR_PROCESS_PROTOCOL_VERSION = 6

IDENTITY_ENVELOPE_FIELDS = (
    "worker_id",
    "worker_generation",
    "worker_process_epoch",
    "session_id",
    "session_epoch",
    "certificate_identity_digest",
    "text_artifact_digest",
    "graph_id",
    "continuation_id",
    "request_id",
    "request_digest",
    "expected_logical_data_versions",
    "expected_text_generation",
    "output_mode",
)

ADOPT_OPTIONAL_ABSENT = {
    "graph_id",
    "continuation_id",
    "expected_logical_data_versions",
}

ALLOWED_REQUEST_KEYS = set(IDENTITY_ENVELOPE_FIELDS) | {
    "type",
    "_request_id",
    "_worker_id",
    "_keep_alive",
    "inputs",
    "target",
    "protocol_version",
}


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _tensor_content_digest(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().to("cpu").contiguous()
    if cpu.numel() == 0:
        payload = b""
    else:
        payload = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    return canonical_digest({
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "values_sha256": hashlib.sha256(payload).hexdigest(),
    })


def tree_content_digest(value: Any) -> str:
    if torch.is_tensor(value):
        return _tensor_content_digest(value)
    if isinstance(value, Mapping):
        return canonical_digest({
            str(key): tree_content_digest(item) for key, item in sorted(value.items())
        })
    if isinstance(value, (list, tuple)):
        return canonical_digest([tree_content_digest(item) for item in value])
    return canonical_digest(value)


def tensor_process_request_digest(
    *,
    worker_id: str,
    worker_generation: int,
    worker_process_epoch: str,
    session_id: str,
    session_epoch: int,
    certificate_identity_digest: str,
    text_artifact_digest: str,
    graph_id: str | None,
    continuation_id: str | None,
    request_id: str,
    expected_logical_data_versions: Mapping[str, int] | None,
    expected_text_generation: int,
    output_mode: str,
    inputs: Sequence[torch.Tensor] | None = None,
    target: torch.Tensor | None = None,
) -> str:
    return canonical_digest({
        "worker_id": worker_id,
        "worker_generation": int(worker_generation),
        "worker_process_epoch": worker_process_epoch,
        "session_id": session_id,
        "session_epoch": int(session_epoch),
        "certificate_identity_digest": certificate_identity_digest,
        "text_artifact_digest": text_artifact_digest,
        "graph_id": graph_id,
        "continuation_id": continuation_id,
        "request_id": request_id,
        "expected_logical_data_versions": (
            None if expected_logical_data_versions is None
            else {str(key): int(value) for key, value in sorted(
                expected_logical_data_versions.items()
            )}
        ),
        "expected_text_generation": int(expected_text_generation),
        "output_mode": output_mode,
        "inputs": None if inputs is None else tree_content_digest(tuple(inputs)),
        "target": None if target is None else tree_content_digest(target),
    })
