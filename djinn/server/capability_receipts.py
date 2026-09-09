"""Worker-authored capability receipts.

A capability policy that leaves no trace cannot be audited. Each executed
subgraph produces a receipt naming the exact overloads that ran, the admission
decision for each, the required level, the mode, and the digest of the manifest
in force -- so a later reader can check that a measured run really executed under
the policy it claims.

The receipts are authored by the **worker**, deliberately. Strict mode is
enforced where execution happens, because a client-side context manager is a
local convenience a client can simply decline to enter.

Receipts go to ``$DJINN_CAPABILITY_RECEIPT_LOG`` as JSONL when that is set, and a
bounded ring is always kept in memory so tests and diagnostics can read the last
few without configuring a file.

This module lives outside the twelve hash-pinned sources in
``state_census/audit/inventory.py``. Putting the receipt in ``djinn/server/server.py``
would have invalidated the frozen state-census provenance, which is a protected
scientific record and not something to amend as a side effect of an unrelated
repair.
"""

from __future__ import annotations

import json
import os
import threading
from collections import deque
from typing import Any, Iterable

_MAX_IN_MEMORY = 64
_recent: deque[dict[str, Any]] = deque(maxlen=_MAX_IN_MEMORY)
_lock = threading.Lock()


def _log_path() -> str | None:
    return os.environ.get("DJINN_CAPABILITY_RECEIPT_LOG") or None


def record_receipt(
    *,
    decisions: Iterable[Any],
    mode: str,
    required_level: str,
    manifest_digest: str | None,
    operation_count: int,
    duration_ms: float | None = None,
    request_id: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Author one receipt for one executed (or refused) subgraph."""
    receipt = {
        "schema": "djinn-capability-receipt-v1",
        "request_id": request_id,
        "mode": mode,
        "required_level": required_level,
        "manifest_digest": manifest_digest,
        "operation_count": operation_count,
        "duration_ms": duration_ms,
        "error": error,
        "decisions": [
            d.to_dict() if hasattr(d, "to_dict") else dict(d) for d in decisions
        ],
    }
    receipt["refused"] = [
        d["qualified_name"] for d in receipt["decisions"] if not d.get("admitted", True)
    ]

    with _lock:
        _recent.append(receipt)
        path = _log_path()
        if path:
            try:
                with open(path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(receipt, sort_keys=True) + "\n")
            except OSError:
                # A receipt sink that cannot be written must not take down
                # execution; the in-memory ring still holds it.
                pass
    return receipt


def recent_receipts() -> list[dict[str, Any]]:
    with _lock:
        return list(_recent)


def clear_receipts() -> None:
    with _lock:
        _recent.clear()
