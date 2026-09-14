"""Effect-once journal types owned by ProcessAuthority.

These types live beside authority rather than under ``v4`` so creating a
process does not import the V4 package. Transaction re-exports them as the
V4 logical contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .persistent_map import PersistentMap


V4_EFFECT_ONCE_SAFETY_FUSE = 1_048_576
V4_EFFECT_ONCE_RETENTION = (
    "process-lifetime-tombstones; drop-only-on-unbind-or-destroy"
)


@dataclass(frozen=True)
class EffectOnceJournal:
    """Persistent request/receipt/output maps with O(log₃₂ n) path-copy updates.

    Tombstones are never evicted to reclaim capacity. The safety fuse is a
    worker-lifetime bound, not a 4,096-request process contract. Authority
    linearization assigns one replacement journal pointer after allocating
    this successor, so a failed allocation cannot publish a partial update.
    Lookup and assoc copy one HAMT spine; they are not O(1).
    """

    requests: PersistentMap = field(default_factory=PersistentMap)
    receipts: PersistentMap = field(default_factory=PersistentMap)
    outputs: PersistentMap = field(default_factory=PersistentMap)
    RETENTION_POLICY = V4_EFFECT_ONCE_RETENTION

    def with_request(self, request_id: str, record: object) -> "EffectOnceJournal":
        return EffectOnceJournal(
            self.requests.assoc(request_id, record),
            self.receipts,
            self.outputs,
        )

    def with_publication(
        self, request_id: str, record: object, receipt_key: str,
        receipt: object, output: object,
    ) -> "EffectOnceJournal":
        return EffectOnceJournal(
            self.requests.assoc(request_id, record),
            self.receipts.assoc(receipt_key, receipt),
            self.outputs.assoc(receipt_key, output),
        )

    def with_acknowledgement(
        self, request_id: str, record: object, receipt_key: str,
        receipt: object,
    ) -> "EffectOnceJournal":
        return EffectOnceJournal(
            self.requests.assoc(request_id, record),
            self.receipts.assoc(receipt_key, receipt),
            self.outputs.dissoc(receipt_key),
        )

    def with_outputs(self, outputs: PersistentMap) -> "EffectOnceJournal":
        if outputs is self.outputs:
            return self
        return EffectOnceJournal(self.requests, self.receipts, outputs)
