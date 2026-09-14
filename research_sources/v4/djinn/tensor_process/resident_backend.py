"""Contract-V2 adapter for the append-extent resident representation.

The adapter is intentionally subordinate to :class:`ProcessAuthority`.  It
owns physical engines, logical root tokens, and effect-once receipts, but no
capabilities, generations, session epochs, or lifecycle policy.  Engines are
constructed from a pre-registered schema; callers never supply an engine or a
device pointer through ``create_process``.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import threading
import uuid
from typing import Any, Callable, ContextManager, Mapping

import torch

from djinn.core.continuation_bundle import ContinuationBundle
from djinn.core.owned_artifact import artifact_retained_bytes, clone_owned_artifact
from djinn.core.request_merkle import REQUEST_MERKLE_SCHEMA, VerifiedInputMapping
from djinn.tensor_process.append_extent import (
    AppendExtentEngine,
    AppendFieldSpec,
    append_schema_digest,
)
from djinn.tensor_process.process_state import (
    AdmittedRequest,
    CommittedStateToken,
    IncompleteProcessState,
    PreparedTransition,
    ProcessStateBackendError,
    ProcessStateDescription,
    ProcessStatePlacementError,
    ReleaseReceipt,
    SeedResult,
    StateVersionToken,
    validate_state_token,
)
from djinn.tensor_process.state_engine import (
    await_resident_attempt,
    resident_attempt_ingress_transfers,
    validate_resident_attempt,
)


class ResidentBackendError(ProcessStateBackendError):
    """A resident representation violated its Contract-V2 adapter contract."""


class ResidentBackendCollision(ResidentBackendError):
    """One request id was reused for a different authenticated envelope."""


@dataclass(frozen=True)
class AppendExtentStateHandle:
    """Opaque backend-minted reference; it carries no physical pointer."""

    backend_id: str
    process_id: str
    session_id: str
    nonce: str


@dataclass
class _AppendSlot:
    handle: AppendExtentStateHandle
    engine: AppendExtentEngine
    continuation_id: str
    state_ids: Mapping[str, str]
    seed_token: StateVersionToken
    token: StateVersionToken
    receipts: "OrderedDict[str, tuple[str, Mapping[str, Any], int]]" = field(
        default_factory=OrderedDict,
    )
    receipt_bytes: int = 0
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)


def _copy_receipt(receipt: Mapping[str, Any], *, replayed: bool) -> dict[str, Any]:
    token = receipt.get("committed_state")
    payload = {
        key: value for key, value in receipt.items() if key != "committed_state"
    }
    copied = clone_owned_artifact(payload)
    if not isinstance(copied, dict):  # pragma: no cover - fixed construction
        raise AssertionError("resident receipt ceased to be a record")
    copied["replayed"] = replayed
    if token is not None:
        copied["committed_state"] = token
    return copied


class AppendExtentProcessStateBackend:
    """Append-only immutable pages behind the common process-state contract.

    The constructor is the admission boundary for representation policy.  One
    instance fixes field topology, capacity, extent size, and placement.  A
    continuation must independently authenticate the identical schema when it
    is seeded; it cannot select a factory or inject an engine instance.
    """

    name = "append-extent-process-state-v1"
    contract_version = 2

    def __init__(
        self,
        *,
        fields: Mapping[str, AppendFieldSpec],
        capacity_records: int,
        page_records: int = 256,
        device: torch.device | str = "cpu",
        max_receipts_per_process: int = 4096,
        max_receipt_bytes_per_process: int = 64 * 1024**2,
        max_release_tombstones: int = 4096,
    ) -> None:
        # Let the engine constructor perform the canonical field/capacity
        # validation once; discard the probe without seeding any state.
        probe = AppendExtentEngine(
            fields=fields,
            capacity_records=capacity_records,
            page_records=page_records,
        )
        target = torch.device(device)
        if target.type not in {"cpu", "cuda"}:
            raise ValueError("append backend supports only CPU or CUDA")
        if target.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA append backend requested without CUDA")
        if type(max_receipts_per_process) is not int or max_receipts_per_process < 0:
            raise ValueError("max receipts must be a non-negative exact integer")
        if (
            type(max_receipt_bytes_per_process) is not int
            or max_receipt_bytes_per_process < 0
        ):
            raise ValueError("max receipt bytes must be a non-negative exact integer")
        if type(max_release_tombstones) is not int or max_release_tombstones <= 0:
            raise ValueError("release tombstone bound must be a positive exact integer")
        self._fields = probe.fields
        self._capacity_records = capacity_records
        self._page_records = page_records
        self._device = target
        self._schema_digest = append_schema_digest(self._fields)
        self._creation_identity = probe.creation_identity
        self._max_receipts = max_receipts_per_process
        self._max_receipt_bytes = max_receipt_bytes_per_process
        self._max_release_tombstones = max_release_tombstones
        self._backend_id = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._slots: dict[str, _AppendSlot] = {}
        self._released: "OrderedDict[AppendExtentStateHandle, None]" = OrderedDict()

    def _new_engine(self) -> AppendExtentEngine:
        return AppendExtentEngine(
            fields=self._fields,
            capacity_records=self._capacity_records,
            page_records=self._page_records,
        )

    def _slot(self, handle: object) -> _AppendSlot:
        if not isinstance(handle, AppendExtentStateHandle):
            raise TypeError("append backend requires AppendExtentStateHandle")
        if handle.backend_id != self._backend_id:
            raise TypeError("append handle belongs to another backend")
        with self._lock:
            slot = self._slots.get(handle.process_id)
        if slot is None or slot.handle != handle:
            raise IncompleteProcessState("append state has been released")
        return slot

    def _topology_digest(self) -> str:
        body = {
            "schema": self.name,
            "engine": self._creation_identity,
            "fields": [
                {
                    "name": name,
                    "dtype": str(spec.dtype),
                    "shape": list(spec.shape),
                }
                for name, spec in self._fields.items()
            ],
        }
        return hashlib.sha256(json.dumps(
            body, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()

    def _state_ids(self, process_id: str) -> Mapping[str, str]:
        return {
            name: f"{process_id}:append:{index}:{name}"
            for index, name in enumerate(self._fields)
        }

    def _description(self, slot: _AppendSlot) -> ProcessStateDescription:
        stats = slot.engine.stats()
        state_ids = dict(slot.state_ids)
        versions = {
            state_id: slot.engine.version for state_id in state_ids.values()
        }
        residency = slot.engine.residency
        return ProcessStateDescription(
            session_id=slot.handle.session_id,
            continuation_id=slot.continuation_id,
            state_ids=state_ids,
            versions=versions,
            residencies=(residency,),
            resident_bytes=(int(stats["resident_bytes"]) if residency == "resident" else 0),
            parked_bytes=(int(stats["parked_bytes"]) if residency == "parked" else 0),
            state_token=slot.token,
        )

    def seed(
        self,
        *,
        process_id: str,
        session_id: str,
        continuation: ContinuationBundle,
    ) -> SeedResult:
        if continuation.session_id != session_id:
            raise ResidentBackendError("continuation belongs to another session")
        engine = self._new_engine()
        try:
            engine.seed(continuation, device=self._device)
        except BaseException:
            # Seed is failure-atomic at the backend seam.  In particular, a
            # malformed authenticated image must not leave device pages to
            # eventual garbage collection.
            engine.destroy()
            raise
        handle = AppendExtentStateHandle(
            self._backend_id, process_id, session_id, uuid.uuid4().hex,
        )
        token = StateVersionToken(
            backend_schema=self.name,
            process_id=process_id,
            session_id=session_id,
            root_version=engine.version,
            root_digest=str(engine.stats()["content_root"]),
            topology_digest=self._topology_digest(),
        )
        slot = _AppendSlot(
            handle=handle,
            engine=engine,
            continuation_id=continuation.continuation_id,
            state_ids=self._state_ids(process_id),
            seed_token=token,
            token=token,
        )
        try:
            with self._lock:
                if process_id in self._slots:
                    raise ResidentBackendError("process already has append state")
                self._slots[process_id] = slot
            return SeedResult(
                handle=handle, token=token, description=self._description(slot),
            )
        except BaseException:
            with self._lock:
                self._slots.pop(process_id, None)
            engine.destroy()
            raise

    def advance(
        self,
        handle: object,
        *,
        request: AdmittedRequest,
        publication_guard: Callable[[], ContextManager[Any]],
    ) -> dict[str, Any]:
        if not isinstance(request, AdmittedRequest):
            raise TypeError("advance requires an AdmittedRequest")
        if not isinstance(request.transition, PreparedTransition):
            raise TypeError("advance requires an admitted PreparedTransition")
        slot = self._slot(handle)
        with slot.lock:
            if (
                request.process_id != slot.handle.process_id
                or request.session_id != slot.handle.session_id
            ):
                raise ResidentBackendError("request identity differs from append handle")
            validate_state_token(
                request.expected_state,
                process_id=slot.handle.process_id,
                session_id=slot.handle.session_id,
            )
            prior = slot.receipts.get(request.request_id)
            if prior is not None:
                if prior[0] != request.request_digest:
                    raise ResidentBackendCollision(
                        "request id collides with a different request"
                    )
                return _copy_receipt(prior[1], replayed=True)
            if request.expected_state != slot.token:
                raise ResidentBackendError("state token precondition is stale")
            if len(slot.receipts) >= self._max_receipts:
                raise ResidentBackendError("append receipt count capacity exceeded")
            spec = request.transition._spec
            if spec is None or spec.digest != request.transition.source_spec_digest:
                raise ResidentBackendError("append transition lost its admitted spec")

            attempt = None
            committed = False
            try:
                attempt = slot.engine.prepare(
                    spec=spec,
                    inputs=request.inputs,
                    ingress_certifier=request.ingress_certifier,
                )
                validate_resident_attempt(
                    attempt, expected_next_version=slot.engine.version + 1,
                )
                await_resident_attempt(attempt)
                slot.engine.validate(attempt)
                transfers = resident_attempt_ingress_transfers(attempt)
                verified_inputs = (
                    request.inputs
                    if isinstance(request.inputs, VerifiedInputMapping) else None
                )
                if verified_inputs is not None:
                    try:
                        verified_inputs.arm_transfers(
                            transfers, certifier=request.ingress_certifier,
                        )
                    except (TypeError, ValueError) as exc:
                        raise ResidentBackendError(
                            "resident engine prepared an invalid ingress transfer"
                        ) from exc
                elif transfers:
                    raise ResidentBackendError(
                        "ingress ownership transfer requires verified ingress"
                    )
                commit_digest = hashlib.sha256(json.dumps({
                    "schema": "djinn.append-commit/v1",
                    "request_digest": request.request_digest,
                    "root_digest": attempt.content_root,
                    "version": attempt.next_version,
                }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
                next_token = CommittedStateToken(
                    backend_schema=self.name,
                    process_id=slot.handle.process_id,
                    session_id=slot.handle.session_id,
                    root_version=attempt.next_version,
                    root_digest=attempt.content_root,
                    topology_digest=slot.token.topology_digest,
                    commit_digest=commit_digest,
                )
                retained = {
                    "status": "success",
                    "outputs": clone_owned_artifact(attempt.outputs),
                    "replayed": False,
                    "committed_state": next_token,
                    "delta_bytes": int(attempt.appended_bytes),
                    "delta_provenance": str(attempt.delta_provenance),
                }
                if request.ingress_accounting is not None:
                    retained["request_identity_schema"] = REQUEST_MERKLE_SCHEMA
                    retained["ingress_identity_accounting"] = (
                        request.ingress_accounting.as_dict()
                    )
                # Count the typed committed token as a retained receipt object,
                # matching the canonical live backend's accounting rule.
                retained_bytes = artifact_retained_bytes(retained)
                if slot.receipt_bytes + retained_bytes > self._max_receipt_bytes:
                    raise ResidentBackendError("append receipt byte capacity exceeded")
                next_receipts = OrderedDict(slot.receipts)
                next_receipts[request.request_id] = (
                    request.request_digest, retained, retained_bytes,
                )
                with publication_guard():
                    # Engine validation has reduced commit to local descriptor
                    # swaps.  The slot update publishes the corresponding
                    # logical token and prebuilt receipt in the same guard.
                    slot.engine.commit(attempt)
                    if verified_inputs is not None:
                        verified_inputs.commit_transfers(transfers)
                    committed = True
                    slot.token = next_token
                    slot.receipts = next_receipts
                    slot.receipt_bytes += retained_bytes
                return _copy_receipt(retained, replayed=False)
            finally:
                if attempt is not None and not committed:
                    slot.engine.abort(attempt)
                if isinstance(request.inputs, VerifiedInputMapping) and not committed:
                    request.inputs.abort_transfers()

    def describe(self, handle: object) -> ProcessStateDescription:
        slot = self._slot(handle)
        with slot.lock:
            return self._description(slot)

    def snapshot(self, handle: object) -> ContinuationBundle:
        slot = self._slot(handle)
        with slot.lock:
            return slot.engine.snapshot()

    def place(self, handle: object, *, target: str) -> dict[str, Any]:
        if target not in {"resident", "parked"}:
            raise ValueError(f"unknown placement target {target}")
        slot = self._slot(handle)
        with slot.lock:
            before = slot.engine.residency
            if before == target:
                return {"status": "already_" + target, "target": target, "moved_bytes": 0}
            moved = slot.engine.park_payload_nbytes()
            if target == "parked":
                slot.engine.park()
            else:
                slot.engine.restore()
            if slot.engine.residency != target:
                raise ProcessStatePlacementError(
                    "append placement did not reach its requested target"
                )
            return {"status": "success", "target": target, "moved_bytes": int(moved)}

    def release(self, handle: object) -> ReleaseReceipt:
        if not isinstance(handle, AppendExtentStateHandle):
            raise TypeError("append backend requires AppendExtentStateHandle")
        if handle.backend_id != self._backend_id:
            raise TypeError("append handle belongs to another backend")
        with self._lock:
            if handle in self._released:
                return ReleaseReceipt(released=0)
            slot = self._slots.get(handle.process_id)
            if slot is None or slot.handle != handle:
                raise IncompleteProcessState("append state has been released")
        with slot.lock:
            with self._lock:
                if self._slots.get(handle.process_id) is not slot:
                    if handle in self._released:
                        return ReleaseReceipt(released=0)
                    raise IncompleteProcessState("append state has been released")
                self._slots.pop(handle.process_id)
                self._released[handle] = None
                while len(self._released) > self._max_release_tombstones:
                    self._released.popitem(last=False)
            slot.engine.destroy()
            slot.receipts.clear()
            slot.receipt_bytes = 0
            return ReleaseReceipt(released=1)

    def stats(self) -> Mapping[str, int]:
        with self._lock:
            slots = tuple(self._slots.values())
        resident = parked = 0
        for slot in slots:
            with slot.lock:
                if slot.engine.residency == "resident":
                    resident += 1
                else:
                    parked += 1
        return {
            "entries": len(slots),
            "resident_states": resident,
            "parked_states": parked,
        }


__all__ = [
    "AppendExtentProcessStateBackend",
    "AppendExtentStateHandle",
    "ResidentBackendCollision",
    "ResidentBackendError",
]
