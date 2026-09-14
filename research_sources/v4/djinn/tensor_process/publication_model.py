"""Torch-free reference model for sole-snapshot Tensor Process publication.

This module is deliberately separate from the runtime.  It is an executable
specification for T3.5: all fallible work prepares immutable values and the
only authoritative publication mutation is replacement of ``current``.

Capacity tokens are stable charges.  Their semantic role is derived from the
current snapshot and pending records; publication never mutates the capacity
ledger or a second committed-Data pointer.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import threading
from typing import Iterable


class ModelError(RuntimeError):
    """An operation was refused without changing authoritative state."""


class ModelCrash(ModelError):
    """A deterministic fault-injection cut."""


class NotReady(ModelError):
    """Retirement is blocked by a host pin or device fence."""


def _digest(domain: str, value: object) -> str:
    body = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(domain.encode("ascii") + b"\0" + body).hexdigest()


@dataclass(frozen=True)
class CapacityToken:
    token: str
    nbytes: int

    def __post_init__(self) -> None:
        if type(self.token) is not str or not self.token:
            raise ModelError("capacity token is required")
        if type(self.nbytes) is not int or self.nbytes < 0:
            raise ModelError("capacity bytes must be a non-negative exact int")


@dataclass(frozen=True)
class Receipt:
    request_id: str
    request_digest: str
    commit_id: str
    payload: bytes

    def __post_init__(self) -> None:
        if type(self.request_id) is not str or not self.request_id:
            raise ModelError("receipt request id is required")
        if type(self.request_digest) is not str or not self.request_digest:
            raise ModelError("receipt request digest is required")
        if type(self.commit_id) is not str or not self.commit_id:
            raise ModelError("receipt commit id is required")
        if type(self.payload) is not bytes:
            raise ModelError("receipt payload must be immutable bytes")


@dataclass(frozen=True)
class ReceiptRoot:
    entries: tuple[Receipt, ...]
    digest: str

    @classmethod
    def build(cls, entries: Iterable[Receipt] = ()) -> "ReceiptRoot":
        normalized = tuple(entries)
        if any(not isinstance(entry, Receipt) for entry in normalized):
            raise ModelError("receipt root contains an invalid entry")
        ids = tuple(entry.request_id for entry in normalized)
        commits = tuple(entry.commit_id for entry in normalized)
        if len(ids) != len(set(ids)) or len(commits) != len(set(commits)):
            raise ModelError("receipt history is not unique")
        body = [
            [entry.request_id, entry.request_digest, entry.commit_id,
             hashlib.sha256(entry.payload).hexdigest()]
            for entry in normalized
        ]
        return cls(normalized, _digest("djinn/model/receipts/v1", body))

    def __post_init__(self) -> None:
        ids = tuple(entry.request_id for entry in self.entries)
        commits = tuple(entry.commit_id for entry in self.entries)
        if (
            any(not isinstance(entry, Receipt) for entry in self.entries)
            or len(ids) != len(set(ids))
            or len(commits) != len(set(commits))
        ):
            raise ModelError("receipt history is not unique")
        body = [
            [entry.request_id, entry.request_digest, entry.commit_id,
             hashlib.sha256(entry.payload).hexdigest()]
            for entry in self.entries
        ]
        if self.digest != _digest("djinn/model/receipts/v1", body):
            raise ModelError("receipt root digest changed")

    def find(self, request_id: str) -> Receipt | None:
        return next(
            (entry for entry in self.entries if entry.request_id == request_id),
            None,
        )

    def has_commit(self, commit_id: str) -> bool:
        return any(entry.commit_id == commit_id for entry in self.entries)

    def append_exact(self, entry: Receipt, *, max_entries: int) -> "ReceiptRoot":
        prior = self.find(entry.request_id)
        if prior is not None:
            if prior.request_digest != entry.request_digest:
                raise ModelError("request id collided with another digest")
            raise ModelError("request was already committed")
        if len(self.entries) + 1 > max_entries:
            raise ModelError("receipt bound exceeded")
        return self.build(self.entries + (entry,))


@dataclass(frozen=True)
class Snapshot:
    process_id: str
    generation: int
    worker_epoch: str
    placement_epoch: int
    sequence: int
    previous_identity: str
    image_digest: str
    program_digest: str
    data_digest: str
    data_capacity: CapacityToken
    receipts: ReceiptRoot
    lifecycle: str
    identity: str

    @classmethod
    def build(
        cls, *, process_id: str, generation: int, worker_epoch: str,
        placement_epoch: int, sequence: int, previous_identity: str,
        image_digest: str, program_digest: str, data_digest: str,
        data_capacity: CapacityToken, receipts: ReceiptRoot,
        lifecycle: str = "RESIDENT",
    ) -> "Snapshot":
        body = {
            "process_id": process_id, "generation": generation,
            "worker_epoch": worker_epoch, "placement_epoch": placement_epoch,
            "sequence": sequence, "previous_identity": previous_identity,
            "image_digest": image_digest, "program_digest": program_digest,
            "data_digest": data_digest,
            "data_capacity": [data_capacity.token, data_capacity.nbytes],
            "receipts": receipts.digest, "lifecycle": lifecycle,
        }
        return cls(
            process_id, generation, worker_epoch, placement_epoch, sequence,
            previous_identity, image_digest, program_digest, data_digest,
            data_capacity, receipts, lifecycle,
            _digest("djinn/model/snapshot/v1", body),
        )

    def __post_init__(self) -> None:
        if self.lifecycle not in {"RESIDENT", "QUIESCING", "PARKED"}:
            raise ModelError("snapshot lifecycle is invalid")
        body = {
            "process_id": self.process_id, "generation": self.generation,
            "worker_epoch": self.worker_epoch,
            "placement_epoch": self.placement_epoch,
            "sequence": self.sequence,
            "previous_identity": self.previous_identity,
            "image_digest": self.image_digest,
            "program_digest": self.program_digest,
            "data_digest": self.data_digest,
            "data_capacity": [
                self.data_capacity.token, self.data_capacity.nbytes,
            ],
            "receipts": self.receipts.digest, "lifecycle": self.lifecycle,
        }
        if self.identity != _digest("djinn/model/snapshot/v1", body):
            raise ModelError("snapshot identity changed")


@dataclass(frozen=True)
class PreparedCommit:
    commit_id: str
    expected: Snapshot
    successor: Snapshot
    request_id: str
    request_digest: str
    request_commitment: str
    program_digest: str
    contract_digest: str
    receipt: Receipt
    candidate_capacity: CapacityToken
    predecessor_capacity: CapacityToken
    terminal_fence_complete: bool

    def validate(self, *, max_receipts: int) -> None:
        if not self.terminal_fence_complete:
            raise ModelError("terminal fence is incomplete")
        if self.request_id != self.receipt.request_id:
            raise ModelError("receipt request id differs")
        if self.request_digest != self.receipt.request_digest:
            raise ModelError("receipt request digest differs")
        if self.commit_id != self.receipt.commit_id:
            raise ModelError("receipt commit id differs")
        if self.program_digest != self.expected.program_digest:
            raise ModelError("prepared program differs from expected snapshot")
        old, new = self.expected, self.successor
        stable_old = (
            old.process_id, old.generation, old.worker_epoch,
            old.placement_epoch, old.image_digest, old.program_digest,
            old.lifecycle,
        )
        stable_new = (
            new.process_id, new.generation, new.worker_epoch,
            new.placement_epoch, new.image_digest, new.program_digest,
            new.lifecycle,
        )
        if stable_old != stable_new:
            raise ModelError("prepared commit changed stable snapshot identity")
        if new.sequence != old.sequence + 1:
            raise ModelError("snapshot sequence is not consecutive")
        if new.previous_identity != old.identity:
            raise ModelError("successor does not name its predecessor")
        if new.data_capacity != self.candidate_capacity:
            raise ModelError("successor does not own candidate capacity")
        if old.data_capacity != self.predecessor_capacity:
            raise ModelError("prepared predecessor capacity differs")
        if new.receipts != old.receipts.append_exact(
            self.receipt, max_entries=max_receipts,
        ):
            raise ModelError("successor receipt transition is not exact")
        expected_commit = _digest("djinn/model/commit/v1", {
            "expected": old.identity, "request_id": self.request_id,
            "request_digest": self.request_digest,
            "request_commitment": self.request_commitment,
            "program": self.program_digest, "contract": self.contract_digest,
            "candidate": [
                self.candidate_capacity.token, self.candidate_capacity.nbytes,
            ],
            "predecessor": [
                self.predecessor_capacity.token,
                self.predecessor_capacity.nbytes,
            ],
            "data": new.data_digest,
        })
        if self.commit_id != expected_commit:
            raise ModelError("prepared commit causal binding changed")


@dataclass
class PinRecord:
    token: str
    snapshot: Snapshot
    host_released: bool = False
    fence_id: str | None = None


class PublicationModel:
    """Executable sole-snapshot publication and retirement state machine."""

    def __init__(self, *, data_bytes: int = 16, max_receipts: int = 16) -> None:
        if data_bytes < 0 or max_receipts <= 0:
            raise ValueError("model bounds are invalid")
        self.max_receipts = max_receipts
        self._next_token = 1
        initial_capacity = self._mint_capacity(data_bytes)
        self.current = Snapshot.build(
            process_id="process", generation=1, worker_epoch="worker-1",
            placement_epoch=1, sequence=0, previous_identity="",
            image_digest="image", program_digest="program",
            data_digest="data-0", data_capacity=initial_capacity,
            receipts=ReceiptRoot.build(),
        )
        self.pending: dict[str, PreparedCommit] = {}
        self.pins: dict[str, PinRecord] = {}
        self.fences: dict[str, bool] = {}
        self.active_capacity: dict[str, CapacityToken] = {
            initial_capacity.token: initial_capacity,
        }
        self._lock = threading.RLock()

    def _new_id(self, prefix: str) -> str:
        value = f"{prefix}-{self._next_token}"
        self._next_token += 1
        return value

    def _mint_capacity(self, nbytes: int) -> CapacityToken:
        token = CapacityToken(self._new_id("capacity"), nbytes)
        if hasattr(self, "active_capacity"):
            self.active_capacity[token.token] = token
        return token

    def _release_capacity(self, token: CapacityToken) -> bool:
        current = self.active_capacity.get(token.token)
        if current is None:
            return False
        if current != token:
            raise ModelError("capacity token identity changed")
        del self.active_capacity[token.token]
        return True

    def prepare(
        self, *, request_id: str, request_digest: str,
        request_commitment: str | None = None,
        contract_digest: str = "contract", data_digest: str | None = None,
        payload: bytes | None = None, fault_at: str | None = None,
    ) -> PreparedCommit | Receipt:
        with self._lock:
            prior = self.current.receipts.find(request_id)
            if prior is not None:
                if prior.request_digest != request_digest:
                    raise ModelError("request id collided with another digest")
                return prior
            if fault_at == "before_capacity":
                raise ModelCrash(fault_at)
            expected = self.current
            candidate = self._mint_capacity(expected.data_capacity.nbytes)
            try:
                if fault_at == "after_capacity":
                    raise ModelCrash(fault_at)
                commitment = request_commitment or f"commitment:{request_digest}"
                next_data = data_digest or f"data:{request_digest}"
                commit_id = _digest("djinn/model/commit/v1", {
                    "expected": expected.identity,
                    "request_id": request_id,
                    "request_digest": request_digest,
                    "request_commitment": commitment,
                    "program": expected.program_digest,
                    "contract": contract_digest,
                    "candidate": [candidate.token, candidate.nbytes],
                    "predecessor": [
                        expected.data_capacity.token,
                        expected.data_capacity.nbytes,
                    ],
                    "data": next_data,
                })
                receipt = Receipt(
                    request_id, request_digest, commit_id,
                    payload if payload is not None else request_digest.encode("ascii"),
                )
                receipts = expected.receipts.append_exact(
                    receipt, max_entries=self.max_receipts,
                )
                successor = Snapshot.build(
                    process_id=expected.process_id,
                    generation=expected.generation,
                    worker_epoch=expected.worker_epoch,
                    placement_epoch=expected.placement_epoch,
                    sequence=expected.sequence + 1,
                    previous_identity=expected.identity,
                    image_digest=expected.image_digest,
                    program_digest=expected.program_digest,
                    data_digest=next_data, data_capacity=candidate,
                    receipts=receipts, lifecycle=expected.lifecycle,
                )
                prepared = PreparedCommit(
                    commit_id, expected, successor, request_id, request_digest,
                    commitment, expected.program_digest, contract_digest,
                    receipt, candidate, expected.data_capacity, True,
                )
                prepared.validate(max_receipts=self.max_receipts)
                if fault_at == "before_pending":
                    raise ModelCrash(fault_at)
                self.pending[commit_id] = prepared
                if fault_at == "after_pending":
                    raise ModelCrash(fault_at)
                return prepared
            except BaseException:
                # Preparation is pre-authoritative and fully compensatable.
                self.pending.pop(locals().get("commit_id", ""), None)
                self._release_capacity(candidate)
                raise

    def _classification(self, prepared: PreparedCommit) -> str:
        if self.current.receipts.has_commit(prepared.commit_id):
            return "PUBLISHED"
        if self.current is prepared.expected:
            return "UNPUBLISHED"
        return "STALE_LOSER"

    def publish(
        self, prepared: PreparedCommit, *, fault_at: str | None = None,
    ) -> bytes:
        with self._lock:
            registered = self.pending.get(prepared.commit_id)
            if registered is not prepared:
                raise ModelError("prepared capability is not registered")
            state = self._classification(prepared)
            if state == "PUBLISHED":
                return prepared.receipt.payload
            if state == "STALE_LOSER":
                raise ModelError("prepared commit expected a stale snapshot")
            if fault_at == "before_validation":
                raise ModelCrash(fault_at)
            prepared.validate(max_receipts=self.max_receipts)
            if self.active_capacity.get(prepared.candidate_capacity.token) != (
                prepared.candidate_capacity
            ):
                raise ModelError("candidate capacity is inactive")
            if self.active_capacity.get(prepared.predecessor_capacity.token) != (
                prepared.predecessor_capacity
            ):
                raise ModelError("predecessor capacity is inactive")
            if fault_at == "after_validation_before_pointer":
                raise ModelCrash(fault_at)

            # Sole authoritative mutation. No subordinate commit follows it.
            self.current = prepared.successor
        if fault_at == "after_pointer":
            raise ModelCrash(fault_at)
        return prepared.receipt.payload

    def abort(
        self, prepared: PreparedCommit, *, fault_at: str | None = None,
    ) -> None:
        with self._lock:
            if self.pending.get(prepared.commit_id) is not prepared:
                return
            if self._classification(prepared) == "PUBLISHED":
                raise ModelError("cannot abort a published commit")
            if fault_at == "before_release":
                raise ModelCrash(fault_at)
            self._release_capacity(prepared.candidate_capacity)
            if fault_at == "after_release_before_remove":
                raise ModelCrash(fault_at)
            self.pending.pop(prepared.commit_id, None)

    def replay(self, *, request_id: str, request_digest: str) -> bytes:
        with self._lock:
            receipt = self.current.receipts.find(request_id)
            if receipt is None:
                raise ModelError("request has no published receipt")
            if receipt.request_digest != request_digest:
                raise ModelError("request id collided with another digest")
            return receipt.payload

    def pin_current(self) -> PinRecord:
        with self._lock:
            token = self._new_id("pin")
            pin = PinRecord(token, self.current)
            self.pins[token] = pin
            return pin

    def release_pin(
        self, pin: PinRecord, *, fence_complete: bool,
    ) -> str:
        with self._lock:
            current = self.pins.get(pin.token)
            if current is not pin or pin.host_released:
                raise ModelError("snapshot pin is not active")
            fence_id = self._new_id("fence")
            pin.host_released = True
            pin.fence_id = fence_id
            self.fences[fence_id] = fence_complete
            if fence_complete:
                del self.pins[pin.token]
            return fence_id

    def complete_fence(self, fence_id: str) -> None:
        with self._lock:
            if fence_id not in self.fences:
                raise ModelError("fence is unknown")
            self.fences[fence_id] = True
            for token, pin in tuple(self.pins.items()):
                if pin.fence_id == fence_id:
                    del self.pins[token]

    def retire(
        self, prepared: PreparedCommit, *, fault_at: str | None = None,
    ) -> None:
        with self._lock:
            if self.pending.get(prepared.commit_id) is not prepared:
                return
            if self._classification(prepared) != "PUBLISHED":
                raise ModelError("cannot retire an unpublished predecessor")
            if any(
                pin.snapshot.identity == prepared.expected.identity
                for pin in self.pins.values()
            ):
                raise NotReady("predecessor has a pin or incomplete fence")
            if fault_at == "before_release":
                raise ModelCrash(fault_at)
            self._release_capacity(prepared.predecessor_capacity)
            if fault_at == "after_release_before_remove":
                raise ModelCrash(fault_at)
            self.pending.pop(prepared.commit_id, None)

    def assert_invariants(self) -> None:
        with self._lock:
            # Rebuilding detects corrupted snapshot and receipt identities.
            self.current.__post_init__()
            self.current.receipts.__post_init__()
            roles: dict[str, list[str]] = {}

            def own(token: CapacityToken, role: str) -> None:
                if token.token in self.active_capacity:
                    roles.setdefault(token.token, []).append(role)

            own(self.current.data_capacity, "current-data")
            for prepared in self.pending.values():
                prepared.validate(max_receipts=self.max_receipts)
                state = self._classification(prepared)
                if state == "PUBLISHED":
                    own(prepared.predecessor_capacity, "retiring")
                else:
                    own(prepared.candidate_capacity, "candidate")
            if set(roles) != set(self.active_capacity):
                raise AssertionError(
                    f"capacity ownership differs: roles={roles}, "
                    f"active={sorted(self.active_capacity)}"
                )
            duplicates = {
                token: owners for token, owners in roles.items()
                if len(owners) != 1
            }
            if duplicates:
                raise AssertionError(f"capacity token has multiple owners: {duplicates}")
            for pin in self.pins.values():
                pin.snapshot.__post_init__()
                if pin.host_released:
                    if pin.fence_id is None or self.fences.get(pin.fence_id, True):
                        raise AssertionError("released pin lacks an incomplete fence")


__all__ = [
    "CapacityToken", "ModelCrash", "ModelError", "NotReady",
    "PreparedCommit", "PublicationModel", "Receipt", "ReceiptRoot",
    "Snapshot",
]
