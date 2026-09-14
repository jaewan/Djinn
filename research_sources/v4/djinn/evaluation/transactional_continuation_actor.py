"""Independent equal-information actor for the compound Djinn experiment.

This is deliberately not implemented in terms of Djinn's state store, session
manager, transition executor, or ProcessAuthority.  It is a local semantic
substitution baseline: one lock, explicit capabilities, conditional versions,
reply deduplication, and explicit host parking.  It shares the continuation
codec and application fixture, so it is not evidence about distributed actor
engineering effort or network performance.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import torch

from djinn.core.continuation_bundle import (
    ContinuationBundle,
    build_continuation,
    restore_continuation,
    validate_continuation,
)


STATE_KEYS = ("__manifest__", "__payload__")


class ActorError(RuntimeError):
    pass


class ActorAuthorizationError(ActorError, PermissionError):
    pass


class ActorStaleGeneration(ActorAuthorizationError):
    pass


class ActorNotAdoptable(ActorAuthorizationError):
    pass


class ActorVersionConflict(ActorError):
    pass


class ActorRequestCollision(ActorError):
    pass


class ActorReplyLost(ConnectionError):
    """The publication committed but its response did not reach the caller."""


@dataclass(frozen=True, repr=False)
class ActorCapability:
    process_id: str
    owner_id: str
    generation: int
    token: str

    def __repr__(self) -> str:
        return (
            "ActorCapability("
            f"process_id={self.process_id!r}, owner_id={self.owner_id!r}, "
            f"generation={self.generation}, token=<redacted>)"
        )


@dataclass(frozen=True)
class ActorCreation:
    capability: ActorCapability
    versions: Mapping[str, int]


def _token_digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


def _canonical_input(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _canonical_input(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical_input(item) for item in value]
    raise TypeError(f"unsupported actor request input {type(value)!r}")


def _request_digest(
    *,
    process_id: str,
    continuation_id: str,
    request_id: str,
    transition: str,
    expected_versions: Mapping[str, int],
    inputs: Mapping[str, Any],
) -> str:
    body = {
        "schema": "djinn.equal-information-actor-request/v1",
        "process_id": process_id,
        "continuation_id": continuation_id,
        "request_id": request_id,
        "transition": transition,
        "expected_versions": {
            key: int(expected_versions[key]) for key in sorted(expected_versions)
        },
        "inputs": _canonical_input(inputs),
    }
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class TransactionalContinuationActor:
    """One-worker, one-process local semantic-substitution baseline.

    Passing this actor proves that the compound contract is reproducible by an
    explicit fixed-function actor.  It says nothing about TCP behavior,
    distributed recovery, actor-framework engineering effort, or performance.
    """

    def __init__(
        self,
        transitions: Mapping[str, Callable[..., Mapping[str, Any]]],
        *,
        worker_generation: int = 1,
        device: torch.device | str = "cpu",
    ) -> None:
        if not transitions:
            raise ValueError("the actor requires at least one fixed transition")
        self._transitions = dict(transitions)
        self.worker_generation = int(worker_generation)
        self.device = torch.device(device)
        self._lock = threading.RLock()
        self._process_id: str | None = None
        self._owner_id: str | None = None
        self._generation = 0
        self._capability_digest: bytes | None = None
        self._adoption_digest: bytes | None = None
        self._detach_request: tuple[str, bytes, bool] | None = None
        self._detach_receipt: dict[str, Any] | None = None
        self._consumed_adoption_digest: bytes | None = None
        self._adopt_request: tuple[str, bytes] | None = None
        self._adoptable = False
        self._session_id: str | None = None
        self._continuation_id: str | None = None
        self._continuation_version = 0
        self._produced_by: str | None = None
        self._versions = {key: 0 for key in STATE_KEYS}
        self._resident_tensors: dict[str, torch.Tensor] | None = None
        self._resident_metadata: Any = None
        self._parked_bundle: ContinuationBundle | None = None
        self._receipts: dict[str, dict[str, Any]] = {}
        self._calls = {name: 0 for name in transitions}

    @staticmethod
    def _secret() -> str:
        return secrets.token_urlsafe(32)

    def create_process(
        self, owner_id: str, continuation: ContinuationBundle
    ) -> ActorCreation:
        validate_continuation(continuation)
        if not owner_id:
            raise ValueError("owner_id is required")
        tensors, metadata = restore_continuation(continuation, device=self.device)
        with self._lock:
            if self._process_id is not None:
                raise ActorError("this actor already owns a process")
            process_id = self._secret()
            capability_token = self._secret()
            self._process_id = process_id
            self._owner_id = owner_id
            self._generation = 0
            self._capability_digest = _token_digest(capability_token)
            self._adoption_digest = None
            self._session_id = continuation.session_id
            self._continuation_id = continuation.continuation_id
            self._continuation_version = continuation.version
            self._produced_by = continuation.produced_by
            self._resident_tensors = tensors
            self._resident_metadata = metadata
            capability = ActorCapability(
                process_id=process_id, owner_id=owner_id,
                generation=0, token=capability_token,
            )
            return ActorCreation(
                capability=capability,
                versions=dict(self._versions),
            )

    def _authorize(self, capability: ActorCapability, *, require_attached: bool = True) -> None:
        if self._process_id is None or capability.process_id != self._process_id:
            raise ActorAuthorizationError("unknown process capability")
        if capability.generation != self._generation:
            raise ActorStaleGeneration(
                f"process generation {capability.generation} is stale; "
                f"current generation is {self._generation}"
            )
        if capability.owner_id != self._owner_id:
            raise ActorAuthorizationError("capability owner mismatch")
        if self._capability_digest is None or not hmac.compare_digest(
            _token_digest(capability.token), self._capability_digest
        ):
            raise ActorAuthorizationError("capability token mismatch")
        if require_attached and self._adoptable:
            raise ActorNotAdoptable("process is detached and must be adopted")

    def _bundle_locked(self) -> ContinuationBundle:
        if self._parked_bundle is not None:
            return self._parked_bundle
        if self._resident_tensors is None:
            raise ActorError("process has no continuation state")
        return build_continuation(
            session_id=self._session_id,
            continuation_id=self._continuation_id,
            tensors=self._resident_tensors,
            metadata=self._resident_metadata,
            version=self._continuation_version,
            produced_by=self._produced_by,
        )

    def _restore_locked(self) -> int:
        if self._parked_bundle is None:
            return 0
        bundle = self._parked_bundle
        tensors, metadata = restore_continuation(bundle, device=self.device)
        self._resident_tensors = tensors
        self._resident_metadata = metadata
        self._parked_bundle = None
        return bundle.charged_bytes

    def advance(
        self,
        capability: ActorCapability,
        *,
        request_id: str,
        transition: str,
        expected_versions: Mapping[str, int],
        inputs: Mapping[str, Any],
        drop_reply_after_commit: bool = False,
    ) -> dict[str, Any]:
        if not request_id:
            raise ValueError("request_id is required")
        with self._lock:
            # Authentication deliberately precedes replay lookup. A stale owner
            # cannot use a known request ID as a receipt-reading capability.
            self._authorize(capability)
            if transition not in self._transitions:
                raise ActorError(f"unknown transition {transition!r}")
            if set(expected_versions) != set(STATE_KEYS):
                raise ActorVersionConflict("expected versions must name all actor states")
            digest = _request_digest(
                process_id=self._process_id,
                continuation_id=self._continuation_id,
                request_id=request_id,
                transition=transition,
                expected_versions=expected_versions,
                inputs=inputs,
            )
            previous = self._receipts.get(request_id)
            if previous is not None:
                if previous["request_digest"] != digest:
                    raise ActorRequestCollision(
                        f"request {request_id!r} was reused with different content"
                    )
                return dict(previous, replayed=True, restored_bytes=0)
            if dict(expected_versions) != self._versions:
                raise ActorVersionConflict(
                    f"expected {dict(expected_versions)}, current {self._versions}"
                )

            restored_bytes = self._restore_locked()
            current = self._bundle_locked()
            # Execute on a reconstruction, not on the authoritative tensors.
            # A failure therefore has no partial effect.
            staged_tensors, staged_metadata = restore_continuation(
                current, device=self.device,
            )
            result = self._transitions[transition](
                tensors=staged_tensors,
                metadata=staged_metadata,
                inputs=dict(inputs),
            )
            if not isinstance(result, Mapping) or "tensors" not in result:
                raise ActorError("transition omitted its tensor state")
            next_bundle = build_continuation(
                session_id=self._session_id,
                continuation_id=self._continuation_id,
                tensors=result["tensors"],
                metadata=result.get("metadata"),
                version=self._continuation_version + 1,
                produced_by=transition,
            )
            next_tensors, next_metadata = restore_continuation(
                next_bundle, device=self.device,
            )
            self._resident_tensors = next_tensors
            self._resident_metadata = next_metadata
            self._parked_bundle = None
            self._continuation_version = next_bundle.version
            self._produced_by = transition
            self._versions = {key: value + 1 for key, value in self._versions.items()}
            self._calls[transition] += 1
            receipt = {
                "status": "success",
                "request_id": request_id,
                "request_digest": digest,
                "transition": transition,
                "versions": dict(self._versions),
                "continuation_version": self._continuation_version,
                "outputs": dict(result.get("outputs", {})),
                "replayed": False,
                "restored_bytes": restored_bytes,
            }
            self._receipts[request_id] = dict(receipt)
            if drop_reply_after_commit:
                raise ActorReplyLost(f"reply for committed request {request_id!r} was lost")
            return receipt

    def park(self, capability: ActorCapability) -> dict[str, Any]:
        with self._lock:
            self._authorize(capability)
            if self._parked_bundle is not None:
                return {"status": "success", "moved_bytes": 0, "already_parked": True}
            bundle = self._bundle_locked()
            self._parked_bundle = bundle
            self._resident_tensors = None
            self._resident_metadata = None
            return {
                "status": "success", "moved_bytes": bundle.charged_bytes,
                "already_parked": False,
            }

    def restore(self, capability: ActorCapability) -> dict[str, Any]:
        with self._lock:
            self._authorize(capability)
            moved = self._restore_locked()
            return {"status": "success", "moved_bytes": moved, "already_resident": moved == 0}

    def detach(
        self, capability: ActorCapability, *, request_id: str,
        adoption_token: str, park: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("detach request_id is required")
        if not isinstance(adoption_token, str) or not adoption_token:
            raise ValueError("adoption_token is required")
        with self._lock:
            self._authorize(capability, require_attached=False)
            offered = _token_digest(adoption_token)
            request = (request_id, offered, bool(park))
            if self._adoptable:
                if self._detach_request == request:
                    assert self._detach_receipt is not None
                    return dict(self._detach_receipt, replayed=True)
                if self._detach_request is not None and request_id == self._detach_request[0]:
                    raise ActorRequestCollision(
                        f"detach request {request_id!r} was reused with different content"
                    )
                raise ActorNotAdoptable("process is already detached")
            moved = 0
            if park and self._parked_bundle is None:
                moved = self.park(capability)["moved_bytes"]
            self._adoption_digest = offered
            self._detach_request = request
            self._adoptable = True
            receipt = {
                "status": "success", "adoptable": True,
                "parked_bytes": moved, "replayed": False,
            }
            self._detach_receipt = dict(receipt)
            return receipt

    def adopt(
        self, owner_id: str, adoption_token: str, *, request_id: str,
        next_capability_token: str,
    ) -> ActorCreation:
        if not isinstance(owner_id, str) or not owner_id:
            raise ValueError("owner_id is required")
        if not isinstance(adoption_token, str) or not adoption_token:
            raise ValueError("adoption_token is required")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("adopt request_id is required")
        if not isinstance(next_capability_token, str) or not next_capability_token:
            raise ValueError("next_capability_token is required")
        with self._lock:
            if self._process_id is None:
                raise ActorNotAdoptable("actor has no process")
            offered = _token_digest(adoption_token)
            next_digest = _token_digest(next_capability_token)
            request = (request_id, next_digest)
            if (
                not self._adoptable
                and self._consumed_adoption_digest is not None
                and hmac.compare_digest(offered, self._consumed_adoption_digest)
                and self._adopt_request == request
                and self._capability_digest is not None
                and hmac.compare_digest(next_digest, self._capability_digest)
                and owner_id == self._owner_id
            ):
                return ActorCreation(
                    capability=ActorCapability(
                        process_id=self._process_id, owner_id=owner_id,
                        generation=self._generation, token=next_capability_token,
                    ),
                    versions=dict(self._versions),
                )
            if (
                not self._adoptable
                and self._consumed_adoption_digest is not None
                and hmac.compare_digest(offered, self._consumed_adoption_digest)
                and self._adopt_request is not None
                and request_id == self._adopt_request[0]
            ):
                raise ActorRequestCollision(
                    f"adopt request {request_id!r} was reused with different content"
                )
            if not self._adoptable:
                raise ActorNotAdoptable("process has not detached")
            if self._adoption_digest is None or not hmac.compare_digest(
                offered, self._adoption_digest
            ):
                raise ActorAuthorizationError("adoption capability mismatch")
            if owner_id != self._owner_id:
                raise ActorAuthorizationError("adoption owner mismatch")
            self._generation += 1
            self._adoptable = False
            self._capability_digest = next_digest
            self._consumed_adoption_digest = offered
            self._adopt_request = request
            self._adoption_digest = None
            return ActorCreation(
                capability=ActorCapability(
                    process_id=self._process_id, owner_id=owner_id,
                    generation=self._generation, token=next_capability_token,
                ),
                versions=dict(self._versions),
            )

    def snapshot(self, capability: ActorCapability) -> ContinuationBundle:
        """Return a value snapshot without changing its residency."""
        with self._lock:
            self._authorize(capability)
            return self._bundle_locked()

    def destroy(self, capability: ActorCapability) -> dict[str, Any]:
        with self._lock:
            self._authorize(capability)
            released = self._bundle_locked().charged_bytes
            receipt_entries = len(self._receipts)
            self._process_id = None
            self._owner_id = None
            self._capability_digest = None
            self._adoption_digest = None
            self._detach_request = None
            self._detach_receipt = None
            self._consumed_adoption_digest = None
            self._adopt_request = None
            self._resident_tensors = None
            self._resident_metadata = None
            self._parked_bundle = None
            self._produced_by = None
            self._receipts.clear()
            self._adoptable = False
            return {
                "status": "success", "released_bytes": released,
                "released_receipts": receipt_entries,
            }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            resident_bytes = 0
            parked_bytes = 0
            if self._process_id is not None:
                if self._parked_bundle is not None:
                    parked_bytes = self._parked_bundle.charged_bytes
                else:
                    resident_bytes = self._bundle_locked().charged_bytes
            return {
                "processes": int(self._process_id is not None),
                "resident_bytes": resident_bytes,
                "parked_bytes": parked_bytes,
                "receipt_entries": len(self._receipts),
                "generation": self._generation,
                "versions": dict(self._versions),
                "transition_calls": dict(self._calls),
                "adoptable": self._adoptable,
            }
