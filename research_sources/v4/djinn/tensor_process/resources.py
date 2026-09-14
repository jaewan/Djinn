"""Deterministic worker resource admission shared by Text, Data and Stack."""

from __future__ import annotations

from dataclasses import dataclass, replace
from contextlib import contextmanager
import secrets
import threading
from typing import Any, Sequence


class ResourceAdmissionError(RuntimeError):
    pass


RESOURCE_CATEGORIES = frozenset({
    "candidate", "compile", "data", "ingress", "retiring", "stack",
    "system", "text",
})
# Kept distinct so Contract V2's exact inventory shape stays immutable.  V4
# names appear in an inventory only after V4 has actually reserved one.
V4_RESOURCE_CATEGORIES = frozenset({
    "TEXT", "PROGRAM_EXECUTABLE", "GRAPH_RESOURCE", "ACTIVE_DATA",
    "CANDIDATE_DATA", "INGRESS", "OUTPUT", "DEVICE_SCRATCH",
    "WARM_PINNED_HOST", "DURABLE_HOST",
})
ALL_RESOURCE_CATEGORIES = RESOURCE_CATEGORIES | V4_RESOURCE_CATEGORIES


@dataclass(frozen=True)
class ResourceLease:
    ledger: "DeviceResourceLedger"
    token: str
    category: str
    owner: str
    nbytes: int


@dataclass(frozen=True)
class ResourceRequest:
    category: str
    owner: str
    nbytes: int


@dataclass(frozen=True)
class ResourceTransferRequest:
    lease: ResourceLease
    category: str
    owner: str


@dataclass(frozen=True, repr=False)
class PreparedResourceTransfer:
    """Invisible, linear capability for one atomic ownership reclassification."""

    ledger: "DeviceResourceLedger"
    token: str
    sources: tuple[ResourceLease, ...]
    targets: tuple[ResourceLease, ...]

    def __repr__(self) -> str:
        return (
            "PreparedResourceTransfer("
            f"sources={len(self.sources)}, targets={len(self.targets)}, "
            "token=<redacted>)"
        )


class ResourceBundle:
    """One idempotently releasable atomic group of reservations."""

    def __init__(self, ledger: "DeviceResourceLedger", leases: Sequence[ResourceLease]):
        self.ledger = ledger
        self._leases = tuple(leases)
        self._lock = threading.RLock()
        self._closed = False

    @property
    def leases(self) -> tuple[ResourceLease, ...]:
        with self._lock:
            return self._leases

    @property
    def nbytes(self) -> int:
        with self._lock:
            return sum(lease.nbytes for lease in self._leases)

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def transfer(
        self, *, category: str, owner: str, nbytes: int | None = None,
    ) -> ResourceLease:
        """Linearly detach one reservation without changing charged bytes.

        The returned lease is no longer owned or released by this bundle.  Its
        recipient must eventually release it or transfer it again.  Requiring
        exactly one matching category makes ownership mistakes fail closed;
        callers cannot silently split or duplicate a capacity reservation.
        """

        with self._lock:
            if self._closed:
                raise ResourceAdmissionError("resource bundle is closed")
            matches = tuple(
                lease for lease in self._leases if lease.category == category
            )
            if len(matches) != 1:
                raise ResourceAdmissionError(
                    "resource bundle requires exactly one matching lease"
                )
            source = matches[0]
            if nbytes is not None and source.nbytes != nbytes:
                raise ResourceAdmissionError("resource transfer byte bound changed")
            remaining = tuple(
                lease for lease in self._leases if lease.token != source.token
            )
            transferred = self.ledger.transfer(source, owner=owner)
            self._leases = remaining
            return transferred

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._leases:
                try:
                    self.ledger.release_many(self._leases)
                except BaseException:
                    # `release_many` validates the complete set before its
                    # deletion loop, but a caller-injected release-then-raise
                    # can report failure after all tokens are inactive. Finish
                    # any still-active members individually and close only if
                    # the whole bundle is now absent.
                    for lease in self._leases:
                        try:
                            self.ledger.release(lease)
                        except ResourceAdmissionError:
                            pass
                    for lease in self._leases:
                        try:
                            self.ledger.validate_active(lease)
                        except ResourceAdmissionError:
                            continue
                        raise
            self._leases = ()
            self._closed = True

    def __enter__(self) -> "ResourceBundle":
        if self._closed:
            raise ResourceAdmissionError("resource bundle is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        self.close()


class DeviceResourceLedger:
    """One conservative logical-capacity ledger.

    Charges are reservations, not claims about allocator internals. PyTorch
    allocated/reserved telemetry remains an independent physical guard.
    """

    def __init__(self, capacity_bytes: int) -> None:
        if type(capacity_bytes) is not int or capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be a positive exact int")
        self.capacity_bytes = capacity_bytes
        self._lock = threading.RLock()
        self._leases: dict[str, ResourceLease] = {}
        self._prepared_transfers: dict[str, PreparedResourceTransfer] = {}
        self._prepared_lease_tokens: dict[str, str] = {}
        self._used_bytes = 0

    def reserve(self, *, category: str, owner: str, nbytes: int) -> ResourceLease:
        bundle = self.reserve_many((ResourceRequest(category, owner, nbytes),))
        return bundle.leases[0]

    @staticmethod
    def _validate_request(request: ResourceRequest) -> None:
        if not isinstance(request, ResourceRequest):
            raise ResourceAdmissionError("resource request has the wrong type")
        if request.category not in ALL_RESOURCE_CATEGORIES:
            raise ResourceAdmissionError("unknown resource category")
        if type(request.owner) is not str or not request.owner:
            raise ResourceAdmissionError("resource owner is required")
        if type(request.nbytes) is not int or request.nbytes < 0:
            raise ResourceAdmissionError(
                "resource bytes must be a non-negative exact int"
            )

    def reserve_many(self, requests: Sequence[ResourceRequest]) -> ResourceBundle:
        normalized = tuple(requests)
        if not normalized:
            raise ResourceAdmissionError("resource bundle requires a request")
        for request in normalized:
            self._validate_request(request)
        requested = sum(request.nbytes for request in normalized)
        with self._lock:
            if self._used_bytes + requested > self.capacity_bytes:
                raise ResourceAdmissionError("device resource capacity exceeded")
            tokens: list[str] = []
            seen: set[str] = set()
            for _request in normalized:
                token = secrets.token_hex(16)
                while token in self._leases or token in seen:
                    token = secrets.token_hex(16)
                tokens.append(token)
                seen.add(token)
            leases = tuple(
                ResourceLease(
                    self, token, request.category, request.owner, request.nbytes,
                )
                for token, request in zip(tokens, normalized, strict=True)
            )
            inserted: list[ResourceLease] = []
            try:
                for lease in leases:
                    self._leases[lease.token] = lease
                    inserted.append(lease)
                self._used_bytes += requested
            except BaseException:
                for lease in inserted:
                    self._leases.pop(lease.token, None)
                raise
        return ResourceBundle(self, leases)

    def transfer(self, lease: ResourceLease, *, owner: str) -> ResourceLease:
        """Atomically change the logical owner of one active reservation."""

        if not isinstance(lease, ResourceLease) or lease.ledger is not self:
            raise ResourceAdmissionError("foreign resource lease")
        if type(owner) is not str or not owner:
            raise ResourceAdmissionError("resource owner is required")
        with self._lock:
            current = self._leases.get(lease.token)
            if current is None:
                raise ResourceAdmissionError("resource lease is not active")
            if current != lease:
                raise ResourceAdmissionError("resource lease identity changed")
            if lease.token in self._prepared_lease_tokens:
                raise ResourceAdmissionError("resource lease has a prepared transfer")
            transferred = replace(current, owner=owner)
            self._leases[lease.token] = transferred
            return transferred

    def adopt(self, lease: ResourceLease, *, owner: str) -> ResourceLease:
        """Rotate one active token into authority-private ownership.

        Adoption rotates the unforgeable token. A complete replacement map is
        prebuilt before the sole in-lock pointer assignment, so capacity never
        passes through an uncharged delete/insert interval.
        """

        if not isinstance(lease, ResourceLease) or lease.ledger is not self:
            raise ResourceAdmissionError("foreign resource lease")
        if type(owner) is not str or not owner:
            raise ResourceAdmissionError("resource owner is required")
        with self._lock:
            current = self._leases.get(lease.token)
            if current is None:
                raise ResourceAdmissionError("resource lease is not active")
            if current != lease:
                raise ResourceAdmissionError("resource lease identity changed")
            if lease.token in self._prepared_lease_tokens:
                raise ResourceAdmissionError("resource lease has a prepared transfer")
            token = secrets.token_hex(16)
            while token in self._leases:
                token = secrets.token_hex(16)
            adopted = replace(current, token=token, owner=owner)
            successor = dict(self._leases)
            del successor[lease.token]
            successor[token] = adopted
            self._leases = successor
            return adopted

    def rollback_adoption(
        self, adopted: ResourceLease, *, original: ResourceLease,
    ) -> None:
        """Restore a caller capability when custody construction fails.

        This is deliberately narrow: the adopted token must still be the
        ledger's exact active value and the original token must remain absent.
        Capacity never becomes uncharged during the rollback.
        """

        if (
            not isinstance(adopted, ResourceLease) or adopted.ledger is not self
            or not isinstance(original, ResourceLease) or original.ledger is not self
        ):
            raise ResourceAdmissionError("foreign resource adoption")
        with self._lock:
            if self._leases.get(adopted.token) != adopted:
                raise ResourceAdmissionError("adopted resource lease changed")
            if original.token == adopted.token:
                raise ResourceAdmissionError("resource adoption did not rotate token")
            if adopted.token in self._prepared_lease_tokens:
                raise ResourceAdmissionError("adopted lease has a prepared transfer")
            if original.token in self._leases:
                raise ResourceAdmissionError("original resource lease is already active")
            predecessor = dict(self._leases)
            del predecessor[adopted.token]
            predecessor[original.token] = original
            self._leases = predecessor

    def prepare_transfer(
        self, requests: Sequence[ResourceTransferRequest],
    ) -> PreparedResourceTransfer:
        """Freeze active source leases and prebuild an atomic reclassification.

        Preparation does not alter inventory or capacity.  While prepared, the
        source leases cannot be released or transferred by another owner.
        Commit only installs already-built lease records under the ledger lock.
        """

        normalized = tuple(requests)
        if not normalized:
            raise ResourceAdmissionError("resource transfer requires a request")
        for request in normalized:
            if not isinstance(request, ResourceTransferRequest):
                raise ResourceAdmissionError("resource transfer request has the wrong type")
            if request.lease.ledger is not self:
                raise ResourceAdmissionError("foreign resource lease")
            if request.category not in ALL_RESOURCE_CATEGORIES:
                raise ResourceAdmissionError("unknown resource category")
            if type(request.owner) is not str or not request.owner:
                raise ResourceAdmissionError("resource owner is required")
        source_tokens = tuple(request.lease.token for request in normalized)
        if len(source_tokens) != len(set(source_tokens)):
            raise ResourceAdmissionError("resource transfer repeats a lease")
        transfer_token = secrets.token_hex(16)
        with self._lock:
            sources = tuple(request.lease for request in normalized)
            for source in sources:
                current = self._leases.get(source.token)
                if current is None:
                    raise ResourceAdmissionError("resource lease is not active")
                if current != source:
                    raise ResourceAdmissionError("resource lease identity changed")
                if source.token in self._prepared_lease_tokens:
                    raise ResourceAdmissionError("resource lease has a prepared transfer")
            targets = tuple(
                replace(
                    request.lease,
                    category=request.category,
                    owner=request.owner,
                )
                for request in normalized
            )
            prepared = PreparedResourceTransfer(
                ledger=self, token=transfer_token,
                sources=sources, targets=targets,
            )
            self._prepared_transfers[transfer_token] = prepared
            self._prepared_lease_tokens.update(
                (source.token, transfer_token) for source in sources
            )
            return prepared

    def commit_transfer(
        self, prepared: PreparedResourceTransfer,
    ) -> tuple[ResourceLease, ...]:
        """Install one previously prepared transfer as one ledger transition."""

        if not isinstance(prepared, PreparedResourceTransfer) or prepared.ledger is not self:
            raise ResourceAdmissionError("foreign prepared resource transfer")
        with self._lock:
            self._validate_prepared_transfer_locked(prepared)
            return self._commit_prevalidated_transfer_locked(prepared)

    def validate_prepared_transfer(
        self, prepared: PreparedResourceTransfer,
    ) -> None:
        """Validate a held transfer without changing visible inventory."""

        if not isinstance(prepared, PreparedResourceTransfer) or prepared.ledger is not self:
            raise ResourceAdmissionError("foreign prepared resource transfer")
        with self._lock:
            self._validate_prepared_transfer_locked(prepared)

    def _validate_prepared_transfer_locked(
        self, prepared: PreparedResourceTransfer,
    ) -> None:
        current = self._prepared_transfers.get(prepared.token)
        if current is not prepared:
            raise ResourceAdmissionError("prepared resource transfer is not active")
        for source in prepared.sources:
            if self._leases.get(source.token) != source:
                raise ResourceAdmissionError("prepared resource source changed")
            if self._prepared_lease_tokens.get(source.token) != prepared.token:
                raise ResourceAdmissionError("prepared resource ownership changed")

    def _commit_prevalidated_transfer_locked(
        self, prepared: PreparedResourceTransfer,
    ) -> tuple[ResourceLease, ...]:
        """Consume prebuilt values while the caller holds ``self._lock``."""

        installed: list[ResourceLease] = []
        holds_removed: list[ResourceLease] = []
        transfer_deleted = False
        try:
            for target in prepared.targets:
                self._leases[target.token] = target
                installed.append(target)
            for source in prepared.sources:
                del self._prepared_lease_tokens[source.token]
                holds_removed.append(source)
            del self._prepared_transfers[prepared.token]
            transfer_deleted = True
            return prepared.targets
        except BaseException:
            source_by_token = {source.token: source for source in prepared.sources}
            for target in reversed(installed):
                source = source_by_token.get(target.token)
                if source is not None:
                    self._leases[source.token] = source
                else:
                    self._leases.pop(target.token, None)
            for source in holds_removed:
                self._prepared_lease_tokens[source.token] = prepared.token
            if transfer_deleted:
                self._prepared_transfers[prepared.token] = prepared
            raise

    def _rollback_prevalidated_transfer_locked(
        self, prepared: PreparedResourceTransfer,
    ) -> None:
        """Restore sources and the prepared hold after a failed publication."""

        current = self._prepared_transfers.get(prepared.token)
        if current is prepared:
            return
        if current is not None:
            raise ResourceAdmissionError("prepared resource transfer is not active")
        restored: list[ResourceLease] = []
        holds: list[ResourceLease] = []
        transfer_restored = False
        try:
            for source in prepared.sources:
                self._leases[source.token] = source
                restored.append(source)
                self._prepared_lease_tokens[source.token] = prepared.token
                holds.append(source)
            self._prepared_transfers[prepared.token] = prepared
            transfer_restored = True
        except BaseException:
            if transfer_restored:
                self._prepared_transfers.pop(prepared.token, None)
            for source in holds:
                self._prepared_lease_tokens.pop(source.token, None)
            target_by_token = {target.token: target for target in prepared.targets}
            for source in restored:
                target = target_by_token.get(source.token)
                if target is not None:
                    self._leases[target.token] = target
            raise

    @contextmanager
    def _publication_transfer_guard(self, prepared: PreparedResourceTransfer):
        """Hold an already prepared transfer invisible through snapshot CAS."""

        if not isinstance(prepared, PreparedResourceTransfer) or prepared.ledger is not self:
            raise ResourceAdmissionError("foreign prepared resource transfer")
        with self._lock:
            self._validate_prepared_transfer_locked(prepared)
            yield

    def abort_transfer(self, prepared: PreparedResourceTransfer) -> None:
        """Cancel a prepared transfer without changing any resource lease."""

        if not isinstance(prepared, PreparedResourceTransfer) or prepared.ledger is not self:
            raise ResourceAdmissionError("foreign prepared resource transfer")
        with self._lock:
            current = self._prepared_transfers.get(prepared.token)
            if current is not prepared:
                raise ResourceAdmissionError("prepared resource transfer is not active")
            for source in prepared.sources:
                if self._prepared_lease_tokens.get(source.token) != prepared.token:
                    raise ResourceAdmissionError("prepared resource ownership changed")
            for source in prepared.sources:
                del self._prepared_lease_tokens[source.token]
            del self._prepared_transfers[prepared.token]

    def abort_transfer_and_release(
        self, prepared: PreparedResourceTransfer,
    ) -> None:
        """Atomically discard every attempt-owned source reservation."""

        if not isinstance(prepared, PreparedResourceTransfer) or prepared.ledger is not self:
            raise ResourceAdmissionError("foreign prepared resource transfer")
        with self._lock:
            self._validate_prepared_transfer_locked(prepared)
            released = 0
            holds_removed: list[ResourceLease] = []
            leases_removed: list[ResourceLease] = []
            transfer_deleted = False
            try:
                for source in prepared.sources:
                    del self._prepared_lease_tokens[source.token]
                    holds_removed.append(source)
                    del self._leases[source.token]
                    leases_removed.append(source)
                    released += source.nbytes
                del self._prepared_transfers[prepared.token]
                transfer_deleted = True
                self._used_bytes -= released
            except BaseException:
                for source in leases_removed:
                    self._leases[source.token] = source
                for source in holds_removed:
                    self._prepared_lease_tokens[source.token] = prepared.token
                if transfer_deleted:
                    self._prepared_transfers[prepared.token] = prepared
                raise

    def validate_active(self, lease: ResourceLease) -> None:
        """Fail closed unless ``lease`` is this ledger's current capability."""

        if not isinstance(lease, ResourceLease) or lease.ledger is not self:
            raise ResourceAdmissionError("foreign resource lease")
        with self._lock:
            current = self._leases.get(lease.token)
            if current is None:
                raise ResourceAdmissionError("resource lease is not active")
            if current != lease:
                raise ResourceAdmissionError("resource lease identity changed")

    def release(self, lease: ResourceLease) -> bool:
        if not isinstance(lease, ResourceLease) or lease.ledger is not self:
            raise ResourceAdmissionError("foreign resource lease")
        with self._lock:
            current = self._leases.get(lease.token)
            if current is None:
                return False
            if current != lease:
                raise ResourceAdmissionError("resource lease identity changed")
            if lease.token in self._prepared_lease_tokens:
                raise ResourceAdmissionError("resource lease has a prepared transfer")
            del self._leases[lease.token]
            self._used_bytes -= current.nbytes
            return True

    def release_many(self, leases: Sequence[ResourceLease]) -> None:
        normalized = tuple(leases)
        if any(not isinstance(lease, ResourceLease) or lease.ledger is not self for lease in normalized):
            raise ResourceAdmissionError("foreign resource lease")
        tokens = [lease.token for lease in normalized]
        if len(tokens) != len(set(tokens)):
            raise ResourceAdmissionError("resource bundle repeats a lease")
        with self._lock:
            for lease in normalized:
                current = self._leases.get(lease.token)
                if current is None:
                    raise ResourceAdmissionError("resource bundle lease is not active")
                if current != lease:
                    raise ResourceAdmissionError("resource lease identity changed")
                if lease.token in self._prepared_lease_tokens:
                    raise ResourceAdmissionError("resource lease has a prepared transfer")
            removed: list[ResourceLease] = []
            try:
                for lease in normalized:
                    del self._leases[lease.token]
                    removed.append(lease)
                self._used_bytes -= sum(lease.nbytes for lease in removed)
            except BaseException:
                for lease in removed:
                    self._leases[lease.token] = lease
                raise

    def inventory(self) -> dict[str, Any]:
        with self._lock:
            categories = {category: 0 for category in sorted(RESOURCE_CATEGORIES)}
            # Avoid changing V2's exact zero-valued inventory, while retaining
            # a complete V4 live-byte census once the V4 path is used.
            categories.update({
                lease.category: 0 for lease in self._leases.values()
                if lease.category in V4_RESOURCE_CATEGORIES
            })
            owners: dict[str, int] = {}
            for lease in self._leases.values():
                categories[lease.category] += lease.nbytes
                owners[lease.owner] = owners.get(lease.owner, 0) + lease.nbytes
            used = sum(categories.values())
            if used != self._used_bytes:
                raise ResourceAdmissionError("resource used-bytes census diverged")
            return {
                "capacity_bytes": self.capacity_bytes,
                "used_bytes": used,
                "free_bytes": self.capacity_bytes - used,
                "categories": categories,
                "owners": owners,
                "leases": len(self._leases),
            }


__all__ = [
    "DeviceResourceLedger", "PreparedResourceTransfer",
    "ResourceAdmissionError", "ResourceBundle", "ResourceLease",
    "ResourceRequest", "ResourceTransferRequest", "RESOURCE_CATEGORIES",
]
