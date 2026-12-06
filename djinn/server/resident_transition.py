"""Process-local continuation placement and atomic version/reply publication."""

from dataclasses import dataclass, replace
from threading import RLock

from djinn.server.persistent_state_store import StateTransitionCollision, StateVersionConflict


@dataclass(frozen=True)
class ResidentVersion:
    version: int
    tensors: dict | None
    metadata: dict | None
    cuda_bytes: int
    cpu_bytes: int = 0
    host_lease: object = None
    checkpoint: object = None
    checkpoint_lease: object = None

    def release_replaced(self, current=None):
        for name in ("host_lease", "checkpoint_lease"):
            lease = getattr(self, name)
            if lease is not None and (current is None or lease is not getattr(current, name)):
                lease.release()


@dataclass(frozen=True)
class _Reply:
    digest: str
    value: dict
    lease: object


@dataclass(frozen=True)
class _Session:
    backing: ResidentVersion
    receipts: dict


def _copy_reply(value):
    result = dict(value, outputs=dict(value["outputs"]))
    if "server_resource_receipt" in value:
        result["server_resource_receipt"] = dict(value["server_resource_receipt"])
    return result


class ResidentContinuations:
    """The owner supplies fenced private candidates and a session publication guard."""

    def __init__(self, manager):
        self._lock = RLock()
        self._sessions = {}
        manager.register_cleanup_callback(self.release)

    def seed(self, session, backing):
        with self._lock:
            if session in self._sessions:
                raise StateVersionConflict("resident continuation already exists")
            self._sessions[session] = _Session(backing, {})

    def current(self, session):
        with self._lock:
            return self._sessions[session].backing

    def parked(self):
        with self._lock:
            return any(row.backing.tensors is None for row in self._sessions.values())

    def history(self, session):
        """Copy retained results for a guarded, offline checkpoint."""
        with self._lock:
            return {attempt: _copy_reply(reply.value) for attempt, reply in self._sessions[session].receipts.items()}

    def replay(self, session, attempt, digest):
        with self._lock:
            saved = self._sessions[session].receipts.get(attempt)
            if saved is None:
                return None
            if saved.digest != digest:
                raise StateTransitionCollision("resident attempt was reused with different bytes")
            return dict(_copy_reply(saved.value), replayed=True)

    def publish(self, session, expected, candidate, attempt, digest, value, lease, retain_terminal):
        """Called inside the authority guard. A CAS also binds the immutable reply."""
        with self._lock:
            row = self._sessions[session]
            if row.backing is not expected or candidate.version != expected.version + 1:
                raise StateVersionConflict("resident continuation changed before publication")
            if attempt in row.receipts:
                raise StateTransitionCollision("resident attempt already published")
            saved = _Reply(digest, _copy_reply(value), lease)
            new = _Session(candidate, {**row.receipts, attempt: saved})
            retain_terminal(lambda: self._sessions.__setitem__(session, new))

    def relocate(self, session, expected, destination):
        """Change the backing of one exact committed version."""
        with self._lock:
            row = self._sessions[session]
            if row.backing is not expected or expected.version != destination.version:
                raise StateVersionConflict("resident continuation changed before relocation")
            self._sessions[session] = replace(row, backing=destination)

    def release(self, session):
        with self._lock:
            row = self._sessions.pop(session, None)
        if row is None:
            return
        for receipt in row.receipts.values():
            if receipt.lease is not None:
                receipt.lease.release()
        row.backing.release_replaced()
