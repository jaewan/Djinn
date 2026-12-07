"""Trusted native broker action for the pinned SAM 2 worker and cache schema."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CacheGrant:
    worker_incarnation: str
    session_id: str
    epoch: int
    revision: int


def release_cached_features(worker, grant):
    """Apply an owner's grant only to its live, idle, named revision.

    The worker assigns a unique incarnation and retains closed-session tombstones.
    Every committed edit or track that can repopulate this cache advances revision.
    A caller can retry a busy result. No GPU bytes are promised by this receipt.
    """
    if grant.worker_incarnation != worker.incarnation:
        return "stale_worker"
    with worker.sessions_lock:
        session = worker.sessions.get(grant.session_id)
    if session is None:
        return "unknown_session"
    if not session.execution_lock.acquire(blocking=False):
        return "busy"
    try:
        with session.authority_lock:
            if grant.epoch != session.epoch:
                return "stale_owner"
            snapshot = session.snapshot
            if snapshot.closed:
                return "closed"
            if snapshot.revision != grant.revision:
                return "stale_revision"
            cache = snapshot.state["cached_features"]
            if not cache:
                return "empty"
            cache.clear()
            return "released"
    finally:
        session.execution_lock.release()
