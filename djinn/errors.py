"""Public Djinn error types.

These are the fail-closed conditions an application is expected to catch.  They
exist because the alternative -- degrading quietly to local CPU execution -- is
indistinguishable from success: a CPU-only client that computes the answer
itself still matches a fully resident local reference, so a broken remote path
would look like a working one.  Every remote request therefore either reaches
the worker or raises.

This module imports nothing from ``djinn`` so it stays safe to import anywhere.
"""

__all__ = [
    "DjinnError",
    "RemoteConnectionRequiredError",
    "RemoteExecutionError",
    "ResourceExhaustedError",
    "WorkerGenerationFailedError",
    "StateHandleClosedError",
    "StateNotFoundError",
    "StaleEpochError",
    "IncompatibleProtocolError",
    "WorkerRoutingError",
    "StateTransferError",
    "StateVersionConflictError",
    "StateTransitionCollisionError",
]


class DjinnError(RuntimeError):
    """Base class for Djinn runtime errors."""


class RemoteConnectionRequiredError(DjinnError):
    """Raised when an explicitly requested remote connection is unavailable.

    Retry ``djinn.init(server_address=...)`` once the worker is reachable, or
    call ``djinn.init(auto_connect=False)`` to opt into local execution.
    """


class RemoteExecutionError(DjinnError):
    """Raised when work that was routed to a remote worker could not complete.

    The runtime does not substitute a local result: the caller decides whether
    to retry, fail, or explicitly re-run locally.
    """


class ResourceExhaustedError(RemoteExecutionError):
    """A worker refused work before launch because a resource was exhausted."""

    code = "RESOURCE_EXHAUSTED"

    def __init__(
        self,
        message: str,
        *,
        reason: str | None = None,
        metrics: dict | None = None,
        worker_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.metrics = dict(metrics or {})
        self.worker_id = worker_id


class WorkerGenerationFailedError(RemoteExecutionError):
    """The supervised CUDA process failed and its local state was fenced."""

    code = "WORKER_GENERATION_FAILED"

    def __init__(
        self,
        message: str,
        *,
        reason: str | None = None,
        generation: int | None = None,
        process_epoch: str | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.generation = generation
        self.process_epoch = process_epoch
        self.session_survived = False


class StateHandleClosedError(DjinnError):
    """Raised when a released persistent-state handle is used again.

    Closing destroys remote state, so a later read cannot be served. This is
    deliberately not a silent empty result.
    """


class StateNotFoundError(DjinnError):
    """Raised when persistent state the caller owns is no longer on the worker.

    Parking must be transparent, so this signals genuine loss (eviction,
    worker restart, or a foreign handle) rather than a value of zero.
    """


class StaleEpochError(DjinnError):
    """Raised when a session-bound request is older than the worker's fence."""


class IncompatibleProtocolError(DjinnError):
    """Raised during handshake when client and worker share no wire version."""


class WorkerRoutingError(DjinnError):
    """Raised when a response comes from a worker other than the named target."""


class StateTransferError(DjinnError):
    """Raised when an explicit-state export, import, or move cannot commit."""


class StateVersionConflictError(DjinnError):
    """A conditional state update lost a race and changed nothing."""

    code = "STATE_VERSION_CONFLICT"

    def __init__(self, message: str, *, versions: dict | None = None) -> None:
        super().__init__(message)
        self.versions = dict(versions or {})


class StateTransitionCollisionError(DjinnError):
    """An invocation identifier was reused for a different transition."""

    code = "STATE_TRANSITION_COLLISION"
