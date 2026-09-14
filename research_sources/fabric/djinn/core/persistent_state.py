"""The narrow persistent-state ownership contract.

Djinn does not infer the lifetime of arbitrary Python or PyTorch state.  An
application designates the state it wants kept on the worker across idle
intervals, and gets back a handle whose ownership rules are explicit.  Anything
outside that designation is ordinary short-lived data.

The contract:

ownership
    A handle belongs to the session that created it.  Every wire operation
    carries that session id, and the client refuses to use a handle from a
    different session, so one tenant cannot read or overwrite another's state
    even if it learns the state id.

mutability
    The tensor passed to :func:`persist` is serialized at submission, so later
    local mutation of that tensor does not change remote state.  Remote state
    changes only through :meth:`PersistentTensor.write`.

lifetime
    From :func:`persist` until :meth:`PersistentTensor.close`.  ``close``
    destroys remote state and is idempotent; using a closed handle raises
    :class:`~djinn.errors.StateHandleClosedError`.  A client-side renewer keeps
    the owning worker lease alive while any handle remains open; abrupt process
    death stops renewal and bounded worker cleanup destroys the session state.
    Exiting ``djinn.session`` alone does not discover or close its handles.

park versus destroy
    Parking to host memory and restoring to the device are runtime decisions and
    have no application-visible API.  ``djinn.signal_phase`` stays a cooperative
    hint.  A read is idempotent and must observe the last written value whether
    or not the state was parked in between; genuine loss raises
    :class:`~djinn.errors.StateNotFoundError` rather than returning zeros.

device affinity
    Chosen by the worker.  A handle never names a device, so parking cannot
    change its meaning.

Known KV state follows a separate specialized implementation today.  It has the
same conceptual ownership/placement split because the runtime can designate KV
state structurally, but its task scheduling, backing pool, and lifetime are not
yet unified with this explicit-state store.

Scope: this module is the client half.  Worker-side residency is deliberately
opaque to the handle and is implemented by the production state store.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Optional

import torch

from ..errors import (
    RemoteConnectionRequiredError,
    StateHandleClosedError,
)

logger = logging.getLogger(__name__)

# Session identity for handles created outside an explicit djinn.session(...).
_IMPLICIT_SESSION_PREFIX = "djinn-implicit-session"
_implicit_session_id: Optional[str] = None


def current_session_id() -> str:
    """The single authority for which session the caller belongs to.

    Anything that names a session on the wire must resolve it through here.
    ``djinn.persist`` and ``djinn.signal_phase`` previously disagreed: state was
    created under the implicit process session while phase signals required an
    explicit ``djinn.session`` context and silently did nothing without one, so
    designated state could never be parked by the documented API pairing.
    """
    return _current_session_id()


def current_session_epoch() -> Optional[int]:
    """Return the active opt-in session epoch, if the caller supplied one."""
    try:
        from .semantic_hints import get_current_hints

        hints = get_current_hints()
        return getattr(hints, "epoch", None) if hints else None
    except Exception:  # pragma: no cover - hints are optional context
        return None


def _current_session_id() -> str:
    """Return the owning session id for a new handle.

    Uses the active ``djinn.session`` context when there is one so that handle
    ownership matches the session the application already reasons about.
    """
    global _implicit_session_id

    try:
        from .semantic_hints import get_current_hints

        hints = get_current_hints()
        session_id = getattr(hints, "session_id", None) if hints else None
        if session_id:
            return str(session_id)
    except Exception:  # pragma: no cover - hints are optional context
        logger.debug("No semantic-hint session context available", exc_info=True)

    if _implicit_session_id is None:
        _implicit_session_id = f"{_IMPLICIT_SESSION_PREFIX}-{uuid.uuid4().hex[:12]}"
    return _implicit_session_id


def _require_coordinator() -> Any:
    """Return the connected coordinator, or fail closed.

    Persisting into local memory would silently produce a plain tensor that
    survives nothing, so a missing remote connection is an error rather than a
    degraded mode.
    """
    from ..backend.runtime.initialization import ensure_initialized, get_runtime_state

    ensure_initialized()
    state = get_runtime_state()
    if state.coordinator is None or not state.server_address:
        raise RemoteConnectionRequiredError(
            "djinn.persist requires a connected worker; call "
            "djinn.init(server_address=...) first. Persistent state is remote "
            "state, so there is no local fallback."
        )
    return state.coordinator


class PersistentTensor:
    """A handle to one tensor the worker keeps on the application's behalf.

    Construct via :func:`djinn.persist`; the constructor is internal because a
    handle is only meaningful once the worker has acknowledged the state.
    """

    __slots__ = (
        "_state_id",
        "_session_id",
        "_epoch",
        "_name",
        "_shape",
        "_dtype",
        "_closed",
        "_lease_renewer",
    )

    def __init__(
        self,
        *,
        state_id: str,
        session_id: str,
        name: Optional[str],
        shape: torch.Size,
        dtype: torch.dtype,
        epoch: Optional[int] = None,
    ) -> None:
        self._state_id = state_id
        self._session_id = session_id
        self._epoch = epoch
        self._name = name
        self._shape = shape
        self._dtype = dtype
        self._closed = False
        self._lease_renewer = None

    @property
    def state_id(self) -> str:
        """Worker-visible identifier for this state."""
        return self._state_id

    @property
    def session_id(self) -> str:
        """Session that owns this handle."""
        return self._session_id

    @property
    def epoch(self) -> Optional[int]:
        """Session incarnation epoch carried by this handle, if opted in."""
        return self._epoch

    @property
    def name(self) -> Optional[str]:
        """Optional application-supplied label, for diagnostics only."""
        return self._name

    @property
    def shape(self) -> torch.Size:
        return self._shape

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def is_closed(self) -> bool:
        return self._closed

    def as_lazy(self):
        """Use this state as an input to a remote computation, in place.

        ``read()`` brings the value back to the client, so building a new remote
        computation from it costs a worker->client->worker round trip and gives
        away the bytes. This instead captures a reference the worker resolves
        from its own store, so the value never leaves the worker and a parked
        handle is restored there rather than here.

        Returns a ``LazyTensor`` usable in ordinary tensor expressions::

            steering = djinn.persist(vector)
            adjusted = (steering.as_lazy() * scale).materialize()

        The reference carries this handle's session, so the worker refuses it
        for anyone else exactly as ``read()`` would.
        """
        self._check_open("use")
        from ..frontend.core.lazy_tensor import LazyTensor
        from ..wire.transport.protocol import STATE_REF_OPERATION

        return LazyTensor(
            operation=STATE_REF_OPERATION,
            inputs=[],
            kwargs={
                "state_id": self._state_id,
                "session_id": self._session_id,
                "epoch": self._epoch,
            },
            shape=self._shape,
            dtype=self._dtype,
            device="remote_accelerator:0",
        )

    def read(self) -> torch.Tensor:
        """Return the current value as a concrete CPU tensor.

        Idempotent, and unaffected by whether the runtime parked the state in
        between.  Raises :class:`~djinn.errors.StateNotFoundError` if the worker
        no longer holds it.
        """
        self._check_open("read")
        from ..backend.runtime.blocking_async_bridge import run_coroutine_blocking

        coordinator = _require_coordinator()
        tensor = run_coroutine_blocking(
            coordinator.read_remote_state(
                state_id=self._state_id,
                session_id=self._session_id,
                epoch=self._epoch,
            )
        )
        self._shape = tensor.shape
        self._dtype = tensor.dtype
        return tensor

    def write(self, tensor: torch.Tensor) -> None:
        """Replace the remote value.

        The tensor is serialized here, so subsequent local mutation of it does
        not affect remote state.
        """
        self._check_open("write")
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"persistent state requires a tensor, got {type(tensor)!r}")
        tensor = _to_concrete_cpu(tensor)

        from ..backend.runtime.blocking_async_bridge import run_coroutine_blocking

        coordinator = _require_coordinator()
        run_coroutine_blocking(
            coordinator.write_remote_state(
                state_id=self._state_id,
                session_id=self._session_id,
                tensor=tensor,
                epoch=self._epoch,
            )
        )
        self._shape = tensor.shape
        self._dtype = tensor.dtype

    def close(self) -> None:
        """Destroy the remote state. Idempotent; distinct from parking."""
        if self._closed:
            return
        from ..backend.runtime.blocking_async_bridge import run_coroutine_blocking

        coordinator = _require_coordinator()
        try:
            run_coroutine_blocking(
                coordinator.release_remote_state(
                    state_id=self._state_id,
                    session_id=self._session_id,
                    epoch=self._epoch,
                )
            )
        finally:
            # Mark closed even if release failed: the handle must not be reused,
            # and the worker's own cleanup owns any orphaned bytes.
            self._closed = True
            if self._lease_renewer is not None:
                self._lease_renewer.unregister(self._session_id)
                self._lease_renewer = None

    def __enter__(self) -> "PersistentTensor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"PersistentTensor(state_id={self._state_id!r}, name={self._name!r}, "
            f"shape={tuple(self._shape)}, dtype={self._dtype}, "
            f"session={self._session_id!r}, epoch={self._epoch!r}, "
            f"closed={self._closed})"
        )

    def _check_open(self, operation: str) -> None:
        if self._closed:
            raise StateHandleClosedError(
                f"cannot {operation} persistent state {self._state_id}: the handle "
                "was closed, which destroyed the remote state"
            )
        owning_session = _current_session_id()
        if owning_session != self._session_id:
            raise StateHandleClosedError(
                f"cannot {operation} persistent state {self._state_id}: it is owned "
                f"by session {self._session_id!r}, not {owning_session!r}"
            )


def _to_concrete_cpu(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize and detach so the payload is plain, owned CPU data."""
    if type(tensor).__name__ == "LazyTensor":
        tensor = tensor.materialize()
    return tensor.detach().to("cpu").contiguous()


def adopt_remote_state(
    *,
    state_id: str,
    session_id: str,
    name: Optional[str],
    shape: torch.Size,
    dtype: torch.dtype,
    epoch: Optional[int] = None,
) -> PersistentTensor:
    """Build a handle for state the worker created on the client's behalf.

    ``persist`` sends a value the client already has.  Activation capture is the
    other direction: the worker produces the value during a forward pass and the
    client only learns its identity and shape afterwards.  The resulting handle
    obeys the same ownership, lifetime and lease rules -- in particular the lease
    renewer must be registered here too, or an abruptly killed client would leave
    the activation with no owner able to renew it.

    Internal: applications reach this through
    :func:`djinn.capture_activation`, which owns the directive that created the
    state.
    """
    if epoch is None:
        epoch = current_session_epoch()
    coordinator = _require_coordinator()
    from .session_lease import get_session_lease_renewer

    lease_renewer = get_session_lease_renewer()
    handle = PersistentTensor(
        state_id=state_id,
        session_id=session_id,
        name=name,
        shape=shape,
        dtype=dtype,
        epoch=epoch,
    )
    try:
        lease_renewer.register(session_id, coordinator, epoch=epoch)
    except BaseException:
        # The worker already holds the state, so compensate exactly as persist
        # does rather than leaving state whose lease can never be renewed.
        try:
            run_coroutine_blocking = _run_coroutine_blocking()
            run_coroutine_blocking(
                coordinator.release_remote_state(
                    state_id=state_id,
                    session_id=session_id,
                    epoch=epoch,
                )
            )
        except Exception:
            logger.exception(
                "Failed to compensate adopted state %s after lease registration failure",
                state_id,
            )
        raise
    handle._lease_renewer = lease_renewer
    logger.debug(
        "Adopted worker-created state %s for session %s (%s, %s)",
        state_id,
        session_id,
        tuple(shape),
        dtype,
    )
    return handle


def _run_coroutine_blocking():
    from ..backend.runtime.blocking_async_bridge import run_coroutine_blocking

    return run_coroutine_blocking


def persist(tensor: torch.Tensor, name: Optional[str] = None) -> PersistentTensor:
    """Designate ``tensor`` as private session state kept on the worker.

    This is the explicit contract the paper claims: the application says what
    must survive, rather than the runtime guessing lifetimes for arbitrary
    Python state.

    Args:
        tensor: Value to place on the worker. Serialized at submission.
        name: Optional label for diagnostics; not an identity.

    Returns:
        A :class:`PersistentTensor` owned by the current session.

    Raises:
        RemoteConnectionRequiredError: if no worker is connected.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"djinn.persist requires a tensor, got {type(tensor)!r}")

    from ..backend.runtime.blocking_async_bridge import run_coroutine_blocking

    coordinator = _require_coordinator()
    from .session_lease import get_session_lease_renewer

    # Validate renewal configuration before creating remote state. Otherwise a
    # malformed local lease configuration would create an unreachable orphan.
    lease_renewer = get_session_lease_renewer()
    payload = _to_concrete_cpu(tensor)
    session_id = _current_session_id()
    epoch = current_session_epoch()
    state_id = f"state-{uuid.uuid4().hex}"

    run_coroutine_blocking(
        coordinator.persist_remote_state(
            state_id=state_id,
            session_id=session_id,
            name=name,
            tensor=payload,
            epoch=epoch,
        )
    )

    handle = PersistentTensor(
        state_id=state_id,
        session_id=session_id,
        name=name,
        shape=payload.shape,
        dtype=payload.dtype,
        epoch=epoch,
    )
    try:
        lease_renewer.register(session_id, coordinator, epoch=epoch)
    except BaseException:
        # Registration is local and happens after the worker acknowledgement.
        # Compensate if it fails so the worker is never left with an owner that
        # cannot renew its lease.
        try:
            run_coroutine_blocking(
                coordinator.release_remote_state(
                    state_id=state_id,
                    session_id=session_id,
                    epoch=epoch,
                )
            )
        except Exception:
            logger.exception(
                "Failed to compensate remote state %s after lease registration failure",
                state_id,
            )
        raise
    handle._lease_renewer = lease_renewer
    logger.debug(
        "Persisted %s state %s for session %s", tuple(payload.shape), state_id, session_id
    )
    return handle
