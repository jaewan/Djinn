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
    changes through explicit writes or successful transition/state-program
    publication, not through later mutation of the caller's original tensor.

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
import weakref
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
        "_version",
        "_closed",
        "_lease_registration",
        "_stop_renewing",
        "_activation_handle",
        "__weakref__",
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
        version: int = 0,
    ) -> None:
        self._state_id = state_id
        self._session_id = session_id
        self._epoch = epoch
        self._name = name
        self._shape = shape
        self._dtype = dtype
        self._version = int(version)
        self._closed = False
        self._lease_registration = None
        self._stop_renewing = None
        self._activation_handle = False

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

    @property
    def version(self) -> int:
        """Last committed version observed by this handle."""
        return self._version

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
        tensor, version = run_coroutine_blocking(
            coordinator.read_remote_state_versioned(
                state_id=self._state_id,
                session_id=self._session_id,
                epoch=self._epoch,
            )
        )
        self._shape = tensor.shape
        self._dtype = tensor.dtype
        self._version = version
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
        version = run_coroutine_blocking(
            coordinator.write_remote_state(
                state_id=self._state_id,
                session_id=self._session_id,
                tensor=tensor,
                epoch=self._epoch,
            )
        )
        self._shape = tensor.shape
        self._dtype = tensor.dtype
        self._version = version

    def close(self) -> None:
        """Destroy the remote state. Idempotent; distinct from parking."""
        if self._closed:
            return
        from ..backend.runtime.blocking_async_bridge import run_coroutine_blocking

        from ..errors import StaleEpochError, StateNotFoundError, StateVersionConflictError
        coordinator = (self._lease_registration.coordinator if self._lease_registration is not None
                       else _require_coordinator())
        try:
            run_coroutine_blocking(coordinator.release_remote_state(
                state_id=self._state_id, session_id=self._session_id,
                epoch=self._epoch, **({'expected_version': self._version} if self._activation_handle else {})))
        except (StaleEpochError, StateNotFoundError, StateVersionConflictError):
            self._retire_handle()
            raise
        # An uncertain delivery or a busy session can be retried using this
        # exact handle. Keep its lease registered until a terminal outcome.
        self._retire_handle()

    def _retire_handle(self):
        if self._closed:
            return
        self._closed = True
        if self._stop_renewing is not None:
            self._stop_renewing()
            self._stop_renewing = self._lease_registration = None

    def _register_lease(self, renewer, coordinator):
        registration = renewer.register(self._session_id, coordinator, epoch=self._epoch)
        self._lease_registration = registration
        # Dropping the last handle stops client renewal. The normal worker TTL
        # then cleans the session; garbage collection never performs a wire RPC.
        try:
            self._stop_renewing = weakref.finalize(
                self, renewer.unregister, self._session_id, registration)
        except BaseException:
            renewer.unregister(self._session_id, registration)
            self._lease_registration = None
            raise

    def __enter__(self) -> "PersistentTensor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"PersistentTensor(state_id={self._state_id!r}, name={self._name!r}, "
            f"shape={tuple(self._shape)}, dtype={self._dtype}, "
            f"session={self._session_id!r}, epoch={self._epoch!r}, "
            f"version={self._version}, "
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
    version: int = 0,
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
        version=version,
    )
    handle._activation_handle = True
    try:
        handle._register_lease(lease_renewer, coordinator)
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
                    expected_version=version,
                )
            )
        except Exception:
            logger.exception(
                "Failed to compensate adopted state %s after lease registration failure",
                state_id,
            )
        raise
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


def commit_state_transition(
    updates: dict[PersistentTensor, torch.Tensor],
    *,
    transition_id: Optional[str] = None,
) -> dict[str, Any]:
    """Atomically replace one or more versioned tensors in the same session.

    The handles' currently observed versions are the CAS preconditions. A
    competing commit raises ``StateVersionConflictError`` and changes nothing.
    Supplying a stable ``transition_id`` makes a byte-identical retry replay the
    first receipt; reusing it for different bytes fails closed.
    """
    if not isinstance(updates, dict) or not updates:
        raise ValueError("a state transition requires a non-empty handle dictionary")
    handles = list(updates)
    if any(not isinstance(handle, PersistentTensor) for handle in handles):
        raise TypeError("state transition keys must be PersistentTensor handles")
    for handle in handles:
        handle._check_open("commit")
    session_ids = {handle.session_id for handle in handles}
    epochs = {handle.epoch for handle in handles}
    if len(session_ids) != 1 or len(epochs) != 1:
        raise ValueError("all state transition handles must share one session and epoch")

    concrete = {}
    for handle, tensor in updates.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"replacement for {handle.state_id} must be a tensor, got {type(tensor)!r}"
            )
        concrete[handle] = _to_concrete_cpu(tensor)

    coordinator = _require_coordinator()
    receipt = _run_coroutine_blocking()(
        coordinator.compare_and_swap_remote_states(
            session_id=handles[0].session_id,
            updates={
                handle.state_id: (handle.version, concrete[handle])
                for handle in handles
            },
            transition_id=transition_id,
            epoch=handles[0].epoch,
        )
    )
    versions = receipt.get("versions", {})
    for handle in handles:
        value = concrete[handle]
        handle._version = int(versions[handle.state_id])
        handle._shape = value.shape
        handle._dtype = value.dtype
    return receipt


def execute_state_program(
    *,
    state_inputs: dict[int, PersistentTensor],
    input_tensors: dict[int, torch.Tensor],
    operations: list[dict[str, Any]],
    state_outputs: dict[PersistentTensor, int],
    result_outputs: Optional[dict[str, int]] = None,
    transition_id: Optional[str] = None,
    chain_step: Optional[int] = None,
    prior_chain_digest: Optional[str] = None,
    chain_input_names: Optional[dict[int, str]] = None,
    chain_state_names: Optional[dict[PersistentTensor, str]] = None,
) -> dict[str, Any]:
    """Compute from resident state and atomically publish declarative DAG outputs.

    The program contains only bounded ``aten::`` operation records. No callable,
    Python source, pickle, or module name crosses the wire. ``state_inputs`` maps
    graph tensor IDs to handles; ``state_outputs`` maps the same handles to graph
    result IDs. Ordinary input tensors are serialized once, while state remains
    worker-local.

    Workers enforce ``state_program_pure_v1``, a finite read-only native ATen
    subset covering the supplied GRU/Kalman/CG programs and selected arithmetic
    and views. Arbitrary ATen names, in-place/out/RNG operations, kwargs and
    generic fallbacks are not accepted. This is not automatic functionalization
    of arbitrary PyTorch. A cancelled caller may leave completed publication;
    cancellation waits for issued work rather than promising immediate abort.
    """
    if not state_inputs or not state_outputs:
        raise ValueError("a state program requires state inputs and outputs")
    if not isinstance(operations, list) or not operations:
        raise ValueError("a state program requires a non-empty operation list")
    handles = list(state_inputs.values())
    if any(not isinstance(handle, PersistentTensor) for handle in handles):
        raise TypeError("state-program inputs must be PersistentTensor handles")
    if not set(state_outputs).issubset(handles):
        raise ValueError("state-program output handles must be bound as state inputs")
    if len(handles) != len(set(handles)):
        raise ValueError("each state handle must have one graph input binding")
    for handle in handles:
        handle._check_open("execute state program")
    session_ids = {handle.session_id for handle in handles}
    epochs = {handle.epoch for handle in handles}
    if len(session_ids) != 1 or len(epochs) != 1 or None in epochs:
        raise ValueError("all state-program handles must share one explicit session epoch")
    if any(not torch.is_tensor(tensor) for tensor in input_tensors.values()):
        raise TypeError("every ordinary state-program input must be a tensor")
    if set(state_inputs) & set(input_tensors):
        raise ValueError("state and ordinary graph tensor IDs must not overlap")
    if chain_state_names is not None:
        if set(chain_state_names) != set(state_outputs):
            raise ValueError("chain_state_names must name every state-program output")
        if any(
            not isinstance(name, str) or not name
            for name in chain_state_names.values()
        ):
            raise ValueError("chain state names must be non-empty strings")
        if len(set(chain_state_names.values())) != len(chain_state_names):
            raise ValueError("chain state names must be unique")
    transition_id = transition_id or str(uuid.uuid4())
    coordinator = _require_coordinator()
    receipt = _run_coroutine_blocking()(
        coordinator.execute_remote_state_program(
            session_id=handles[0].session_id,
            epoch=handles[0].epoch,
            transition_id=transition_id,
            expected_versions={handle.state_id: handle.version for handle in handles},
            state_inputs={
                int(tensor_id): handle.state_id
                for tensor_id, handle in state_inputs.items()
            },
            input_tensors={
                int(tensor_id): _to_concrete_cpu(tensor)
                for tensor_id, tensor in input_tensors.items()
            },
            operations=operations,
            state_outputs={
                handle.state_id: int(tensor_id)
                for handle, tensor_id in state_outputs.items()
            },
            result_outputs=result_outputs,
            chain_step=chain_step,
            prior_chain_digest=prior_chain_digest,
            chain_input_names=chain_input_names,
            chain_state_names={
                handle.state_id: name
                for handle, name in (chain_state_names or {}).items()
            },
        )
    )
    versions = receipt.get("versions", {})
    for handle in state_outputs:
        handle._version = int(versions[handle.state_id])
    return receipt


def execute_state_program_batch(
    *,
    state_inputs: dict[int, PersistentTensor],
    input_steps: list[dict[int, torch.Tensor]],
    operations: list[dict[str, Any]],
    state_outputs: dict[PersistentTensor, int],
    transition_ids: list[str],
    result_outputs: Optional[dict[str, int]] = None,
    chain_start_step: Optional[int] = None,
    prior_chain_digest: Optional[str] = None,
    chain_input_names: Optional[dict[int, str]] = None,
    chain_state_names: Optional[dict[PersistentTensor, str]] = None,
) -> dict[str, Any]:
    """Execute an ordered resident continuation with one remote admission.

    Publications remain per-step and atomic. If acknowledgement is lost after
    a prefix commits, resubmitting the identical batch replays those invocation
    IDs and continues from the first uncommitted step. The same finite pure
    operator policy as :func:`execute_state_program` applies. Cancellation does
    not roll back an already committed prefix.
    """
    if not input_steps or len(input_steps) != len(transition_ids):
        raise ValueError("input_steps and transition_ids must be non-empty and aligned")
    if result_outputs:
        raise ValueError("state-program batches cannot return per-step result tensors")
    if not state_inputs or not state_outputs or not operations:
        raise ValueError("a state-program batch requires state, outputs, and operations")
    handles = list(state_inputs.values())
    if any(not isinstance(handle, PersistentTensor) for handle in handles):
        raise TypeError("state-program inputs must be PersistentTensor handles")
    if len(handles) != len(set(handles)):
        raise ValueError("each state handle must have one graph input binding")
    if not set(state_outputs).issubset(handles):
        raise ValueError("state-program output handles must be bound as state inputs")
    if len(set(transition_ids)) != len(transition_ids) or any(
        not isinstance(value, str) or not value for value in transition_ids
    ):
        raise ValueError("batch transition IDs must be unique non-empty strings")
    for handle in handles:
        handle._check_open("execute state program batch")
    session_ids = {handle.session_id for handle in handles}
    epochs = {handle.epoch for handle in handles}
    if len(session_ids) != 1 or len(epochs) != 1 or None in epochs:
        raise ValueError("all state-program handles must share one explicit session epoch")
    if any(
        not torch.is_tensor(tensor)
        for step in input_steps
        for tensor in step.values()
    ):
        raise TypeError("every ordinary state-program input must be a tensor")
    if any(set(state_inputs) & set(step) for step in input_steps):
        raise ValueError("state and ordinary graph tensor IDs must not overlap")
    if chain_start_step is None and any(
        value is not None
        for value in (prior_chain_digest, chain_input_names, chain_state_names)
    ):
        raise ValueError("chain_start_step is required when chain metadata is supplied")
    if chain_start_step is not None:
        if chain_start_step < 0 or prior_chain_digest is None:
            raise ValueError("batch chain requires a non-negative start and prior digest")
        if chain_state_names is None or set(chain_state_names) != set(state_outputs):
            raise ValueError("chain_state_names must name every state-program output")

    predicted_versions = {handle.state_id: handle.version for handle in handles}
    steps = []
    for index, (input_tensors, transition_id) in enumerate(
        zip(input_steps, transition_ids)
    ):
        steps.append(
            {
                "transition_id": transition_id,
                "expected_versions": dict(predicted_versions),
                "input_tensors": {
                    int(tensor_id): _to_concrete_cpu(tensor)
                    for tensor_id, tensor in input_tensors.items()
                },
                "chain_step": (
                    chain_start_step + index if chain_start_step is not None else None
                ),
            }
        )
        for handle in state_outputs:
            predicted_versions[handle.state_id] += 1

    coordinator = _require_coordinator()
    receipt = _run_coroutine_blocking()(
        coordinator.execute_remote_state_program_batch(
            session_id=handles[0].session_id,
            epoch=handles[0].epoch,
            state_inputs={
                int(tensor_id): handle.state_id
                for tensor_id, handle in state_inputs.items()
            },
            operations=operations,
            state_outputs={
                handle.state_id: int(tensor_id)
                for handle, tensor_id in state_outputs.items()
            },
            steps=steps,
            result_outputs=result_outputs,
            prior_chain_digest=prior_chain_digest,
            chain_input_names=chain_input_names,
            chain_state_names={
                handle.state_id: name
                for handle, name in (chain_state_names or {}).items()
            },
        )
    )
    versions = receipt.get("versions", {})
    for handle in state_outputs:
        handle._version = int(versions[handle.state_id])
    return receipt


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

    version = run_coroutine_blocking(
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
        version=version,
    )
    try:
        handle._register_lease(lease_renewer, coordinator)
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
    logger.debug(
        "Persisted %s state %s for session %s", tuple(payload.shape), state_id, session_id
    )
    return handle
