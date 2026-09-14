"""Client-side activation capture and patching.

This is the application-facing half of M0 requirement 4: a tensor-level task no
completion endpoint can express.  The application names a module by dotted path,
captures that module's activation on one forward pass, and substitutes it on a
later pass::

    with djinn.capture_activation(model, "transformer.h.3") as clean:
        model(clean_ids)

    with djinn.patch_activation(model, "transformer.h.3", clean.handle, positions=[4]):
        patched = model(corrupt_ids)

``clean.handle`` is an ordinary :class:`~djinn.core.persistent_state.PersistentTensor`
whose value lives on the worker.  The activation is never sent to the client and
never sent back, so patching costs no tensor bytes on the wire -- the point of
designating state rather than round-tripping it.  ``handle.read()`` is still
available when the application genuinely wants to inspect the values.

Why context managers rather than arguments to ``model(...)``: activation patching
is scoped to a region of application code, the same shape as ``torch.no_grad()``,
and it must apply to whatever forward calls happen inside that region without
changing their signatures.

Where module paths are checked: a ghost carries metadata, not a module tree --
weights never reach the client -- so the *worker* is the authority on whether
``transformer.h.3`` exists, and it refuses an unknown path with an explicit error.
The client checks what it can prove from the ghost's config, namely that a layer
index is in range, because that is the common mistake and catching it at the call
site is much cheaper than one round trip. Against a real local module tree
(tests, or a non-ghost model) the path is resolved strictly.

Recorded application change (M0 requirement 4 asks for these to be exact): the
two context managers and reading ``capture.handle``.  The forward calls
themselves stay ordinary PyTorch, and no coordinator, RPC, or registration call
appears in application code.

Scope: one module per directive, hooked on the module's output; see
``djinn.server.activation_hooks`` for the worker-side limits, which are the ones
that bound what this can express.
"""

from __future__ import annotations

import logging
import threading
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence

from ...errors import DjinnError

logger = logging.getLogger(__name__)

# The metadata key the directives travel under, and the metrics key the worker
# reports completed captures under.
DIRECTIVES_HINT_KEY = "activation_directives"
CAPTURES_METRICS_KEY = "activation_captures"


class ActivationPatchError(DjinnError):
    """An activation directive that cannot be formed or completed."""


class _State(threading.local):
    """Directives are per-thread: two threads may patch different models."""

    def __init__(self) -> None:
        self.captures: List["ActivationCapture"] = []
        self.patches: List[Dict[str, Any]] = []


_state = _State()


# Config keys different architecture families use for their layer count.
_LAYER_COUNT_KEYS = ("n_layer", "num_hidden_layers", "num_layers", "n_layers")


def _target_module_tree(model: Any) -> Any:
    """Return the module tree the worker will address paths against.

    A Djinn ghost arrives wrapped, so ``transformer.h.3`` names a module of the
    wrapped model rather than of the wrapper.  Paths must mean the same thing here
    and on the worker, where the model is unwrapped, so unwrap before resolving.
    """
    if getattr(model, "_is_ghost_model", False):
        inner = getattr(model, "model", None)
        if inner is not None:
            return inner
    return model


def _is_ghost(module: Any) -> bool:
    metadata = getattr(module, "_djinn_ghost_metadata", None)
    return bool(isinstance(metadata, dict) and metadata.get("ghost"))


def _config_dict(module: Any) -> Dict[str, Any]:
    config = getattr(module, "config", None)
    if isinstance(config, dict):
        return config
    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        try:
            return dict(to_dict())
        except Exception:  # pragma: no cover - defensive
            return {}
    return {}


def _validate_against_ghost(ghost: Any, module: str) -> None:
    """Check a path against everything a ghost actually knows.

    A ghost holds metadata, not a module tree: weights never reach the client, so
    there is nothing here to resolve ``transformer.h.3`` against and the worker is
    the authority on whether the path exists.  What the ghost's config *does* pin
    down is the layer count, which catches the common mistake -- an out-of-range
    layer index -- at the call site instead of one round trip later.
    """
    config = _config_dict(ghost)
    layer_count = None
    for key in _LAYER_COUNT_KEYS:
        value = config.get(key)
        if isinstance(value, int) and value > 0:
            layer_count = value
            break
    if layer_count is None:
        return

    indices = [part for part in module.split(".") if part.isdigit()]
    if not indices:
        return
    index = int(indices[-1])
    if index >= layer_count:
        raise ActivationPatchError(
            f"module {module!r} names index {index}, but {ghost.model_id if hasattr(ghost, 'model_id') else 'this model'} "
            f"has {layer_count} layers (valid indices 0-{layer_count - 1})"
        )


def _validate_module_path(model: Any, module: str) -> None:
    """Refuse what the client can prove wrong; leave the rest to the worker."""
    if not isinstance(module, str) or not module:
        raise ActivationPatchError(
            f"activation module must be a non-empty dotted path, got {module!r}"
        )
    tree = _target_module_tree(model)
    if _is_ghost(tree):
        _validate_against_ghost(tree, module)
        return
    getter = getattr(tree, "get_submodule", None)
    if getter is None:
        # Not an nn.Module; the worker remains the authority, so allow it through
        # rather than refusing a model shape that cannot be inspected here.
        logger.debug("Cannot validate %r: %s has no get_submodule", module, type(tree))
        return
    try:
        getter(module)
    except AttributeError as exc:
        raise ActivationPatchError(
            f"{type(tree).__name__} has no submodule {module!r}. Djinn addresses "
            "activations by dotted module path, e.g. 'transformer.h.3'."
        ) from exc


def _normalize_positions(positions: Optional[Sequence[Any]]) -> Optional[List[int]]:
    """Coerce positions to a plain list of ints, or None for all positions."""
    if positions is None:
        return None
    if isinstance(positions, int):
        return [int(positions)]
    if isinstance(positions, str) or not isinstance(positions, Sequence):
        raise ActivationPatchError(
            f"positions must be an int, a sequence of ints, or None; got {positions!r}"
        )
    try:
        normalized = [int(value) for value in positions]
    except (TypeError, ValueError) as exc:
        raise ActivationPatchError(f"positions must be integers: {positions!r}") from exc
    if not normalized:
        raise ActivationPatchError("positions is empty; pass None to patch every position")
    return normalized


class ActivationCapture:
    """A pending capture, and the handle the worker's answer produces.

    ``handle`` is unavailable until a forward pass has actually run inside the
    context, because until then no state exists and its shape is unknown.
    """

    __slots__ = ("_module", "_state_id", "_session_id", "_name", "_positions",
                 "_output_index", "_handle", "_worker_report")

    def __init__(
        self,
        *,
        module: str,
        state_id: str,
        session_id: str,
        name: Optional[str],
        positions: Optional[List[int]],
        output_index: int,
    ) -> None:
        self._module = module
        self._state_id = state_id
        self._session_id = session_id
        self._name = name
        self._positions = positions
        self._output_index = output_index
        self._handle = None
        self._worker_report: Optional[Dict[str, Any]] = None

    @property
    def module(self) -> str:
        return self._module

    @property
    def state_id(self) -> str:
        """The worker-side identity, fixed before the forward pass runs."""
        return self._state_id

    @property
    def completed(self) -> bool:
        return self._handle is not None

    @property
    def worker_report(self) -> Optional[Dict[str, Any]]:
        """What the worker said it captured: shape, dtype and byte count."""
        return dict(self._worker_report) if self._worker_report else None

    @property
    def handle(self):
        """The worker-resident activation, as a persistent-state handle.

        Raises:
            ActivationPatchError: if no forward pass ran inside the capture
                context, or the worker did not report the capture. Returning
                ``None`` here would let a silent miss look like a normal result.
        """
        if self._handle is None:
            raise ActivationPatchError(
                f"no activation was captured from {self._module!r}. Call the model "
                "inside the capture context, and check the worker accepted the "
                "directive."
            )
        return self._handle

    def as_directive(self) -> Dict[str, Any]:
        return {
            "module": self._module,
            "state_id": self._state_id,
            "session_id": self._session_id,
            "name": self._name,
            "positions": self._positions,
            "output_index": self._output_index,
        }

    def _settle(self, report: Dict[str, Any]) -> None:
        """Build the handle from the worker's report of what it stored."""
        import torch

        from ...core.persistent_state import adopt_remote_state

        shape = torch.Size(int(dim) for dim in report.get("shape") or ())
        dtype_name = str(report.get("dtype") or "").replace("torch.", "")
        dtype = getattr(torch, dtype_name, None)
        if dtype is None:
            raise ActivationPatchError(
                f"worker reported an unknown activation dtype {report.get('dtype')!r}"
            )
        self._worker_report = dict(report)
        self._handle = adopt_remote_state(
            state_id=self._state_id,
            session_id=self._session_id,
            name=self._name,
            shape=shape,
            dtype=dtype,
        )
        logger.debug(
            "Adopted captured activation %s from %s: %s %s",
            self._state_id,
            self._module,
            tuple(shape),
            dtype,
        )

    def __repr__(self) -> str:
        return (
            f"ActivationCapture(module={self._module!r}, state_id={self._state_id!r}, "
            f"completed={self.completed})"
        )


@contextmanager
def capture_activation(
    model: Any,
    module: str,
    *,
    name: Optional[str] = None,
    positions: Optional[Sequence[int]] = None,
    output_index: int = 0,
) -> Iterator[ActivationCapture]:
    """Keep ``module``'s activation on the worker for later reuse.

    Args:
        model: The Djinn-loaded model whose forward will run in this context.
        module: Dotted path to the module whose output to capture, e.g.
            ``"transformer.h.3"``.
        name: Optional diagnostic label; not an identity.
        positions: Token positions to keep, or ``None`` for the whole activation.
            Keeping only the positions to be patched is cheaper worker-side state.
        output_index: Which element of a tuple output holds the activation.
            Transformer blocks put the residual stream at 0.

    Yields:
        An :class:`ActivationCapture` whose ``handle`` becomes available once a
        forward pass has run inside the context.

    The captured tensor is worker state owned by the current session, and it
    outlives this context: close ``capture.handle`` when finished with it.
    """
    from ...core.persistent_state import current_session_id

    _validate_module_path(model, module)
    capture = ActivationCapture(
        module=module,
        state_id=f"activation-{uuid.uuid4().hex}",
        session_id=current_session_id(),
        name=name,
        positions=_normalize_positions(positions),
        output_index=int(output_index),
    )
    _state.captures.append(capture)
    try:
        yield capture
    finally:
        # Remove by identity: nested contexts must not pop each other's entry.
        try:
            _state.captures.remove(capture)
        except ValueError:  # pragma: no cover - defensive
            logger.debug("Capture for %s was already removed", module)


@contextmanager
def patch_activation(
    model: Any,
    module: str,
    source: Any,
    *,
    positions: Optional[Sequence[int]] = None,
    output_index: int = 0,
) -> Iterator[None]:
    """Substitute worker-resident state into ``module``'s activation.

    Args:
        model: The Djinn-loaded model whose forward will run in this context.
        module: Dotted path to the module whose output to patch.
        source: A :class:`~djinn.core.persistent_state.PersistentTensor`, or an
            :class:`ActivationCapture` whose forward has completed.
        positions: Token positions to overwrite, or ``None`` to replace the whole
            activation. When ``source`` holds exactly these positions its rows are
            used in order; when it holds a full activation the same positions are
            taken from it.
        output_index: Which element of a tuple output holds the activation.

    The forward pass fails loudly rather than running unpatched if the worker
    refuses the directive -- a wrong dtype, a shape mismatch, or state owned by
    another session.
    """
    _validate_module_path(model, module)

    if isinstance(source, ActivationCapture):
        source = source.handle
    state_id = getattr(source, "state_id", None)
    session_id = getattr(source, "session_id", None)
    if not state_id or not session_id:
        raise ActivationPatchError(
            "patch source must be a PersistentTensor or a completed "
            f"ActivationCapture, got {type(source).__name__}"
        )
    if getattr(source, "is_closed", False):
        raise ActivationPatchError(
            f"cannot patch from {state_id}: the handle was closed, which destroyed "
            "the remote state"
        )

    directive = {
        "module": module,
        "state_id": state_id,
        "session_id": session_id,
        "positions": _normalize_positions(positions),
        "output_index": int(output_index),
    }
    _state.patches.append(directive)
    try:
        yield
    finally:
        try:
            _state.patches.remove(directive)
        except ValueError:  # pragma: no cover - defensive
            logger.debug("Patch directive for %s was already removed", module)


def pending_directives() -> Optional[Dict[str, Any]]:
    """The directives to attach to a forward request, or None.

    Called by the ghost-model wrapper. Returns plain JSON-safe data so it can
    ride in the request's semantic metadata.
    """
    captures = [capture.as_directive() for capture in _state.captures]
    patches = [dict(directive) for directive in _state.patches]
    if not captures and not patches:
        return None
    return {"capture": captures, "patch": patches}


def settle_captures(metrics: Any) -> None:
    """Turn the worker's capture reports into usable handles.

    A capture that the worker did not report stays incomplete, so reading its
    handle raises instead of yielding a handle to state that does not exist.
    """
    if not _state.captures:
        return
    reports = None
    if isinstance(metrics, dict):
        reports = metrics.get(CAPTURES_METRICS_KEY)
    if not isinstance(reports, list):
        return
    by_state_id = {
        str(report.get("state_id")): report
        for report in reports
        if isinstance(report, dict) and report.get("state_id")
    }
    for capture in _state.captures:
        report = by_state_id.get(capture.state_id)
        if report is not None:
            capture._settle(report)


def active_directive_count() -> int:
    """Diagnostics: how many directives this thread currently has installed."""
    return len(_state.captures) + len(_state.patches)
