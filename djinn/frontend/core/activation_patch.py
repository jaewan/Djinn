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
import sys
import threading
import uuid
from contextlib import contextmanager
from numbers import Integral
from typing import Any, Dict, Iterator, List, Optional, Sequence

from ...core.activation_positions import normalize_activation_positions
from ...errors import DjinnError

logger = logging.getLogger(__name__)

# The metadata key the directives travel under, and the metrics key the worker
# reports completed captures under.
DIRECTIVES_HINT_KEY = "activation_directives"
CAPTURES_METRICS_KEY = "activation_captures"
# Wire names for inline patch values and returned captures (step 4b, D6). Must
# equal djinn.server.activation_hooks.VALUE_INPUT_PREFIX and the server's
# "activation:<state_id>" result keys; a test pins both.
VALUE_INPUT_PREFIX = "__djinn_activation_value__:"
RETURNED_KEY_PREFIX = "activation:"
RESULT_OUTPUT_KEY = "output"
OMITTED_METRICS_KEY = "activation_values_omitted"
_UNVERSIONED = object()


class ActivationPatchError(DjinnError):
    """An activation directive that cannot be formed or completed."""


class _State(threading.local):
    """Directives are per-thread: two threads may patch different models."""

    def __init__(self) -> None:
        self.captures: List["ActivationCapture"] = []
        self.patches: list[tuple[dict, Optional[int]]] = []
        # Inline patch sources (D6b): wire name -> tensor, sent with the request.
        self.values: Dict[str, Any] = {}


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


_HF_TO_DICT: Any = None


def _layer_count_source(module: Any) -> Dict[str, Any]:
    """A mapping whose ``_LAYER_COUNT_KEYS`` values equal ``_config_dict(module)``'s.

    ``PretrainedConfig.to_dict()`` deep-copies the whole config (tens of
    microseconds per forward for GPT-2) only for the caller to read one integer.
    For an unmodified ``PretrainedConfig.to_dict`` the layer-count keys come
    straight from the instance ``__dict__``: the deep copy of an int is the
    same int, and none of these keys is removed, renamed or converted by
    ``to_dict``. So read them there. Any other config shape -- a dict, a
    subclass overriding ``to_dict``, an instance-level ``to_dict`` -- takes the
    general path unchanged. The live config is read on every call, so later
    mutation is still seen.
    """
    global _HF_TO_DICT
    config = getattr(module, "config", None)
    if config is not None and not isinstance(config, dict):
        hf_to_dict = _HF_TO_DICT
        if hf_to_dict is None:
            # Only a config whose class came from transformers can take the
            # fast path, so never import transformers just to find out.
            configuration_utils = sys.modules.get("transformers.configuration_utils")
            base = getattr(configuration_utils, "PretrainedConfig", None)
            hf_to_dict = getattr(base, "to_dict", None)
            if hf_to_dict is not None:
                _HF_TO_DICT = hf_to_dict
        cls = type(config)
        if hf_to_dict is not None and getattr(cls, "to_dict", None) is hf_to_dict:
            attributes = getattr(config, "__dict__", None)
            attribute_map = getattr(cls, "attribute_map", None)
            if (isinstance(attributes, dict) and "to_dict" not in attributes
                    and isinstance(attribute_map, dict) and "to_dict" not in attribute_map):
                return attributes
    return _config_dict(module)


def _validate_against_ghost(ghost: Any, module: str) -> None:
    """Check a path against everything a ghost actually knows.

    A ghost holds metadata, not a module tree: weights never reach the client, so
    there is nothing here to resolve ``transformer.h.3`` against and the worker is
    the authority on whether the path exists.  What the ghost's config *does* pin
    down is the layer count, which catches the common mistake -- an out-of-range
    layer index -- at the call site instead of one round trip later.
    """
    config = _layer_count_source(ghost)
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
    """Accept a single token or the list form used on the wire."""
    if isinstance(positions, Integral):
        positions = [positions]
    try:
        return normalize_activation_positions(positions)
    except ValueError as exc:
        raise ActivationPatchError(str(exc)) from exc


class ActivationCapture:
    """A pending capture, and the handle the worker's answer produces.

    ``handle`` is unavailable until a forward pass has actually run inside the
    context, because until then no state exists and its shape is unknown.
    """

    __slots__ = ("_module", "_state_id", "_session_id", "_name", "_positions",
                 "_output_index", "_handle", "_worker_report", "_return_value", "_value")

    def __init__(
        self,
        *,
        module: str,
        state_id: str,
        session_id: str,
        name: Optional[str],
        positions: Optional[List[int]],
        output_index: int,
        return_value: bool = False,
    ) -> None:
        self._return_value = bool(return_value)
        self._value = None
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

        The handle records the version the worker reported for this forward.
        Older workers that omit the version use the legacy default of zero.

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

    @property
    def value(self):
        """The captured tensor, when requested with ``return_value=True`` (D6a).

        Raises:
            ActivationPatchError: if the value was not requested, no forward ran,
                or the worker omitted it (e.g. over its byte cap).
        """
        if not self._return_value:
            raise ActivationPatchError(
                "this capture did not request its value; pass return_value=True, "
                "or read it through capture.handle"
            )
        if self._value is None:
            raise ActivationPatchError(
                f"no value was returned for the capture from {self._module!r}"
            )
        return self._value

    def as_directive(self) -> Dict[str, Any]:
        directive = {
            "module": self._module,
            "state_id": self._state_id,
            "session_id": self._session_id,
            "name": self._name,
            "positions": self._positions,
            "output_index": self._output_index,
        }
        if self._return_value:
            directive["return"] = True
        return directive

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
        version = report.get("version", 0)
        if type(version) is not int or version < 0:
            raise ActivationPatchError(
                f"worker reported an invalid activation version {version!r}"
            )
        self._handle = adopt_remote_state(
            state_id=self._state_id,
            session_id=self._session_id,
            name=self._name,
            shape=shape,
            dtype=dtype,
            version=version,
        )
        self._worker_report = dict(report)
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
    return_value: bool = False,
) -> Iterator[ActivationCapture]:
    """Keep ``module``'s activation on the worker for later reuse.

    Args:
        model: The Djinn-loaded model whose forward will run in this context.
        module: Dotted path to the module whose output to capture, e.g.
            ``"transformer.h.3"``.
        name: Optional diagnostic label; not an identity.
        positions: Distinct token positions in a (batch, sequence, hidden)
            output, or ``None`` to keep the whole output tensor. Negative
            positions count from the end of the sequence.
        output_index: Which element of a tuple output holds the activation.
            Transformer blocks put the residual stream at 0.
        return_value: Also send the captured tensor back with the response
            (``capture.value``); the worker still keeps it as session state.
            Bounded by the worker's byte cap.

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
        return_value=return_value,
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
    inline: bool = False,
) -> Iterator[None]:
    """Substitute worker-resident state into ``module``'s activation.

    Args:
        model: The Djinn-loaded model whose forward will run in this context.
        module: Dotted path to the module whose output to patch.
        source: A :class:`~djinn.core.persistent_state.PersistentTensor`, or an
            :class:`ActivationCapture` whose forward has completed. The patch
            uses the version observed on entering this context. A subsequent
            revision requires a current handle. The worker must confirm the
            version it used, including on the implicit-session path.
            Legacy handle-like objects exposing only the state and session IDs
            select the current value by name.
        positions: Distinct token positions to overwrite, or ``None`` to replace the whole
            activation. When ``source`` holds exactly these positions its rows are
            used in order; when it holds a full activation the same positions are
            taken from it.
        output_index: Which element of a tuple output holds the activation.
        inline: ``source`` is a local tensor sent with the request and used
            once, without being stored on the worker. Explicit, so a tensor
            passed by mistake for a handle is still refused.

    The forward pass fails loudly rather than running unpatched if the worker
    refuses the directive -- a wrong dtype, a shape mismatch, or state owned by
    another session.
    """
    _validate_module_path(model, module)

    import torch

    if inline:
        if not torch.is_tensor(source):
            raise ActivationPatchError(
                f"inline=True needs a tensor source, got {type(source).__name__}")
        # D6b: an inline source travels with the request; nothing is stored.
        from ...core.persistent_state import current_session_id

        value_name = f"value-{uuid.uuid4().hex}"
        directive = {
            "module": module,
            "value": value_name,
            "session_id": current_session_id(),
            "positions": _normalize_positions(positions),
            "output_index": int(output_index),
        }
        _state.values[VALUE_INPUT_PREFIX + value_name] = source.detach()
        patch = (directive, None)
        _state.patches.append(patch)
        try:
            yield
        finally:
            _state.values.pop(VALUE_INPUT_PREFIX + value_name, None)
            try:
                _state.patches.remove(patch)
            except ValueError:  # pragma: no cover - defensive
                logger.debug("Patch directive for %s was already removed", module)
        return

    if isinstance(source, ActivationCapture):
        source = source.handle
    state_id = getattr(source, "state_id", None)
    session_id = getattr(source, "session_id", None)
    if not state_id or not session_id:
        hint = " (pass inline=True to send a local tensor with the request)" if torch.is_tensor(source) else ""
        raise ActivationPatchError(
            "patch source must be a PersistentTensor or a completed "
            f"ActivationCapture, got {type(source).__name__}{hint}"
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
    # Legacy handle-like objects can name only the current value. A supplied
    # version, including zero, must be enforced or explicitly refused.
    version = getattr(source, "version", _UNVERSIONED)
    if version is not _UNVERSIONED:
        if type(version) is not int or version < 0:
            raise ActivationPatchError(f"invalid activation handle version {version!r}")
        directive["expected_version"] = version
    patch = (directive, getattr(source, "epoch", None))
    _state.patches.append(patch)
    try:
        yield
    finally:
        try:
            _state.patches.remove(patch)
        except ValueError:  # pragma: no cover - defensive
            logger.debug("Patch directive for %s was already removed", module)


def pending_directives() -> Optional[Dict[str, Any]]:
    """The directives to attach to a forward request, or None.

    Called by the ghost-model wrapper. Returns plain JSON-safe data so it can
    ride in the request's semantic metadata.
    """
    if not _state.captures and not _state.patches:
        return None
    from ...core.persistent_state import current_session_epoch, current_session_id
    captures = [capture.as_directive() for capture in _state.captures]
    patches = []
    for directive, epoch in _state.patches:
        if "expected_version" in directive:
            active_epoch = current_session_epoch()
            if (epoch != active_epoch or
                    (epoch is not None and directive["session_id"] != current_session_id())):
                raise ActivationPatchError(
                    f"activation {directive['state_id']!r} belongs to session "
                    f"{directive['session_id']!r} at epoch {epoch!r}, while the current "
                    f"session is {current_session_id()!r} at epoch {active_epoch!r}"
                )
        patches.append(dict(directive))
    return {"capture": captures, "patch": patches}


def verify_patch_reads(directives: dict, metrics: Any) -> None:
    """Check each versioned read against the worker's receipt for this forward."""
    expected = [(d["state_id"], d["expected_version"]) for d in directives["patch"]
                if "expected_version" in d]
    if not expected:
        return
    reads = metrics.get("activation_reads") if isinstance(metrics, dict) else None
    if not isinstance(reads, list) or not all(
        isinstance(row, dict) and isinstance(row.get("state_id"), str)
        and type(row.get("version")) is int for row in reads
    ):
        raise ActivationPatchError("worker did not return valid exact-version activation read receipts")
    observed = [(row["state_id"], row["version"]) for row in reads]
    # Execution order follows the model. Multiple layers can read one donor.
    if sorted(observed) != sorted(expected):
        raise ActivationPatchError(
            f"activation read receipts {observed!r} differ from requested versions {expected!r}"
        )


def pending_values() -> Dict[str, Any]:
    """Inline patch sources to send as extra request tensors (D6b)."""
    return dict(_state.values)


def settle_returned_values(result: Any, metrics: Any) -> Any:
    """Hand returned capture values to their captures; return the model output.

    Only when some capture asked for its value does the worker send a dict of
    {"output": ..., "activation:<state_id>": ...}; anything else is returned
    unchanged. A requested value the worker omitted stays unset, so
    ``capture.value`` raises with the worker's reason instead of returning None.
    """
    wanted = [capture for capture in _state.captures if capture._return_value]
    if wanted and isinstance(metrics, dict) and metrics.get(OMITTED_METRICS_KEY):
        logger.warning("worker omitted returned activations: %s", metrics[OMITTED_METRICS_KEY])
    if not wanted or not isinstance(result, dict):
        return result
    returned = {k: v for k, v in result.items()
                if isinstance(k, str) and k.startswith(RETURNED_KEY_PREFIX)}
    if not returned:
        return result
    for capture in wanted:
        value = returned.get(RETURNED_KEY_PREFIX + capture.state_id)
        if value is not None:
            capture._value = value
    # The server wraps a tensor output as {"output": ...} and merges into an
    # output that is already a dict; undo exactly that.
    rest = {k: v for k, v in result.items() if k not in returned}
    return rest[RESULT_OUTPUT_KEY] if set(rest) == {RESULT_OUTPUT_KEY} else rest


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
