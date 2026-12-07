"""Worker-side activation capture and patching for one forward pass.

M0 requirement 4 asks for a tensor-level task that a completion endpoint cannot
express.  Activation patching is the canonical one: run a model on a clean
prompt, keep an internal activation, then run it again on a different prompt with
that activation substituted at a chosen layer and token position.  A text-in /
text-out API has no way to name, read, or replace an intermediate tensor.

The naive way to serve this over a client/worker split is to ship the activation
to the client and send it back on the next request.  For a residual stream that
is (batch x sequence x hidden) fp16 per patched layer, and it hands the client
bytes it never needs to see.  Instead the activation is captured *into the
worker's own persistent-state store* and the second pass consumes it from there,
so the tensor never crosses the wire in either direction.  The client holds only
a handle, exactly as ``djinn.persist`` gives it one.

Ownership follows the store's existing rules: a capture writes under the session
named in the directive and a patch borrows under it, so the store refuses a
directive that names another tenant's state. A worker normally restores a parked
activation. DJINN_TRANSIENT_PATCH_READ=1 lets an ordinary exact-version probe
stage its host donor for the hook while preserving the stored placement.

V1 directives can fence a stored name with an integer ``expected_version``.
Creating a bank requires -1 on every destination and publishes version 0 for
every name together. A single replacement advances the matched version by one.
A stored patch can pin a nonnegative version. The worker returns the published
versions in ``activation_captures`` and the consumed versions in
``activation_reads``. A stale duplicate receives ``STATE_VERSION_CONFLICT``
with the first conflicting name and its expected and actual versions. A lost
reply can therefore be followed by an exact-version read in the live epoch.

Deliberate limits:

- One module per directive, addressed by dotted path, hooked on its *output*.
  Patching a module's inputs, or a tensor with no module boundary, is not
  expressible here.
- Capturing and patching the same module in one pass is refused rather than
  given an invented precedence.
- A patch executes with the live activation's exact dtype and device.
  Casting silently would make a precision change look like a modelling result.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from djinn.core.activation_positions import normalize_activation_positions
from .gpu_reservation import device_allocation_preflight

logger = logging.getLogger(__name__)

# Which modules currently carry Djinn activation hooks, and for whom.
#
# Isolation here is otherwise accidental. Hooks are installed on the *cached model
# object*, which two tenants share whenever they share a fingerprint, and they stay
# installed for the duration of the model call. Today nothing can interleave,
# because the executor's hooked region contains no await and the forward runs
# inline on the event loop -- but that is a property of code elsewhere, not of this
# module. Offloading the forward to a thread is the obvious next optimisation (a
# synchronous forward currently blocks the whole worker loop), and it would
# silently turn one tenant's capture into a read of another tenant's activations.
#
# So the invariant is enforced rather than assumed: a module may carry hooks for
# one owner at a time, and a second concurrent attempt fails closed.
_ACTIVE_HOOKS: Dict[int, str] = {}
_ACTIVE_HOOKS_LOCK = threading.Lock()

# The key under which the client's directives ride inside the executor's input
# dict, mirroring the existing ``_generation_params`` convention.
DIRECTIVES_INPUT_KEY = "_activation_directives"


def ordinary_patch_read_enabled(request):
    """Called after V1 validates the ordinary read-only KV probe and its owner."""
    if os.environ.get("DJINN_TRANSIENT_PATCH_READ") != "1":
        return False
    directives = request.get(DIRECTIVES_INPUT_KEY) or {}
    patches = directives.get("patch") or []
    return (bool(patches) and not directives.get("capture")
            and "_patch_grid" not in request
            and "parked_probe" not in (request.get("_stage_options") or {})
            and all("expected_version" in item and "value" not in item for item in patches))


class ActivationDirectiveError(ValueError):
    """A directive the worker refuses to execute.

    Raised before or during the forward pass, so the client gets an error
    response rather than a silently unpatched result.
    """


class ActivationHookConflict(ActivationDirectiveError):
    """Another owner already has activation hooks on this module.

    Refused rather than layered, because two owners' hooks on one shared module
    would let one tenant capture or patch the other's activations. A cross-tenant
    observability leak is the one failure this module must never produce, so it
    fails the request instead.
    """


def _resolve_module(model: nn.Module, path: str) -> nn.Module:
    """Return the submodule at ``path``, or refuse.

    ``get_submodule`` raises ``AttributeError`` for a path that does not exist,
    which would otherwise surface as a confusing error deep in the request
    handler; name the actual problem instead.
    """
    if not path or not isinstance(path, str):
        raise ActivationDirectiveError(
            f"activation module path must be a non-empty string, got {path!r}"
        )
    try:
        return model.get_submodule(path)
    except AttributeError as exc:
        raise ActivationDirectiveError(
            f"model has no submodule {path!r}: {exc}"
        ) from exc


def _select(output: Any, index: int) -> torch.Tensor:
    """Pull the tensor a directive addresses out of a module's output.

    Transformer blocks conventionally return a tuple whose first element is the
    residual stream, so ``index`` addresses that position; a bare tensor output
    only accepts index 0.
    """
    if torch.is_tensor(output):
        if index != 0:
            raise ActivationDirectiveError(
                f"module output is a single tensor, so output_index must be 0, got {index}"
            )
        return output
    if isinstance(output, (tuple, list)):
        if index >= len(output):
            raise ActivationDirectiveError(
                f"output_index {index} is out of range for a {len(output)}-element output"
            )
        selected = output[index]
        if not torch.is_tensor(selected):
            raise ActivationDirectiveError(
                f"output_index {index} is {type(selected).__name__}, not a tensor"
            )
        return selected
    raise ActivationDirectiveError(
        f"cannot address a {type(output).__name__} module output; expected a tensor or tuple"
    )


def _replace(output: Any, index: int, replacement: torch.Tensor) -> Any:
    """Rebuild ``output`` with ``replacement`` at ``index``, preserving its type."""
    if torch.is_tensor(output):
        return replacement
    rebuilt = list(output)
    rebuilt[index] = replacement
    # Named tuples (HuggingFace uses them in places) reconstruct positionally.
    if isinstance(output, tuple) and hasattr(output, "_fields"):
        return type(output)(*rebuilt)
    return type(output)(rebuilt)


def _position_index(positions: List[int], device: torch.device):
    """An index over the sequence dimension that never makes the host wait for the GPU.

    Indexing a CUDA tensor with a Python list builds the index with a pageable
    host-to-device copy, which blocks the host until all queued work has run:
    every hooked layer then drains the launch queue (span 8 costs ~6 ms per step
    on an H100). A contiguous ascending run is a slice; any other order is sent
    from pinned memory without blocking. Both select exactly the same elements.
    """
    first = positions[0]
    if positions == list(range(first, first + len(positions))):
        return slice(first, first + len(positions))
    index = torch.tensor(positions, dtype=torch.long)
    if torch.device(device).type == "cuda":
        # The caching host allocator keeps the pinned block until the copy has run.
        return index.pin_memory().to(device, non_blocking=True)
    return index


def _normalize_positions(
    positions: Optional[Sequence[Any]], sequence_length: int, what: str
) -> Optional[List[int]]:
    try:
        return normalize_activation_positions(positions, sequence_length)
    except ValueError as exc:
        raise ActivationDirectiveError(f"{what}: {exc}") from exc


class ActivationSession:
    """Installs one forward pass' capture/patch hooks and removes them again.

    Used as a context manager around the model call.  Hooks are removed on every
    exit path, including an exception, because a leaked hook would silently
    corrupt every later request for that cached model.
    """

    def __init__(
        self,
        model: nn.Module,
        directives: Optional[Dict[str, Any]],
        *,
        store: Any = None,
        values: Optional[Dict[str, torch.Tensor]] = None,
        capture_budget: int = 0,
        preserve_patch_placement: bool = False,
    ) -> None:
        self._model = model
        self._directives = directives or {}
        self._store = store
        # Inline patch sources carried with the request (step 4b, D6b); transient.
        self._values = dict(values or {})
        # (state_id, session_id) of captures the client asked to receive back (D6a).
        self._returns: List[tuple] = []
        self._handles: List[Any] = []
        self._captures: List[Dict[str, Any]] = []
        self._reads: List[Dict[str, Any]] = []
        # Modules this session has claimed, so __exit__ releases exactly those.
        self._claimed: List[int] = []
        # Captures taken during the forward, published only if it succeeds.
        self._staged: List[Dict[str, Any]] = []
        # Capture bytes the request's admission already reserved as durable
        # growth; captures within it are checked physically only, anything
        # beyond it is admitted in full at its site.
        self._capture_budget = max(0, int(capture_budget))
        self._preserve_patch_placement = preserve_patch_placement
        self._pending_conditional_modules = set()

    @property
    def captures(self) -> List[Dict[str, Any]]:
        """What was captured, for the response metrics.

        Shape and dtype are the worker's answer to something the client cannot
        know in advance, and the client needs them to build a usable handle.
        """
        return list(self._captures)

    @property
    def reads(self) -> List[Dict[str, Any]]:
        """Stored versions whose borrow actually supplied a patch."""
        return list(self._reads)

    @property
    def returned_states(self) -> List[tuple]:
        """Captures whose values go back in the response (D6a)."""
        return list(self._returns)

    @property
    def active(self) -> bool:
        return bool(self._directives.get("capture") or self._directives.get("patch"))

    def __enter__(self) -> "ActivationSession":
        if not self.active:
            return self
        try:
            self._install()
        except BaseException:
            self._remove()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None:
                if self._pending_conditional_modules:
                    missing = ", ".join(sorted(self._pending_conditional_modules))
                    raise ActivationDirectiveError(f"conditional modules did not run: {missing}")
                self._commit_captures()
        finally:
            self._staged.clear()
            self._remove()

    def _commit_captures(self) -> None:
        """Publish the captures staged during the forward, only after it succeeded.

        Review 2 (F1): persisting inside the hook left an earlier capture in
        place when a later hook, the deadline or the forward failed - and with
        a reused state id silently replaced the previous good value under an
        error response. A capture whose state id is new is released again if a
        later commit in the same request fails; a replaced value cannot be
        restored (documented residual: commits only fail on lease/deadline
        loss or allocation failure, after the whole forward succeeded).
        """
        if not self._staged:
            return
        store = self._resolved_store()
        if len(self._staged) > 1 and all(item["condition"] == {"expected_version": -1}
                                         for item in self._staged):
            session_id = self._staged[0]["session_id"]
            if any(item["session_id"] != session_id for item in self._staged):
                raise ActivationDirectiveError("a conditional bank must belong to one session")
            entries = store.create_capture_bank(session_id, (
                (item["state_id"], item["name"], item["tensor"], item["admitted"])
                for item in self._staged))
            for item in self._staged:
                self._record_capture(item, entries[item["state_id"]])
            return
        committed = []
        try:
            self._commit_staged(store, committed)
        except BaseException:
            for item in committed:
                if not item["existed"]:
                    try:
                        store.release(state_id=item["state_id"], session_id=item["session_id"])
                    except Exception:  # pragma: no cover - best effort
                        logger.exception("Could not release a partially committed capture")
            self._captures.clear()
            raise

    @staticmethod
    def _admitted_scope(admitted: bool):
        """Inside, allocation sites check an admitted capture's bytes physically only."""
        if admitted:
            from .gpu_reservation import persistent_growth_admitted
            return persistent_growth_admitted()
        return contextlib.nullcontext()

    def _commit_staged(self, store, committed) -> None:
        persist = getattr(store, "persist_activation", store.persist)
        for item in self._staged:
            with self._admitted_scope(item["admitted"]):
                entry = persist(
                    state_id=item["state_id"],
                    session_id=item["session_id"],
                    tensor=item["tensor"],
                    name=item["name"],
                    **item.get("condition", {}),
                )
            committed.append(item)
            self._record_capture(item, entry)

    def _record_capture(self, item, entry):
        record = {k: v for k, v in item.items() if k not in ("tensor", "existed", "admitted", "condition")}
        if hasattr(entry, "version"):
            record["version"] = entry.version
        record["nbytes"] = int(entry.nbytes)
        self._captures.append(record)
        logger.info("Captured activation %s from %s for session %s (%s, %d bytes)",
                    item["state_id"], item["module"], item["session_id"], tuple(item["shape"]), entry.nbytes)

    def _resolved_store(self):
        if self._store is not None:
            return self._store
        from .persistent_state_store import get_persistent_state_store

        return get_persistent_state_store()

    def _install(self) -> None:
        captures = self._directives.get("capture") or []
        patches = self._directives.get("patch") or []
        if not isinstance(captures, list) or not isinstance(patches, list):
            raise ActivationDirectiveError(
                "activation directives must supply lists for 'capture' and 'patch'"
            )

        captured_modules = {str(item.get("module")) for item in captures}
        patched_modules = {str(item.get("module")) for item in patches}
        collision = captured_modules & patched_modules
        if collision:
            # Both orderings are defensible (capture the pre-patch value, or the
            # post-patch one), so refuse rather than pick one silently.
            raise ActivationDirectiveError(
                "cannot capture and patch the same module in one pass: "
                + ", ".join(sorted(collision))
            )

        # Claim every module up front, before any hook is installed, so a conflict
        # cannot leave this pass half-hooked.
        owner = self._owner_label()
        for directive in list(captures) + list(patches):
            module_path = str(directive.get("module"))
            self._claim(_resolve_module(self._model, module_path), module_path, owner)

        store = self._resolved_store()
        conditional = [directive for directive in captures + patches if "expected_version" in directive]
        if conditional:
            owners = {directive["session_id"] for directive in conditional}
            if len(owners) != 1:
                raise ActivationDirectiveError("conditional activations must belong to one session")
            store.check_activation_versions(owners.pop(), (
                (directive["state_id"], directive["expected_version"]) for directive in conditional
            ))
            self._pending_conditional_modules = {str(directive["module"]) for directive in conditional}
        for directive in captures:
            self._install_capture(store, directive)
        for directive in patches:
            self._install_patch(store, directive)

    def _mark_conditional_module(self, module_path):
        if module_path not in self._pending_conditional_modules:
            raise ActivationDirectiveError(f"conditional module ran more than once: {module_path}")
        self._pending_conditional_modules.remove(module_path)

    def _owner_label(self) -> str:
        """Identify the requester, for the conflict message.

        The session id is what makes a conflict interpretable: "another tenant is
        mid-forward on this model" is actionable, "hooks already present" is not.
        """
        for group in ("capture", "patch"):
            for directive in self._directives.get(group) or []:
                session_id = directive.get("session_id")
                if session_id:
                    return str(session_id)
        return "unknown-session"

    def _claim(self, module: nn.Module, module_path: str, owner: str) -> None:
        with _ACTIVE_HOOKS_LOCK:
            key = id(module)
            holder = _ACTIVE_HOOKS.get(key)
            if holder is not None:
                raise ActivationHookConflict(
                    f"module {module_path!r} already carries activation hooks for "
                    f"session {holder!r}; refusing to install hooks for {owner!r}. "
                    "Two owners' hooks on one shared model object would let one "
                    "tenant read or overwrite the other's activations."
                )
            _ACTIVE_HOOKS[key] = owner
            self._claimed.append(key)

    def _install_capture(self, store: Any, directive: Dict[str, Any]) -> None:
        module_path = str(directive.get("module"))
        state_id = directive.get("state_id")
        session_id = directive.get("session_id")
        if not state_id or not session_id:
            raise ActivationDirectiveError(
                f"capture directive for {module_path!r} needs both state_id and session_id"
            )
        index = int(directive.get("output_index", 0))
        name = directive.get("name")
        positions_spec = directive.get("positions")
        module = _resolve_module(self._model, module_path)

        def hook(_module, _args, output):
            if "expected_version" in directive:
                self._mark_conditional_module(module_path)
            activation = _select(output, index).detach()
            positions = None
            elements = activation.numel()
            if positions_spec is not None:
                if activation.ndim != 3:
                    raise ActivationDirectiveError(
                        f"indexed capture of {module_path} expects a (batch, sequence, hidden) "
                        f"activation, got shape {tuple(activation.shape)}"
                    )
                positions = _normalize_positions(
                    positions_spec, activation.shape[1], f"capture {module_path}"
                )
                elements = activation.shape[0] * len(positions) * activation.shape[2]
            selected_bytes = elements * activation.element_size()
            # The private hook snapshot and the store's durable copy coexist at publication.
            admitted = selected_bytes <= self._capture_budget
            if admitted:
                self._capture_budget -= selected_bytes
            else:
                # An under-estimated capture is admitted in full at its site and
                # may use the slack admission set aside for the budget; no later
                # capture may then rely on that budget (review adm_review F2').
                self._capture_budget = 0
            with self._admitted_scope(admitted), device_allocation_preflight(
                activation.device, selected_bytes,
                phase="activation_capture", persistent_bytes=selected_bytes,
            ):
                if positions is None:
                    # Later modules can modify this very storage in-place.
                    snapshot = activation.clone(memory_format=torch.contiguous_format)
                else:
                    # A copy, as list indexing made: later modules can modify the storage in place.
                    snapshot = activation[:, _position_index(positions, activation.device), :].clone(
                        memory_format=torch.contiguous_format)
            # Staged, not persisted: the reference keeps the values alive until
            # the forward has succeeded (_commit_captures publishes them).
            self._staged.append(
                {
                    "module": module_path,
                    "state_id": state_id,
                    "session_id": session_id,
                    "output_index": index,
                    "positions": positions,
                    "shape": list(snapshot.shape),
                    "dtype": str(snapshot.dtype),
                    "name": name,
                    "tensor": snapshot,
                    "existed": _state_exists(store, state_id, session_id),
                    "admitted": admitted,
                    "condition": {"expected_version": directive["expected_version"]}
                                 if "expected_version" in directive else {},
                }
            )
            # Capture observes; it must not alter the forward pass.
            return None

        self._handles.append(module.register_forward_hook(hook))
        if directive.get("return"):
            self._returns.append((state_id, session_id))

    @contextlib.contextmanager
    def _patch_source(self, store, state_id, session_id, value_name, expected_version=None):
        if value_name is not None:
            yield self._values[value_name]
            return
        if expected_version is not None:
            from .parked_probe import current_source
            snapshot = current_source(session_id, state_id, expected_version)
            if snapshot is not None:
                # Resident probes charge staging scratch in the hook; the parked
                # reader already admits all of its pinned donor bytes at launch.
                yield snapshot if self._preserve_patch_placement else snapshot.to(store.device, non_blocking=True)
                return
            if self._preserve_patch_placement:
                from .completion_safe_launch import quarantine_if_completion_unknown
                pins = contextlib.ExitStack()
                try:
                    handles = pins.enter_context(store.borrow_many_for_execution(
                        session_id=session_id, expected_versions={state_id: expected_version},
                        preserve_placement=True))
                    yield handles[state_id]
                finally:
                    if not quarantine_if_completion_unknown(pins):
                        pins.close()
                return
            with store.borrow_many_for_execution(session_id=session_id,
                                                 expected_versions={state_id: expected_version}) as handles:
                yield handles[state_id]
            return
        # borrow_for_execution restores a parked value on the worker and
        # returns the live tensor, so no bytes travel to the client.
        with store.borrow_for_execution(state_id=state_id, session_id=session_id) as source:
            yield source

    def _install_patch(self, store: Any, directive: Dict[str, Any]) -> None:
        module_path = str(directive.get("module"))
        state_id = directive.get("state_id")
        session_id = directive.get("session_id")
        value_name = directive.get("value")
        if value_name is not None:
            # D6b: an inline source sent with this request instead of a state id.
            if state_id is not None or value_name not in self._values or not session_id:
                raise ActivationDirectiveError(
                    f"patch directive for {module_path!r} needs session_id and exactly one "
                    "of state_id or a value carried in this request"
                )
            state_id = f"<inline:{value_name}>"
        elif not state_id or not session_id:
            raise ActivationDirectiveError(
                f"patch directive for {module_path!r} needs both state_id and session_id"
            )
        index = int(directive.get("output_index", 0))
        positions_spec = directive.get("positions")
        module = _resolve_module(self._model, module_path)

        def hook(_module, _args, output):
            if "expected_version" in directive:
                self._mark_conditional_module(module_path)
            activation = _select(output, index)
            if activation.dim() != 3:
                raise ActivationDirectiveError(
                    f"patching {module_path} expects a (batch, sequence, hidden) "
                    f"activation, got shape {tuple(activation.shape)}"
                )
            positions = _normalize_positions(
                positions_spec, activation.shape[-2], f"patch {module_path}"
            )
            with self._patch_source(store, state_id, session_id, value_name, directive.get("expected_version")) as source:
                if source.dtype != activation.dtype:
                    raise ActivationDirectiveError(
                        f"patch source for {module_path} is {source.dtype} but the live "
                        f"activation is {activation.dtype}; casting would disguise a "
                        "precision change as a modelling result"
                    )
                stage_host = (self._preserve_patch_placement and source.device.type == "cpu"
                              and activation.device.type == "cuda" and value_name is None
                              and "expected_version" in directive)
                if source.device != activation.device and not stage_host:
                    raise ActivationDirectiveError(
                        f"patch source for {module_path} is on {source.device} but the "
                        f"activation is on {activation.device}"
                    )
                if source.dim() != 3 or source.shape[0] != activation.shape[0]:
                    raise ActivationDirectiveError(
                        f"patch source for {module_path} has shape {tuple(source.shape)}, "
                        f"incompatible with activation {tuple(activation.shape)}"
                    )
                if source.shape[-1] != activation.shape[-1]:
                    raise ActivationDirectiveError(
                        f"patch source hidden size {source.shape[-1]} does not match "
                        f"activation hidden size {activation.shape[-1]} at {module_path}"
                    )

                # Validate shapes before allocating the out-of-place result.
                if positions is None:
                    if source.shape != activation.shape:
                        raise ActivationDirectiveError(
                            f"whole-activation patch at {module_path} needs matching "
                            f"shapes, got source {tuple(source.shape)} and activation "
                            f"{tuple(activation.shape)}"
                        )
                else:
                    if source.shape[-2] != len(positions) and source.shape[-2] <= max(positions):
                        raise ActivationDirectiveError(
                            f"patch source at {module_path} has sequence length "
                            f"{source.shape[-2]}, which is neither the {len(positions)} "
                            f"patched positions nor long enough to index them"
                        )

                indexed_source = positions is not None and source.shape[-2] != len(positions)
                extra_slice_bytes = (source.shape[0] * len(positions) * source.shape[-1]
                                     * source.element_size() if indexed_source else 0)
                scratch_bytes = activation.nbytes + extra_slice_bytes + (source.nbytes if stage_host else 0)
                with device_allocation_preflight(activation.device, scratch_bytes, phase="activation_patch"), \
                        (_staged_patch(source, activation) if stage_host
                         else contextlib.nullcontext((source, None))) as (source, owners):
                    # Out-of-place so no earlier observer's tensor is modified.
                    patched = activation.clone(memory_format=torch.contiguous_format)
                    if owners is not None:
                        owners.append(patched)
                    if positions is None:
                        patched.copy_(source)
                        replaced = list(range(activation.shape[-2]))
                    else:
                        slice_source = (source[:, _position_index(positions, source.device), :]
                                        if indexed_source else source)
                        if owners is not None and indexed_source:
                            owners.append(slice_source)
                        patched[:, _position_index(positions, patched.device), :] = slice_source
                        replaced = positions
                if "expected_version" in directive:
                    # Reaching this point required the borrow to validate and pin
                    # exactly this version, including when the tensor was parked.
                    self._reads.append({"state_id": state_id, "version": directive["expected_version"]})

                logger.info(
                    "Patched %s positions %s of %s from state %s",
                    len(replaced),
                    replaced,
                    module_path,
                    state_id,
                )
                return _replace(output, index, patched)

        self._handles.append(module.register_forward_hook(hook))

    def _remove(self) -> None:
        while self._handles:
            handle = self._handles.pop()
            try:
                handle.remove()
            except Exception:  # pragma: no cover - defensive
                logger.exception("Failed to remove an activation hook")
        # Release claims last and unconditionally: a module left marked as claimed
        # would refuse every later request for that model, turning a transient fault
        # into a permanent one.
        if self._claimed:
            with _ACTIVE_HOOKS_LOCK:
                for key in self._claimed:
                    _ACTIVE_HOOKS.pop(key, None)
            self._claimed.clear()


@contextlib.contextmanager
def _staged_patch(host, activation):
    """Keep the pinned borrow and every overlapping allocation through this stream's last use."""
    from .completion_safe_launch import assert_gpu_completion_known, mark_gpu_completion_unknown
    assert_gpu_completion_known()
    stream = torch.cuda.current_stream(activation.device)
    staged = torch.empty_like(host, device=activation.device, memory_format=torch.contiguous_format)
    owners = [host, activation, staged]
    try:
        staged.copy_(host, non_blocking=True)
        yield staged, owners
    finally:
        try:
            stream.synchronize()
        except BaseException as error:
            mark_gpu_completion_unknown(error, owners=owners)


def _state_exists(store: Any, state_id: str, session_id: str) -> bool:
    """Whether a capture would replace an existing entry (best effort, for rollback)."""
    entries = getattr(store, "_entries", None)
    if isinstance(entries, dict):
        entry = entries.get(state_id)
        return entry is not None and getattr(entry, "session_id", None) == session_id
    return True        # unknown store: never release on rollback


VALUE_INPUT_PREFIX = "__djinn_activation_value__:"


def values_from_inputs(inputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Pop inline patch sources (D6b) out of an executor input dict.

    They travel as ordinary request tensors named VALUE_INPUT_PREFIX + name
    and are referenced by a patch directive's "value": name. Popped so the
    model's forward never sees them.
    """
    if not isinstance(inputs, dict):
        return {}
    keys = [k for k in inputs if isinstance(k, str) and k.startswith(VALUE_INPUT_PREFIX)]
    values = {k[len(VALUE_INPUT_PREFIX):]: inputs.pop(k) for k in keys}
    for name, value in values.items():
        if not torch.is_tensor(value):
            raise ActivationDirectiveError(f"inline activation value {name!r} must be a tensor")
    return values


def directives_from_inputs(inputs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Pop the activation directives out of an executor input dict.

    Popping matters: the directives are not model inputs, and leaving the key in
    place would pass an unexpected keyword to the model's forward.
    """
    if not isinstance(inputs, dict):
        return None
    directives = inputs.pop(DIRECTIVES_INPUT_KEY, None)
    if directives is None:
        return None
    if not isinstance(directives, dict):
        raise ActivationDirectiveError(
            f"{DIRECTIVES_INPUT_KEY} must be a dict, got {type(directives).__name__}"
        )
    return directives
