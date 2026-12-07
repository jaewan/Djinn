"""
Ghost Model Interception: Hooks HuggingFace model loading to prevent weight downloads on client.

Instead of downloading model weights to the client, we:
1. Intercept from_pretrained() calls
2. Record a server-load descriptor for later registration
3. Create a metadata-only "ghost" model on the client
4. Return a DjinnWrapper that delegates execution to server
"""

from dataclasses import dataclass
from functools import wraps
import importlib
import importlib.util
import inspect
import json
import logging
import os
import sys
import threading
import weakref
from collections.abc import Mapping
from typing import Any, Optional

import torch.nn as nn

logger = logging.getLogger(__name__)


class ModelInterceptionError(RuntimeError):
    """Raised when explicit ghost-model interception cannot stay remote."""


# The worker may only name output classes from these modules. A response is
# untrusted input, so it must never be able to make the client import an
# arbitrary module (WS-SEC-1).
_ALLOWED_OUTPUT_MODULES = frozenset(
    {
        "transformers.modeling_outputs",
        "transformers.models.gpt2.modeling_gpt2",
    }
)


def _restore_structured_output(result: Any, metrics: Any) -> Any:
    """Rebuild the Hugging Face output object the worker reduced to a tensor.

    The worker sends a bare tensor plus a descriptor naming the class and field
    it came from, because KV and other fields stay server-side. Rebuilding the
    declared class here is what makes ordinary ``outputs.logits`` work instead of
    raising ``AttributeError`` on a raw tensor.

    Any uncertainty returns the payload unchanged: a wrong wrapper would be worse
    than an honest tensor.
    """
    if not isinstance(metrics, Mapping):
        return result

    descriptor = metrics.get("output_descriptor")
    if not isinstance(descriptor, Mapping):
        return result

    field = descriptor.get("payload_field")
    module_name = descriptor.get("output_module")
    class_name = descriptor.get("output_class")
    if not field or not module_name or not class_name:
        return result
    if module_name not in _ALLOWED_OUTPUT_MODULES:
        logger.debug(
            "Not reconstructing output class %s.%s: module is not allowlisted",
            module_name,
            class_name,
        )
        return result

    try:
        module = importlib.import_module(module_name)
        output_class = getattr(module, class_name)
        restored = output_class(**{field: result})
    except Exception as exc:
        logger.debug(
            "Could not reconstruct %s.%s from field %r: %s",
            module_name,
            class_name,
            field,
            exc,
        )
        return result

    withheld = descriptor.get("withheld_fields")
    if withheld:
        # Those fields read as None on the client by design: the worker owns
        # them (KV stays there for the scheduler). Recorded so the reason a
        # field is empty is discoverable rather than mysterious.
        logger.debug(
            "Worker withheld %s from the response; they are unset on the client",
            ", ".join(withheld),
        )
    return restored


_ABSOLUTE_NAMES: dict = {}


_INLINE = threading.local()
_STEP_PHASES = frozenset({'prefill', 'decode', 'llm_prefill', 'llm_decode'})


def _close_inline_loop(loop):
    from ...wire.owned_response import close_idle_connections

    close_idle_connections(loop)
    loop.close()


class _InlineLoopOwner:
    """Let thread-local teardown close the private loop and its idle sockets."""

    def __init__(self, loop):
        self.loop = loop
        weakref.finalize(self, _close_inline_loop, loop)


def _inline_eligible(model, model_id, hints) -> bool:
    """Whether this invocation may run on the caller's thread (the hot path only).

    The blocking bridge hands every call to a dedicated loop thread and back.
    On an idle client CPU those two wake-ups, plus running the SDK on a core
    that has dropped its clock, cost about 1.5 ms per call. The hot path - an
    already registered model, a connected coordinator, no session model-step
    client - touches no manager asyncio lock and no loop-bound state except
    the owned-response connection pool, which is keyed per loop. It runs on a
    private per-thread loop. Everything else (registration, connection setup,
    model-step sessions, lease renewal) stays on the bridge.
    """
    # Default on (decided 6 Dec 2026); DJINN_CLIENT_INLINE_LOOP=0 restores the
    # single-owner contract (every coordinator operation on the bridge thread).
    # See test_asplos_m0_wrapper_invocation for both contracts.
    if os.environ.get("DJINN_CLIENT_INLINE_LOOP", "1") == "0":
        return False
    if getattr(_INLINE, "driving", False):
        return False
    manager_module = sys.modules.get(__package__.rsplit(".", 2)[0] + ".core.enhanced_model_manager")
    manager = getattr(manager_module, "_global_manager", None) if manager_module else None
    if manager is None or getattr(manager, "coordinator", None) is None:
        return False
    try:
        fingerprint, _ = manager._compute_fingerprint(model, model_id=model_id)
    except Exception:
        return False
    if fingerprint not in manager.registered_models:
        return False
    merged = {}
    try:
        context = _lazy_module("...core.semantic_hints").get_hints_dict()
    except Exception:
        return False
    if context:
        merged.update(context)
    if hints:
        merged.update(hints)
    epoch = merged.get("epoch")
    if (merged.get("session_id") and type(epoch) is int and epoch >= 0
            and merged.get("execution_phase") in _STEP_PHASES):
        return False   # a model-step session client may be needed: bridge
    return True


def _run_inline(coroutine):
    """Drive one model invocation on a private loop owned by the calling thread.

    The application's running loop on this thread (an IPython kernel's, for
    instance) is set aside for the duration and restored after. That loop
    could not run meanwhile under the bridge either: its thread is blocked.
    On any exception, including KeyboardInterrupt, the private loop's tasks
    are cancelled and drained so nothing half-done resumes on a later call.
    """
    import asyncio
    owner = getattr(_INLINE, "owner", None)
    if owner is None or owner.loop.is_closed():
        owner = _INLINE.owner = _InlineLoopOwner(asyncio.new_event_loop())
    loop = owner.loop
    outer = asyncio.events._get_running_loop()
    asyncio.events._set_running_loop(None)
    _INLINE.driving = True
    try:
        return loop.run_until_complete(coroutine)
    except BaseException:
        pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            try:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except BaseException:
                pass
        raise
    finally:
        _INLINE.driving = False
        asyncio.events._set_running_loop(outer)


def _lazy_module(name: str):
    """Return the module ``name`` (relative to this package), importing on demand.

    These imports stay deferred to first use, as before, but a function-level
    relative ``from ... import`` re-resolved the package name through the
    import machinery on every forward (~4.5 us for the five below). The
    resolved absolute name is remembered; the module itself is still looked up
    in ``sys.modules`` on every call, exactly as an import statement would, and
    attributes are read from it at call time, so patching a function on its
    module keeps working.
    """
    absolute = _ABSOLUTE_NAMES.get(name)
    if absolute is None:
        absolute = importlib.util.resolve_name(name, __package__)
        _ABSOLUTE_NAMES[name] = absolute
    module = sys.modules.get(absolute)
    if module is None:
        module = importlib.import_module(absolute)
    return module


class DjinnModelWrapper(nn.Module):
    """
    Wraps a metadata-only ghost model.
    
    When called, delegates execution to remote server instead of local computation.
    Tracks model fingerprint for server-side caching.
    """
    
    def __init__(self, model: nn.Module, model_id: str):
        """
        Initialize wrapper around ghost model.
        
        Args:
            model: Metadata-only ghost model
            model_id: Hugging Face model identifier (e.g., "gpt2-xl")
        """
        super().__init__()
        self.model = model
        self.model_id = model_id
        
        # Track that this model should use remote execution
        self._is_ghost_model = True
        super().train(False)
        
        logger.info(f"🎭 Created ghost model wrapper for {model_id}")

    def register(self) -> str:
        """Explicitly register/warm the remote model without executing a session.

        Fleet barriers use this method instead of a throwaway one-token forward,
        so registration cannot create hidden KV or lifecycle state.
        """
        from ...backend.runtime.blocking_async_bridge import run_coroutine_blocking
        from ...core.enhanced_model_manager import get_model_manager

        manager = get_model_manager()
        return run_coroutine_blocking(
            manager.register_model(self.model, model_id=self.model_id)
        )
    
    def forward(self, *args, **kwargs):
        """Execute model on remote server."""
        if len(args) > 1:
            raise ModelInterceptionError(
                "Djinn ghost-model invocation accepts at most one positional "
                "argument; pass additional inputs by keyword"
            )
        if args and "input_ids" in kwargs:
            raise ModelInterceptionError(
                "Djinn ghost-model invocation received input_ids both positionally "
                "and by keyword"
            )

        # Convert args to dict format for remote execution
        inputs_dict = {}
        if len(args) > 0:
            inputs_dict["input_ids"] = args[0]
        inputs_dict.update(kwargs)

        # Any djinn.capture_activation / djinn.patch_activation context enclosing
        # this call. These are directives about the forward pass, not inputs to
        # it, so they travel in the request metadata rather than in inputs_dict.
        activation_patch = _lazy_module(".activation_patch")
        response_contract = _lazy_module(".response_contract")

        directives = activation_patch.pending_directives()
        # Any enclosing djinn.last_token_logits(). Captured before the call so the
        # response is checked against what this forward actually asked for.
        reduction = response_contract.requested_reduction()
        tier = response_contract.requested_exactness()

        hints = {}
        if directives:
            hints[activation_patch.DIRECTIVES_HINT_KEY] = directives
            # Inline patch sources ride as extra request tensors (D6b).
            inputs_dict.update(activation_patch.pending_values())
        if reduction:
            hints[response_contract.CONTRACT_HINT_KEY] = reduction
        if tier:
            hints[response_contract.EXACTNESS_HINT_KEY] = tier

        # Natural-path per-session KV: when this forward runs inside a stateful
        # djinn.session (session_id set) and the caller did not pin an execution
        # phase, derive it from the input geometry and attach it to the request
        # so the server's per-session KV manager (get_or_create/update_kv) runs
        # WITHOUT manual hint injection. Convention (matches the KV probe):
        # a multi-token input_ids is prefill; a single new token is decode.
        # Gated on session_id so stateless forwards are unaffected.
        try:
            _ctx = _lazy_module("...core.semantic_hints").get_current_hints()
            # V1 accepts hooks on ordinary forwards or explicit probes. An
            # inferred KV commit cannot publish the result of an intervention.
            if (_ctx is not None and _ctx.session_id and _ctx.phase is None
                    and not (directives and _ctx.epoch is not None)):
                _ids = inputs_dict.get("input_ids")
                if _ids is not None and getattr(_ids, "shape", None) is not None \
                        and len(_ids.shape) >= 1:
                    hints.setdefault(
                        "execution_phase",
                        "decode" if _ids.shape[-1] == 1 else "prefill",
                    )
        except Exception:
            # Phase derivation is best-effort; never fail a forward over it.
            pass

        hints = hints or None

        async def execute_remote():
            # Construct the manager on the bridge loop as well.  This keeps its
            # asyncio primitives and all subsequent operations on one owner.
            manager = _lazy_module("...core.enhanced_model_manager").get_model_manager()
            return await manager.execute_model(
                self.model,
                inputs_dict,
                model_id=self.model_id,
                hints=hints,
                return_metrics=True,
            )

        run_coroutine_blocking = _lazy_module(
            "...backend.runtime.blocking_async_bridge").run_coroutine_blocking

        if _inline_eligible(self.model, self.model_id, hints):
            result, metrics = _run_inline(execute_remote())
        else:
            result, metrics = run_coroutine_blocking(execute_remote())
        # Verify the response contract before anything reads the payload: a
        # silently unreduced (or unrequested-reduced) result changes what
        # outputs.logits means, and every check downstream would inherit that.
        response_contract.verify_response(metrics, reduction)
        response_contract.verify_exactness(metrics, tier)
        if directives:
            activation_patch.verify_patch_reads(directives, metrics)
            # Turn the worker's capture reports into handles before returning, so
            # capture.handle is usable as soon as the forward call returns.
            activation_patch.settle_captures(metrics)
            # Returned capture values (D6a) are split off before the output is
            # restored, so the caller sees the model output as usual.
            result = activation_patch.settle_returned_values(result, metrics)
        return _restore_structured_output(result, metrics)

    def generate(self, *args, **kwargs):
        """Fail closed until generation is routed through remote execution."""
        raise ModelInterceptionError(
            "Djinn ghost models do not yet support generate(); call the model "
            "through the supported remote forward path"
        )

    def train(self, mode: bool = True):
        """Keep the client wrapper consistent with server-side inference mode."""
        if mode:
            raise ModelInterceptionError(
                "Djinn ghost models are inference-only and cannot enter training mode"
            )
        return super().train(False)
    
    def to(self, *args, **kwargs):
        """Device movement (no-op for ghost models)."""
        # Ghost models are always on meta device
        # No actual device movement needed
        logger.debug(f"Ghost model {self.model_id} .to() called - no-op")
        return self
    
    def __getattr__(self, name: str) -> Any:
        """Delegate attribute access to wrapped model."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            model = super().__getattr__("model")
            return getattr(model, name)


@dataclass(frozen=True)
class HookInstallResult:
    """Outcome of installing the process-global loader hooks."""

    installed: bool
    installed_now: bool


@dataclass(frozen=True)
class _HookPatch:
    """Enough information to restore one class attribute without clobbering peers."""

    target: type
    attribute: str
    original_defined_on_target: bool
    original_descriptor: Any
    installed_descriptor: Any


class ModelLoaderInterceptor:
    """
    Intercepts HuggingFace model loading to create ghost models.
    
    Installation:
        interceptor = ModelLoaderInterceptor()
        interceptor.install_hooks()
    
    Installation is the explicit enablement boundary. After installation,
    calls to ``AutoModel.from_pretrained()`` create a ghost model or fail
    closed; they never silently fall back to downloading model weights locally.
    """
    
    def __init__(self):
        """Initialize an uninstalled interceptor."""
        self._patches: list[_HookPatch] = []
        self._hooked = False
        self._lock = threading.RLock()

    @property
    def hooks_installed(self) -> bool:
        """Whether every target still carries this interceptor's hook."""
        with self._lock:
            return self._hooked and all(
                inspect.getattr_static(patch.target, patch.attribute)
                is patch.installed_descriptor
                for patch in self._patches
            )
    
    def install_hooks(self) -> bool:
        """Patch HuggingFace transformers and report whether it succeeded."""
        with self._lock:
            if self._hooked:
                if self.hooks_installed:
                    return True
                logger.error(
                    "Hugging Face loader hooks were replaced after Djinn installed them"
                )
                return False

            try:
                from transformers import AutoModel, AutoModelForCausalLM
            except ImportError:
                logger.warning(
                    "transformers library not found - model loader interception unavailable"
                )
                return False

            targets = (
                (AutoModel, None, "transformers.AutoModel", False),
                (
                    AutoModelForCausalLM,
                    "causal-lm",
                    "transformers.AutoModelForCausalLM",
                    True,
                ),
            )
            applied: list[_HookPatch] = []
            try:
                for target, task, model_class_name, supported in targets:
                    attribute = "from_pretrained"
                    original_descriptor = inspect.getattr_static(target, attribute)
                    installed_descriptor = self._patched_from_pretrained(
                        target.from_pretrained,
                        task=task,
                        model_class_name=model_class_name,
                        supported=supported,
                    )
                    patch = _HookPatch(
                        target=target,
                        attribute=attribute,
                        original_defined_on_target=attribute in target.__dict__,
                        original_descriptor=original_descriptor,
                        installed_descriptor=installed_descriptor,
                    )
                    setattr(target, attribute, installed_descriptor)
                    applied.append(patch)
            except Exception:
                for patch in reversed(applied):
                    self._restore_patch(patch, require_ownership=True)
                raise

            self._patches = applied
            self._hooked = True
            logger.info("Ghost Model Interception hooks installed")
            return True

    def _patched_from_pretrained(
        self,
        original,
        *,
        task: Optional[str],
        model_class_name: str,
        supported: bool,
    ):
        """Create a descriptor-compatible, fail-closed ``from_pretrained`` hook."""

        @wraps(original)
        def from_pretrained_hook(
            _bound_model_class,
            pretrained_model_name_or_path=None,
            *model_args,
            **kwargs,
        ):
            """
            Intercepts HuggingFace model loading.
            
            Flow:
            1. Load model configuration only
            2. Create a metadata-only ghost model
            3. Return a wrapper carrying the public model identity

            Hook installation is explicit, so a failure must not invoke the
            original weight-loading method. That would unexpectedly download
            model contents into a CPU-only client.
            """

            model_id = pretrained_model_name_or_path
            logger.info("Intercepting model load: %s", model_id)

            try:
                if not isinstance(model_id, str) or not model_id:
                    raise ModelInterceptionError(
                        "Intercepted model identifiers must be non-empty Hub ID strings"
                    )
                if os.path.exists(model_id):
                    raise ModelInterceptionError(
                        "Client-local model paths are not supported by remote interception: "
                        f"{model_id!r}"
                    )
                if not supported:
                    raise ModelInterceptionError(
                        f"{model_class_name} is intercepted to prevent a local weight "
                        "load, but its remote semantics are not yet supported"
                    )
                if model_args:
                    raise ModelInterceptionError(
                        f"Positional model arguments are unsupported for intercepted model "
                        f"{model_id!r}"
                    )

                config = kwargs.pop("config", None)
                if config is not None:
                    raise ModelInterceptionError(
                        f"Unsupported from_pretrained options for intercepted model "
                        f"{model_id!r}: config"
                    )
                # A pinned revision is content-identifying, and pinning one is the
                # documented mitigation for the single aliasing case a ghost
                # cannot detect client-side: one public name, same architecture
                # and parameter signature, different weight values. Accept it and
                # fold it into identity instead of rejecting it.
                revision = kwargs.pop("revision", None)
                if revision is not None and (
                    not isinstance(revision, str) or not revision.strip()
                ):
                    raise ModelInterceptionError(
                        f"revision for intercepted model {model_id!r} must be a "
                        "non-empty string"
                    )
                unsupported = self._unsupported_loader_options(kwargs)
                if unsupported:
                    raise ModelInterceptionError(
                        f"Unsupported from_pretrained options for intercepted model "
                        f"{model_id!r}: {', '.join(unsupported)}"
                    )

                # Create config for ghost model
                if config is None:
                    try:
                        from transformers import AutoConfig

                        # Resolve the config at the same revision, so config and
                        # weights can never describe different checkpoints.
                        config = AutoConfig.from_pretrained(
                            model_id, revision=revision
                        )
                        logger.debug(
                            "Loaded config for %s at revision %r", model_id, revision
                        )
                    except Exception as exc:
                        logger.error("Failed to load config for %s: %s", model_id, exc)
                        raise ModelInterceptionError(
                            "Failed to load configuration for intercepted model "
                            f"{model_id!r}"
                        ) from exc

                try:
                    from ...core.ghost_loader import create_hf_ghost_model

                    config_dict = self._config_to_dict(config)
                    ghost_model = create_hf_ghost_model(
                        model_id,
                        task=task,
                        config_dict=config_dict,
                        revision=revision,
                    )
                    ghost_model.config = config
                    ghost_model._djinn_ghost_metadata["model_class"] = model_class_name
                    ghost_model._djinn_ghost_metadata["descriptor"][
                        "model_class"
                    ] = model_class_name
                    logger.info("Created metadata-only ghost model for %s", model_id)
                except Exception as exc:
                    logger.error("Failed to create ghost model: %s", exc)
                    raise ModelInterceptionError(
                        f"Failed to create ghost model for {model_id!r}"
                    ) from exc

                return DjinnModelWrapper(model=ghost_model, model_id=model_id)

            except Exception as exc:
                logger.error("Ghost model interception failed: %s", exc)
                if isinstance(exc, ModelInterceptionError):
                    raise
                raise ModelInterceptionError(
                    f"Failed to intercept model load for {model_id!r}"
                ) from exc

        return classmethod(from_pretrained_hook)

    @staticmethod
    def _unsupported_loader_options(kwargs: dict[str, Any]) -> list[str]:
        """Reject options whose semantics cannot be honored by the remote loader."""
        ignorable_defaults = {
            "cache_dir": (None,),
            "force_download": (False, None),
            "local_files_only": (False, None),
            "proxies": (None,),
            "resume_download": (False, None),
            # "revision" is not listed: it is popped and validated before this
            # check because a pinned revision is supported and identity-bearing.
            "subfolder": ("", None),
            "token": (None, False),
            "trust_remote_code": (False, None),
            "use_auth_token": (None, False),
        }
        return sorted(
            name
            for name, value in kwargs.items()
            if name not in ignorable_defaults
            or value not in ignorable_defaults[name]
        )

    @staticmethod
    def _config_to_dict(config: Any) -> dict[str, Any]:
        """Return a JSON-safe configuration for the registration descriptor."""
        if hasattr(config, "to_dict"):
            config_dict = config.to_dict()
        elif isinstance(config, Mapping):
            config_dict = dict(config)
        else:
            raise TypeError("model config must provide to_dict() or be a mapping")
        if not isinstance(config_dict, dict):
            raise TypeError("model config to_dict() must return a dictionary")
        json.dumps(config_dict, sort_keys=True)
        return config_dict

    @staticmethod
    def _restore_patch(patch: _HookPatch, *, require_ownership: bool) -> bool:
        try:
            current = inspect.getattr_static(patch.target, patch.attribute)
        except AttributeError:
            current = None
        if require_ownership and current is not patch.installed_descriptor:
            logger.warning(
                "Not restoring %s.%s because another component replaced Djinn's hook",
                patch.target.__name__,
                patch.attribute,
            )
            return False
        if patch.original_defined_on_target:
            setattr(patch.target, patch.attribute, patch.original_descriptor)
        else:
            delattr(patch.target, patch.attribute)
        return True

    def uninstall_hooks(self) -> bool:
        """Restore owned model-loading descriptors exactly and idempotently."""
        with self._lock:
            if not self._hooked:
                return True

            restored = True
            for patch in reversed(self._patches):
                patch_restored = self._restore_patch(
                    patch, require_ownership=True
                )
                restored = patch_restored and restored
            self._hooked = False
            self._patches = []
            logger.info("Ghost Model Interception hooks removed")
            return restored


# Global interceptor instance
_global_interceptor: Optional[ModelLoaderInterceptor] = None
_global_interceptor_lock = threading.RLock()


def install_model_loader_hooks_with_status() -> HookInstallResult:
    """Install global hooks and report whether this call changed process state."""
    global _global_interceptor

    with _global_interceptor_lock:
        if _global_interceptor is None:
            _global_interceptor = ModelLoaderInterceptor()
        if _global_interceptor.hooks_installed:
            return HookInstallResult(installed=True, installed_now=False)
        installed = _global_interceptor.install_hooks()
        return HookInstallResult(installed=installed, installed_now=installed)


def install_model_loader_hooks() -> bool:
    """Install ghost model interception hooks globally."""
    return install_model_loader_hooks_with_status().installed


def uninstall_model_loader_hooks() -> bool:
    """Uninstall ghost model interception hooks."""
    with _global_interceptor_lock:
        if _global_interceptor is None:
            return True
        return _global_interceptor.uninstall_hooks()
