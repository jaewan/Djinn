"""Explicit, scoped vocabulary-head projection for greedy Qwen2 generation.

Absent/``full`` mode delegates to the existing generation loop unchanged.
``qwen2_last_position_v1`` is opt-in and requires the pinned HF 4.44.2 Qwen2
implementation. It slices only the head input; the decoder and its cache still
process every input position. Changing the GEMM shape can change rounding and,
near a tie, the selected token. This is not a promise of numerical equivalence
for unqualified models, shapes, or devices.

G1 returns all input-position logits in the existing generation contract. The
first head call therefore stays full for G1 and for EOS-stopping requests,
which may also end at G1. Their prefill head is not optimized. Later generation
steps already have one position. Ordinary forwards outside the scope and all
existing output fields retain their behavior; only opt-in results receive
tensor-free ``generation_projection`` diagnostics.

The caller must hold the process-wide GPU execution guard throughout this
function. Hooks are instance-local and removed on every exit, including partial
installation and forward failures. No weights or caller-owned caches are
cloned/rebound. A failed decoder/head may have updated a DynamicCache, just as
in the ordinary path: hook restoration is not a cache rollback.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterator, Mapping, Optional

import torch


FULL_PROJECTION = "full"
QWEN2_LAST_POSITION_V1 = "qwen2_last_position_v1"
PINNED_TRANSFORMERS_VERSION = "4.44.2"
_CONTEXT_ATTRIBUTE = "_djinn_generation_projection_context"


def generation_projection_mode(generation_params: Mapping[str, Any]) -> str:
    """Validate the request mode without importing a model implementation."""
    mode = generation_params.get("generation_projection", FULL_PROJECTION)
    if type(mode) is not str or mode not in (FULL_PROJECTION, QWEN2_LAST_POSITION_V1):
        raise ValueError(
            "GENERATION_PROJECTION_UNSUPPORTED: generation_projection must be "
            "'full' or 'qwen2_last_position_v1'"
        )
    return mode


def projection_first_full_reason(generation_params: Mapping[str, Any]) -> Optional[str]:
    """Whether the first projection must retain all returned logit positions.

    This describes opt-in mode's bypass rule. It does not validate a request's
    other generation options, which remain the generation loop's responsibility.
    """
    if generation_params.get("max_new_tokens", 50) == 1:
        return "G1 returns full input-position logits"
    if bool(generation_params.get("stop_on_eos", False)):
        return "EOS stopping can return full input-position logits at G1"
    return None


def validate_qwen2_projection_model(model) -> None:
    """Require the exact supported class and unmodified forward/head methods."""
    # The default path must not acquire a transformers dependency or import the
    # Qwen implementation merely because this module is imported by the server.
    import transformers
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    if transformers.__version__ != PINNED_TRANSFORMERS_VERSION:
        raise ValueError("GENERATION_PROJECTION_UNSUPPORTED: requires transformers==4.44.2")
    if type(model) is not Qwen2ForCausalLM:
        raise TypeError("GENERATION_PROJECTION_UNSUPPORTED: requires exact Qwen2ForCausalLM")
    if getattr(model.forward, "__func__", None) is not Qwen2ForCausalLM.forward:
        raise TypeError("GENERATION_PROJECTION_UNSUPPORTED: requires the ordinary Qwen2 forward")
    if (type(model.lm_head) is not torch.nn.Linear
            or getattr(model.lm_head.forward, "__func__", None) is not torch.nn.Linear.forward):
        raise TypeError("GENERATION_PROJECTION_UNSUPPORTED: requires the ordinary nn.Linear lm_head")
    if model.training:
        raise ValueError("GENERATION_PROJECTION_UNSUPPORTED: requires eval mode")
    if _CONTEXT_ATTRIBUTE in model.__dict__:
        raise RuntimeError("nested generation projection contexts are unsupported")


def validate_generation_projection_request(model, generation_params: Mapping[str, Any]) -> str:
    """Validate opt-in eligibility before the model can change its cache."""
    mode = generation_projection_mode(generation_params)
    if mode == QWEN2_LAST_POSITION_V1:
        if bool(generation_params.get("do_sample", False)):
            raise ValueError("GENERATION_PROJECTION_UNSUPPORTED: opt-in projection requires greedy generation")
        validate_qwen2_projection_model(model)
    return mode


@dataclass
class _ProjectionStats:
    """Host-only counters of attempted head calls, without retained tensors."""

    first_full_reason: Optional[str]
    schema: str = "generation-projection/1"
    mode: str = QWEN2_LAST_POSITION_V1
    enabled: bool = True
    head_calls: int = 0
    full_projection_calls: int = 0
    final_projection_calls: int = 0
    input_positions: int = 0
    projected_positions: int = 0


class _ProjectionRun:
    def __init__(self, model, generation_params: Mapping[str, Any]):
        self._model = model
        self._params = dict(generation_params)
        self.stats = _ProjectionStats(projection_first_full_reason(self._params))
        self._active = False
        self._running = False
        self._used = False
        self._inside_forward = False
        self._forward_calls = 0

    def run(self, gpu_inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self._active:
            raise RuntimeError("generation projection run requires an active context")
        if self._used:
            raise RuntimeError("generation projection context accepts exactly one request")
        self._used = True
        self._running = True
        try:
            # HybridExecutor calls this module, so importing the real loop here
            # avoids a circular import and preserves one generation algorithm.
            from .hybrid_executor import run_generation_loop

            return run_generation_loop(self._model, gpu_inputs, self._params)
        finally:
            self._running = False
            self._inside_forward = False

    def _before_model(self, model, args, kwargs):
        if not self._running:
            raise RuntimeError("generation projection context only accepts its own generation call")
        if model.training or torch.is_grad_enabled():
            raise ValueError("generation projection requires eval mode and no_grad generation")
        expected = {"input_ids", "past_key_values", "use_cache", "return_dict"}
        if (args or set(kwargs) != expected or kwargs["use_cache"] is not True
                or kwargs["return_dict"] is not True):
            raise ValueError("generation projection requires the run_generation_loop forward contract")
        if self._inside_forward:
            raise RuntimeError("recursive or concurrent generation projection forwards are unsupported")
        self._inside_forward = True
        self._forward_calls += 1

    def _after_model(self, model, args, kwargs, output):
        self._inside_forward = False

    def _before_head(self, head, args, kwargs):
        if not self._inside_forward or not self._running:
            raise RuntimeError("projection head called outside its generation forward")
        if len(args) != 1 or kwargs:
            raise ValueError("generation projection requires the ordinary Qwen2 head call")
        hidden = args[0]
        if (not torch.is_tensor(hidden) or hidden.ndim != 3
                or hidden.shape[0] != 1 or hidden.shape[1] == 0):
            raise ValueError("generation projection requires [1, nonempty_positions, hidden] head input")
        positions = int(hidden.shape[1])
        preserve_first = self._forward_calls == 1 and self.stats.first_full_reason is not None
        narrow = positions > 1 and not preserve_first
        self.stats.head_calls += 1
        self.stats.input_positions += positions
        self.stats.projected_positions += 1 if narrow else positions
        if narrow:
            self.stats.final_projection_calls += 1
            return (hidden[:, -1:, :],), kwargs
        self.stats.full_projection_calls += 1
        return None


@contextmanager
def _qwen2_projection_scope(model, generation_params: Mapping[str, Any]) -> Iterator[_ProjectionRun]:
    if validate_generation_projection_request(model, generation_params) != QWEN2_LAST_POSITION_V1:
        raise ValueError("generation projection scope requires explicit opt-in mode")
    run = _ProjectionRun(model, generation_params)
    handles = []
    model.__dict__[_CONTEXT_ATTRIBUTE] = run
    try:
        handles.append(model.register_forward_pre_hook(run._before_model, with_kwargs=True, prepend=True))
        handles.append(model.lm_head.register_forward_pre_hook(run._before_head, with_kwargs=True))
        handles.append(model.register_forward_hook(run._after_model, with_kwargs=True, always_call=True))
        run._active = True
        yield run
    finally:
        run._active = False
        run._running = False
        run._inside_forward = False
        for handle in reversed(handles):
            handle.remove()
        if model.__dict__.get(_CONTEXT_ATTRIBUTE) is run:
            del model.__dict__[_CONTEXT_ATTRIBUTE]


def _run_generation_with_projection_impl(
    model,
    gpu_inputs: Dict[str, Any],
    generation_params: Mapping[str, Any],
) -> Dict[str, Any]:
    """Run generation; add tensor-free diagnostics only for explicit opt-in."""
    if generation_projection_mode(generation_params) == FULL_PROJECTION:
        from .hybrid_executor import run_generation_loop

        return run_generation_loop(model, gpu_inputs, generation_params)
    with _qwen2_projection_scope(model, generation_params) as run:
        result = run.run(gpu_inputs)
        diagnostics = asdict(run.stats)
    result["generation_projection"] = diagnostics
    return result


def run_generation_with_projection(model, gpu_inputs, generation_params):
    from .qwen2_native_gqa import native_gqa_scope
    with native_gqa_scope(model):
        return _run_generation_with_projection_impl(model, gpu_inputs, generation_params)
