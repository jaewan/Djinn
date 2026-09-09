"""Opt-in, instance-local head-projection diagnostic for HF Qwen2 4.44.2.

This is a pilot adapter, not a runtime change or a performance qualification.
It runs the real ``run_generation_loop`` and temporarily slices only the input
to ``lm_head``. The decoder still processes every input position and owns all
cache updates. Nothing clones, restores, or rebinds cache tensors or weights.

The returned generation contract matters: G1 returns [1, input_length, vocab]
logits, whereas a later decode step returns [1, 1, vocab]. Consequently the
first projection stays full for G1 and whenever ``stop_on_eos`` is enabled
(which may terminate at G1). Those cases obtain no prefill projection saving.
No output key, generation option, or logits dtype is changed. With G>=2 and
EOS stopping disabled, earlier logits are narrowed before the head; the final
step already has one position in the ordinary path.

Changing the matrix multiplication shape can change floating-point rounding,
including the winning token near a tie. CPU tolerance checks cannot qualify
GPU bit identity, speed, or capacity. Compare actual generated IDs and every
final-position vector on the target GPU before drawing those conclusions.

Usage (the context allows exactly one generation request)::

    with qwen2_final_position_projection(model, params, enabled=True) as run:
        result = run.run(inputs)
        diagnostics = run.stats.as_dict()

Only ``run.run`` may call the adapted model inside an enabled context; direct
ordinary forwards are refused before the decoder runs. Outside the context,
ordinary forward behavior is unchanged. The caller must serialize use of this
model and its head for the context's lifetime; this is not a serving adapter.
Cleanup removes only this adapter's hooks, even on failure. A decoder/head
failure can still mutate a caller-owned DynamicCache exactly as an ordinary
failed forward can; hook cleanup is not a cache transaction or rollback.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterator, Mapping, Optional

import torch
import transformers
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

from djinn.server.hybrid_executor import run_generation_loop


PINNED_TRANSFORMERS_VERSION = "4.44.2"
_CONTEXT_ATTRIBUTE = "_quick_pilot_final_projection_context"


@dataclass
class ProjectionStats:
    """Host-only counts of attempted head calls, without retained tensors."""

    enabled: bool
    first_full_reason: Optional[str]
    head_calls: int = 0
    full_projection_calls: int = 0
    final_projection_calls: int = 0
    input_positions: int = 0
    projected_positions: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class _ProjectionRun:
    def __init__(self, model, params: Mapping[str, Any], enabled: bool):
        self._model = model
        self._params = dict(params)
        reason = "disabled" if not enabled else None
        if enabled and self._params.get("max_new_tokens", 50) == 1:
            reason = "G1 returns full input-position logits"
        elif enabled and bool(self._params.get("stop_on_eos", False)):
            reason = "EOS stopping can return full input-position logits at G1"
        self.stats = ProjectionStats(enabled=enabled, first_full_reason=reason)
        self._active = False
        self._running = False
        self._used = False
        self._inside_forward = False
        self._forward_calls = 0

    def run(self, gpu_inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self._active:
            raise RuntimeError("projection run requires an active context")
        if self._used:
            raise RuntimeError("projection context accepts exactly one generation request")
        self._used = True
        self._running = True
        try:
            return run_generation_loop(self._model, gpu_inputs, self._params)
        finally:
            self._running = False
            self._inside_forward = False

    def _before_model(self, model, args, kwargs):
        if not self._running:
            raise RuntimeError("enabled projection context only accepts its run.run generation call")
        if model.training or torch.is_grad_enabled():
            raise ValueError("projection diagnostic requires eval mode and no_grad generation")
        expected = {"input_ids", "past_key_values", "use_cache", "return_dict"}
        if args or set(kwargs) != expected or kwargs["use_cache"] is not True or kwargs["return_dict"] is not True:
            raise ValueError("projection diagnostic accepts only the run_generation_loop forward contract")
        if self._inside_forward:
            raise RuntimeError("recursive or concurrent projection forwards are unsupported")
        self._inside_forward = True
        self._forward_calls += 1

    def _after_model(self, model, args, kwargs, output):
        self._inside_forward = False

    def _before_head(self, head, args, kwargs):
        if not self._inside_forward or not self._running:
            raise RuntimeError("projection head called outside its generation forward")
        if len(args) != 1 or kwargs:
            raise ValueError("projection diagnostic requires the ordinary Qwen2 head call")
        hidden = args[0]
        if not torch.is_tensor(hidden) or hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[1] == 0:
            raise ValueError("projection diagnostic requires [1, nonempty_positions, hidden] head input")
        positions = int(hidden.shape[1])
        preserve_first = self._forward_calls == 1 and self.stats.first_full_reason is not None
        narrow = positions > 1 and not preserve_first
        projected = 1 if narrow else positions
        self.stats.head_calls += 1
        self.stats.input_positions += positions
        self.stats.projected_positions += projected
        if narrow:
            self.stats.final_projection_calls += 1
            return (hidden[:, -1:, :],), kwargs
        self.stats.full_projection_calls += 1
        return None


def _validate_model(model) -> None:
    if transformers.__version__ != PINNED_TRANSFORMERS_VERSION:
        raise ValueError("projection diagnostic requires transformers==4.44.2")
    if type(model) is not Qwen2ForCausalLM:
        raise TypeError("projection diagnostic requires exact Qwen2ForCausalLM, without a subclass or wrapper")
    if getattr(model.forward, "__func__", None) is not Qwen2ForCausalLM.forward:
        raise TypeError("projection diagnostic requires the ordinary Qwen2 forward")
    if type(model.lm_head) is not torch.nn.Linear or getattr(model.lm_head.forward, "__func__", None) is not torch.nn.Linear.forward:
        raise TypeError("projection diagnostic requires the ordinary nn.Linear lm_head")
    if model.training:
        raise ValueError("projection diagnostic requires eval mode")
    if _CONTEXT_ATTRIBUTE in model.__dict__:
        raise RuntimeError("nested projection contexts for the same model are unsupported")


@contextmanager
def qwen2_final_position_projection(
    model, generation_params: Mapping[str, Any], *, enabled: bool = False
) -> Iterator[_ProjectionRun]:
    """Yield a single-use generation runner and restore its local hooks on exit.

    ``enabled=False`` is an untouched delegate, including for non-Qwen models.
    Enabling this requires the exact pinned class and ordinary linear head.
    No class/global method is replaced. Existing hooks and parameter aliases
    are preserved, but concurrent calls or modifications are out of scope.
    """
    if type(enabled) is not bool:
        raise TypeError("enabled must be an explicit bool")
    run = _ProjectionRun(model, generation_params, enabled)
    if not enabled:
        run._active = True
        try:
            yield run
        finally:
            run._active = False
        return

    _validate_model(model)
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


def run_generation_with_projection(
    model,
    gpu_inputs: Dict[str, Any],
    generation_params: Mapping[str, Any],
    *,
    enabled: bool = False,
) -> Dict[str, Any]:
    """Return the original generation dictionary; opt in with enabled=True."""
    with qwen2_final_position_projection(model, generation_params, enabled=enabled) as run:
        return run.run(gpu_inputs)
