"""Captured functional transition for the pinned PyTorch word-LM application."""

from __future__ import annotations

import torch
from torch.func import functional_call


_MODEL = None
_CRITERION = None
_PARAMETER_NAMES: tuple[str, ...] = ()
_LR = 0.0
_CLIP = 0.0


def configure_word_lm_transition(model, criterion, parameter_names, *, lr, clip) -> None:
    global _MODEL, _CRITERION, _PARAMETER_NAMES, _LR, _CLIP
    _MODEL = model
    _CRITERION = criterion
    _PARAMETER_NAMES = tuple(parameter_names)
    _LR = float(lr)
    _CLIP = float(clip)


def word_lm_storage_step(*args):
    """Forward, backward, clipped SGD, and hidden publication as one ATen graph."""
    count = len(_PARAMETER_NAMES)
    parameters = args[:count]
    hidden, cell, data, target = args[count:]
    output, (next_hidden, next_cell) = functional_call(
        _MODEL,
        {name: parameter for name, parameter in zip(_PARAMETER_NAMES, parameters)},
        (data, (hidden, cell)),
        strict=False,
    )
    loss = _CRITERION(output, target)
    gradients = torch.autograd.grad(loss, parameters)
    norms = torch.stack([torch.linalg.vector_norm(gradient, 2) for gradient in gradients])
    total_norm = torch.linalg.vector_norm(norms, 2)
    scale = torch.clamp(_CLIP / (total_norm + 1e-6), max=1.0)
    for parameter, gradient in zip(parameters, gradients):
        parameter.detach().add_(gradient * scale, alpha=-_LR)
    hidden.copy_(next_hidden)
    cell.copy_(next_cell)
    # Loss is the only value payload. The parameter is returned as a resident
    # descriptor so the endpoint also proves that authoritative Data did not egress.
    return loss.detach(), parameters[0]


__all__ = ["configure_word_lm_transition", "word_lm_storage_step"]
