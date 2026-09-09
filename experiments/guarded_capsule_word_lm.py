"""Native word-LM transaction body for the H-GSC1 application gate.

Unlike ``word_lm_storagegraph_transition.py``, this is not a functional rewrite
and does not replace the module's Parameters.  The resident module executes its
ordinary forward/backward path, including cuDNN, inside a private capsule slot.
"""

from __future__ import annotations

import torch


def word_lm_native_transaction(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
    data: torch.Tensor,
    target: torch.Tensor,
    *,
    learning_rate: float = 20.0,
    clip: float = 0.25,
) -> torch.Tensor:
    model.zero_grad(set_to_none=True)
    output, (next_hidden, next_cell) = model(
        data, (state["hidden"], state["cell"]),
    )
    loss = torch.nn.functional.nll_loss(output, target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(parameter.grad, alpha=-learning_rate)
        state["hidden"].copy_(next_hidden.detach())
        state["cell"].copy_(next_cell.detach())
    return loss.detach()


__all__ = ["word_lm_native_transaction"]
