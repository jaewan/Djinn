"""Pure tensor program matching one pinned GPT-2 MLP plus residual add."""

import math


def mlp_residual(torch, x, c_fc_weight, c_fc_bias, c_proj_weight, c_proj_bias):
    """Execute GPT-2's Conv1D/NewGELU/Conv1D path from explicit state."""
    shape = tuple(x.shape)
    flat = x.view(-1, shape[-1])
    hidden = torch.addmm(c_fc_bias, flat, c_fc_weight)
    hidden = 0.5 * hidden * (
        1.0
        + torch.tanh(
            math.sqrt(2.0 / math.pi)
            * (hidden + 0.044715 * torch.pow(hidden, 3.0))
        )
    )
    projected = torch.addmm(c_proj_bias, hidden, c_proj_weight).view(shape)
    return x + projected


def stacked_mlp_residual(torch, x, *state):
    """Compose one or more explicit-state MLP residual blocks."""
    if not state or len(state) % 4:
        raise ValueError("each MLP block requires four state tensors")
    for offset in range(0, len(state), 4):
        x = mlp_residual(torch, x, *state[offset:offset + 4])
    return x
