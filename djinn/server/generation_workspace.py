"""Known logits-allocation floor for the pinned FP16 Qwen generation path.

This is NOT a total forward-workspace predictor or a calibrated safe budget.
The caller must retain its phase high-water and safety margin, for example::

    required = max(controller.workspace_bytes(phase),
                   generation_workspace_floor(model, inputs, params) or 0)

The check and launch must share the existing GPU execution guard. A returned
floor does not certify that the request fits. Attention, hidden states, KV
growth/reallocation, earlier live outputs, allocator fragmentation, and model
placement are outside this lower bound. In particular, do not add a guessed
whole KV image: an existing cached prefix is already reflected in live memory.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

import torch


def generation_workspace_floor(model, inputs, generation_params) -> Optional[int]:
    """Return known additional logits bytes, or None outside the supported scope.

Pinned Qwen2 4.44.2 projects the head in FP16, then allocates an FP32 copy while
the FP16 result is still live. Thus one projection requires at least
``positions * vocabulary * (2 + 4)`` bytes. Default/full generation projects
all incoming positions on its first forward, including for G>=2. The validated
opt-in fixed-budget G>=2 path projects one position; G1 and EOS stopping retain
the full first forward's response and therefore its full allocation floor.

Incoming positions mean the actual query/suffix length, not cached-prefix
length. This routine inspects metadata only: no model execution, tensor-value
reads, CUDA query, allocation, or KV traversal. Unknown modes are rejected by
the shared mode parser. Unsupported models, dtypes, sources, and input shapes
return None, which means unknown rather than zero workspace or permission to
reduce the controller's existing requirement.
"""
    if not isinstance(inputs, Mapping) or not isinstance(generation_params, Mapping):
        return None

    from .generation_projection import (
        QWEN2_LAST_POSITION_V1,
        generation_projection_mode,
        projection_first_full_reason,
        validate_qwen2_projection_model,
    )

    mode = generation_projection_mode(generation_params)
    try:
        validate_qwen2_projection_model(model)
    except (TypeError, ValueError):
        return None

    # FP32 .float() can alias its input, so six bytes per element would not be
    # a valid lower bound there. Other serving dtypes are not selected here.
    weight = model.lm_head.weight
    if weight.dtype != torch.float16 or weight.ndim != 2 or weight.shape[0] <= 0:
        return None

    input_ids = inputs.get("input_ids")
    if not (
        torch.is_tensor(input_ids)
        and input_ids.ndim == 2
        and input_ids.shape[0] == 1
        and input_ids.shape[1] > 0
        and input_ids.dtype in (torch.int64, torch.int32)
    ):
        return None
    if any(inputs.get(key) is not None for key in ("attention_mask", "position_ids", "cache_position")):
        return None

    positions = int(input_ids.shape[1])
    budget = generation_params.get("max_new_tokens", 50)
    # Uncertain/invalid budgets never select a smaller floor. The generation
    # path owns option validation; this helper does not grant extra support.
    narrow = (
        mode == QWEN2_LAST_POSITION_V1
        and type(budget) is int
        and budget >= 2
        and not generation_params.get("do_sample", False)
        and projection_first_full_reason(generation_params) is None
    )
    projected_positions = 1 if narrow else positions
    vocabulary = int(weight.shape[0])  # The actual Linear weight sets output width.
    return projected_positions * vocabulary * (2 + 4)
