"""Read-only positional grids for the pinned single-image SAM 2.1 FP32 predictor."""
import uuid

import torch


class ModelPositions:
    def __init__(self, module):
        from sam2.modeling.position_encoding import PositionEmbeddingSine

        if type(module) is not PositionEmbeddingSine or module.training:
            raise ValueError("expected the inference image neck's sine position encoder")
        self.scope = uuid.uuid4().hex
        self.by_name = {}
        self.names = {}
        by_shape = {}
        for shape, position in module.cache.items():
            if position.dtype != torch.float32 or position.device.type != "cuda":
                continue
            # Match repeat(1,1,1,1)'s contiguous NCHW layout. Retire the old
            # backing in the module itself so the model pays only once per shape.
            base = position.contiguous()
            module.cache[shape] = base
            grid = base.unsqueeze(0)
            name = f"{shape[0]}x{shape[1]}"
            self.by_name[name] = grid
            self.names[id(grid)] = name
            by_shape[shape] = grid
        if not by_shape:
            raise ValueError("expected the qualified predictor's warmed CUDA grids")
        original = module.forward

        def forward(features):
            grid = by_shape.get(tuple(features.shape[-2:]))
            if (grid is not None and features.shape[0] == 1 and features.device == grid.device
                    and features.dtype == grid.dtype and not torch.is_grad_enabled()):
                return grid
            return original(features)

        module.forward = forward

    def resolve(self, scope, name):
        if scope != self.scope or name not in self.by_name:
            raise ValueError("unknown model position reference")
        return self.by_name[name]
