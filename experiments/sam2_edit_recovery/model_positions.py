"""Read-only positional grids for the pinned single-image SAM 2.1 FP32 predictor."""
import uuid
import weakref

import torch


class PositionSchemaError(ValueError):
    """State cannot be represented under this model generation's SAM schema."""


def storage_span(tensor):
    # A DLPack alias can have a distinct StorageImpl and start inside the grid.
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    return tensor.device, start, start + storage.nbytes()


class ModelPositions:
    def __init__(self, module):
        from sam2.modeling.position_encoding import PositionEmbeddingSine

        if type(module) is not PositionEmbeddingSine or module.training:
            raise ValueError("expected the inference image neck's sine position encoder")
        self.scope = uuid.uuid4().hex
        self.omit_cached_positions = False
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
        self.storage_spans = tuple(storage_span(grid) for grid in by_shape.values())
        # The module owns this override. A bound fallback would keep the
        # retired predictor's cache alive until cyclic garbage collection.
        original = type(module).forward
        self.module_ref = module_ref = weakref.ref(module)

        def forward(features):
            grid = by_shape.get(tuple(features.shape[-2:]))
            if (grid is not None and features.shape[0] == 1 and features.device == grid.device
                    and features.dtype == grid.dtype and not torch.is_grad_enabled()):
                return grid
            return original(module_ref(), features)

        module.forward = forward

    def for_weight_generation(self):
        """Use this slot's immutable sine grids under a fresh logical scope."""
        import copy
        result = copy.copy(self)
        result.scope = uuid.uuid4().hex
        return result

    def resolve(self, scope, name):
        if scope != self.scope or name not in self.by_name:
            raise PositionSchemaError("unknown model position reference")
        return self.by_name[name]

    def aliases_grid(self, tensor):
        device, start, stop = storage_span(tensor)
        return start < stop and any(device == other and low < stop and start < high
                                    for other, low, high in self.storage_spans)

    def cached_grids(self, features):
        if type(features) is not list or len(features) != 3:
            raise PositionSchemaError("unexpected SAM feature pyramid")
        grids = []
        for feature in features:
            if not torch.is_tensor(feature) or feature.ndim != 4 or feature.shape[0] != 1:
                raise PositionSchemaError("unexpected SAM feature layout")
            height, width = feature.shape[-2:]
            grid = self.resolve(self.scope, f"{height}x{width}")
            if feature.device != grid.device or feature.dtype != grid.dtype:
                raise PositionSchemaError("incompatible SAM feature placement or dtype")
            grids.append(grid)
        return grids


def project_cached_positions(state, positions, *, restore):
    """Omit/rebuild the fixed SAM cache field on copies of its container path."""
    if not isinstance(state, dict) or not isinstance(state.get("cached_features"), dict):
        raise PositionSchemaError("expected SAM cached_features")
    cache = state["cached_features"].copy()
    for frame, entry in cache.items():
        if (type(frame) is not int or type(entry) is not tuple or len(entry) != 2
                or not isinstance(entry[1], dict)):
            raise PositionSchemaError("unexpected SAM cache entry")
        image, backbone = entry
        grids = positions.cached_grids(backbone.get("backbone_fpn"))
        field = backbone.get("vision_pos_enc")
        if restore:
            if type(field) is not list or field:
                raise PositionSchemaError("expected omitted SAM position field")
        elif (type(field) is not list or len(field) != len(grids)
              or any(actual is not expected for actual, expected in zip(field, grids))):
            raise PositionSchemaError("cached positions differ from the predictor generation")
        backbone = backbone.copy()
        backbone["vision_pos_enc"] = grids if restore else []
        cache[frame] = image, backbone
    projected = state.copy()
    projected["cached_features"] = cache
    return projected
