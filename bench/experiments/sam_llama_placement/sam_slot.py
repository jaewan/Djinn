"""A logical SAM generation can outlive its one physical predictor."""

from copy import copy
from dataclasses import dataclass, replace
from hashlib import sha256
import gc
from pathlib import Path
import sys
from uuid import uuid4
import weakref

import torch

from djinn.server.completion_safe_launch import mark_gpu_completion_unknown

SAM = Path(__file__).resolve().parents[1] / "sam2_edit_recovery"
if str(SAM) not in sys.path:
    sys.path.insert(0, str(SAM))
from predictor_generations import GenerationError, PredictorGenerations


def digest(values):
    result = sha256()
    for tensor in values:
        result.update(memoryview(tensor.detach().numpy()))
    return result.hexdigest()


def grids(predictor):
    return {(name, shape): value for name, module in predictor.named_modules()
            for shape, value in getattr(module, "cache", {}).items()
            if isinstance(value, torch.Tensor) and value.device.type == "cuda"}


@dataclass(frozen=True)
class HostImage:
    values: tuple
    digest: str
    owners: tuple

    @classmethod
    @torch.no_grad()
    def capture(cls, sources, host, pinned, name):
        size = sum(t.numel() * t.element_size() for t in sources)
        owned = host.reserve(name, name, size)
        pin = pinned.reserve(name, name, size)
        flat = torch.empty(size // 4, dtype=torch.float32, device="cpu", pin_memory=True)
        values = []
        offset = 0
        for source in sources:
            if source.dtype != torch.float32:
                raise ValueError("the qualified SAM image uses FP32")
            view = flat[offset:offset + source.numel()].view(source.shape)
            view.copy_(source, non_blocking=False)
            values.append(view)
            offset += source.numel()
        owned.commit([flat])
        pin.commit([flat])
        return cls(tuple(values), digest(values), (owned, pin))


class EvictableSamSlot(PredictorGenerations):
    def __init__(self, predictor, positions, device, *, host, pinned, factory):
        super().__init__(predictor, positions, device)
        if not positions.omit_cached_positions or self.device.type != "cuda":
            raise ValueError("evictable SAM requires qualified omitted CUDA grids")
        self.host, self.pinned, self.factory = host, pinned, factory
        self._predictor, self._positions = predictor, positions
        self._slot_targets = predictor.state_dict()
        self._schema = tuple((name, tensor.shape, tensor.dtype)
                             for name, tensor in self._slot_targets.items())
        bank = grids(predictor)
        self._grid_names = tuple(sorted(bank))
        self._grid_image = HostImage.capture(
            tuple(bank[name] for name in self._grid_names), host, pinned, "sam_grids")
        weights = HostImage.capture(tuple(self._slot_targets.values()), host, pinned, "sam_weights")
        self.current = replace(self.current, predictor=None, positions=None, weights=weights)
        self._resident = self.current.scope
        self._retired = ()

    @property
    def single_slot(self):
        return True

    def placement(self):
        if self._quarantined:
            return "unknown"
        if self._resident is not None:
            return "gpu:" + self._resident
        return "draining" if any(ref() is not None for ref in self._retired) else "host"

    def _known_fence(self, *owners):
        try:
            self._fence()
        except BaseException as error:
            self._quarantined = True
            mark_gpu_completion_unknown(error, owners=(self, *owners))

    def _bound(self, generation):
        positions = copy(self._positions)
        positions.scope = generation.scope
        return replace(generation, predictor=self._predictor, positions=positions)

    def pin_open(self, sid, *, required_scope=None):
        return self._bound(super().pin_open(sid, required_scope=required_scope))

    def get(self, sid, scope, *, activate=True):
        generation = super().get(sid, scope, activate=activate)
        return self._bound(generation) if activate else generation

    def require_portable(self, sid):
        with self._lock:
            if sid in self._pins:
                raise GenerationError("model_generation_required", "SAM requires its original generation")

    def stage_slot_weights(self, weights):
        with self.execution(), self._lock:
            if (self._prepared is not None or any(g is not self.current for g in self._pins.values())
                    or self._quarantined):
                raise GenerationError("generation_capacity", "a second generation is live or unavailable")
            if set(weights) != {name for name, _, _ in self._schema}:
                raise ValueError("weight names differ from the qualified SAM schema")
            values = []
            for name, shape, dtype in self._schema:
                source = weights[name]
                if source.device.type != "cpu" or source.shape != shape or source.dtype != dtype:
                    raise ValueError(f"invalid host weight {name}")
                values.append(source)
            image = HostImage.capture(tuple(values), self.host, self.pinned, "sam_weights")
            self._prepared = replace(self.current, weights=image, scope=uuid4().hex)
            return self._prepared.scope

    def _activate(self, generation):
        if self._predictor is None or self._quarantined:
            raise GenerationError("generation_unavailable", "the SAM slot requires a settled restore")
        if self._resident == generation.scope:
            return
        if not getattr(self._execution_context, "depth", 0):
            raise RuntimeError("SAM generation switch requires slot ownership")
        self._known_fence()
        self._resident = None
        try:
            self._upload_checked(generation)
        finally:
            self._known_fence(generation)
        self._resident = generation.scope

    @torch.no_grad()
    def _upload_checked(self, generation):
        if digest(generation.weights.values) != generation.weights.digest:
            raise ValueError("SAM host weight image digest mismatch")
        self._upload_weights(generation.weights.values)

    def evict(self):
        with self.execution(), self._lock:
            if self._predictor is None or self._quarantined:
                raise GenerationError("generation_unavailable", "no resident SAM predictor to retire")
            self._known_fence()
            before = torch.cuda.memory_allocated(self.device)
            self._retired = (weakref.ref(self._predictor), *(
                weakref.ref(t.untyped_storage()) for t in
                (*self._slot_targets.values(), *grids(self._predictor).values())))
            self._slot_targets = self._predictor = self._positions = self._resident = None
            gc.collect()
            self._known_fence()
            return max(0, before - torch.cuda.memory_allocated(self.device)) if self.placement() == "host" else 0

    @torch.no_grad()
    def restore(self, sid, scope, *, interrupt=False):
        with self.execution(), self._lock:
            generation = self.get(sid, scope, activate=False)
            if self.placement() != "host":
                raise GenerationError("generation_unavailable", "SAM slot still has a physical holder")
            predictor = positions = targets = bank = target = None
            try:
                predictor, positions = self.factory()
                targets = predictor.state_dict()
                if tuple((name, t.shape, t.dtype) for name, t in targets.items()) != self._schema:
                    raise ValueError("restored predictor has a different weight schema")
                bank = grids(predictor)
                if tuple(sorted(bank)) != self._grid_names:
                    raise ValueError("restored predictor has a different grid schema")
                if digest(self._grid_image.values) != self._grid_image.digest or any(
                    not torch.equal(bank[name].cpu(), saved)
                    for name, saved in zip(self._grid_names, self._grid_image.values, strict=True)
                ):
                    raise ValueError("restored predictor grid digest mismatch")
                if digest(generation.weights.values) != generation.weights.digest:
                    raise ValueError("SAM host weight image digest mismatch")
                for index, (target, source) in enumerate(zip(targets.values(), generation.weights.values, strict=True)):
                    target.copy_(source, non_blocking=True)
                    if interrupt and index == 0:
                        raise RuntimeError("injected partial SAM restore")
            except Exception:
                self._known_fence(predictor, positions, targets, generation)
                predictor = positions = targets = bank = target = None
                gc.collect()
                raise
            self._known_fence(predictor, positions, targets, generation)
            self._predictor, self._positions, self._slot_targets = predictor, positions, targets
            self._resident = scope
