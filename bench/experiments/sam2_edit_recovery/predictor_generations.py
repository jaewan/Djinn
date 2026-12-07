"""Bound process-local SAM predictor lifetimes across open, reload and close."""
from dataclasses import dataclass
from contextlib import contextmanager
import gc
import threading
import uuid

import torch


class GenerationError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, eq=False)
class _Generation:
    predictor: object
    positions: object
    scope: str
    weights: object = None

    @classmethod
    def create(cls, predictor, positions):
        if predictor is None:
            raise ValueError("a predictor is required")
        if positions is not None and positions.module_ref() is not predictor.image_encoder.neck.position_encoding:
            raise ValueError("position bank belongs to another predictor")
        return cls(predictor, positions, positions.scope if positions is not None else uuid.uuid4().hex)


class PredictorGenerations:
    """At most one current and one retiring or loading generation per worker."""

    def __init__(self, predictor, positions, device):
        self.current = _Generation.create(predictor, positions)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._pins = {}
        self._prepared = None
        self._lock = threading.RLock()
        self._reload = threading.Lock()
        self._execution = threading.RLock()
        self._execution_context = threading.local()
        self._resident = None
        self._quarantined = False
        self._quarantine_image = None
        self._slot_targets = None

    def _fence(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @property
    def single_slot(self):
        return self._slot_targets is not None

    @contextmanager
    def execution(self):
        """Keep physical predictor weights stable across an entire device offer."""
        if not self.single_slot:
            yield
            return
        with self._execution:
            depth = getattr(self._execution_context, "depth", 0)
            self._execution_context.depth = depth + 1
            try:
                yield
            finally:
                self._execution_context.depth = depth

    @torch.no_grad()
    def _pin_weights(self, values):
        if set(values) != set(self._slot_targets):
            raise ValueError("replacement keys differ from the qualified predictor")
        for name, target in self._slot_targets.items():
            source = values[name]
            if (not isinstance(source, torch.Tensor) or source.device.type != "cpu"
                    or source.shape != target.shape or source.dtype != target.dtype
                    or not source.is_contiguous()):
                raise ValueError(f"incompatible host predictor weight {name}")
        size = sum(value.numel() for value in values.values())
        host = torch.empty(size, dtype=torch.float32, device="cpu", pin_memory=True)
        views = []
        offset = 0
        for name, target in self._slot_targets.items():
            view = host[offset:offset + target.numel()].view(target.shape)
            view.copy_(values[name])
            views.append(view)
            offset += target.numel()
        return tuple(views)

    def enable_single_slot(self, initial_weights):
        """Adopt the warmed eager CUDA predictor as the only physical execution slot."""
        with self._reload, self._execution, self._lock:
            if self.single_slot or self._pins or self._prepared is not None:
                raise GenerationError("generation_capacity", "enable the slot before opening sessions")
            predictor, positions = self.current.predictor, self.current.positions
            if (self.device.type != "cuda" or positions is None or not positions.omit_cached_positions
                    or predictor.training or type(predictor).__module__ != "sam2.sam2_video_predictor"
                    or type(predictor).__name__ != "SAM2VideoPredictor"
                    or "forward" in vars(predictor.image_encoder)):
                raise ValueError("single slot requires the qualified eager CUDA SAM predictor")
            targets = predictor.state_dict()
            spans = []
            for tensor in targets.values():
                if tensor.device != self.device or tensor.dtype != torch.float32 or not tensor.is_contiguous():
                    raise ValueError("unsupported physical predictor weight layout")
                if tensor.numel():
                    start = tensor.data_ptr()
                    spans.append((start, start + tensor.numel() * tensor.element_size()))
            spans.sort()
            if any(stop > next_start for (_, stop), (next_start, _) in zip(spans, spans[1:])):
                raise ValueError("overlapping physical predictor weights")
            self._slot_targets = targets
            try:
                weights = self._pin_weights(initial_weights)
            except Exception:
                self._slot_targets = None
                raise
            self.current = _Generation(predictor, positions, self.current.scope, weights)
            # Treat the provided image as authoritative even if the caller
            # built the initial module from a different file.
            with self.execution():
                self._activate(self.current)

    def stage_slot_weights(self, weights):
        """Stage an exact CPU weight image. Only the existing slot may execute it."""
        with self._execution, self._lock:
            if not self.single_slot or self._quarantined:
                raise GenerationError("generation_unavailable", "no usable single slot")
            if self._prepared is not None or any(g is not self.current for g in self._pins.values()):
                raise GenerationError("generation_capacity", "a second predictor generation is already live")
            host = self._pin_weights(weights)
            positions = self.current.positions.for_weight_generation()
            self._prepared = _Generation(self.current.predictor, positions, positions.scope, host)
            return positions.scope

    @torch.no_grad()
    def _activate(self, generation):
        if not self.single_slot:
            return
        if not getattr(self._execution_context, "depth", 0):
            raise GenerationError("generation_unavailable", "predictor slot execution guard is required")
        if self._quarantined:
            raise GenerationError("generation_unavailable", "predictor slot completion is unknown")
        if self._resident == generation.scope:
            return
        try:
            self._fence()
        except Exception:
            self._quarantined = True
            self._resident = None
            raise
        self._resident = None
        try:
            self._upload_weights(generation.weights)
        finally:
            try:
                self._fence()
            except Exception:
                self._quarantined = True
                self._quarantine_image = generation.weights
                raise
        self._resident = generation.scope

    def _upload_weights(self, weights):
        for target, source in zip(self._slot_targets.values(), weights, strict=True):
            target.copy_(source, non_blocking=True)

    def pin_open(self, sid, *, required_scope=None):
        with self._lock:
            if sid in self._pins:
                raise RuntimeError("live predictor lease already exists")
            if required_scope is not None and self.current.scope != required_scope:
                raise GenerationError("generation_unavailable", "requested generation is no longer current")
            self._activate(self.current)
            self._pins[sid] = self.current
            return self.current

    def get(self, sid, scope, *, activate=True):
        with self._lock:
            generation = self._pins.get(sid)
            if generation is None or generation.scope != scope:
                raise GenerationError("generation_unavailable", "session predictor lease expired")
            if activate:
                self._activate(generation)
            return generation

    def release(self, sid):
        with self._lock:
            generation = self._pins.get(sid)
            if generation is None:
                return
            retire = generation is not self.current and sum(g is generation for g in self._pins.values()) == 1
            if retire and not self.single_slot:
                # A retired grid may still be read on an execution stream.
                self._fence()
            del self._pins[sid]
            if retire and not self.single_slot:
                # SAM and its instrumentation can form cycles. The next open
                # needs those GPU allocations as soon as close returns.
                del generation
                gc.collect()

    def require_portable(self, sid):
        with self._lock:
            bound = self._pins.get(sid)
            if bound is not None and bound.positions is not None:
                raise GenerationError("model_generation_required",
                                      "SAM continuation requires the source predictor generation")

    def _load(self, load_generation, *, publish):
        if not self._reload.acquire(blocking=False):
            raise GenerationError("reload_busy", "another predictor load is in progress")
        try:
            with self._lock:
                if self.single_slot:
                    raise GenerationError("generation_unavailable", "stage CPU weights for the single slot")
                if self._prepared is not None or any(g is not self.current for g in self._pins.values()):
                    raise GenerationError("generation_capacity", "a second predictor generation is already live")
            gc.collect()
            candidate = _Generation.create(*load_generation())
            with self._lock:
                if candidate.predictor is self.current.predictor or candidate.scope == self.current.scope:
                    raise ValueError("reload requires a fresh predictor and position bank")
                self._fence()
                if publish:
                    self._publish(candidate)
                else:
                    self._prepared = candidate
                return candidate.scope
        finally:
            self._reload.release()

    def _publish(self, candidate):
        retire = self.current not in self._pins.values()
        self.current = candidate
        if retire and not self.single_slot:
            gc.collect()

    def reload(self, load_generation):
        return self._load(load_generation, publish=True)

    def prepare(self, load_generation):
        """Materialize an authorized replacement without changing any open's binding."""
        return self._load(load_generation, publish=False)

    def finish_preparation(self, scope, *, publish):
        with self.execution(), self._lock:
            if self._prepared is None or self._prepared.scope != scope:
                raise GenerationError("generation_unavailable", "prepared generation ticket is stale")
            if publish and self._quarantined:
                raise GenerationError("generation_unavailable", "predictor slot completion is unknown")
            candidate, self._prepared = self._prepared, None
            if publish:
                self._publish(candidate)
            else:
                del candidate
                gc.collect()
            return scope

    def status(self):
        with self._lock:
            return {"current": self.current.scope,
                    "session_generations": {sid: g.scope for sid, g in self._pins.items()}}
