"""Bound process-local SAM predictor lifetimes across open, reload and close."""
from dataclasses import dataclass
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
        self._pins = {}
        self._lock = threading.RLock()
        self._reload = threading.Lock()

    def _fence(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def pin_open(self, sid):
        with self._lock:
            if sid in self._pins:
                raise RuntimeError("live predictor lease already exists")
            self._pins[sid] = self.current
            return self.current

    def get(self, sid, scope):
        with self._lock:
            generation = self._pins.get(sid)
            if generation is None or generation.scope != scope:
                raise GenerationError("generation_unavailable", "session predictor lease expired")
            return generation

    def release(self, sid):
        with self._lock:
            generation = self._pins.get(sid)
            if generation is None:
                return
            retire = generation is not self.current and sum(g is generation for g in self._pins.values()) == 1
            if retire:
                # A retired grid may still be read on an execution stream.
                self._fence()
            del self._pins[sid]
            if retire:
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

    def reload(self, load_generation):
        if not self._reload.acquire(blocking=False):
            raise GenerationError("reload_busy", "another predictor load is in progress")
        try:
            with self._lock:
                if any(g is not self.current for g in self._pins.values()):
                    raise GenerationError("generation_capacity", "a previous predictor generation is pinned")
            # The pinned predictor and tracing wrappers may contain Python cycles.
            # Collect unowned predecessors before allocating another model.
            gc.collect()
            candidate = _Generation.create(*load_generation())
            with self._lock:
                if candidate.predictor is self.current.predictor or candidate.scope == self.current.scope:
                    raise ValueError("reload requires a fresh predictor and position bank")
                # Publish all model initialization work, including nondefault streams.
                self._fence()
                retire = self.current not in self._pins.values()
                self.current = candidate
                if retire:
                    gc.collect()
                return candidate.scope
        finally:
            self._reload.release()

    def status(self):
        with self._lock:
            return {"current": self.current.scope,
                    "session_generations": {sid: g.scope for sid, g in self._pins.items()}}
