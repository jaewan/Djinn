"""Monotonic live worker resource snapshots for Fabric admission."""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Dict


class ResourceReporter:
    def __init__(self, worker_id: str) -> None:
        self.worker_id = worker_id
        self._generation = 0
        self.process_epoch = uuid.uuid4().hex
        self._lock = threading.Lock()

    def sample(self, server) -> Dict[str, Any]:
        from djinn.backend.runtime.host_memory import get_host_memory_budget
        from .persistent_state_store import (
            _configured_host_capacity_bytes,
            peek_persistent_state_store,
        )

        store = peek_persistent_state_store()
        if store is None:
            state_stats = {
                "device": "cuda:0" if _cuda_available() else "cpu",
                "resident_bytes": 0, "parked_bytes": 0,
                "host_reserved_bytes": 0,
                "host_capacity_bytes": _configured_host_capacity_bytes(),
            }
            inventory = []
        else:
            state_stats = store.stats()
            inventory = store.inventory()
        with self._lock:
            self._generation += 1
            generation = self._generation

        hbm_total = hbm_free = hbm_allocated = 0
        try:
            import torch
            if torch.cuda.is_available():
                hbm_free, hbm_total = torch.cuda.mem_get_info(0)
                hbm_allocated = torch.cuda.memory_allocated(0)
        except Exception:
            pass

        model_keys = []
        try:
            from . import model_cache_v23
            cache = model_cache_v23._global_cache
            if cache is not None:
                with cache.lock:
                    model_keys = sorted(cache.models)
        except Exception:
            pass

        registration_depth = 0
        queue = getattr(server, "_registration_queue", None)
        if queue is not None:
            registration_depth = queue.qsize()
        execution_depth = len(getattr(server, "_pending_tasks", {}))
        pinned_used = state_stats["host_reserved_bytes"]
        pinned_capacity = state_stats["host_capacity_bytes"]
        return {
            "status": "success",
            "worker_id": self.worker_id,
            "generation": generation,
            "worker_process_epoch": self.process_epoch,
            "schema": "djinn.worker-resource/v1",
            "sampled_at_unix_s": time.time(),
            "hbm": {
                "total_bytes": hbm_total,
                "free_bytes": hbm_free,
                "allocated_bytes": hbm_allocated,
                # Explicit state currently resident is reclaimable by parking.
                "reclaimable_bytes": (
                    state_stats["resident_bytes"]
                    if str(state_stats["device"]).startswith("cuda") else 0
                ),
            },
            "pinned_host": {
                "capacity_bytes": pinned_capacity,
                "used_bytes": pinned_used,
                "free_bytes": max(pinned_capacity - pinned_used, 0),
                "reclaimable_bytes": state_stats["parked_bytes"],
            },
            "queue_depth": {
                "registration": registration_depth,
                "execution": execution_depth,
                "prefill": int(getattr(server, "prefill_queue_depth", 0)),
                "total": registration_depth + execution_depth + int(getattr(server, "prefill_queue_depth", 0)),
            },
            "resident_model_keys": model_keys,
            "private_states": inventory,
            "host_payload_budget": get_host_memory_budget().snapshot(),
        }


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False
