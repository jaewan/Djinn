"""
Enhanced Model Manager: Client-side integration for model cache system.

Handles explicit model registration, fingerprinting, and execution routing for
Djinn's semantic cache pipeline.
"""

from __future__ import annotations

import asyncio
import time
import logging
import socket
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from .fingerprint_policy import FingerprintPolicy
from djinn.core.semantic_hints import get_hints_dict

logger = logging.getLogger(__name__)


class ModelNotRegisteredError(RuntimeError):
    """Raised when executing a model that hasn't been registered."""


class _UsageTracker:
    """Simple usage tracker to back future cache policies."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._usage: Dict[str, int] = defaultdict(int)

    def record(self, fingerprint: str) -> None:
        with self._lock:
            self._usage[fingerprint] += 1

    def reset(self, fingerprint: str) -> None:
        with self._lock:
            self._usage[fingerprint] = 0

    def get(self, fingerprint: str) -> int:
        with self._lock:
            return self._usage.get(fingerprint, 0)


class _FingerprintAdapter:
    """Wrap FingerprintPolicy with a legacy-compatible .compute() shim."""

    def __init__(self, policy: FingerprintPolicy):
        self._policy = policy

    def compute(self, model: nn.Module, model_id: Optional[str] = None) -> str:
        fingerprint, _ = self._policy.compute_fingerprint(
            model=model,
            model_id=model_id,
        )
        return fingerprint


class EnhancedModelManager:
    """
    Client-side model manager for the semantic cache system.
    """

    def __init__(self, coordinator=None, server_address: Optional[str] = None):
        from .model_registry import get_model_registry
        from .cache_query import get_cache_query_client

        self.fingerprint_policy = FingerprintPolicy()
        self.fingerprint = _FingerprintAdapter(self.fingerprint_policy)
        self.registry = get_model_registry()
        self.cache_client = get_cache_query_client()
        self._server_address = server_address

        if coordinator is None:
            from .coordinator import get_coordinator

            try:
                self.coordinator = get_coordinator()
            except RuntimeError:
                self.coordinator = None
                logger.warning("Coordinator not available, will use direct TCP")
        else:
            self.coordinator = coordinator

        self.registered_models: Dict[str, Dict[str, Any]] = {}
        self._registration_locks: Dict[str, asyncio.Lock] = {}
        self._connection_pool: Dict[str, List[tuple]] = {}
        self._connection_lock = asyncio.Lock()
        self._connection_timeout = 60.0
        self._max_connection_errors = 3
        self._max_connections_per_target = 100  # OPTIMIZED: Increased from 20 to support high concurrency

        loop = None
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = None
        debug_mode = bool(loop and loop.get_debug())
        max_workers = 4 if debug_mode else 8
        self._serialization_executor = ThreadPoolExecutor(
            max_workers=min(20, max_workers),
            thread_name_prefix="djinn-serialize",
        )

        self.usage_tracker = _UsageTracker()
        self._server_address_cache: Dict[Tuple[str, str], Tuple[str, float]] = {}
        self._cache_lock = asyncio.Lock()
        self._last_execution_metrics: Dict[str, Any] = {}
        self._model_step_clients: Dict[Tuple[str, int], Any] = {}
        self._model_step_lock = asyncio.Lock()

    def _optimize_tcp_socket(self, sock) -> None:
        try:
            from djinn.wire.tcp_options import configure_low_latency
            configure_low_latency(sock)
            actual_sndbuf = sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
            actual_rcvbuf = sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
            logger.debug(
                "✅ TCP policy: NODELAY=1, autotuned SNDBUF=%sMB, RCVBUF=%sMB",
                f"{actual_sndbuf/(1024*1024):.1f}",
                f"{actual_rcvbuf/(1024*1024):.1f}",
            )
        except Exception as exc:  # pragma: no cover - safety path
            logger.warning(f"⚠️  Failed to optimize TCP socket: {exc}")

    def __del__(self):
        if hasattr(self, "_serialization_executor"):
            try:
                self._serialization_executor.shutdown(wait=False)
            except Exception:  # pragma: no cover - best effort cleanup
                pass

    async def register_model(self, model: nn.Module, model_id: Optional[str] = None) -> str:
        fingerprint, metadata = self._compute_fingerprint(model, model_id=model_id)

        lock = self._registration_locks.setdefault(fingerprint, asyncio.Lock())
        async with lock:
            if fingerprint in self.registered_models:
                return fingerprint
            ghost_metadata = getattr(model, "_djinn_ghost_metadata", None)
            if self.coordinator:
                # Publish local success only after remote acknowledgement. A
                # failed/cancelled attempt must be retryable on the next call.
                await self.coordinator.register_remote_model(
                    fingerprint=fingerprint,
                    model=model,
                    model_id=model_id,
                    ghost_metadata=ghost_metadata,
                )
            self.registered_models[fingerprint] = {
                "model_id": model_id, "model": model, "registered_at": time.time(),
                "fingerprint_meta": metadata, "ghost_metadata": ghost_metadata,
            }

        return fingerprint

    async def execute_model(
        self,
        model: nn.Module,
        inputs: Dict[str, Any],
        model_id: Optional[str] = None,
        profile_id: Optional[str] = None,
        hints: Optional[Dict[str, Any]] = None,
        *,
        return_metrics: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        fingerprint, _ = self._compute_fingerprint(model, model_id=model_id)

        if fingerprint not in self.registered_models:
            logger.warning(
                "⚠️  Model %s not registered; auto-registering (first run may be slow)...",
                fingerprint[:16],
            )
            await self.register_model(model, model_id)
            logger.info("✅ Model %s auto-registered", fingerprint[:8])

        semantic_hints: Dict[str, Any] = {}
        context_hints = get_hints_dict()
        if context_hints:
            semantic_hints.update(context_hints)
        if hints:
            semantic_hints.update(hints)

        return await self._execute_via_cache(
            fingerprint=fingerprint,
            inputs=inputs,
            hints=semantic_hints or None,
            profile_id=profile_id,
            return_metrics=return_metrics,
        )

    async def _execute_via_graph(self, model: nn.Module, inputs: Dict[str, Any]):
        logger.info("Executing via graph fallback (SLOW)...")
        await asyncio.sleep(0.5)
        if isinstance(model, nn.Module):
            if "input_ids" in inputs:
                return model(inputs["input_ids"])
            if "x" in inputs:
                return model(inputs["x"])
            return model(**inputs)
        return torch.zeros(1)

    async def _execute_via_cache(
        self,
        fingerprint: str,
        inputs: Dict[str, Any],
        hints: Optional[Dict[str, Any]] = None,
        profile_id: Optional[str] = None,
        *,
        return_metrics: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        if fingerprint not in self.registered_models:
            raise ModelNotRegisteredError(f"Model {fingerprint} not registered")

        if self.coordinator:
            try:
                qos_hints = hints or {}
                semantic_payload = {
                    k: v
                    for k, v in qos_hints.items()
                    if k not in ("qos_class", "deadline_ms")
                } or None
                step_client = await self._model_step_client_for(qos_hints)
                if step_client is not None:
                    options = {k: v for k, v in qos_hints.items()
                               if k not in ('session_id', 'epoch', 'session_prompt',
                                            'execution_phase', 'qos_class', 'deadline_ms')}
                    result, metrics = await step_client.execute(
                        fingerprint, inputs, phase=qos_hints['execution_phase'],
                        prompt_mode=qos_hints.get('session_prompt', 'delta'),
                        options=options, profile_id=profile_id,
                        qos_class=qos_hints.get('qos_class'),
                        deadline_ms=qos_hints.get('deadline_ms'))
                    self._last_execution_metrics = metrics or {}
                    return (result, self._last_execution_metrics) if return_metrics else result
                result, metrics = await self.coordinator.execute_remote_model(
                    fingerprint=fingerprint,
                    inputs=inputs,
                    profile_id=profile_id,
                    qos_class=qos_hints.get("qos_class"),
                    deadline_ms=qos_hints.get("deadline_ms"),
                    return_metrics=True,
                    semantic_hints=semantic_payload,
                )
                self._last_execution_metrics = metrics or {}
                if return_metrics:
                    return result, self._last_execution_metrics
                return result
            except Exception as exc:
                # BUGFIX (2026-08-08, found while investigating why absolute
                # success rates looked worse than expected): this used to log
                # the real exception and then discard it, always raising the
                # SAME generic "no coordinator available" message below --
                # even though the coordinator exists and DID respond, with a
                # specific, often-expected reason (e.g. a clean
                # RESOURCE_EXHAUSTED rejection, which coordinator.py already
                # puts in `exc`'s message). That made every failure mode --
                # a clean rejection, a real OOM, an actual connectivity
                # problem -- look identical from the client's side, actively
                # misleading anyone debugging a real deployment toward
                # infrastructure issues. Re-raise the real reason instead.
                logger.warning("Remote execution failed: %s", exc)
                raise

        raise RuntimeError(
            f"Cannot execute model {fingerprint}: no coordinator available. "
            "Ensure Djinn server is running and client is connected."
        )

    async def _model_step_client_for(self, hints):
        """Bind natural semantic calls to the worker's negotiated contract."""
        session_id, epoch = hints.get('session_id'), hints.get('epoch')
        phase = hints.get('execution_phase')
        if (not session_id or type(epoch) is not int or epoch < 0
                or phase not in {'prefill', 'decode', 'llm_prefill', 'llm_decode'}
                or not callable(getattr(self.coordinator, '_query_remote_capabilities', None))):
            return None
        key = (session_id, epoch)
        async with self._model_step_lock:
            existing = self._model_step_clients.get(key)
            if existing is not None:
                return existing
            # Refresh on each new session: a worker may have been replaced since
            # a previous session negotiated its process incarnation.
            capabilities = await self.coordinator._query_remote_capabilities()
            contract = (capabilities.get('deployment_profile') or {}).get('model_step') or {}
            if not contract.get('required_for_semantic_kv'):
                return None
            if contract.get('schema') != 'djinn.model-step/1':
                raise RuntimeError('worker requires an unsupported model-step contract')
            if len(self._model_step_clients) >= 4096:
                raise RuntimeError('model-step client session capacity is exhausted')
            from .model_step_client import ModelStepClient
            client = ModelStepClient(self.coordinator, session_id, epoch,
                                     capabilities.get('worker_process_epoch'))
            self._model_step_clients[key] = client
            return client

    async def retry_model_step(self, session_id: str, epoch: int):
        """Recover a pending model call without submitting its mutation twice."""
        client = self._model_step_clients.get((session_id, epoch))
        if client is None:
            raise RuntimeError('no model-step session exists for this identity')
        result, metrics = await client.retry()
        self._last_execution_metrics = metrics or {}
        return result, self._last_execution_metrics

    async def acknowledge_model_step_unavailable(self, session_id: str, epoch: int):
        client = self._model_step_clients.get((session_id, epoch))
        if client is None:
            raise RuntimeError('no model-step session exists for this identity')
        await client.acknowledge_unavailable()

    def pending_model_step_reduction(self, session_id: str, epoch: int):
        client = self._model_step_clients.get((session_id, epoch))
        if client is None or not client.has_pending_step:
            raise RuntimeError('no pending model step exists for this identity')
        return client.pending_reduction

    async def forget_model_step_session(self, session_id: str, epoch: int):
        """Release local bookkeeping after a resolved session is closed."""
        async with self._model_step_lock:
            key = (session_id, epoch)
            client = self._model_step_clients.get(key)
            if client is not None and client.has_pending_step:
                raise RuntimeError('cannot forget an unresolved model step')
            self._model_step_clients.pop(key, None)

    async def execute_encoder_stage(
        self,
        model: nn.Module,
        encoder_inputs: Dict[str, Any],
        model_id: Optional[str] = None,
        session_id: Optional[str] = None,
        handle_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        if not self.coordinator:
            raise RuntimeError("Coordinator unavailable for stage execution")

        fingerprint, _ = self._compute_fingerprint(model, model_id=model_id)
        if fingerprint not in self.registered_models:
            await self.register_model(model, model_id)

        result = await self.coordinator.execute_remote_stage(
            fingerprint=fingerprint,
            stage="encoder",
            inputs=encoder_inputs,
            session_id=session_id,
            stage_options=handle_metadata,
        )
        return result.get("state_handle"), result.get("session_id") or session_id

    async def execute_decoder_stage(
        self,
        model: nn.Module,
        decoder_inputs: Dict[str, Any],
        state_handle: Optional[Dict[str, Any]],
        model_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Tuple[Any, Optional[str]]:
        if not self.coordinator:
            raise RuntimeError("Coordinator unavailable for stage execution")

        fingerprint, _ = self._compute_fingerprint(model, model_id=model_id)
        if fingerprint not in self.registered_models:
            await self.register_model(model, model_id)

        result = await self.coordinator.execute_remote_stage(
            fingerprint=fingerprint,
            stage="decoder",
            inputs=decoder_inputs,
            session_id=session_id,
            state_handle=state_handle,
        )
        return result.get("result"), result.get("session_id") or session_id

    def _compute_fingerprint(
        self,
        model: nn.Module,
        model_id: Optional[str] = None,
        tenant_id: str = "default",
        version_tag: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        # Resolve model_id from the model itself when the caller omits it, so
        # register-time and execute-time fingerprints are identical even if
        # execute_model() is called without model_id (mirrors the resolution in
        # coordinator.register_remote_model). model_id is both a fingerprint
        # component and part of the fingerprint cache key, so an inconsistent
        # value here silently produces a different fingerprint.
        if model_id is None:
            ghost_meta = getattr(model, "_djinn_ghost_metadata", None)
            if isinstance(ghost_meta, dict):
                model_id = ghost_meta.get("model_id")
            if model_id is None:
                model_id = getattr(model, "model_id", None)
        return self.fingerprint_policy.compute_fingerprint(
            model=model,
            model_id=model_id,
            tenant_id=tenant_id,
            version_tag=version_tag,
        )

    def _detect_framework(self, model: nn.Module) -> Optional[str]:
        module_name = model.__class__.__module__
        if module_name.startswith("transformers"):
            return "transformers"
        if module_name.startswith("torchvision"):
            return "torchvision"
        return None

    def _serialize_tensor(self, tensor: torch.Tensor) -> Dict[str, Any]:
        tensor_cpu = tensor.detach().cpu()
        return {
            "data": tensor_cpu.tolist(),
            "shape": list(tensor_cpu.shape),
            "dtype": str(tensor_cpu.dtype).replace("torch.", ""),
        }

    def _serialize_weights(self, weights: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, Any]]:
        return {name: self._serialize_tensor(tensor) for name, tensor in weights.items()}

    def _serialize_inputs(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, Any]]:
        return {name: self._serialize_tensor(tensor) for name, tensor in inputs.items()}

    def _deserialize_tensor(self, data: Dict[str, Any]) -> torch.Tensor:
        dtype = self._dtype_from_string(data.get("dtype", "float32"))
        tensor = torch.tensor(data["data"], dtype=dtype)
        return tensor.reshape(data["shape"])

    @staticmethod
    def _dtype_from_string(dtype_str: str) -> torch.dtype:
        mapping = {
            "float32": torch.float32,
            "float": torch.float32,
            "float16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "float64": torch.float64,
            "double": torch.float64,
            "int64": torch.int64,
            "long": torch.int64,
            "int32": torch.int32,
            "int": torch.int32,
            "int16": torch.int16,
            "short": torch.int16,
            "int8": torch.int8,
            "uint8": torch.uint8,
            "bool": torch.bool,
        }
        return mapping.get(dtype_str, torch.float32)

    @property
    def last_execution_metrics(self) -> Dict[str, Any]:
        return self._last_execution_metrics


def get_model_manager() -> EnhancedModelManager:
    global _global_manager
    try:
        manager = _global_manager
    except NameError:
        manager = None
    if manager is None:
        manager = EnhancedModelManager()
        globals()["_global_manager"] = manager
    return manager


_global_manager: Optional[EnhancedModelManager] = None
