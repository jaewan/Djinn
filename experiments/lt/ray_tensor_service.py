"""Real Ray actor for the strongest equal-information PyTorch baseline.

The implementation is intentionally independent of Djinn.  Identity, caching,
leases and accounting live in :mod:`ray_trace_service_core`, which is also the
CPU-verifiable target of the prospectively frozen defect plants.
"""

from __future__ import annotations

import platform
import os
import hashlib

import ray
import torch

from ray_trace_service_core import (
    CapacityExceeded,
    ComponentIdentityError,
    ComponentSpec,
    HandleNotFound,
    OwnershipError,
    ProgrammableServiceCore,
    RemoteProgramError,
    RequestIdentityConflict,
    StaleGenerationError,
)
from ray_trace_client_errors import ConfigurationMismatch


def _load_huggingface(spec: ComponentSpec, device: torch.device, dtype: torch.dtype):
    """Load the pinned artifact described by ``spec`` onto the actor's device."""
    import transformers

    model = transformers.AutoModelForCausalLM.from_pretrained(
        spec.component_id,
        revision=spec.revision,
        torch_dtype=dtype,
        attn_implementation="eager",
    ).eval().to(device)
    return model


def _load_synthetic_tensor(spec: ComponentSpec, device: torch.device, dtype: torch.dtype):
    """Acceptance-only allocation with the same declared capacity charge."""
    element_size = torch.empty((), dtype=dtype).element_size()
    count = max(1, spec.declared_size_bytes // element_size)
    return torch.zeros(count, dtype=dtype, device=device)


@ray.remote(num_gpus=1)
class TensorService:
    """One programmable GPU owner with shared capacity-bounded component cache."""

    def __init__(self, dtype: str = "float16",
                 component_capacity_bytes: int = 40 * 1024**3,
                 component_loader_kind: str = "huggingface",
                 component_guard_mode: str = "validation"):
        import ray.cloudpickle as cloudpickle

        torch.backends.cuda.matmul.allow_tf32 = True
        self.dtype_name = dtype
        self.dtype = getattr(torch, dtype)
        self.device = torch.device("cuda:0")
        loaders = {"huggingface": _load_huggingface,
                   "synthetic_tensor": _load_synthetic_tensor}
        if component_loader_kind not in loaders:
            raise ValueError(f"unknown component_loader_kind {component_loader_kind!r}")
        self.component_loader_kind = component_loader_kind
        self._core = ProgrammableServiceCore(
            device=self.device,
            dtype=self.dtype,
            component_capacity_bytes=component_capacity_bytes,
            component_loader=loaders[component_loader_kind],
            program_loader=cloudpickle.loads,
            component_guard_mode=component_guard_mode,
        )
        self._registered_programs: dict[str, bytes] = {}

    def register_program(self, program: bytes) -> str:
        if not isinstance(program, bytes) or not program:
            raise ValueError("registered program must be non-empty bytes")
        digest = hashlib.sha256(b"ray-registered-program-v1\0" + program).hexdigest()
        prior = self._registered_programs.setdefault(digest, program)
        if prior != program:
            raise RuntimeError("registered program digest collision")
        return digest

    # -- shared immutable component cache ---------------------------------
    def ensure_component(self, *, component_id: str, revision: str,
                         content_sha256: str, declared_size_bytes: int,
                         profile: dict) -> dict:
        """Load/hit one exactly identified component and enforce cache capacity."""
        return self._core.ensure_component(ComponentSpec(
            component_id=component_id,
            revision=revision,
            content_sha256=content_sha256,
            declared_size_bytes=declared_size_bytes,
            profile=profile,
        ))

    def ensure_model(self, model_id: str, revision: str, *, content_sha256: str,
                     declared_size_bytes: int, profile: dict) -> dict:
        """Compatibility name with no weak identity shortcut."""
        return self.ensure_component(
            component_id=model_id, revision=revision,
            content_sha256=content_sha256,
            declared_size_bytes=declared_size_bytes, profile=profile)

    # -- sessions ----------------------------------------------------------
    def open_session(self, session_id: str, ttl_s: float = 300.0,
                     adoption_token: str | None = None) -> dict:
        return self._core.open_session(session_id, ttl_s, adoption_token)

    # -- generic programmable endpoint ------------------------------------
    def execute(self, session_id: str, generation: int, request_id: str,
                program: bytes, handle_ids: list[str] | None = None,
                inputs: dict | None = None, component_identity: str | None = None,
                keep: bool = False, handle_ttl_s: float = 300.0,
                receipt_ttl_s: float = 300.0, session_ttl_s: float = 300.0,
                expected_handle_versions: dict[str, int] | None = None,
                writable_handle_ids: list[str] | None = None):
        return self._core.execute(
            session_id=session_id,
            generation=generation,
            request_id=request_id,
            program_bytes=program,
            handle_ids=handle_ids,
            expected_handle_versions=expected_handle_versions,
            inputs=inputs,
            component_identity=component_identity,
            keep=keep,
            handle_ttl_s=handle_ttl_s,
            receipt_ttl_s=receipt_ttl_s,
            session_ttl_s=session_ttl_s,
            writable_handle_ids=writable_handle_ids,
        )

    def execute_registered(
        self, session_id: str, generation: int, request_id: str,
        program_digest: str, handle_ids: list[str] | None = None,
        inputs: dict | None = None, component_identity: str | None = None,
        keep: bool = False, handle_ttl_s: float = 300.0,
        receipt_ttl_s: float = 300.0, session_ttl_s: float = 300.0,
        expected_handle_versions: dict[str, int] | None = None,
        writable_handle_ids: list[str] | None = None,
    ):
        program = self._registered_programs.get(program_digest)
        if program is None:
            raise ValueError("unknown registered program identity")
        return self.execute(
            session_id, generation, request_id, program, handle_ids, inputs,
            component_identity, keep, handle_ttl_s, receipt_ttl_s,
            session_ttl_s, expected_handle_versions, writable_handle_ids,
        )

    # -- configuration and observability ----------------------------------
    def describe(self) -> dict:
        snapshot = self._core.resource_snapshot(include_events=False)
        return {
            "dtype": str(self.dtype),
            "device": str(self.device),
            "attn_implementation": "eager",
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "component_capacity_bytes": self._core.component_capacity_bytes,
            "component_loader_kind": self.component_loader_kind,
            "component_guard_mode": self._core.component_guard_mode,
            "torch_version": torch.__version__,
            "ray_version": ray.__version__,
            "python_version": platform.python_version(),
            "actor_pid": os.getpid(),
            "ray_accelerator_ids": ray.get_runtime_context().get_accelerator_ids(),
            "component_identities": [item["identity"] for item in snapshot["components"]],
            "registered_programs": len(self._registered_programs),
        }

    def resource_snapshot(self, include_events: bool = True) -> dict:
        return self._core.resource_snapshot(include_events=include_events)

    def sweep_expired(self) -> dict:
        return self._core.sweep_expired()

    # -- lifecycle ---------------------------------------------------------
    def release(self, session_id: str, generation: int, handle_id: str) -> bool:
        return self._core.release(session_id, generation, handle_id)

    def close_session(self, session_id: str, generation: int) -> int:
        return self._core.close_session(session_id, generation)

    def inventory(self) -> dict:
        snapshot = self._core.resource_snapshot(include_events=False)
        return {
            "handles": snapshot["handles"],
            "sessions": snapshot["sessions"],
            "receipts": snapshot["receipts"],
            "models_cached": len(snapshot["components"]),
            "component_cache_bytes": snapshot["component_cache_bytes"],
            **snapshot["stats"],
        }
