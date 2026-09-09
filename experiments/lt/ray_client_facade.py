"""Reusable client facade for the Ray tensor service.

Counting fairness requires this. Djinn's arm is written against roughly 1,400
lines of reusable frontend framework; charging the Ray arm for raw actor calls --
named lookup, session open/close, generation plumbing, request identity,
cloudpickle, cleanup -- while Djinn's equivalents are hidden inside its framework
biases F2 toward Djinn no matter how the setup asymmetry is fixed.

This is library code, reported separately as infrastructure, not as
workload-specific application code. A competent engineer building on Ray would
write it once and reuse it, exactly as Djinn's frontend is written once.
"""

from __future__ import annotations

import itertools
import uuid

import ray
import ray.cloudpickle as cloudpickle

from ray_trace_client_errors import ConfigurationMismatch, ServiceUnavailable


class RemoteHandle:
    """Client-side reference to a server-resident tensor."""

    __slots__ = ("_session", "_id", "_version")

    def __init__(self, session: "RemoteSession", handle_id: str, version: int = 0):
        self._session = session
        self._id = handle_id
        self._version = version

    @property
    def id(self) -> str:
        return self._id

    @property
    def version(self) -> int:
        return self._version

    def release(self) -> bool:
        return self._session.release(self._id)

    def __repr__(self) -> str:
        return f"RemoteHandle({self._id!r})"


class RemoteSession:
    """Attach to a shared tensor service and run tensor programs on it.

    Hides named-actor lookup, session lifecycle, generation plumbing, request
    identity and program serialisation, so an application writes a tensor program
    and a call.
    """

    def __init__(self, name: str = "lt-svc", session_id: str | None = None,
                 dtype: str = "float16", namespace: str | None = None,
                 component_capacity_bytes: int = 40 * 1024**3,
                 session_ttl_s: float = 300.0,
                 component_loader_kind: str = "huggingface",
                 component_guard_mode: str = "trusted_sync",
                 allow_tf32: bool = True,
                 attn_implementation: str = "eager",
                 torch_version: str | None = None,
                 ray_version: str | None = None,
                 expected_component_identities: set[str] | None = None,
                 adoption_token: str | None = None):
        try:
            self._svc = ray.get_actor(name, namespace=namespace)
        except ValueError as exc:
            raise ServiceUnavailable(
                f"named actor {name!r} is not provisioned in namespace {namespace!r}; "
                "start ray_trace_service_server.py on the GPU worker first") from exc
        # Validate the live actor's configuration: get_if_exists may attach to an
        # actor built with a different dtype or attention mode, silently changing
        # the numerical regime. That is the class of defect the NDIF bf16 audit
        # found, and it is refused here rather than discovered in the results.
        live = ray.get(self._svc.describe.remote())
        want = f"torch.{dtype}"
        if live["dtype"] != want:
            raise ConfigurationMismatch(
                f"attached actor {name!r} runs {live['dtype']}, caller asked for {want}")
        if live["component_capacity_bytes"] != component_capacity_bytes:
            raise ConfigurationMismatch(
                f"attached actor {name!r} has component capacity "
                f"{live['component_capacity_bytes']}, caller asked for "
                f"{component_capacity_bytes}")
        if live["component_loader_kind"] != component_loader_kind:
            raise ConfigurationMismatch(
                f"attached actor {name!r} uses component loader "
                f"{live['component_loader_kind']!r}, caller asked for "
                f"{component_loader_kind!r}")
        if live["component_guard_mode"] != component_guard_mode:
            raise ConfigurationMismatch("component guard/trust mode mismatch")
        if live["allow_tf32"] is not allow_tf32:
            raise ConfigurationMismatch(
                f"attached actor TF32={live['allow_tf32']}, caller asked for {allow_tf32}")
        if live["attn_implementation"] != attn_implementation:
            raise ConfigurationMismatch("attention implementation mismatch")
        if torch_version is not None and live["torch_version"] != torch_version:
            raise ConfigurationMismatch("PyTorch runtime mismatch")
        if ray_version is not None and live["ray_version"] != ray_version:
            raise ConfigurationMismatch("Ray runtime mismatch")
        if expected_component_identities is not None and not \
                expected_component_identities.issubset(set(live["component_identities"])):
            raise ConfigurationMismatch("required component identity is not resident")
        self._session_id = session_id or f"s-{uuid.uuid4().hex[:12]}"
        self._session_ttl_s = session_ttl_s
        opened = ray.get(self._svc.open_session.remote(
            self._session_id, session_ttl_s, adoption_token))
        self._generation = opened["generation"]
        self._adoption_token = opened["adoption_token"]
        self._seq = itertools.count()
        self._last_receipt = None

    # -- shared immutable artifacts ---------------------------------------
    def component(self, component_id: str, revision: str, *,
                  content_sha256: str, declared_size_bytes: int,
                  profile: dict) -> str:
        info = ray.get(self._svc.ensure_component.remote(
            component_id=component_id, revision=revision,
            content_sha256=content_sha256,
            declared_size_bytes=declared_size_bytes, profile=profile))
        return info["identity"]

    def model(self, model_id: str, revision: str, *, content_sha256: str,
              declared_size_bytes: int, profile: dict) -> str:
        return self.component(
            model_id, revision, content_sha256=content_sha256,
            declared_size_bytes=declared_size_bytes, profile=profile)

    # -- the one call an application makes --------------------------------
    def run(self, program, *, handles=None, keep=False, request_id=None,
            component_identity=None, model_key=None, handle_ttl_s=300.0,
            receipt_ttl_s=300.0, **inputs):
        """Run `program` on the worker. One call is one remote request."""
        if component_identity is not None and model_key is not None:
            raise ValueError("use component_identity or model_key, not both")
        component_identity = component_identity if component_identity is not None else model_key
        if any(not isinstance(h, RemoteHandle) for h in (handles or [])):
            raise TypeError("handles must be RemoteHandle objects with authoritative versions")
        remote_handles = list(handles or [])
        hids = [h.id for h in remote_handles]
        expected_handle_versions = {h.id: h.version for h in remote_handles}
        rid = request_id or f"r{next(self._seq)}"
        out = ray.get(self._svc.execute.remote(
            self._session_id, self._generation, rid,
            cloudpickle.dumps(program), hids, inputs, component_identity, keep,
            handle_ttl_s, receipt_ttl_s, self._session_ttl_s,
            expected_handle_versions))
        self._last_receipt = out.get("receipt")
        for handle in remote_handles:
            if handle.id in self._last_receipt.get("resulting_handle_versions", {}):
                handle._version = self._last_receipt["resulting_handle_versions"][handle.id]
        if "handles" in out:
            versions = out.get("handle_versions", {})
            def wrap(value):
                if isinstance(value, str) and value.startswith("h-"):
                    return RemoteHandle(self, value, versions[value])
                if isinstance(value, dict):
                    return {key: wrap(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [wrap(item) for item in value]
                if isinstance(value, tuple):
                    return tuple(wrap(item) for item in value)
                return value
            return wrap(out["handles"])
        return out["value"]

    def register_program(self, program) -> str:
        return ray.get(self._svc.register_program.remote(cloudpickle.dumps(program)))

    def run_registered(
        self, program_digest: str, *, handles=None, writable_handles=None,
        keep=False, request_id=None, component_identity=None,
        handle_ttl_s=300.0, receipt_ttl_s=300.0, **inputs,
    ):
        remote_handles = list(handles or [])
        writable = list(writable_handles or [])
        if any(not isinstance(h, RemoteHandle) for h in remote_handles + writable):
            raise TypeError("handles must be RemoteHandle objects")
        if not set(writable).issubset(remote_handles):
            raise ValueError("writable handles must be submitted handles")
        rid = request_id or f"r{next(self._seq)}"
        expected = {h.id: h.version for h in remote_handles}
        out = ray.get(self._svc.execute_registered.remote(
            self._session_id, self._generation, rid, program_digest,
            [h.id for h in remote_handles], inputs, component_identity, keep,
            handle_ttl_s, receipt_ttl_s, self._session_ttl_s, expected,
            [h.id for h in writable],
        ))
        self._last_receipt = out.get("receipt")
        for handle in remote_handles:
            version = self._last_receipt.get("resulting_handle_versions", {}).get(handle.id)
            if version is not None:
                handle._version = version
        if "handles" in out:
            versions = out.get("handle_versions", {})
            def wrap(value):
                if isinstance(value, str) and value.startswith("h-"):
                    return RemoteHandle(self, value, versions[value])
                if isinstance(value, dict):
                    return {key: wrap(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [wrap(item) for item in value]
                if isinstance(value, tuple):
                    return tuple(wrap(item) for item in value)
                return value
            return wrap(out["handles"])
        return out["value"]

    @property
    def last_receipt(self) -> dict | None:
        return self._last_receipt

    @property
    def adoption_token(self) -> str:
        return self._adoption_token

    def release(self, handle_id: str) -> bool:
        return ray.get(self._svc.release.remote(self._session_id, self._generation, handle_id))

    def inventory(self) -> dict:
        return ray.get(self._svc.inventory.remote())

    def resource_snapshot(self, include_events: bool = True) -> dict:
        return ray.get(self._svc.resource_snapshot.remote(include_events))

    def sweep_expired(self) -> dict:
        return ray.get(self._svc.sweep_expired.remote())

    def close(self) -> int:
        return ray.get(self._svc.close_session.remote(self._session_id, self._generation))

    def __enter__(self) -> "RemoteSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
