"""Representation routing beneath one Tensor Process authority.

The router is deliberately a :class:`ProcessStateBackend`, not another process
manager.  Process identity, capability generations, lifecycle serialization,
and request admission remain in ``ProcessAuthority``.  A seed's immutable
metadata selects one pre-registered representation backend, and the resulting
opaque handle pins that choice for the process lifetime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Callable, ContextManager, Mapping

from djinn.core.continuation_bundle import ContinuationBundle
from djinn.tensor_process.process_state import (
    AdmittedRequest,
    CommittedStateToken,
    ProcessStateBackend,
    ProcessStateBackendError,
    ProcessStateDescription,
    ReleaseReceipt,
    SeedResult,
    StateVersionToken,
    validate_state_description,
    validate_state_token,
)


@dataclass(frozen=True)
class RoutedStateHandle:
    """Router-minted binding from one process to one representation backend."""

    process_id: str
    session_id: str
    backend_name: str
    inner_handle: object


class RoutedProcessStateBackend:
    """Dispatch multiple V2 representations behind one authority contract."""

    name = "routed-process-state-v1"
    contract_version = 2

    def __init__(
        self,
        backends: Mapping[str, ProcessStateBackend],
        *,
        default_backend: str,
        metadata_key: str = "djinn_state_backend",
    ) -> None:
        if type(metadata_key) is not str or not metadata_key:
            raise TypeError("metadata_key must be a nonempty exact str")
        normalized = dict(backends)
        if not normalized or any(type(key) is not str or not key for key in normalized):
            raise TypeError("backends require nonempty exact-string names")
        if default_backend not in normalized:
            raise ValueError("default_backend is not registered")
        identities: set[int] = set()
        required = ("seed", "advance", "describe", "snapshot", "place", "release", "stats")
        for key, backend in normalized.items():
            if getattr(backend, "contract_version", None) != 2:
                raise TypeError(f"backend {key!r} does not implement Contract V2")
            if type(getattr(backend, "name", None)) is not str or not backend.name:
                raise TypeError(f"backend {key!r} has no stable schema name")
            if any(not callable(getattr(backend, method, None)) for method in required):
                raise TypeError(f"backend {key!r} is incomplete")
            if id(backend) in identities:
                raise ValueError("one backend instance cannot occupy two router names")
            identities.add(id(backend))
        self.backends = MappingProxyType(normalized)
        self.default_backend = default_backend
        self.metadata_key = metadata_key

    def _backend(self, handle: RoutedStateHandle) -> ProcessStateBackend:
        if not isinstance(handle, RoutedStateHandle):
            raise TypeError("routed backend requires RoutedStateHandle")
        try:
            return self.backends[handle.backend_name]
        except KeyError as exc:  # pragma: no cover - handles are router minted
            raise ProcessStateBackendError("routed handle names an absent backend") from exc

    def _selected_backend(self, continuation: ContinuationBundle) -> str:
        """Read one exact string from the continuation's closed wire metadata.

        ``ContinuationBundle.metadata`` is intentionally stored in its encoded
        form.  Routing must not materialize tensors or use a permissive decoder,
        so this recognizes only the canonical top-level record/string shape.
        The ordinary continuation validator has already authenticated the tree.
        """
        root = continuation.metadata
        if type(root) is not dict or root.get("t") != "record" or type(root.get("v")) is not dict:
            raise ProcessStateBackendError("process image has invalid canonical metadata")
        encoded = root["v"].get(self.metadata_key)
        if encoded is None:
            return self.default_backend
        if type(encoded) is not dict or encoded.get("t") != "str" or type(encoded.get("v")) is not str:
            raise ProcessStateBackendError("state backend selector must be an exact string")
        return encoded["v"]

    def _outward_token(
        self, token: StateVersionToken, *, route: str,
    ) -> StateVersionToken:
        routed_topology = f"{len(route)}:{route}:{token.topology_digest}"
        if isinstance(token, CommittedStateToken):
            return replace(
                token,
                backend_schema=self.name,
                topology_digest=routed_topology,
            )
        return replace(
            token,
            backend_schema=self.name,
            topology_digest=routed_topology,
        )

    def _inward_token(
        self, token: StateVersionToken, backend: ProcessStateBackend, *, route: str,
    ) -> StateVersionToken:
        if token.backend_schema != self.name:
            raise ProcessStateBackendError("state token targets another routed backend")
        prefix = f"{len(route)}:{route}:"
        if not token.topology_digest.startswith(prefix):
            raise ProcessStateBackendError("state token targets another routed backend")
        return replace(
            token,
            backend_schema=backend.name,
            topology_digest=token.topology_digest[len(prefix):],
        )

    def _outward_description(
        self,
        description: ProcessStateDescription,
        *,
        process_id: str,
        session_id: str,
        backend: ProcessStateBackend,
        route: str,
    ) -> ProcessStateDescription:
        validate_state_description(
            description,
            process_id=process_id,
            session_id=session_id,
            backend_schema=backend.name,
        )
        token = description.state_token
        if token is None:
            raise ProcessStateBackendError("routed backend description omitted its token")
        return replace(
            description,
            state_token=self._outward_token(token, route=route),
        )

    def seed(
        self,
        *,
        process_id: str,
        session_id: str,
        continuation: ContinuationBundle,
    ) -> SeedResult:
        selected = self._selected_backend(continuation)
        if type(selected) is not str or selected not in self.backends:
            raise ProcessStateBackendError("process image selects an unregistered state backend")
        backend = self.backends[selected]
        seeded = backend.seed(
            process_id=process_id,
            session_id=session_id,
            continuation=continuation,
        )
        if not isinstance(seeded, SeedResult):
            raise ProcessStateBackendError("routed backend returned an invalid seed result")
        validate_state_token(seeded.token, process_id=process_id, session_id=session_id)
        outward_description = self._outward_description(
            seeded.description,
            process_id=process_id,
            session_id=session_id,
            backend=backend,
            route=selected,
        )
        outward_token = self._outward_token(seeded.token, route=selected)
        if outward_description.state_token != outward_token:
            raise ProcessStateBackendError("seed token and description token disagree")
        return SeedResult(
            handle=RoutedStateHandle(process_id, session_id, selected, seeded.handle),
            token=outward_token,
            description=outward_description,
        )

    def advance(
        self,
        handle: object,
        *,
        request: AdmittedRequest,
        publication_guard: Callable[[], ContextManager[Any]],
    ) -> dict[str, Any]:
        routed = handle
        if not isinstance(routed, RoutedStateHandle):
            raise TypeError("routed backend requires RoutedStateHandle")
        if request.process_id != routed.process_id or request.session_id != routed.session_id:
            raise ProcessStateBackendError("request identity differs from routed handle")
        backend = self._backend(routed)
        inward = replace(
            request,
            expected_state=self._inward_token(
                request.expected_state,
                backend,
                route=routed.backend_name,
            ),
        )
        result = backend.advance(
            routed.inner_handle,
            request=inward,
            publication_guard=publication_guard,
        )
        # Token translation is symmetric.  Returning an inner committed token
        # would make ProcessAuthority compare the child schema/topology with
        # the router's outward description and reject every typed commit.
        if isinstance(result, CommittedStateToken):
            return {
                "committed_state": self._outward_token(
                    result, route=routed.backend_name,
                ),
            }
        if (
            isinstance(result, tuple)
            and len(result) == 2
            and isinstance(result[0], CommittedStateToken)
            and isinstance(result[1], Mapping)
        ):
            outward = dict(result[1])
            outward["committed_state"] = self._outward_token(
                result[0], route=routed.backend_name,
            )
            return outward
        if isinstance(result, Mapping):
            outward = dict(result)
            committed = outward.get("committed_state")
            if committed is not None:
                if not isinstance(committed, CommittedStateToken):
                    raise ProcessStateBackendError(
                        "routed backend returned an invalid committed token"
                    )
                outward["committed_state"] = self._outward_token(
                    committed, route=routed.backend_name,
                )
            return outward
        raise ProcessStateBackendError("routed backend returned an invalid advance result")

    def describe(self, handle: object) -> ProcessStateDescription:
        if not isinstance(handle, RoutedStateHandle):
            raise TypeError("routed backend requires RoutedStateHandle")
        backend = self._backend(handle)
        return self._outward_description(
            backend.describe(handle.inner_handle),
            process_id=handle.process_id,
            session_id=handle.session_id,
            backend=backend,
            route=handle.backend_name,
        )

    def snapshot(self, handle: object) -> ContinuationBundle:
        if not isinstance(handle, RoutedStateHandle):
            raise TypeError("routed backend requires RoutedStateHandle")
        return self._backend(handle).snapshot(handle.inner_handle)

    def place(self, handle: object, *, target: str) -> dict[str, Any]:
        if not isinstance(handle, RoutedStateHandle):
            raise TypeError("routed backend requires RoutedStateHandle")
        return dict(self._backend(handle).place(handle.inner_handle, target=target))

    def release(self, handle: object) -> ReleaseReceipt:
        if not isinstance(handle, RoutedStateHandle):
            raise TypeError("routed backend requires RoutedStateHandle")
        receipt = self._backend(handle).release(handle.inner_handle)
        if not isinstance(receipt, ReleaseReceipt):
            raise ProcessStateBackendError("routed backend returned an invalid release receipt")
        return receipt

    def stats(self) -> Mapping[str, int]:
        totals: dict[str, int] = {
            "entries": 0,
            "resident_states": 0,
            "parked_states": 0,
        }
        for backend in self.backends.values():
            for key, value in backend.stats().items():
                if type(key) is not str or type(value) is not int or value < 0:
                    raise ProcessStateBackendError("routed backend returned invalid statistics")
                totals[key] = totals.get(key, 0) + value
        return MappingProxyType(totals)


__all__ = ["RoutedProcessStateBackend", "RoutedStateHandle"]
