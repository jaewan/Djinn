"""Validated, immutable addressing for a set of Djinn workers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional, Union


WorkerAddressSpec = Union[str, Mapping[str, str]]


@dataclass(frozen=True)
class WorkerEndpoint:
    worker_id: str
    address: str


class WorkerRegistry:
    """Resolve stable worker identities to transport endpoints.

    A mapping is required for multi-worker operation because addresses are not
    identities: failover, DNS and port remapping must not silently change the
    worker named by an epoch fence or execution receipt.
    """

    def __init__(self, spec: Optional[WorkerAddressSpec]) -> None:
        if spec is None:
            spec = "localhost:5556"
        if isinstance(spec, str):
            pairs = [("default", spec)]
        elif isinstance(spec, Mapping):
            pairs = list(spec.items())
        else:
            raise TypeError("server_address must be a host:port string or worker-ID mapping")
        if not pairs:
            raise ValueError("at least one worker endpoint is required")

        endpoints = {}
        addresses = set()
        for worker_id, address in pairs:
            if not isinstance(worker_id, str) or not worker_id.strip():
                raise ValueError("worker IDs must be non-empty strings")
            if not isinstance(address, str) or not address.strip():
                raise ValueError("worker addresses must be non-empty strings")
            worker_id, address = worker_id.strip(), address.strip()
            if worker_id in endpoints:
                raise ValueError(f"duplicate worker ID: {worker_id}")
            if address in addresses:
                raise ValueError(f"duplicate worker address: {address}")
            endpoints[worker_id] = WorkerEndpoint(worker_id, address)
            addresses.add(address)
        self._endpoints = endpoints
        self._default_id = next(iter(endpoints))

    @property
    def default_worker_id(self) -> str:
        return self._default_id

    def resolve(self, worker_id: Optional[str] = None) -> WorkerEndpoint:
        key = self._default_id if worker_id is None else worker_id
        try:
            return self._endpoints[key]
        except KeyError as exc:
            raise KeyError(f"unknown worker ID {key!r}") from exc

    def endpoints(self) -> tuple[WorkerEndpoint, ...]:
        return tuple(self._endpoints.values())

    def as_dict(self) -> dict[str, str]:
        return {key: endpoint.address for key, endpoint in self._endpoints.items()}
