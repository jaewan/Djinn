"""ProcessAuthority-subordinate execution of ProcessImage programs on TensorHeap."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from djinn.core.continuation_bundle import ContinuationBundle
from djinn.core.transition_registry import TransitionSpec
from djinn.tensor_process.process_image import ProcessImage, ProcessImageError
from djinn.tensor_process.tensor_heap import (
    TensorHeap, TensorHeapAttempt, TensorHeapError,
)
from djinn.tensor_process.transaction_contract import PortRole
from djinn.tensor_process.transition_lease import TransitionLease
from djinn.tensor_process.storage_identity import (
    backing_storage_keys, has_backing_storage,
)


class TensorHeapProcessError(TensorHeapError):
    pass


def _storage_key(tensor: torch.Tensor) -> tuple[str, int]:
    return str(tensor.device), int(tensor.untyped_storage()._cdata)


class TensorHeapProcessEngine:
    """One Data authority for replace and append transaction contracts."""

    name = "tensor_heap_process/v1"
    discipline = "tensor_heap_root/v1"

    def __init__(
        self, *, expected_image_digest: str,
        device_reservation_bytes: int,
    ) -> None:
        if type(expected_image_digest) is not str or not expected_image_digest:
            raise ValueError("expected_image_digest is required")
        if type(device_reservation_bytes) is not int or device_reservation_bytes <= 0:
            raise ValueError("device_reservation_bytes must be positive")
        self.expected_image_digest = expected_image_digest
        self.device_reservation_bytes = device_reservation_bytes
        self._heap: TensorHeap | None = TensorHeap()
        self._parked: ContinuationBundle | None = None
        self._parked_root: str | None = None
        self._device = torch.device("cpu")
        self._destroyed = False
        self._seed_attempted = False
        self._expected_attempt: TensorHeapAttempt | None = None

    @property
    def creation_identity(self) -> str:
        return (
            f"{self.name}:image={self.expected_image_digest}:"
            f"reservation={self.device_reservation_bytes}"
        )

    @property
    def version(self) -> int:
        self._require_live()
        if self._heap is not None:
            return self._heap.version
        assert self._parked is not None
        return int(self._parked.version)

    @property
    def residency(self) -> str:
        self._require_live()
        return "parked" if self._parked is not None else "resident"

    def seed(self, bundle: ContinuationBundle, *, device: torch.device) -> None:
        self._require_not_seeded()
        self._seed_attempted = True
        assert self._heap is not None
        self._device = torch.device(device)
        self._heap.seed(bundle, device=self._device)
        if self._heap.resident_bytes > self.device_reservation_bytes:
            self._heap.destroy()
            raise TensorHeapProcessError("seed exceeds TensorHeap Data reservation")

    def prepare(
        self, *, spec: TransitionSpec, inputs: Mapping[str, Any],
        artifact_lease: Any = None, transition_lease: Any = None,
        ingress_certifier: object | None = None,
        request_commitment: str | None = None,
    ) -> TensorHeapAttempt:
        del ingress_certifier
        heap = self._require_resident()
        if artifact_lease is None:
            raise TensorHeapProcessError("TensorHeap transition lacks ProcessImage Text")
        image = getattr(artifact_lease, "payload", None)
        if not isinstance(image, ProcessImage):
            raise TensorHeapProcessError("artifact payload is not a ProcessImage")
        if image.digest != self.expected_image_digest:
            raise TensorHeapProcessError("process image differs from process creation")
        if spec.binds.get("process_image_digest") != image.digest:
            raise TensorHeapProcessError("transition does not bind this ProcessImage")
        contract_digest = spec.binds.get("transaction_contract_digest")
        if type(contract_digest) is not str:
            raise TensorHeapProcessError("transition lacks a transaction contract")
        try:
            admitted = image.resolve_contract(contract_digest)
        except ProcessImageError as exc:
            raise TensorHeapProcessError("transaction contract is not admitted") from exc
        contract = admitted.contract
        if not isinstance(transition_lease, TransitionLease):
            raise TensorHeapProcessError("transaction lacks a complete working-set lease")
        transition_lease.validate_contract(contract)
        if transition_lease.evidence.artifact_generation != artifact_lease.generation:
            raise TensorHeapProcessError("Text generation changed after reservation")
        allowed_inputs = {
            port.name for port in contract.inputs if port.role is PortRole.EPHEMERAL
        }
        supplied = set(inputs) - {"_request_id"}
        if supplied != allowed_inputs:
            raise TensorHeapProcessError("transaction inputs differ from the contract")
        ordered_inputs = []
        for port in contract.inputs:
            if port.role is PortRole.DATA_READ:
                ordered_inputs.append(heap.read(port.name))
            else:
                ordered_inputs.append(inputs[port.name])
        placement = getattr(artifact_lease, "placement", None)
        if placement is None:
            raise TensorHeapProcessError("ProcessImage lacks physical Text placement")
        result = admitted.executable(placement, tuple(ordered_inputs))
        values = (result,) if torch.is_tensor(result) else tuple(result)
        if len(values) != len(contract.outputs):
            raise TensorHeapProcessError("transaction output arity changed")
        replacements: dict[str, torch.Tensor] = {}
        appends: dict[str, torch.Tensor] = {}
        public: dict[str, torch.Tensor] = {}
        for port, value in zip(contract.outputs, values):
            if not torch.is_tensor(value):
                raise TensorHeapProcessError("transaction returned a non-tensor")
            if port.role is PortRole.DATA_SUCCESSOR:
                assert port.target is not None
                replacements[port.target] = value
            elif port.role is PortRole.DATA_APPEND_DELTA:
                assert port.target is not None
                appends[port.target] = value
            elif port.role is PortRole.PUBLIC_OUTPUT:
                public[port.name] = value
        retained_storage = {
            _storage_key(tensor)
            for tensor in tuple(replacements.values()) + tuple(appends.values())
            if has_backing_storage(tensor)
        }
        if retained_storage & backing_storage_keys(public):
            raise TensorHeapProcessError("public output aliases retained Data")
        attempt = heap.prepare(
            replacements=replacements, appends=appends, outputs=public,
            contract_digest=contract.digest,
            causal_commitment=request_commitment,
        )
        unique = {}
        for segments in attempt.tensors.values():
            for tensor in segments:
                unique.setdefault(_storage_key(tensor), tensor)
        if sum(
            int(tensor.untyped_storage().nbytes()) for tensor in unique.values()
        ) > self.device_reservation_bytes:
            raise TensorHeapProcessError("candidate exceeds TensorHeap Data reservation")
        self._expected_attempt = attempt
        return attempt

    def validate(self, attempt: TensorHeapAttempt) -> None:
        heap = self._require_resident()
        if self._expected_attempt is not attempt:
            raise TensorHeapProcessError("attempt was not prepared by this engine")
        heap.validate(attempt)

    def commit(self, attempt: TensorHeapAttempt) -> None:
        heap = self._require_resident()
        if self._expected_attempt is not attempt:
            raise TensorHeapProcessError("attempt was not prepared by this engine")
        heap.commit(attempt)
        self._expected_attempt = None

    def abort(self, attempt: TensorHeapAttempt | None = None) -> None:
        if self._heap is not None:
            self._heap.abort(attempt)
        if self._expected_attempt is attempt:
            self._expected_attempt = None

    def snapshot(self) -> ContinuationBundle:
        self._require_live()
        if self._parked is not None:
            return self._parked
        return self._require_resident().snapshot()

    def park_payload_nbytes(self) -> int:
        return len(self.snapshot().payload)

    def park(self) -> None:
        heap = self._require_resident()
        self._parked_root = heap.root.content_root
        self._parked = heap.snapshot()
        heap.destroy()
        self._heap = None

    def restore(self) -> None:
        self._require_live()
        if self._parked is None:
            return
        heap = TensorHeap()
        heap.seed(self._parked, device=self._device)
        self._heap = heap
        self._parked = None
        self._parked_root = None

    def destroy(self) -> None:
        if self._heap is not None:
            self._heap.destroy()
        self._heap = None
        self._parked = None
        self._parked_root = None
        self._destroyed = True

    def stats(self) -> Mapping[str, Any]:
        self._require_live()
        resident = 0 if self._heap is None else self._heap.resident_bytes
        return {
            "name": self.name, "discipline": self.discipline,
            "resident_bytes": resident, "reserved_bytes": resident,
            "parked_bytes": 0 if self._parked is None else len(self._parked.payload),
            "residency": self.residency,
            "content_root": (
                self._heap.root.content_root if self._heap is not None
                else self._parked_root
            ),
        }

    def _require_not_seeded(self) -> None:
        if self._destroyed or self._seed_attempted:
            raise TensorHeapProcessError("TensorHeap process engine is not seedable")

    def _require_live(self) -> None:
        if (
            self._destroyed or not self._seed_attempted
            or (self._heap is None and self._parked is None)
        ):
            raise TensorHeapProcessError("TensorHeap process engine is not live")

    def _require_resident(self) -> TensorHeap:
        self._require_live()
        if self._heap is None:
            raise TensorHeapProcessError("TensorHeap process must be restored")
        return self._heap


__all__ = ["TensorHeapProcessEngine", "TensorHeapProcessError"]
