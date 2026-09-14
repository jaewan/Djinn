"""Complete pre-execution working-set reservation for one transition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from djinn.tensor_process.resources import (
    DeviceResourceLedger, ResourceBundle, ResourceLease, ResourceRequest,
)
from djinn.tensor_process.transaction_contract import TransactionContract


class TransitionLeaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class WorkingSetEvidence:
    text_bytes: int
    committed_data_bytes: int
    artifact_generation: int

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if type(value) is not int or value < 0:
                raise TransitionLeaseError(
                    f"working-set {name} must be a non-negative exact int"
                )


class TransitionLease:
    """Linear ownership of every private byte needed by one transaction."""

    def __init__(
        self, *, contract: TransactionContract, owner: str,
        evidence: WorkingSetEvidence, bundle: ResourceBundle,
    ) -> None:
        self.contract = contract
        self.owner = owner
        self.evidence = evidence
        self._bundle = bundle
        self._closed = False
        self._candidate_delegated_bytes = 0

    @classmethod
    def acquire(
        cls, *, ledger: DeviceResourceLedger, contract: TransactionContract,
        owner: str, evidence: WorkingSetEvidence,
    ) -> "TransitionLease":
        if evidence.text_bytes != contract.resources.text_bytes:
            raise TransitionLeaseError("complete Text working set differs from contract")
        if evidence.committed_data_bytes > contract.resources.committed_data_bytes:
            raise TransitionLeaseError("committed Data exceeds its contract bound")
        bounds = contract.resources
        requests = tuple(request for request in (
            ResourceRequest("candidate", owner, bounds.candidate_data_bytes),
            ResourceRequest("stack", owner, bounds.stack_bytes),
            ResourceRequest("ingress", owner, bounds.ingress_bytes),
            ResourceRequest("compile", owner, bounds.compile_bytes),
            ResourceRequest("retiring", owner, bounds.retiring_bytes),
        ) if request.nbytes)
        if not requests:
            # Preserve a linear lease even for a genuinely allocation-free
            # transaction without minting five meaningless zero-byte tokens.
            requests = (ResourceRequest("stack", owner, 0),)
        bundle = ledger.reserve_many(requests)
        return cls(
            contract=contract, owner=owner, evidence=evidence, bundle=bundle,
        )

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def reserved_bytes(self) -> int:
        return self._bundle.nbytes

    @property
    def candidate_delegated_bytes(self) -> int:
        return self._candidate_delegated_bytes

    def delegate_candidate(self, *, owner: str) -> ResourceLease:
        """Transfer candidate capacity to the Data authority exactly once.

        This changes ownership in the ledger but never reserves additional
        capacity.  Closing this transition subsequently releases only the
        reservations which were not delegated.
        """

        if self._closed:
            raise TransitionLeaseError("transition lease is closed")
        if self._candidate_delegated_bytes:
            raise TransitionLeaseError("candidate reservation was already delegated")
        expected = self.contract.resources.candidate_data_bytes
        if expected <= 0:
            raise TransitionLeaseError("transition has no candidate reservation")
        try:
            lease = self._bundle.transfer(
                category="candidate", owner=owner, nbytes=expected,
            )
        except Exception as exc:
            raise TransitionLeaseError("candidate reservation transfer failed") from exc
        self._candidate_delegated_bytes = lease.nbytes
        return lease

    def validate_contract(self, contract: TransactionContract) -> None:
        if self._closed:
            raise TransitionLeaseError("transition lease is closed")
        if contract.digest != self.contract.digest:
            raise TransitionLeaseError("transition lease contract changed")

    def close(self) -> None:
        if self._closed:
            return
        self._bundle.close()
        self._closed = True

    def inventory(self) -> dict[str, Any]:
        return {
            "contract_digest": self.contract.digest,
            "owner": self.owner,
            "artifact_generation": self.evidence.artifact_generation,
            "reserved_bytes": self.reserved_bytes,
            "candidate_delegated_bytes": self.candidate_delegated_bytes,
            "closed": self.closed,
        }

    def __enter__(self) -> "TransitionLease":
        if self._closed:
            raise TransitionLeaseError("transition lease is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        self.close()


__all__ = ["TransitionLease", "TransitionLeaseError", "WorkingSetEvidence"]
