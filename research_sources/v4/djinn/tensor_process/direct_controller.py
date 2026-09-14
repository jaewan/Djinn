"""Equal-information local controller for isolating ProcessAuthority overhead."""

from __future__ import annotations

import threading
from typing import Any, Mapping

import torch

from djinn.core.request_merkle import request_merkle_digest, snapshot_verified_inputs
from djinn.core.transition_registry import TransitionSpec
from djinn.tensor_process.artifact import ArtifactStore
from djinn.tensor_process.process_image import ProcessImage
from djinn.tensor_process.resources import DeviceResourceLedger
from djinn.tensor_process.state_engine import (
    await_resident_attempt, validate_resident_attempt,
)
from djinn.tensor_process.transition_lease import (
    TransitionLease, WorkingSetEvidence,
)


class DirectControllerError(RuntimeError):
    pass


def _copy(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, Mapping):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_copy(item) for item in value)
    if isinstance(value, list):
        return [_copy(item) for item in value]
    return value


class DirectTransactionController:
    """Same graph, Text, Data, lease, request identity, and receipt semantics.

    It deliberately omits capabilities, adoption, placement generations and
    network framing. Comparisons against it isolate that ProcessAuthority tax;
    it is not a weaker-information service baseline.
    """

    def __init__(
        self, *, engine: Any, artifact_store: ArtifactStore,
        resource_ledger: DeviceResourceLedger, spec: TransitionSpec,
    ) -> None:
        self.engine = engine
        self.artifact_store = artifact_store
        self.resource_ledger = resource_ledger
        self.spec = spec
        self._lock = threading.RLock()
        self._receipts: dict[str, tuple[str, dict[str, Any]]] = {}

    def execute(
        self, *, request_id: str, expected_version: int,
        inputs: Mapping[str, Any],
    ) -> dict[str, Any]:
        if type(request_id) is not str or not request_id:
            raise DirectControllerError("request_id is required")
        with self._lock:
            execution_inputs, _ = snapshot_verified_inputs({
                **dict(inputs), "_request_id": request_id,
            })
            digest = request_merkle_digest(
                session_id="direct-controller",
                continuation_id="root", transition_id=request_id,
                transition_digest=self.spec.digest,
                schema_version=self.spec.schema_version,
                continuation_states={"root": "resident"},
                expected_versions={"root": expected_version},
                input_root=execution_inputs.input_root,
                generators_consumed=self.spec.generators_consumed,
            )
            prior = self._receipts.get(request_id)
            if prior is not None:
                execution_inputs.close()
                if prior[0] != digest:
                    raise DirectControllerError("changed request-id reuse collided")
                receipt = _copy(prior[1]); receipt["replayed"] = True
                return receipt
            if self.engine.version != expected_version:
                execution_inputs.close()
                raise DirectControllerError("resident state version conflict")
            artifact_digest = self.spec.binds.get("model_manifest_digest")
            artifact_lease = self.artifact_store.acquire(artifact_digest)
            transition_lease = None
            attempt = None
            published = False
            try:
                image = artifact_lease.payload
                if not isinstance(image, ProcessImage):
                    raise DirectControllerError("artifact is not a ProcessImage")
                contract = image.resolve_contract(
                    self.spec.binds["transaction_contract_digest"]
                ).contract
                transition_lease = TransitionLease.acquire(
                    ledger=self.resource_ledger, contract=contract,
                    owner=f"direct/{request_id}",
                    evidence=WorkingSetEvidence(
                        text_bytes=sum(
                            storage.nbytes for storage in artifact_lease.manifest.storages
                        ),
                        committed_data_bytes=int(self.engine.stats()["resident_bytes"]),
                        artifact_generation=artifact_lease.generation,
                    ),
                )
                attempt = self.engine.prepare(
                    spec=self.spec, inputs=execution_inputs,
                    artifact_lease=artifact_lease,
                    transition_lease=transition_lease,
                    request_commitment=digest,
                )
                validate_resident_attempt(
                    attempt, expected_next_version=expected_version + 1,
                )
                await_resident_attempt(attempt)
                artifact_lease.validate_integrity()
                self.engine.validate(attempt)
                artifact_lease.close()
                self.engine.commit(attempt)
                published = True
                receipt = {
                    "status": "success", "outputs": _copy(attempt.outputs),
                    "continuation_version": attempt.next_version,
                    "content_root": attempt.content_root, "replayed": False,
                    "model_manifest_digest": artifact_digest,
                    "transaction_contract_digest": contract.digest,
                }
                self._receipts[request_id] = (digest, _copy(receipt))
                return _copy(receipt)
            except BaseException:
                if attempt is not None and not published:
                    self.engine.abort(attempt)
                raise
            finally:
                artifact_lease.close()
                if transition_lease is not None:
                    transition_lease.close()
                execution_inputs.close()


__all__ = ["DirectControllerError", "DirectTransactionController"]
