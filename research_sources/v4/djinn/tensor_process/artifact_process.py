"""Resident activation state executed by a placement-bound ArtifactPipeline."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
from typing import Any, Mapping, Optional

import torch

from djinn.core.continuation_bundle import (
    ContinuationBundle, build_continuation, restore_continuation,
    validate_continuation,
)
from djinn.core.transition_registry import TransitionSpec
from djinn.tensor_process.artifact import ArtifactError
from djinn.tensor_process.artifact_executable import ArtifactPipelineExecutable
from djinn.tensor_process.state_engine import (
    CompletionFence, FunctionalReplaceStateEngine, ResidentAttempt,
    completion_fence_for,
)


ARTIFACT_ACTIVATION_SCHEMA = "djinn.artifact-activation/v1"


class ArtifactProcessError(ArtifactError):
    pass


def _payload(tensor: torch.Tensor) -> bytes:
    value = tensor.detach().to("cpu").contiguous().view(torch.uint8)
    return memoryview(value.numpy()).tobytes()


@dataclass(frozen=True)
class ArtifactActivationAttempt:
    tensors: Mapping[str, torch.Tensor]
    tensor_versions: Mapping[str, int]
    outputs: Mapping[str, Any]
    content_root: str
    next_version: int
    completion_fence: CompletionFence


class ArtifactActivationProcessEngine(FunctionalReplaceStateEngine):
    """Minimal workload-neutral process engine for explicit artifact regions.

    It owns one mutable activation value. Code and immutable Text arrive only
    through an ArtifactLease; no model key, Python module registry, parameter
    object, or CUDA pointer is part of the process identity.
    """

    name = "artifact_activation_process/v1"
    discipline = "functional_replace/v1"

    def __init__(
        self, *, expected_program_digest: str,
        device_reservation_bytes: Optional[int] = None,
    ) -> None:
        if type(expected_program_digest) is not str or not expected_program_digest:
            raise ValueError("expected_program_digest is required")
        if device_reservation_bytes is not None and (
            type(device_reservation_bytes) is not int or device_reservation_bytes <= 0
        ):
            raise ValueError("device_reservation_bytes must be a positive exact int")
        self.expected_program_digest = expected_program_digest
        self.device_reservation_bytes = device_reservation_bytes
        self._device = torch.device("cpu")
        self._tensor: Optional[torch.Tensor] = None
        self._tensor_version = 0
        self._logical_version = 0
        self._content_root = ""
        self._session_id = ""
        self._continuation_id = ""
        self._parked: Optional[ContinuationBundle] = None
        self._destroyed = False
        self._functional_replace_init()

    @property
    def creation_identity(self) -> str:
        return (
            f"{self.name}:program={self.expected_program_digest}:"
            f"reservation={self.device_reservation_bytes}"
        )

    @property
    def version(self) -> int:
        self._require_live()
        return self._logical_version

    @property
    def residency(self) -> str:
        self._require_live()
        return "parked" if self._parked is not None else "resident"

    def seed(self, bundle: ContinuationBundle, *, device: torch.device) -> None:
        if self._tensor is not None or self._parked is not None or self._destroyed:
            raise ArtifactProcessError("artifact process engine is single-use")
        validate_continuation(bundle)
        tensors, metadata = restore_continuation(bundle, device=device)
        if set(tensors) != {"activation"}:
            raise ArtifactProcessError("artifact process seed requires one activation")
        if metadata.get("schema") != ARTIFACT_ACTIVATION_SCHEMA:
            raise ArtifactProcessError("artifact process seed has the wrong schema")
        tensor = tensors["activation"]
        if not tensor.is_contiguous() or tensor.requires_grad:
            raise ArtifactProcessError("artifact process activation must be dense and detached")
        self._device = torch.device(device)
        self._tensor = tensor
        self._tensor_version = int(tensor._version)
        self._logical_version = int(bundle.version)
        root = metadata.get("resident_content_root", bundle.digest)
        if type(root) is not str or len(root) != 64:
            raise ArtifactProcessError("artifact process content root is invalid")
        try:
            bytes.fromhex(root)
        except ValueError as exc:
            raise ArtifactProcessError("artifact process content root is invalid") from exc
        self._content_root = root
        self._session_id = bundle.session_id
        self._continuation_id = bundle.continuation_id

    def prepare(
        self, *, spec: TransitionSpec, inputs: Mapping[str, Any],
        artifact_lease: object | None = None, ingress_certifier: object | None = None,
    ) -> ArtifactActivationAttempt:
        del ingress_certifier
        self._require_resident()
        if set(inputs) - {"_request_id"}:
            raise ArtifactProcessError("artifact activation transition accepts no inputs")
        if spec.binds.get("artifact_program_digest") != self.expected_program_digest:
            raise ArtifactProcessError("transition names the wrong artifact program")
        if artifact_lease is None:
            raise ArtifactProcessError("artifact activation transition lacks Text lease")
        pipeline = getattr(artifact_lease, "payload", None)
        if not isinstance(pipeline, ArtifactPipelineExecutable):
            raise ArtifactProcessError("artifact lease lacks its admitted executable")
        if pipeline.program_digest != self.expected_program_digest:
            raise ArtifactProcessError("artifact lease has the wrong executable")
        manifest = getattr(artifact_lease, "manifest", None)
        if getattr(manifest, "digest", None) != pipeline.manifest_digest:
            raise ArtifactProcessError("artifact executable and Text manifest differ")
        placement = getattr(artifact_lease, "placement", None)
        if placement is None:
            raise ArtifactProcessError("artifact executable lacks physical Text placement")
        assert self._tensor is not None
        before = int(self._tensor._version)
        candidate = pipeline(placement, self._tensor)
        if int(self._tensor._version) != before:
            raise ArtifactProcessError("artifact program mutated committed activation")
        if not candidate.is_contiguous():
            candidate = candidate.contiguous()
        raw = _payload(candidate)
        digest = hashlib.sha256()
        digest.update(b"djinn/artifact-activation-attempt/v1\0")
        digest.update(self._content_root.encode("ascii"))
        digest.update(spec.digest.encode("ascii"))
        digest.update(hashlib.sha256(raw).digest())
        return ArtifactActivationAttempt(
            tensors={"activation": candidate},
            tensor_versions={"activation": int(candidate._version)},
            outputs={}, content_root=digest.hexdigest(),
            next_version=self._logical_version + 1,
            completion_fence=completion_fence_for(candidate.device),
        )

    def _committed_tensors(self) -> Mapping[str, torch.Tensor]:
        self._require_resident()
        assert self._tensor is not None
        return {"activation": self._tensor}

    def _committed_versions(self) -> Mapping[str, int]:
        return {"activation": self._tensor_version}

    def _validate_prepared_attempt(self, attempt: ResidentAttempt) -> None:
        if not isinstance(attempt, ArtifactActivationAttempt):
            raise ArtifactProcessError("attempt is not artifact activation state")
        if attempt.tensor_versions != {
            "activation": int(attempt.tensors["activation"]._version)
        }:
            raise ArtifactProcessError("artifact activation candidate changed")

    def _install_private_attempt(self, attempt: ResidentAttempt) -> None:
        assert isinstance(attempt, ArtifactActivationAttempt)
        self._tensor = attempt.tensors["activation"]
        self._tensor_version = attempt.tensor_versions["activation"]
        self._logical_version = attempt.next_version
        self._content_root = attempt.content_root

    def snapshot(self) -> ContinuationBundle:
        self._require_live()
        if self._parked is not None:
            return copy.deepcopy(self._parked)
        assert self._tensor is not None
        return build_continuation(
            session_id=self._session_id, continuation_id=self._continuation_id,
            tensors={"activation": self._tensor},
            metadata={
                "schema": ARTIFACT_ACTIVATION_SCHEMA,
                "resident_content_root": self._content_root,
            },
            version=self._logical_version, produced_by=self.name,
        )

    def park_payload_nbytes(self) -> int:
        if self._parked is not None:
            return len(self._parked.payload)
        assert self._tensor is not None
        return int(self._tensor.untyped_storage().nbytes())

    def park(self) -> None:
        if self._parked is None:
            self._parked = self.snapshot()
            self._tensor = None

    def restore(self) -> None:
        if self._parked is None:
            return
        bundle = self._parked
        tensors, _ = restore_continuation(bundle, device=self._device)
        self._tensor = tensors["activation"]
        self._tensor_version = int(self._tensor._version)
        self._parked = None

    def destroy(self) -> None:
        self._tensor = None
        self._parked = None
        self._destroyed = True

    def stats(self) -> Mapping[str, Any]:
        self._require_live()
        resident = 0 if self._tensor is None else int(self._tensor.untyped_storage().nbytes())
        parked = 0 if self._parked is None else len(self._parked.payload)
        return {
            "name": self.name, "discipline": self.discipline,
            "resident_bytes": resident, "reserved_bytes": resident,
            "parked_bytes": parked, "residency": self.residency,
            "content_root": self._content_root,
        }

    def _require_live(self) -> None:
        if self._destroyed or (self._tensor is None and self._parked is None):
            raise ArtifactProcessError("artifact process engine is not live")

    def _require_resident(self) -> None:
        self._require_live()
        if self._parked is not None:
            raise ArtifactProcessError("artifact process must be restored")
        assert self._tensor is not None
        if int(self._tensor._version) != self._tensor_version:
            raise ArtifactProcessError("committed activation changed outside publication")


def build_artifact_activation_seed(
    *, session_id: str, activation: torch.Tensor, version: int = 0,
) -> ContinuationBundle:
    return build_continuation(
        session_id=session_id, continuation_id="activation",
        tensors={"activation": activation.detach()},
        metadata={"schema": ARTIFACT_ACTIVATION_SCHEMA}, version=version,
    )


__all__ = [
    "ARTIFACT_ACTIVATION_SCHEMA", "ArtifactActivationAttempt",
    "ArtifactActivationProcessEngine", "ArtifactProcessError",
    "build_artifact_activation_seed",
]
