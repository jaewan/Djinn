"""Private fresh-output training transition for the resident-root kernel.

The registered functional executable creates the sole unpublished successor.
There is no clone-initialized destination and no copy epilogue.  This module is
deliberately absent from the package-root API while physical allocator bounds,
worker teardown, and ProcessAuthority migration remain unproved.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import struct
import threading
from typing import Mapping, Sequence

import torch

from djinn.core.request_merkle import IngressTensorBatch, VerifiedInputMapping
from djinn.tensor_process.execution_domain import (
    DomainTerminalFence, SingleStreamExecutionDomain,
)
from djinn.tensor_process.physical_allocation import (
    PhysicalAllocationAuthority, PhysicalAllocationObservation,
    PhysicalAllocationTicket,
)
from djinn.tensor_process.resident_root import (
    ResidentRootKernel, SnapshotReadLease,
)
from djinn.tensor_process.resources import (
    DeviceResourceLedger, ResourceAdmissionError, ResourceBundle,
    ResourceLease, ResourceRequest,
)
from djinn.tensor_process.tensor_heap import (
    TENSOR_HEAP_SCHEMA, TensorHeapRoot, TensorHeapView, _heap_view,
    _unique_nbytes,
)
from djinn.tensor_process.text_arena import (
    TextArenaBorrowToken, TextArenaExecutionLease, TextArenaPlacement,
)
from djinn.tensor_process.text_placement import TextPlacementCapability
from djinn.tensor_process.state_engine import ImmediateCompletionFence
from djinn.tensor_process.training_executable import (
    TrainingStepExecutable, TrainingStepResult,
)
from djinn.tensor_process.worker_fatal import WorkerEpochFatalController


class FreshTrainingTransitionError(RuntimeError):
    pass


def _hex(value: str, *, field: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise FreshTrainingTransitionError(f"{field} must be SHA-256 hex")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise FreshTrainingTransitionError(f"{field} must be SHA-256 hex") from exc
    if value != value.lower():
        raise FreshTrainingTransitionError(f"{field} must be canonical lowercase hex")
    return value


def _digest(domain: bytes, value: object) -> str:
    body = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(domain + b"\0" + body).hexdigest()


def _storage_identity(tensor: torch.Tensor) -> tuple[str, int]:
    return str(tensor.device), int(tensor.untyped_storage()._cdata)


def _semantic_bytes(tensors: Mapping[str, torch.Tensor]) -> int:
    return _unique_nbytes(tuple(tensors.values()))


@dataclass(frozen=True)
class FreshTrainingResourceBounds:
    candidate_data_bytes: int
    workspace_bytes: int
    text_bytes: int
    ingress_bytes: int = 0

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if type(value) is not int or value < 0:
                raise FreshTrainingTransitionError(
                    f"{name} must be a non-negative exact int"
                )
        if self.candidate_data_bytes <= 0:
            raise FreshTrainingTransitionError("candidate Data must be non-empty")


@dataclass(frozen=True)
class FreshTransitionStorageCensus:
    committed_storage_ids: tuple[tuple[str, int], ...]
    candidate_storage_ids: tuple[tuple[str, int], ...]
    committed_bytes: int
    candidate_bytes: int
    complete_data_images: int


class _VerifiedFreshIngress:
    """Retain authority-certified staged inputs through the terminal fence."""

    def __init__(
        self, *, mapping: VerifiedInputMapping, certifier: object,
        batch: IngressTensorBatch,
    ) -> None:
        self.mapping = mapping
        self.certifier = certifier
        self.batch = batch
        self.transfers = tuple(batch.transfers)
        self.state = "STAGED"
        mapping.validate_transfers(self.transfers, certifier=certifier)

    @property
    def readiness(self):
        return self.batch.readiness

    def close_drained(
        self, fence: DomainTerminalFence,
        domain: SingleStreamExecutionDomain,
    ) -> None:
        if self.state == "CLOSED":
            return
        if self.state != "STAGED" or not fence.complete:
            raise FreshTrainingTransitionError(
                "ingress release requires a completed terminal proof"
            )
        domain.release_ingress(
            self.batch.readiness, fence, expected_sequence=fence.sequence,
        )
        if any(transfer.state != "aborted" for transfer in self.transfers):
            raise FreshTrainingTransitionError("ingress transfer did not abort")
        self.transfers = ()
        self.state = "CLOSED"

    def abort_before_submission(self) -> None:
        if self.state == "CLOSED":
            return
        if self.state != "STAGED":
            raise FreshTrainingTransitionError("ingress custody is not abortable")
        self.batch.abort_and_drain()
        self.transfers = ()
        self.state = "CLOSED"


class _LocalFreshIngressFixture:
    """Explicitly non-production path for already-local test tensors."""

    state = "STAGED"

    def close_drained(
        self, fence: DomainTerminalFence,
        domain: SingleStreamExecutionDomain,
    ) -> None:
        del domain
        if not fence.complete:
            raise FreshTrainingTransitionError(
                "local ingress release requires a completed terminal proof"
            )
        self.state = "CLOSED"

    def abort_before_submission(self) -> None:
        self.state = "CLOSED"


class _FreshOutputCustody:
    """One provisional record owns every output before submission begins."""

    def __init__(
        self, *, root: ResidentRootKernel, snapshot: SnapshotReadLease,
        writer_token: object,
        lease: ResourceLease, executable: TrainingStepExecutable,
        request_id: str, request_digest: str, request_commitment: str,
        contract_digest: str, device: torch.device,
        committed_tensors: Mapping[str, torch.Tensor],
        forbidden_tensors: Sequence[torch.Tensor],
        text_lease: TextArenaExecutionLease,
        text_borrow: TextArenaBorrowToken,
        ingress: _VerifiedFreshIngress | _LocalFreshIngressFixture,
        domain: SingleStreamExecutionDomain,
    ) -> None:
        self.root = root
        self.snapshot = snapshot
        self._writer_token = writer_token
        self.base_descriptor = snapshot.descriptor
        self.lease: ResourceLease | None = lease
        self.executable = executable
        self.request_id = request_id
        self.request_digest = request_digest
        self.request_commitment = request_commitment
        self.contract_digest = contract_digest
        self.device = torch.device(device)
        self.outputs: dict[str, torch.Tensor] = {}
        self.public_loss: torch.Tensor | None = None
        self.fence: DomainTerminalFence | None = None
        self.sequence = 0
        self.view: TensorHeapView | None = None
        self.receipt_payload: bytes | None = None
        self.physical_ticket: PhysicalAllocationTicket | None = None
        self.physical_observation: PhysicalAllocationObservation | None = None
        self.state = "RESERVED"
        self._pin_open = True
        self._text_lease = text_lease
        self._text_borrow = text_borrow
        self._text_open = True
        self._ingress = ingress
        self._domain = domain
        self._ingress_open = True
        self._forbidden_storage = frozenset(
            _storage_identity(tensor) for tensor in forbidden_tensors
            if tensor.untyped_storage().nbytes()
        )
        self._committed_storage = frozenset(
            _storage_identity(tensor) for tensor in committed_tensors.values()
            if tensor.untyped_storage().nbytes()
        )
        self._source_specs = {
            name: (
                str(tensor.dtype), tuple(tensor.shape), tuple(tensor.stride()),
                int(tensor.untyped_storage().nbytes()),
            )
            for name, tensor in committed_tensors.items()
        }
        self._guarded_versions = tuple(
            (tensor, int(tensor._version)) for tensor in forbidden_tensors
        )
        self._lock = threading.RLock()

    def capture(self, result: TrainingStepResult) -> None:
        if not isinstance(result, TrainingStepResult):
            raise FreshTrainingTransitionError(
                "registered training executable returned the wrong result"
            )
        with self._lock:
            if self.state != "EXECUTING" or self.outputs or self.public_loss is not None:
                raise FreshTrainingTransitionError("fresh output sink is not writable")
            # Populate the authority-owned mapping before callback return. A
            # later terminal-record failure therefore cannot lose output refs.
            for name, tensor in result.mutable_successor.items():
                self.outputs[name] = tensor
            self.public_loss = result.loss

    def start(self) -> None:
        with self._lock:
            if self.state != "RESERVED":
                raise FreshTrainingTransitionError("fresh custody already started")
            self.state = "EXECUTING"

    def bind_terminal(
        self, *, fence: DomainTerminalFence, sequence: int,
    ) -> None:
        with self._lock:
            if self.state != "EXECUTING":
                raise FreshTrainingTransitionError("fresh custody is not executing")
            self.fence = fence
            self.sequence = sequence
            self.state = "FENCED"

    def close_source_pin(self) -> None:
        with self._lock:
            if not self._pin_open:
                return
            fence = self.fence
            if fence is None or not fence.complete:
                raise FreshTrainingTransitionError(
                    "source pin requires a completed terminal proof"
                )
            self.snapshot.close(completion_fence=fence)
            self._pin_open = False

    def close_text_lease(self) -> None:
        with self._lock:
            if not self._text_open:
                return
            fence = self.fence
            if fence is None or not fence.complete:
                raise FreshTrainingTransitionError(
                    "Text release requires a completed terminal proof"
                )
            outputs = tuple(self.outputs.values()) + (
                (() if self.public_loss is None else (self.public_loss,))
            )
            self._text_borrow.validate_outputs(outputs)
            self._text_lease.validate_integrity()
            self._text_borrow.complete()
            self._text_lease.close(completion_fence=fence)
            self._text_open = False

    def close_ingress(self) -> None:
        with self._lock:
            if not self._ingress_open:
                return
            fence = self.fence
            if fence is None or not fence.complete:
                raise FreshTrainingTransitionError(
                    "ingress release requires a completed terminal proof"
                )
            self._ingress.close_drained(fence, self._domain)
            self._ingress_open = False

    def seal(self) -> FreshTransitionStorageCensus:
        with self._lock:
            if self.state != "FENCED" or self.fence is None or not self.fence.complete:
                raise FreshTrainingTransitionError("fresh outputs are not fenced")
            if self._pin_open:
                raise FreshTrainingTransitionError("source snapshot pin remains open")
            if self._text_open:
                raise FreshTrainingTransitionError("Text execution lease remains open")
            if self._ingress_open:
                raise FreshTrainingTransitionError("ingress execution lease remains open")
            if any(
                int(tensor._version) != version
                for tensor, version in self._guarded_versions
            ):
                raise FreshTrainingTransitionError(
                    "registered execution mutated source or input storage"
                )
            expected_names = tuple(sorted(self.executable.contract.data_names))
            if tuple(sorted(self.outputs)) != expected_names:
                raise FreshTrainingTransitionError(
                    "fresh successor is not a complete Data image"
                )
            if self.public_loss is None or self.public_loss.numel() != 1:
                raise FreshTrainingTransitionError("training loss must be one scalar")
            if self.public_loss.device != self.device:
                raise FreshTrainingTransitionError("public loss moved to another device")
            source = self.base_descriptor.data_root
            if source.logical_names != expected_names:
                raise FreshTrainingTransitionError(
                    "registered executable Data names differ from resident root"
                )
            candidate_ids: list[tuple[str, int]] = []
            schema = []
            for name in expected_names:
                tensor = self.outputs[name]
                if type(tensor) is not torch.Tensor or tensor.device != self.device:
                    raise FreshTrainingTransitionError(
                        f"fresh output {name!r} is not a plain receiver tensor"
                    )
                if tensor.requires_grad or tensor.grad_fn is not None or tensor.grad is not None:
                    raise FreshTrainingTransitionError(
                        f"fresh output {name!r} retained autograd state"
                    )
                if (
                    not tensor.is_contiguous() or tensor.storage_offset() != 0
                    or tensor.nbytes != tensor.untyped_storage().nbytes()
                ):
                    raise FreshTrainingTransitionError(
                        f"fresh output {name!r} lacks complete dense coverage"
                    )
                live_spec = (
                    str(tensor.dtype), tuple(tensor.shape), tuple(tensor.stride()),
                    int(tensor.untyped_storage().nbytes()),
                )
                if live_spec != self._source_specs.get(name):
                    raise FreshTrainingTransitionError(
                        f"fresh output {name!r} changed its Data schema"
                    )
                identity = _storage_identity(tensor)
                if identity in self._forbidden_storage:
                    raise FreshTrainingTransitionError(
                        f"fresh output {name!r} aliases committed or input storage"
                    )
                candidate_ids.append(identity)
                schema.append({
                    "name": name, "dtype": str(tensor.dtype),
                    "shape": list(tensor.shape), "stride": list(tensor.stride()),
                    "storage_bytes": tensor.untyped_storage().nbytes(),
                })
            if len(candidate_ids) != len(set(candidate_ids)):
                raise FreshTrainingTransitionError("fresh outputs alias each other")
            if _storage_identity(self.public_loss) in set(candidate_ids):
                raise FreshTrainingTransitionError("public loss aliases persistent Data")
            semantic_bytes = _semantic_bytes(self.outputs)
            lease = self.lease
            if lease is None or semantic_bytes != lease.nbytes:
                raise FreshTrainingTransitionError(
                    "fresh successor bytes differ from candidate reservation"
                )
            content_root = _digest(
                b"djinn/fresh-successor-lineage/v1",
                {
                    "predecessor": source.content_root,
                    "program": self.executable.contract.identity_digest,
                    "contract": self.contract_digest,
                    "request": self.request_commitment,
                    "schema": schema,
                },
            )
            candidate_root = TensorHeapRoot(
                TENSOR_HEAP_SCHEMA, source.version + 1, content_root,
                expected_names, semantic_bytes,
            )
            self.view = _heap_view(
                root=candidate_root,
                segments={name: (self.outputs[name],) for name in expected_names},
                tensor_versions={
                    name: (int(self.outputs[name]._version),)
                    for name in expected_names
                },
            )
            value = float(self.public_loss.detach().cpu().item())
            self.receipt_payload = struct.pack(">d", value)
            self.state = "SEALED"
            committed_ids = tuple(sorted(self._committed_storage))
            return FreshTransitionStorageCensus(
                committed_storage_ids=committed_ids,
                candidate_storage_ids=tuple(sorted(candidate_ids)),
                committed_bytes=source.resident_bytes,
                candidate_bytes=semantic_bytes,
                complete_data_images=2,
            )

    def _borrow_for_resident_root(self, *, root: ResidentRootKernel) -> dict[str, object]:
        with self._lock:
            if root is not self.root or self.state != "SEALED":
                raise FreshTrainingTransitionError("fresh custody is not transferable")
            if self.view is None or self.lease is None or self.fence is None:
                raise FreshTrainingTransitionError("fresh custody lost live material")
            if self.receipt_payload is None:
                raise FreshTrainingTransitionError("fresh custody lacks its receipt")
            return {
                "request_id": self.request_id,
                "request_digest": self.request_digest,
                "request_commitment": self.request_commitment,
                "program_digest": self.executable.contract.identity_digest,
                "contract_digest": self.contract_digest,
                "view": self.view,
                "lease": self.lease,
                "receipt_payload": self.receipt_payload,
                "completion_fence": self.fence,
            }

    def _mark_transferred(self, *, root: ResidentRootKernel) -> None:
        with self._lock:
            if root is not self.root or self.state != "SEALED":
                raise FreshTrainingTransitionError("fresh custody transfer changed")
            self.outputs = {}
            self.public_loss = None
            self.view = None
            self.lease = None
            self._guarded_versions = ()
            self._source_specs = {}
            self.state = "TRANSFERRED"

    def _mark_root_rejected(self, *, root: ResidentRootKernel) -> None:
        """Scrub stale caller material after the root releases its adoption."""

        with self._lock:
            if root is not self.root or self.state != "SEALED":
                raise FreshTrainingTransitionError(
                    "fresh custody rejection changed"
                )
            self.outputs = {}
            self.public_loss = None
            self.view = None
            self.lease = None
            self._guarded_versions = ()
            self._source_specs = {}
            self.state = "RELEASED"

    def abort_before_submission(self) -> None:
        with self._lock:
            if self.state != "EXECUTING" or self.fence is not None:
                raise FreshTrainingTransitionError(
                    "fresh custody has already submitted work"
                )
            lease = self.lease
            fence = ImmediateCompletionFence()
            fence.wait()
            self.snapshot.close(completion_fence=fence)
            self._pin_open = False
            self._text_borrow.close()
            self._text_lease.close()
            self._text_open = False
            self._ingress.abort_before_submission()
            self._ingress_open = False
            self.outputs = {}
            self.public_loss = None
            self._guarded_versions = ()
            self._source_specs = {}
            self.state = "RELEASE_PENDING"
        if lease is None:
            raise FreshTrainingTransitionError("fresh custody lost candidate quota")
        released = lease.ledger.release(lease)
        if not released:
            try:
                lease.ledger.validate_active(lease)
            except ResourceAdmissionError:
                released = True
        if not released:
            raise FreshTrainingTransitionError("candidate quota release was refused")
        with self._lock:
            self.lease = None
            self.state = "RELEASED"

    def abort_drained(self) -> None:
        with self._lock:
            if self.state in {"TRANSFERRED", "QUARANTINED", "RELEASED"}:
                raise FreshTrainingTransitionError("fresh custody is not abortable")
            fence = self.fence
            lease = self.lease
        if fence is None or not fence.complete:
            raise FreshTrainingTransitionError("fresh abort requires a drained frontier")
        self.close_source_pin()
        self.close_text_lease()
        self.close_ingress()
        with self._lock:
            self.outputs = {}
            self.public_loss = None
            self.view = None
            self._guarded_versions = ()
            self._source_specs = {}
            self.state = "RELEASE_PENDING"
        if lease is None:
            raise FreshTrainingTransitionError("fresh custody lost candidate quota")
        released = lease.ledger.release(lease)
        if not released:
            try:
                lease.ledger.validate_active(lease)
            except ResourceAdmissionError:
                released = True
        if not released:
            raise FreshTrainingTransitionError("candidate quota release was refused")
        with self._lock:
            self.lease = None
            self.state = "RELEASED"

    def quarantine(self) -> None:
        with self._lock:
            self.state = "QUARANTINED"


class _PreparedFreshTrainingTransition:
    def __init__(
        self, *, root: ResidentRootKernel, prepared: object,
        workspace: ResourceBundle, census: FreshTransitionStorageCensus,
        physical_observation: PhysicalAllocationObservation,
    ) -> None:
        self.root = root
        self.prepared = prepared
        self.workspace = workspace
        self.census = census
        self.physical_observation = physical_observation
        self.state = "PREPARED"


@dataclass(frozen=True)
class _FreshReplay:
    payload: bytes


class FreshTrainingTransitionKernel:
    """One-writer fresh functional transition over a resident root."""

    def __init__(
        self, *, root: ResidentRootKernel, ledger: DeviceResourceLedger,
        domain: SingleStreamExecutionDomain,
        executable: TrainingStepExecutable,
        text_placement: TextArenaPlacement,
        expected_text_manifest_digest: str,
        expected_placement_plan_digest: str,
        bounds: FreshTrainingResourceBounds, contract_digest: str,
        physical_authority: PhysicalAllocationAuthority,
        fatal_controller: WorkerEpochFatalController,
        ingress_certifier: object | None = None,
        allow_local_ingress_fixture: bool = False,
    ) -> None:
        if not isinstance(root, ResidentRootKernel):
            raise TypeError("fresh training requires ResidentRootKernel")
        if not isinstance(ledger, DeviceResourceLedger):
            raise TypeError("fresh training requires DeviceResourceLedger")
        if not isinstance(domain, SingleStreamExecutionDomain):
            raise TypeError("fresh training requires an execution domain")
        if not isinstance(executable, TrainingStepExecutable):
            raise TypeError("fresh training requires a registered executable")
        if not isinstance(physical_authority, PhysicalAllocationAuthority):
            raise TypeError("fresh training requires physical allocation authority")
        if physical_authority.device != domain.device:
            raise FreshTrainingTransitionError(
                "physical allocation authority belongs to another device"
            )
        if not isinstance(fatal_controller, WorkerEpochFatalController):
            raise TypeError("fresh training requires a worker-fatal controller")
        if fatal_controller.worker_epoch != root.current_descriptor.worker_epoch:
            raise FreshTrainingTransitionError(
                "worker-fatal controller belongs to another epoch"
            )
        if type(allow_local_ingress_fixture) is not bool:
            raise FreshTrainingTransitionError(
                "local ingress fixture flag must be bool"
            )
        if ingress_certifier is None and not allow_local_ingress_fixture:
            raise FreshTrainingTransitionError(
                "production fresh training requires an ingress certifier"
            )
        if (
            executable.contract.execution_form
            != "AOT_JOINT_FORWARD_BACKWARD_PLUS_FUNCTIONAL_SGD_V1"
            or executable.contract.mode != "TRAINING_STEP"
            or executable.contract.rng_policy != "NONE"
        ):
            raise FreshTrainingTransitionError(
                "fresh v1 requires deterministic functional AOT training"
            )
        if root.current_descriptor.program_digest != executable.contract.identity_digest:
            raise FreshTrainingTransitionError(
                "resident program differs from registered training executable"
            )
        if not isinstance(text_placement, TextArenaPlacement):
            raise TypeError("fresh training requires canonical Text placement")
        identity = text_placement.identity
        if (
            identity.manifest_digest != expected_text_manifest_digest
            or identity.plan_digest != expected_placement_plan_digest
        ):
            raise FreshTrainingTransitionError("training Text placement identity changed")
        if identity.device != str(domain.device):
            raise FreshTrainingTransitionError("training Text placement moved device")
        if not {
            TextPlacementCapability.FULL_RESIDENT,
            TextPlacementCapability.STABLE_STORAGE,
        }.issubset(identity.capabilities):
            raise FreshTrainingTransitionError(
                "fresh v1 requires stable full-resident Text"
            )
        text_inventory = text_placement.inventory()
        if text_inventory["resident_bytes"] != bounds.text_bytes:
            raise FreshTrainingTransitionError("training Text bytes differ from bound")
        try:
            text_placement.validate_resource_authority(ledger)
        except BaseException as exc:
            raise FreshTrainingTransitionError(
                "training Text lacks the shared device resource authority"
            ) from exc
        if text_placement.plan.pipeline_digest != executable.contract.identity_digest:
            raise FreshTrainingTransitionError(
                "training Text plan belongs to another program"
            )
        if root.current_descriptor.data_root.resident_bytes != bounds.candidate_data_bytes:
            raise FreshTrainingTransitionError(
                "candidate bound differs from complete resident Data"
            )
        _hex(contract_digest, field="contract digest")
        self.root = root
        self.ledger = ledger
        self.domain = domain
        self.executable = executable
        self.text_placement = text_placement
        self._bounds = bounds
        self.physical_authority = physical_authority
        self.ingress_certifier = ingress_certifier
        self._allow_local_ingress_fixture = allow_local_ingress_fixture
        self.fatal_controller = fatal_controller
        self.contract_digest = contract_digest
        self._lock = threading.RLock()
        self._active: _FreshOutputCustody | None = None
        self._quarantined: list[tuple[_FreshOutputCustody, ResourceBundle]] = []
        self._cleanup_failures: list[object] = []

    @property
    def bounds(self) -> FreshTrainingResourceBounds:
        return self._bounds

    def _reserve(self, *, owner: str) -> tuple[ResourceBundle, ResourceLease]:
        requests = [
            ResourceRequest("candidate", owner, self._bounds.candidate_data_bytes),
        ]
        if self._bounds.workspace_bytes:
            requests.append(
                ResourceRequest("stack", owner, self._bounds.workspace_bytes),
            )
        if self._bounds.ingress_bytes:
            requests.append(
                ResourceRequest("ingress", owner, self._bounds.ingress_bytes),
            )
        bundle = self.ledger.reserve_many(tuple(requests))
        try:
            candidate = bundle.transfer(
                category="candidate", owner=f"{owner}/fresh-output",
                nbytes=self._bounds.candidate_data_bytes,
            )
        except BaseException:
            bundle.close()
            raise
        return bundle, candidate

    def prepare(
        self, *, request_id: str, request_digest: str,
        request_commitment: str,
        inputs: Sequence[torch.Tensor] | None = None,
        target: torch.Tensor | None = None,
        verified_ingress: VerifiedInputMapping | None = None,
        input_fields: Sequence[str] = (), target_field: str = "",
    ) -> _PreparedFreshTrainingTransition | _FreshReplay:
        _hex(request_digest, field="request digest")
        _hex(request_commitment, field="request commitment")
        self.fatal_controller.assert_live()
        replay = self.root.replay(
            request_id=request_id, request_digest=request_digest,
        )
        if replay is not None:
            return _FreshReplay(replay)
        self.root.reap(wait=False)
        bundle: ResourceBundle | None = None
        candidate_lease: ResourceLease | None = None
        writer_token: object | None = None
        snapshot: SnapshotReadLease | None = None
        text_lease: TextArenaExecutionLease | None = None
        text_borrow: TextArenaBorrowToken | None = None
        physical_ticket: PhysicalAllocationTicket | None = None
        staged_ingress: _VerifiedFreshIngress | _LocalFreshIngressFixture | None = None
        try:
            text_lease = self.text_placement.acquire()
            text_borrow = text_lease.borrow_pipeline_text()
            text = dict(text_borrow.named_views(
                self.executable.contract.read_only_names,
            ))
            with self._lock:
                if self._active is not None:
                    raise FreshTrainingTransitionError(
                        "fresh transition already active"
                    )
                writer_token, snapshot = self.root.begin_fresh_transition()
                bundle, candidate_lease = self._reserve(
                    owner=f"fresh-transition/{request_id}",
                )
                physical_ticket = self.physical_authority.begin(
                    required_growth_bytes=(
                        self._bounds.candidate_data_bytes
                        + self._bounds.workspace_bytes
                        + self._bounds.ingress_bytes
                    ),
                )
                if verified_ingress is not None:
                    if inputs is not None or target is not None:
                        raise FreshTrainingTransitionError(
                            "verified and local ingress cannot be mixed"
                        )
                    if self.ingress_certifier is None:
                        raise FreshTrainingTransitionError(
                            "verified ingress lacks its authority certifier"
                        )
                    normalized_fields = tuple(input_fields)
                    if (
                        len(normalized_fields)
                        != self.executable.contract.user_input_arity
                        or type(target_field) is not str or not target_field
                    ):
                        raise FreshTrainingTransitionError(
                            "verified ingress field binding changed"
                        )
                    verified_ingress.validate_unchanged()
                    batch_fields = (*normalized_fields, target_field)
                    ingress_batch = verified_ingress.stage_tensor_batch(
                        batch_fields, certifier=self.ingress_certifier,
                        device=self.domain.device,
                    )
                    transfers = ingress_batch.transfers
                    if sum(lease.nbytes for lease in transfers) != self._bounds.ingress_bytes:
                        raise FreshTrainingTransitionError(
                            "verified ingress bytes differ from bound"
                        )
                    staged_ingress = _VerifiedFreshIngress(
                        mapping=verified_ingress,
                        certifier=self.ingress_certifier,
                        batch=ingress_batch,
                    )
                    staged = ingress_batch.candidates(batch_fields)
                    inputs = staged[:-1]
                    target = staged[-1]
                else:
                    if not self._allow_local_ingress_fixture:
                        raise FreshTrainingTransitionError(
                            "already-local ingress is disabled"
                        )
                    if self._bounds.ingress_bytes:
                        raise FreshTrainingTransitionError(
                            "local ingress fixture cannot consume ingress quota"
                        )
                    if inputs is None or target is None:
                        raise FreshTrainingTransitionError(
                            "local ingress fixture is incomplete"
                        )
                    inputs = tuple(inputs)
                    staged_ingress = _LocalFreshIngressFixture()
                source_view = snapshot._view_for_trusted_executor()
                committed = {
                    name: source_view.read(name)
                    for name in source_view.root.logical_names
                }
                committed_identities = [
                    _storage_identity(tensor) for tensor in committed.values()
                    if tensor.untyped_storage().nbytes()
                ]
                if len(committed_identities) != len(set(committed_identities)):
                    raise FreshTrainingTransitionError(
                        "fresh v1 does not admit aliased resident Data"
                    )
                if any(
                    not tensor.is_contiguous() or tensor.storage_offset() != 0
                    or tensor.nbytes != tensor.untyped_storage().nbytes()
                    for tensor in committed.values()
                ):
                    raise FreshTrainingTransitionError(
                        "fresh v1 requires dense complete resident Data"
                    )
                state = dict(text)
                state.update({
                    name: source_view.read(name)
                    for name in source_view.root.logical_names
                })
                if len(inputs) != self.executable.contract.user_input_arity:
                    raise FreshTrainingTransitionError("training input arity changed")
                ephemeral = [*inputs, target]
                if any(
                    type(tensor) is not torch.Tensor
                    or tensor.device != self.domain.device
                    for tensor in ephemeral
                ):
                    raise FreshTrainingTransitionError(
                        "training inputs moved off receiver device"
                    )
                state_ids = {
                    _storage_identity(tensor) for tensor in state.values()
                    if tensor.untyped_storage().nbytes()
                }
                ephemeral_ids = [
                    _storage_identity(tensor) for tensor in ephemeral
                    if tensor.untyped_storage().nbytes()
                ]
                if (
                    len(ephemeral_ids) != len(set(ephemeral_ids))
                    or state_ids.intersection(ephemeral_ids)
                ):
                    raise FreshTrainingTransitionError(
                        "training ingress aliases another admitted storage"
                    )
                text_ids = {
                    _storage_identity(tensor)
                    for tensor in text.values()
                    if tensor.untyped_storage().nbytes()
                }
                committed_ids = set(committed_identities)
                if text_ids.intersection(committed_ids):
                    raise FreshTrainingTransitionError(
                        "one storage crosses Text and Data roles"
                    )
                forbidden = [*state.values(), *inputs, target]
                custody = _FreshOutputCustody(
                    root=self.root, snapshot=snapshot,
                    writer_token=writer_token, lease=candidate_lease,
                    executable=self.executable, request_id=request_id,
                    request_digest=request_digest,
                    request_commitment=request_commitment,
                    contract_digest=self.contract_digest,
                    device=self.domain.device,
                    committed_tensors=committed,
                    forbidden_tensors=forbidden,
                    text_lease=text_lease, text_borrow=text_borrow,
                    ingress=staged_ingress,
                    domain=self.domain,
                )
                custody.physical_ticket = physical_ticket
                self._active = custody
        except BaseException:
            if staged_ingress is not None:
                try:
                    staged_ingress.abort_before_submission()
                except BaseException as cleanup_error:
                    self._cleanup_failures.append((staged_ingress, cleanup_error))
            if physical_ticket is not None and physical_ticket.state == "ACTIVE":
                try:
                    physical_ticket.finish()
                except BaseException as cleanup_error:
                    self.physical_authority.quarantine(
                        "fresh setup physical interval failed"
                    )
                    self.domain.quarantine(
                        "fresh setup physical allocation contract failed"
                    )
                    self._cleanup_failures.append((physical_ticket, cleanup_error))
            if text_borrow is not None:
                try:
                    text_borrow.close()
                except BaseException as cleanup_error:
                    self._cleanup_failures.append((text_borrow, cleanup_error))
            if text_lease is not None:
                try:
                    text_lease.close()
                except BaseException as cleanup_error:
                    self._cleanup_failures.append((text_lease, cleanup_error))
            if snapshot is not None:
                try:
                    fence = ImmediateCompletionFence()
                    fence.wait()
                    snapshot.close(completion_fence=fence)
                except BaseException as cleanup_error:
                    self._cleanup_failures.append((snapshot, cleanup_error))
            if writer_token is not None:
                try:
                    self.root.cancel_fresh_transition(writer_token)
                except BaseException as cleanup_error:
                    self._cleanup_failures.append(
                        ((self.root, writer_token), cleanup_error)
                    )
            if candidate_lease is not None:
                try:
                    self.ledger.release(candidate_lease)
                except BaseException as cleanup_error:
                    self._cleanup_failures.append((candidate_lease, cleanup_error))
            if bundle is not None:
                try:
                    bundle.close()
                except BaseException as cleanup_error:
                    self._cleanup_failures.append((bundle, cleanup_error))
            raise
        assert bundle is not None and writer_token is not None
        borrow = None
        candidate = None
        physical_observation: PhysicalAllocationObservation | None = None
        try:
            custody.start()
            borrow = self.domain.acquire(
                readiness=(
                    custody._ingress.readiness
                    if isinstance(custody._ingress, _VerifiedFreshIngress)
                    else None
                ),
            )

            def execute_registered() -> None:
                result = self.executable.execute(state, inputs, target)
                custody.capture(result)
                return None

            execution = borrow.execute(execute_registered)
            custody.bind_terminal(
                fence=execution.completion_fence, sequence=borrow.sequence,
            )
            self.domain.wait_terminal(
                execution.completion_fence, expected_sequence=borrow.sequence,
            )
            try:
                physical_observation = custody.physical_ticket.finish()
            except BaseException:
                self.physical_authority.quarantine(
                    "fresh transition physical interval failed"
                )
                self.domain.quarantine(
                    "fresh transition physical allocation contract failed"
                )
                custody.quarantine()
                raise
            custody.close_ingress()
            custody.close_text_lease()
            custody.close_source_pin()
            census = custody.seal()
            candidate = self.root.accept_fresh_candidate(custody)
            try:
                prepared = self.root.prepare_publication(candidate)
            except BaseException:
                if candidate.state != "TRANSFERRED":
                    raise
                prepared = self.root.recover_transferred_candidate(candidate)
            with self._lock:
                self._active = None
            return _PreparedFreshTrainingTransition(
                root=self.root, prepared=prepared,
                workspace=bundle, census=census,
                physical_observation=physical_observation,
            )
        except BaseException:
            if (
                borrow is None and custody.physical_ticket is not None
                and custody.physical_ticket.state == "ACTIVE"
            ):
                try:
                    physical_observation = custody.physical_ticket.finish()
                except BaseException as cleanup_error:
                    self.physical_authority.quarantine(
                        "fresh setup physical interval failed"
                    )
                    self.domain.quarantine(
                        "fresh setup physical allocation contract failed"
                    )
                    self._cleanup_failures.append(
                        (custody.physical_ticket, cleanup_error)
                    )
            if borrow is None and custody.state == "EXECUTING":
                try:
                    custody.abort_before_submission()
                except BaseException as cleanup_error:
                    self._cleanup_failures.append((custody, cleanup_error))
            if (
                borrow is not None and self.domain.quarantined
                and custody.state in {"EXECUTING", "FENCED"}
            ):
                custody.quarantine()
            if borrow is not None and custody.state == "EXECUTING":
                try:
                    drained = self.domain.claim_drained_failure(
                        sequence=borrow.sequence,
                    )
                    custody.bind_terminal(
                        fence=drained, sequence=borrow.sequence,
                    )
                except BaseException:
                    custody.quarantine()
            if (
                custody.state == "FENCED"
                and custody.physical_ticket is not None
                and custody.physical_ticket.state == "ACTIVE"
            ):
                try:
                    physical_observation = custody.physical_ticket.finish()
                except BaseException as cleanup_error:
                    self.physical_authority.quarantine(
                        "failed transition physical interval failed"
                    )
                    self.domain.quarantine(
                        "failed transition physical allocation contract failed"
                    )
                    self._cleanup_failures.append(
                        (custody.physical_ticket, cleanup_error)
                    )
                    custody.quarantine()
            if custody.state == "QUARANTINED":
                self.physical_authority.quarantine(
                    "fresh transition retained an unknown device frontier"
                )
                with self._lock:
                    self._quarantined.append((custody, bundle))
                    self._active = None
                    retained_records = len(self._quarantined)
                self.fatal_controller.trip(
                    reason=(
                        self.domain.quarantine_reason
                        or "fresh transition frontier is unknown"
                    ),
                    domain_digest=self.domain.descriptor.identity_digest,
                    retained_logical_bytes=self.ledger.inventory()["used_bytes"],
                    retained_records=retained_records,
                )
                raise
            try:
                if candidate is not None and candidate.state == "SEALED":
                    self.root.abort_candidate(candidate)
                elif custody.state not in {"TRANSFERRED", "RELEASED"}:
                    custody.abort_drained()
            except BaseException as cleanup_error:
                self._cleanup_failures.append((custody, cleanup_error))
            try:
                bundle.close()
            except BaseException as cleanup_error:
                self._cleanup_failures.append((bundle, cleanup_error))
            try:
                if self.root.diagnostic_state()["fresh_writer"]:
                    self.root.cancel_fresh_transition(writer_token)
            except BaseException as cleanup_error:
                self._cleanup_failures.append(
                    ((self.root, writer_token), cleanup_error)
                )
            with self._lock:
                self._active = None
            raise

    def publish(
        self, transition: _PreparedFreshTrainingTransition, *,
        fault_at: str | None = None,
    ) -> bytes:
        if not isinstance(transition, _PreparedFreshTrainingTransition):
            raise FreshTrainingTransitionError("fresh transition is invalid")
        if transition.state not in {"PREPARED", "PUBLISHED_CLEANUP_PENDING"}:
            raise FreshTrainingTransitionError(
                "fresh transition is not publishable"
            )
        try:
            payload = self.root.publish(transition.prepared, fault_at=fault_at)
        except BaseException:
            if (
                transition.prepared.successor_identity_digest
                == self.root.current_descriptor.identity_digest
            ):
                transition.state = "PUBLISHED_CLEANUP_PENDING"
                try:
                    transition.workspace.close()
                except BaseException as cleanup_error:
                    self._cleanup_failures.append(
                        (transition.workspace, cleanup_error)
                    )
            raise
        transition.state = "PUBLISHED_CLEANUP_PENDING"
        try:
            transition.workspace.close()
        except BaseException as cleanup_error:
            self._cleanup_failures.append((transition.workspace, cleanup_error))
            raise
        transition.state = "PUBLISHED"
        return payload

    def abort(self, transition: _PreparedFreshTrainingTransition) -> None:
        if not isinstance(transition, _PreparedFreshTrainingTransition):
            raise FreshTrainingTransitionError("fresh transition is invalid")
        if transition.state == "ABORTED_CLEANUP_PENDING":
            transition.workspace.close()
            transition.state = "ABORTED"
            return
        if transition.state != "PREPARED":
            raise FreshTrainingTransitionError("fresh transition is not abortable")
        self.root.abort(transition.prepared)
        transition.state = "ABORTED_CLEANUP_PENDING"
        try:
            transition.workspace.close()
        except BaseException as cleanup_error:
            self._cleanup_failures.append((transition.workspace, cleanup_error))
            raise
        transition.state = "ABORTED"


# Private until worker teardown, allocator accounting and ProcessAuthority
# migration are implemented and reviewed.
__all__: list[str] = []
