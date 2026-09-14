"""One schema-driven persistent Data root with replace and append policies."""

from __future__ import annotations

from dataclasses import dataclass, replace
from contextlib import contextmanager
import hashlib
import json
import threading
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import torch

from djinn.core.continuation_bundle import (
    ContinuationBundle, build_continuation, restore_continuation,
    validate_continuation,
)
from djinn.tensor_process.state_engine import CompletionFence, completion_fence_for
from djinn.tensor_process.resources import DeviceResourceLedger, ResourceLease
from djinn.tensor_process.storage_identity import (
    backing_storage_keys, has_backing_storage, storage_key,
)


TENSOR_HEAP_SCHEMA = "djinn.tensor-heap/v1"


class TensorHeapError(RuntimeError):
    pass


def _storage_key(tensor: torch.Tensor) -> tuple[str, int]:
    return storage_key(tensor)


def _payload(tensor: torch.Tensor) -> bytes:
    value = tensor.detach().to("cpu").contiguous().view(torch.uint8)
    return memoryview(value.numpy()).tobytes()


def _version(tensor: torch.Tensor) -> int:
    try:
        return int(tensor._version)
    except RuntimeError as exc:
        raise TensorHeapError(
            "TensorHeap refuses inference tensors without mutation versions"
        ) from exc


def _unique_nbytes(tensors: Sequence[torch.Tensor]) -> int:
    seen = set()
    total = 0
    for tensor in tensors:
        key = _storage_key(tensor)
        if key not in seen:
            seen.add(key)
            total += int(tensor.untyped_storage().nbytes())
    return total


@dataclass(frozen=True)
class TensorHeapRoot:
    schema: str
    version: int
    content_root: str
    logical_names: tuple[str, ...]
    resident_bytes: int


@dataclass(frozen=True, repr=False)
class TensorHeapView:
    """Immutable committed-state view pinned by one ProcessSnapshot."""

    root: TensorHeapRoot
    segments: Mapping[str, tuple[torch.Tensor, ...]]
    tensor_versions: Mapping[str, tuple[int, ...]]

    def read(self, name: str) -> torch.Tensor:
        current = {
            key: tuple(_version(tensor) for tensor in values)
            for key, values in self.segments.items()
        }
        if current != dict(self.tensor_versions):
            raise TensorHeapError("committed TensorHeap view storage changed")
        try:
            values = self.segments[name]
        except KeyError as exc:
            raise TensorHeapError(f"TensorHeap lacks Data {name!r}") from exc
        if len(values) == 1:
            return values[0]
        return torch.cat(values, dim=0)


def _heap_view(
    *, root: TensorHeapRoot,
    segments: Mapping[str, tuple[torch.Tensor, ...]],
    tensor_versions: Mapping[str, tuple[int, ...]],
) -> TensorHeapView:
    # Copy before wrapping so no retained caller-owned dict can mutate the view.
    return TensorHeapView(
        root=root,
        segments=MappingProxyType(dict(segments)),
        tensor_versions=MappingProxyType(dict(tensor_versions)),
    )


@dataclass(frozen=True)
class TensorHeapAttempt:
    tensors: Mapping[str, tuple[torch.Tensor, ...]]
    tensor_versions: Mapping[str, tuple[int, ...]]
    replaced: tuple[str, ...]
    appended: tuple[str, ...]
    outputs: Mapping[str, Any]
    contract_digest: str
    base_content_root: str
    content_root: str
    next_version: int
    completion_fence: CompletionFence
    delta_bytes: int
    delta_hash_bytes: int
    delta_provenance: str
    complete_successor: bool = False
    physical_coverage: tuple["TensorHeapPhysicalCoverage", ...] = ()


@dataclass(frozen=True)
class TensorHeapPhysicalCoverage:
    """Proof that one logical successor covers its complete physical storage."""

    name: str
    logical_bytes: int
    storage_bytes: int
    storage_offset_bytes: int
    contiguous: bool
    policy: str


@dataclass(frozen=True)
class PreparedTensorHeapSuccessor:
    """Sealed, non-published successor awaiting ProcessAuthority integration.

    The candidate tensors remain private to TensorHeap.  This capability has
    deliberately no public install/commit method; T3.5 will bind consumption
    to ProcessAuthority's atomic reply-and-root publication.
    """

    prior_root: TensorHeapRoot
    candidate_root: TensorHeapRoot
    replaced: tuple[str, ...]
    physical_coverage: tuple[TensorHeapPhysicalCoverage, ...]
    delta_bytes: int
    delta_hash_bytes: int
    delta_provenance: str
    completion_fence: CompletionFence
    candidate_reserved_bytes: int = 0


@dataclass(frozen=True, repr=False)
class _PreparedTensorHeapInstall:
    """Authority-bound, single-use physical install capability."""

    heap: "TensorHeap"
    authority: object
    successor: PreparedTensorHeapSuccessor
    view: TensorHeapView
    quota_lease_token: str
    quota_lease_bytes: int

    def __repr__(self) -> str:
        return (
            "PreparedTensorHeapInstall("
            f"prior={self.successor.prior_root.content_root[:12]!r}..., "
            f"candidate={self.successor.candidate_root.content_root[:12]!r}..., "
            "authority=<redacted>)"
        )


class TensorHeapTrainingCandidate:
    """Linear begin/adopt/seal/abort capability for one private successor."""

    def __init__(
        self, *, heap: "TensorHeap", base_root: TensorHeapRoot,
        contract_digest: str, causal_commitment: str,
        quota_lease: ResourceLease,
    ) -> None:
        self._heap = heap
        self.base_root = base_root
        self.contract_digest = contract_digest
        self.causal_commitment = causal_commitment
        self._quota_lease: ResourceLease | None = quota_lease
        self._attempt: TensorHeapAttempt | None = None
        self._prepared: PreparedTensorHeapSuccessor | None = None
        self._state = "BEGUN"

    @property
    def state(self) -> str:
        return self._state


class TensorHeap:
    """Immutable-root Data owner; candidate work is private until commit."""

    def __init__(
        self, *, candidate_ledger: DeviceResourceLedger | None = None,
        candidate_owner: str = "tensor-heap-training",
    ) -> None:
        self._committed = _heap_view(
            root=TensorHeapRoot(TENSOR_HEAP_SCHEMA, 0, "", (), 0),
            segments={}, tensor_versions={},
        )
        self._session_id = ""
        self._continuation_id = ""
        self._device = torch.device("cpu")
        self._seeded = False
        self._validated: TensorHeapAttempt | None = None
        self._prepared_successor: tuple[PreparedTensorHeapSuccessor, TensorHeapAttempt] | None = None
        self._training_candidate: TensorHeapTrainingCandidate | None = None
        self._candidate_ledger = candidate_ledger
        self._candidate_owner = candidate_owner
        self._publication_authority: object | None = None
        self._prepared_install: _PreparedTensorHeapInstall | None = None
        self._publication_lock = threading.RLock()

    @property
    def _segments(self) -> Mapping[str, tuple[torch.Tensor, ...]]:
        return self._committed.segments

    @property
    def _versions(self) -> Mapping[str, tuple[int, ...]]:
        return self._committed.tensor_versions

    @property
    def _root(self) -> TensorHeapRoot:
        return self._committed.root

    @property
    def root(self) -> TensorHeapRoot:
        self._require_seeded()
        return self._root

    def committed_view(self) -> TensorHeapView:
        """Return the immutable view that an authority snapshot must pin."""

        self._validate_committed()
        return self._committed

    @property
    def version(self) -> int:
        return self.root.version

    @property
    def resident_bytes(self) -> int:
        return self.root.resident_bytes

    def seed(self, bundle: ContinuationBundle, *, device: torch.device | str) -> None:
        if self._seeded:
            raise TensorHeapError("TensorHeap instances are single-use")
        validate_continuation(bundle)
        tensors, metadata = restore_continuation(bundle, device=torch.device(device))
        if not tensors or any(tensor.requires_grad for tensor in tensors.values()):
            raise TensorHeapError("TensorHeap seed requires detached tensors")
        segments = {name: (tensor,) for name, tensor in tensors.items()}
        versions = {
            name: (_version(tensor),) for name, tensor in tensors.items()
        }
        root = metadata.get("tensor_heap_content_root", bundle.digest)
        if type(root) is not str or len(root) != 64:
            raise TensorHeapError("TensorHeap seed content root is invalid")
        try:
            bytes.fromhex(root)
        except ValueError as exc:
            raise TensorHeapError("TensorHeap seed content root is invalid") from exc
        self._session_id = bundle.session_id
        self._continuation_id = bundle.continuation_id
        self._device = torch.device(device)
        root = TensorHeapRoot(
            TENSOR_HEAP_SCHEMA, int(bundle.version), root,
            tuple(sorted(tensors)), _unique_nbytes(tuple(tensors.values())),
        )
        self._committed = _heap_view(
            root=root, segments=segments, tensor_versions=versions,
        )
        self._seeded = True

    def read(self, name: str) -> torch.Tensor:
        self._validate_committed()
        try:
            segments = self._segments[name]
        except KeyError as exc:
            raise TensorHeapError(f"TensorHeap lacks Data {name!r}") from exc
        if len(segments) == 1:
            return segments[0]
        # Correctness fallback only. A claim-bearing append workload must use a
        # registered paged consumer rather than materializing retained history.
        return torch.cat(segments, dim=0)

    def prepare(
        self, *, replacements: Mapping[str, torch.Tensor] | None = None,
        appends: Mapping[str, torch.Tensor] | None = None,
        outputs: Mapping[str, Any] | None = None,
        contract_digest: str, causal_commitment: str | None = None,
    ) -> TensorHeapAttempt:
        self._validate_committed()
        if self._prepared_successor is not None:
            raise TensorHeapError("TensorHeap already has a sealed successor")
        replacements = dict(replacements or {})
        appends = dict(appends or {})
        outputs = dict(outputs or {})
        if type(contract_digest) is not str or len(contract_digest) != 64:
            raise TensorHeapError("TensorHeap contract digest must be SHA-256 hex")
        try:
            bytes.fromhex(contract_digest)
        except ValueError as exc:
            raise TensorHeapError("TensorHeap contract digest must be SHA-256 hex") from exc
        if set(replacements) & set(appends):
            raise TensorHeapError("one Data value cannot replace and append together")
        unknown = (set(replacements) | set(appends)) - set(self._segments)
        if unknown:
            raise TensorHeapError(f"TensorHeap attempt targets unknown Data {sorted(unknown)[0]!r}")
        if not replacements and not appends:
            raise TensorHeapError("TensorHeap attempt has no Data successor")
        committed_storage = {
            _storage_key(tensor)
            for segments in self._segments.values() for tensor in segments
            if has_backing_storage(tensor)
        }
        new_segments = dict(self._segments)
        delta: list[tuple[str, str, torch.Tensor]] = []
        for name, tensor in replacements.items():
            self._validate_delta(name, tensor, committed_storage)
            new_segments[name] = (tensor,)
            delta.append(("replace", name, tensor))
        for name, tensor in appends.items():
            self._validate_delta(name, tensor, committed_storage)
            prior = self._segments[name]
            if not prior[0].is_contiguous() or not tensor.is_contiguous():
                raise TensorHeapError("TensorHeap append requires contiguous extents")
            if prior[0].ndim != tensor.ndim or prior[0].shape[1:] != tensor.shape[1:]:
                raise TensorHeapError("TensorHeap append shape differs after axis zero")
            new_segments[name] = prior + (tensor,)
            delta.append(("append", name, tensor))
        digest = hashlib.sha256()
        digest.update(b"djinn/tensor-heap-root/v1\0")
        digest.update(self._root.content_root.encode("ascii"))
        digest.update(contract_digest.encode("ascii"))
        if causal_commitment is not None:
            if type(causal_commitment) is not str or len(causal_commitment) != 64:
                raise TensorHeapError("TensorHeap causal commitment must be SHA-256 hex")
            try:
                bytes.fromhex(causal_commitment)
            except ValueError as exc:
                raise TensorHeapError(
                    "TensorHeap causal commitment must be SHA-256 hex"
                ) from exc
            digest.update(b"causal\0")
            digest.update(causal_commitment.encode("ascii"))
        delta_bytes = 0
        delta_hash_bytes = 0
        for operation, name, tensor in sorted(delta, key=lambda item: item[:2]):
            tensor_bytes = int(tensor.numel() * tensor.element_size())
            delta_bytes += tensor_bytes
            descriptor = json.dumps({
                "operation": operation, "name": name,
                "dtype": str(tensor.dtype), "shape": list(tensor.shape),
                "stride": list(tensor.stride()),
            }, sort_keys=True, separators=(",", ":")).encode("utf-8")
            digest.update(len(descriptor).to_bytes(8, "big")); digest.update(descriptor)
            if causal_commitment is None:
                raw = _payload(tensor)
                delta_hash_bytes += len(raw)
                digest.update(hashlib.sha256(raw).digest())
        versions = {
            name: tuple(_version(tensor) for tensor in segments)
            for name, segments in new_segments.items()
        }
        return TensorHeapAttempt(
            tensors=new_segments, tensor_versions=versions,
            replaced=tuple(sorted(replacements)), appended=tuple(sorted(appends)),
            outputs=outputs, contract_digest=contract_digest,
            base_content_root=self._root.content_root,
            content_root=digest.hexdigest(),
            next_version=self._root.version + 1,
            completion_fence=completion_fence_for(self._device),
            delta_bytes=delta_bytes, delta_hash_bytes=delta_hash_bytes,
            delta_provenance=(
                "deterministic_causal_commitment"
                if causal_commitment is not None else "independent_output_hash"
            ),
        )

    def prepare_complete_successor(
        self, *, replacements: Mapping[str, torch.Tensor],
        outputs: Mapping[str, Any] | None = None,
        contract_digest: str, causal_commitment: str,
    ) -> TensorHeapAttempt:
        """Adopt one fresh, complete, physically covered functional successor.

        V1 intentionally admits only one dense logical tensor covering each
        entire storage. Views, holes, padding, segmented values, partial name
        sets, and alias changes are refused instead of silently retaining stale
        bytes or charging an inaccurate Data footprint.
        """

        self._validate_committed()
        replacements = dict(replacements)
        expected = set(self._segments)
        if set(replacements) != expected:
            missing = sorted(expected - set(replacements))
            extra = sorted(set(replacements) - expected)
            raise TensorHeapError(
                f"complete successor names changed: missing={missing}, extra={extra}"
            )
        if any(len(segments) != 1 for segments in self._segments.values()):
            raise TensorHeapError("complete successor refuses segmented Data")
        committed_keys = [
            _storage_key(segments[0]) for segments in self._segments.values()
            if has_backing_storage(segments[0])
        ]
        if len(committed_keys) != len(set(committed_keys)):
            raise TensorHeapError("complete successor refuses aliased Data schema")
        candidate_storages: set[tuple[str, int]] = set()
        coverage: list[TensorHeapPhysicalCoverage] = []
        for name in sorted(replacements):
            prior = self._segments[name][0]
            tensor = replacements[name]
            self._validate_delta(
                name, tensor,
                {
                    _storage_key(value[0]) for value in self._segments.values()
                    if has_backing_storage(value[0])
                },
            )
            prior_descriptor = (
                prior.dtype, tuple(prior.shape), tuple(prior.stride()),
                int(prior.storage_offset()), int(prior.untyped_storage().nbytes()),
            )
            candidate_descriptor = (
                tensor.dtype, tuple(tensor.shape), tuple(tensor.stride()),
                int(tensor.storage_offset()), int(tensor.untyped_storage().nbytes()),
            )
            if candidate_descriptor != prior_descriptor:
                raise TensorHeapError(
                    f"complete successor physical schema changed for {name!r}"
                )
            key = _storage_key(tensor)
            if has_backing_storage(tensor) and key in candidate_storages:
                raise TensorHeapError("complete successor introduced a storage alias")
            candidate_storages.add(key)
            logical_bytes = int(tensor.numel() * tensor.element_size())
            storage_bytes = int(tensor.untyped_storage().nbytes())
            offset_bytes = int(tensor.storage_offset() * tensor.element_size())
            full = (
                tensor.is_contiguous() and offset_bytes == 0
                and logical_bytes == storage_bytes
            )
            if not full:
                raise TensorHeapError(
                    f"complete successor cannot prove full physical coverage for {name!r}"
                )
            coverage.append(TensorHeapPhysicalCoverage(
                name=name, logical_bytes=logical_bytes,
                storage_bytes=storage_bytes, storage_offset_bytes=offset_bytes,
                contiguous=True, policy="REQUIRE_COMPLETE_STORAGE_V1",
            ))
        retained = backing_storage_keys(replacements)
        if retained & backing_storage_keys(outputs or {}):
            raise TensorHeapError("public output aliases complete successor Data")
        attempt = self.prepare(
            replacements=replacements, outputs=outputs,
            contract_digest=contract_digest,
            causal_commitment=causal_commitment,
        )
        return replace(
            attempt,
            complete_successor=True,
            physical_coverage=tuple(coverage),
        )

    def begin_training_candidate(
        self, *, contract_digest: str, causal_commitment: str,
        mode: str = "FRESH_STORAGE", quota_lease: ResourceLease | None = None,
    ) -> TensorHeapTrainingCandidate:
        """Own candidate quota before any functional successor allocation.

        A caller executing under a complete TransitionLease must delegate that
        lease's candidate reservation here.  Standalone callers may omit it and
        retain the historical self-reservation behavior.
        """

        self._validate_committed()
        if mode != "FRESH_STORAGE":
            raise TensorHeapError("stable-slot training candidates are not implemented")
        if self._training_candidate is not None or self._prepared_successor is not None:
            raise TensorHeapError("TensorHeap already has a training candidate")
        if self._candidate_ledger is None:
            raise TensorHeapError("training candidate requires a device quota ledger")
        if quota_lease is None:
            # V1 preserves the physical schema exactly, so the maximum fresh
            # successor footprint equals committed resident Data bytes.
            quota = self._candidate_ledger.reserve(
                category="candidate", owner=self._candidate_owner,
                nbytes=self.resident_bytes,
            )
        else:
            if quota_lease.ledger is not self._candidate_ledger:
                raise TensorHeapError("training candidate quota uses another ledger")
            if quota_lease.category != "candidate":
                raise TensorHeapError("training candidate quota has the wrong category")
            if quota_lease.nbytes < self.resident_bytes:
                raise TensorHeapError("training candidate quota is below resident Data")
            try:
                self._candidate_ledger.validate_active(quota_lease)
            except Exception as exc:
                raise TensorHeapError("training candidate quota is not active") from exc
            quota = quota_lease
        candidate = TensorHeapTrainingCandidate(
            heap=self, base_root=self._root, contract_digest=contract_digest,
            causal_commitment=causal_commitment, quota_lease=quota,
        )
        self._training_candidate = candidate
        return candidate

    def adopt_training_candidate(
        self, candidate: TensorHeapTrainingCandidate, *,
        replacements: Mapping[str, torch.Tensor],
        outputs: Mapping[str, Any] | None = None,
    ) -> None:
        if self._training_candidate is not candidate or candidate._heap is not self:
            raise TensorHeapError("training candidate belongs to another authority")
        if candidate._state != "BEGUN":
            raise TensorHeapError("training candidate is not adoptable")
        try:
            candidate._attempt = self.prepare_complete_successor(
                replacements=replacements, outputs=outputs,
                contract_digest=candidate.contract_digest,
                causal_commitment=candidate.causal_commitment,
            )
            candidate._state = "ADOPTED"
        except BaseException:
            self.abort_training_candidate(candidate)
            raise

    def seal_training_candidate(
        self, candidate: TensorHeapTrainingCandidate,
    ) -> PreparedTensorHeapSuccessor:
        if self._training_candidate is not candidate or candidate._heap is not self:
            raise TensorHeapError("training candidate belongs to another authority")
        if candidate._state != "ADOPTED" or candidate._attempt is None:
            raise TensorHeapError("training candidate is not sealable")
        try:
            prepared = self.seal_successor(candidate._attempt)
        except BaseException:
            self.abort_training_candidate(candidate)
            raise
        prepared = replace(
            prepared,
            candidate_reserved_bytes=(
                0 if candidate._quota_lease is None else candidate._quota_lease.nbytes
            ),
        )
        assert self._prepared_successor is not None
        self._prepared_successor = (prepared, self._prepared_successor[1])
        candidate._prepared = prepared
        candidate._state = "SEALED"
        return prepared

    def abort_training_candidate(self, candidate: TensorHeapTrainingCandidate) -> None:
        if self._prepared_install is not None:
            raise TensorHeapError("training candidate has an active authority install")
        if self._training_candidate is not candidate or candidate._heap is not self:
            raise TensorHeapError("training candidate belongs to another authority")
        if candidate._prepared is not None and self._prepared_successor is not None:
            if self._prepared_successor[0] is candidate._prepared:
                self._prepared_successor = None
        if self._validated is candidate._attempt:
            self._validated = None
        candidate._attempt = None
        candidate._prepared = None
        candidate._state = "ABORTED"
        if candidate._quota_lease is not None:
            candidate._quota_lease.ledger.release(candidate._quota_lease)
            candidate._quota_lease = None
        self._training_candidate = None

    def seal_successor(
        self, attempt: TensorHeapAttempt,
    ) -> PreparedTensorHeapSuccessor:
        """Validate and seal a complete successor without publishing it."""

        if not attempt.complete_successor:
            raise TensorHeapError("only a complete successor can be sealed")
        self.validate(attempt)
        all_tensors = tuple(
            tensor for segments in attempt.tensors.values() for tensor in segments
        )
        prepared = PreparedTensorHeapSuccessor(
            prior_root=self._root,
            candidate_root=TensorHeapRoot(
                TENSOR_HEAP_SCHEMA, attempt.next_version, attempt.content_root,
                tuple(sorted(attempt.tensors)), _unique_nbytes(all_tensors),
            ),
            replaced=attempt.replaced,
            physical_coverage=attempt.physical_coverage,
            delta_bytes=attempt.delta_bytes,
            delta_hash_bytes=attempt.delta_hash_bytes,
            delta_provenance=attempt.delta_provenance,
            completion_fence=attempt.completion_fence,
        )
        self._validated = None
        self._prepared_successor = (prepared, attempt)
        return prepared

    def abort_prepared(self, prepared: PreparedTensorHeapSuccessor) -> None:
        """Drop TensorHeap's only authority over an unpublished candidate."""

        if self._prepared_install is not None:
            raise TensorHeapError("prepared successor has an active authority install")
        if self._prepared_successor is None or self._prepared_successor[0] is not prepared:
            raise TensorHeapError("prepared successor belongs to another authority")
        self._prepared_successor = None
        candidate = self._training_candidate
        if candidate is not None and candidate._prepared is prepared:
            candidate._prepared = None
            candidate._attempt = None
            candidate._state = "ABORTED"
            if candidate._quota_lease is not None:
                candidate._quota_lease.ledger.release(candidate._quota_lease)
                candidate._quota_lease = None
            self._training_candidate = None

    def bind_publication_authority(self, authority: object) -> None:
        """Bind this heap once to the sole object allowed to install successors."""

        with self._publication_lock:
            if authority is None:
                raise TensorHeapError("publication authority is required")
            if self._publication_authority is not None:
                raise TensorHeapError("TensorHeap publication authority is already bound")
            if self._prepared_successor is not None:
                raise TensorHeapError("cannot bind authority with a prepared successor")
            self._publication_authority = authority

    def _prepare_authority_install(
        self, prepared: PreparedTensorHeapSuccessor, *, authority: object,
    ) -> _PreparedTensorHeapInstall:
        if authority is not self._publication_authority:
            raise TensorHeapError("TensorHeap publication authority differs")
        if self._prepared_install is not None:
            raise TensorHeapError("TensorHeap already has a prepared install")
        if self._prepared_successor is None or self._prepared_successor[0] is not prepared:
            raise TensorHeapError("prepared successor belongs to another authority")
        if prepared.prior_root != self._root:
            raise TensorHeapError("prepared successor targets a stale Data root")
        if not prepared.completion_fence.complete:
            raise TensorHeapError("prepared successor completion fence is incomplete")
        attempt = self._prepared_successor[1]
        self.validate(attempt)
        candidate = self._training_candidate
        if (
            candidate is None or candidate._prepared is not prepared
            or candidate._quota_lease is None
        ):
            raise TensorHeapError("prepared successor lacks candidate quota ownership")
        candidate._quota_lease.ledger.validate_active(candidate._quota_lease)
        view = _heap_view(
            root=prepared.candidate_root,
            segments=attempt.tensors,
            tensor_versions=attempt.tensor_versions,
        )
        install = _PreparedTensorHeapInstall(
            heap=self, authority=authority, successor=prepared, view=view,
            quota_lease_token=candidate._quota_lease.token,
            quota_lease_bytes=candidate._quota_lease.nbytes,
        )
        self._validated = None
        self._prepared_install = install
        return install

    def _validate_authority_install(
        self, install: _PreparedTensorHeapInstall, *, authority: object,
    ) -> None:
        if authority is not self._publication_authority:
            raise TensorHeapError("TensorHeap publication authority differs")
        if self._prepared_install is not install or install.heap is not self:
            raise TensorHeapError("TensorHeap install capability is not active")
        if install.authority is not authority:
            raise TensorHeapError("TensorHeap install capability changed authority")
        if self._root != install.successor.prior_root:
            raise TensorHeapError("TensorHeap install targets a stale Data root")
        if self._prepared_successor is None or self._prepared_successor[0] is not install.successor:
            raise TensorHeapError("TensorHeap install successor changed")

    @contextmanager
    def _authority_publication_guard(
        self, install: _PreparedTensorHeapInstall, *, authority: object,
    ):
        """Serialize validation through the final ProcessSnapshot assignment."""

        with self._publication_lock:
            self._validate_authority_install(install, authority=authority)
            yield

    def _commit_prevalidated_install(
        self, install: _PreparedTensorHeapInstall,
    ) -> None:
        """Exception-free assignments after `_validate_authority_install`."""

        self._committed = install.view
        candidate = self._training_candidate
        if candidate is not None:
            candidate._quota_lease = None
            candidate._attempt = None
            candidate._prepared = None
            candidate._state = "COMMITTED"
        self._training_candidate = None
        self._prepared_successor = None
        self._prepared_install = None

    def _abort_authority_install(
        self, install: _PreparedTensorHeapInstall, *, authority: object,
    ) -> None:
        self._validate_authority_install(install, authority=authority)
        self._prepared_install = None

    @staticmethod
    def _validate_delta(
        name: str, tensor: torch.Tensor,
        committed_storage: set[tuple[str, int]],
    ) -> None:
        if type(name) is not str or not torch.is_tensor(tensor):
            raise TensorHeapError("TensorHeap delta requires named tensors")
        if tensor.requires_grad:
            raise TensorHeapError("TensorHeap delta must be detached")
        if has_backing_storage(tensor) and _storage_key(tensor) in committed_storage:
            raise TensorHeapError("TensorHeap delta aliases committed Data")

    def validate(self, attempt: TensorHeapAttempt) -> None:
        self._validated = None
        if not isinstance(attempt, TensorHeapAttempt):
            raise TensorHeapError("attempt belongs to another Data authority")
        self._validate_committed()
        if attempt.next_version != self._root.version + 1:
            raise TensorHeapError("TensorHeap attempt version changed")
        if attempt.base_content_root != self._root.content_root:
            raise TensorHeapError("TensorHeap attempt belongs to another root")
        current = {
            name: tuple(_version(tensor) for tensor in segments)
            for name, segments in attempt.tensors.items()
        }
        if current != dict(attempt.tensor_versions):
            raise TensorHeapError("TensorHeap candidate changed before publication")
        self._validated = attempt

    def commit(self, attempt: TensorHeapAttempt) -> None:
        if attempt.complete_successor:
            raise TensorHeapError(
                "complete successors require ProcessAuthority publication"
            )
        if self._validated is not attempt:
            raise TensorHeapError("TensorHeap attempt was not validated")
        self._validated = None
        segments = dict(attempt.tensors)
        versions = dict(attempt.tensor_versions)
        all_tensors = tuple(
            tensor for values in segments.values() for tensor in values
        )
        root = TensorHeapRoot(
            TENSOR_HEAP_SCHEMA, attempt.next_version, attempt.content_root,
            tuple(sorted(segments)), _unique_nbytes(all_tensors),
        )
        self._committed = _heap_view(
            root=root, segments=segments, tensor_versions=versions,
        )

    def abort(self, attempt: TensorHeapAttempt | None = None) -> None:
        if self._validated is attempt:
            self._validated = None

    def snapshot(self) -> ContinuationBundle:
        self._validate_committed()
        tensors = {name: self.read(name) for name in self._segments}
        return build_continuation(
            session_id=self._session_id, continuation_id=self._continuation_id,
            tensors=tensors, metadata={
                "schema": TENSOR_HEAP_SCHEMA,
                "tensor_heap_content_root": self._root.content_root,
            }, version=self._root.version, produced_by=TENSOR_HEAP_SCHEMA,
        )

    def destroy(self) -> None:
        if self._training_candidate is not None:
            self.abort_training_candidate(self._training_candidate)
        self._committed = _heap_view(
            root=TensorHeapRoot(TENSOR_HEAP_SCHEMA, 0, "", (), 0),
            segments={}, tensor_versions={},
        )
        self._seeded = False
        self._validated = None
        self._prepared_successor = None
        self._prepared_install = None

    def _validate_committed(self) -> None:
        self._require_seeded()
        current = {
            name: tuple(_version(tensor) for tensor in segments)
            for name, segments in self._segments.items()
        }
        if current != self._versions:
            raise TensorHeapError("committed TensorHeap storage changed")

    def _require_seeded(self) -> None:
        if not self._seeded:
            raise TensorHeapError("TensorHeap is not live")


__all__ = [
    "PreparedTensorHeapSuccessor", "TENSOR_HEAP_SCHEMA", "TensorHeap",
    "TensorHeapAttempt", "TensorHeapError", "TensorHeapPhysicalCoverage",
    "TensorHeapRoot", "TensorHeapTrainingCandidate", "TensorHeapView",
]
